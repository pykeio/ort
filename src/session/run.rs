#[cfg(all(feature = "std", not(all(target_family = "wasm", target_os = "unknown"))))]
use alloc::sync::Arc;
use alloc::{ffi::CString, format};
#[cfg(not(all(target_family = "wasm", target_os = "unknown")))]
use core::ffi::c_void;
use core::{
	ffi::c_char,
	iter,
	ptr::{self, NonNull},
	slice
};

use smallvec::SmallVec;

#[cfg(all(feature = "std", not(all(target_family = "wasm", target_os = "unknown"))))]
use super::r#async::{AsyncInferenceContext, InferenceFut, InferenceFutInner, async_callback};
use super::{
	Session, SessionInputValue, SessionInputs, SessionOutputs,
	run_options::{RunOptions, SelectedOutputMarker, UntypedRunOptions}
};
#[cfg(not(all(target_family = "wasm", target_os = "unknown")))]
use super::{
	io_binding::{BoundOutput, IoBinding},
	run_options::NoSelectedOutputs
};
#[cfg(not(all(target_family = "wasm", target_os = "unknown")))]
use crate::value::{DynTensor, ValueInner, ValueType};
use crate::{
	AsPointer,
	error::{Error, ErrorCode, Result},
	ortsys,
	util::{STACK_SESSION_INPUTS, STACK_SESSION_OUTPUTS, with_cstr_ptr_array},
	value::DynValue
};

/// Ensures each output doesn't share its data with an input or another output.
#[cfg(not(all(target_family = "wasm", target_os = "unknown")))]
pub(super) struct OutputAliasGuard {
	seen: SmallVec<[*const c_void; STACK_SESSION_INPUTS]>,
	// sequence elements cant be accessed without copying them so we cant tell if an output aliases an input sequence
	// (the concern with that isnt mutability but UAF when we drop the original elements' backings)
	sequences: Vec<Arc<ValueInner>>
}

#[cfg(not(all(target_family = "wasm", target_os = "unknown")))]
impl OutputAliasGuard {
	pub fn new() -> Self {
		Self {
			seen: SmallVec::new(),
			sequences: Vec::new()
		}
	}

	pub(crate) fn add(&mut self, value: &Arc<ValueInner>) {
		if let Some(data_ptr) = value.data_ptr() {
			self.seen.push(data_ptr);
		}

		if value.has_borrowed_elements() {
			value.for_each_data_ptr(&mut |data_ptr| self.seen.push(data_ptr));
			self.sequences.push(Arc::clone(value));
		}
	}

	pub(crate) fn unalias(&mut self, mut output: DynValue) -> Result<DynValue> {
		if let ValueType::Sequence(el_ty) = &output.inner.dtype {
			output.set_sequence_backing(
				self.sequences
					.iter()
					.filter(|i| match &i.dtype {
						// retain any elements which could conceivably be aliased
						ValueType::Sequence(inp_el_ty) => match (&**el_ty, &**inp_el_ty) {
							(ValueType::Tensor { ty, .. }, ValueType::Tensor { ty: input_ty, .. }) => ty == input_ty,
							_ => true
						},
						_ => false
					})
					.cloned()
					.collect()
			);
			return Ok(output);
		}

		let Some(data_ptr) = output.inner.data_ptr() else {
			return Ok(output);
		};

		if !self.seen.contains(&data_ptr) {
			self.seen.push(data_ptr);
			return Ok(output);
		}

		let tensor: &DynTensor = unsafe { output.transmute_type_ref() };
		let memory_info = output.inner.memory_info.as_ref().expect("infallible");
		let copy = tensor.to(memory_info.allocation_device(), memory_info.device_id())?.into_dyn();
		self.add(&copy.inner);
		Ok(copy)
	}
}

super::mut_methods! {
	/// Run input data through the ONNX graph, performing inference.
	///
	/// See [`crate::inputs!`] for a convenient macro which will help you create your session inputs from `ndarray`s or
	/// other data. You can also provide a `Vec`, array, or `HashMap` of [`Value`]s if you create your inputs
	/// dynamically.
	///
	/// ```
	/// # use std::sync::Arc;
	/// # use ort::{session::{RunOptions, Session}, value::{Value, ValueType, TensorRef, TensorElementType}};
	/// # fn main() -> ort::Result<()> {
	/// # let env = ort_test_util::test_env().clone();
	/// let mut session = Session::builder(&env)?.commit_from_file("tests/data/upsample.onnx")?;
	/// let input = ndarray::Array4::<f32>::zeros((1, 64, 64, 3));
	/// let outputs = session.run(ort::inputs![TensorRef::from_array_view(&input)?])?;
	/// # 	Ok(())
	/// # }
	/// ```
	#[cfg(not(all(target_family = "wasm", target_os = "unknown")))]
	pub fn run['s, 'i, 'v: 'i, const N: usize](&'s mut self, input_values: impl Into<SessionInputs<'i, 'v, N>>) -> Result<SessionOutputs<'s>> {
		match input_values.into() {
			SessionInputs::ValueSlice(input_values) => {
				self.run_inner(self.inputs.iter().map(|input| input.name()).collect(), input_values.iter().collect(), None)
			}
			SessionInputs::ValueArray(input_values) => {
				self.run_inner(self.inputs.iter().map(|input| input.name()).collect(), input_values.iter().collect(), None)
			}
			SessionInputs::ValueMap(input_values) => {
				self.run_inner(input_values.iter().map(|(k, _)| k.as_ref()).collect(), input_values.iter().map(|(_, v)| v).collect(), None)
			}
		}
	}

	/// Run input data through the ONNX graph, performing inference, with a [`RunOptions`] struct. The most common usage
	/// of `RunOptions` is to allow the session run to be terminated from a different thread.
	///
	/// ```no_run
	/// # // no_run because upsample.onnx is too simple of a model for the termination signal to be reliable enough
	/// # use std::sync::Arc;
	/// # use ort::{session::{Session, RunOptions}, value::{Value, ValueType, TensorRef, TensorElementType}};
	/// # fn main() -> ort::Result<()> {
	/// # 	let env = ort_test_util::test_env().clone();
	/// # 	let mut session = Session::builder(&env)?.commit_from_file("tests/data/upsample.onnx")?;
	/// # 	let input = Value::from_array(ndarray::Array4::<f32>::zeros((1, 64, 64, 3)))?;
	/// let run_options = Arc::new(RunOptions::new()?);
	///
	/// let run_options_ = Arc::clone(&run_options);
	/// std::thread::spawn(move || {
	/// 	let _ = run_options_.terminate();
	/// });
	///
	/// let res = session.run_with_options(ort::inputs![&input], &*run_options);
	/// // upon termination, the session will return an `Error::SessionRun` error.
	/// assert_eq!(
	/// 	&res.unwrap_err().to_string(),
	/// 	"Failed to run inference on model: Exiting due to terminate flag being set to true."
	/// );
	/// # 	Ok(())
	/// # }
	/// ```
	#[cfg(not(all(target_family = "wasm", target_os = "unknown")))]
	pub fn run_with_options['r, 's: 'r, 'i, 'v: 'i, O: SelectedOutputMarker, const N: usize](
		&'s mut self,
		input_values: impl Into<SessionInputs<'i, 'v, N>>,
		run_options: &'r RunOptions<O>
	) -> Result<SessionOutputs<'r>> {
		match input_values.into() {
			SessionInputs::ValueSlice(input_values) => {
				self.run_inner(self.inputs.iter().map(|input| input.name()).collect(), input_values.iter().collect(), Some(&run_options.inner))
			}
			SessionInputs::ValueArray(input_values) => {
				self.run_inner(self.inputs.iter().map(|input| input.name()).collect(), input_values.iter().collect(), Some(&run_options.inner))
			}
			SessionInputs::ValueMap(input_values) => {
				self.run_inner(input_values.iter().map(|(k, _)| k.as_ref()).collect(), input_values.iter().map(|(_, v)| v).collect(), Some(&run_options.inner))
			}
		}
	}

	#[cfg(not(all(target_family = "wasm", target_os = "unknown")))]
	pub fn run_binding['b, 's: 'b](&'s mut self, binding: &'b IoBinding) -> Result<SessionOutputs<'b>> {
		self.run_binding_inner(binding, None, true)
	}

	#[cfg(not(all(target_family = "wasm", target_os = "unknown")))]
	pub fn run_binding_with_options['r, 'b, 's: 'b](
		&'s mut self,
		binding: &'b IoBinding,
		run_options: &'r RunOptions<NoSelectedOutputs>
	) -> Result<SessionOutputs<'b>> {
		self.run_binding_inner(binding, Some(run_options), true)
	}

	/// Asynchronously run input data through the ONNX graph, performing inference.
	///
	/// Inference will be performed on a thread in the session's thread pool. **Thus, the session must have been
	/// configured to have multiple intra-op threads**; see [`SessionBuilder::with_intra_threads`].
	///
	/// See [`crate::inputs!`] for a convenient macro which will help you create your session inputs from `ndarray`s or
	/// other data. You can also provide a `Vec`, array, or `HashMap` of [`Value`]s if you create your inputs
	/// dynamically.
	///
	/// ```
	/// # use std::sync::Arc;
	/// # use ort::{session::{Session, RunOptions}, value::{Value, ValueType, Tensor, TensorElementType}};
	/// # fn main() -> ort::Result<()> { tokio::runtime::Builder::new_current_thread().enable_all().build().unwrap().block_on(async {
	/// # let env = ort_test_util::test_env().clone();
	/// let mut session = Session::builder(&env)?.with_intra_threads(2)?.commit_from_file("tests/data/upsample.onnx")?;
	/// let input = ndarray::Array4::<f32>::zeros((1, 64, 64, 3));
	/// let options = RunOptions::new()?;
	/// let outputs = session.run_async(ort::inputs![Tensor::from_array(input)?], &options)?.await?;
	/// # 	Ok(())
	/// # }) }
	/// ```
	///
	/// ## Cancellation safety
	/// This function is *cancel-safe*, though note that ONNX Runtime will not terminate execution immediately (only
	/// between kernel launches). It is for this reason that **only owned tensors** are accepted.
	#[cfg(all(feature = "std", not(all(target_family = "wasm", target_os = "unknown"))))]
	#[cfg_attr(docsrs, doc(cfg(feature = "std")))]
	pub fn run_async['r, 's: 'r, 'i, O: SelectedOutputMarker, const N: usize](
		&'s mut self,
		input_values: impl Into<SessionInputs<'i, 'static, N>>,
		run_options: &'r RunOptions<O>
	) -> Result<InferenceFut<'r>> {
		match input_values.into() {
			SessionInputs::ValueSlice(input_values) => {
				self.run_inner_async(self.inputs.iter().map(|input| input.name()).collect(), input_values.iter().collect(), &run_options.inner)
			}
			SessionInputs::ValueArray(input_values) => {
				self.run_inner_async(self.inputs.iter().map(|input| input.name()).collect(), input_values.iter().collect(), &run_options.inner)
			}
			SessionInputs::ValueMap(input_values) => {
				self.run_inner_async(input_values.iter().map(|(k, _)| k.as_ref()).collect(), input_values.iter().map(|(_, v)| v).collect(), &run_options.inner)
			}
		}
	}
}

super::mut_methods! {
	/// Run input data through the ONNX graph, performing inference.
	///
	/// See [`crate::inputs!`] for a convenient macro which will help you create your session inputs from `ndarray`s or
	/// other data. You can also provide a `Vec`, array, or `HashMap` of [`Value`]s if you create your inputs
	/// dynamically.
	///
	/// ```
	/// # use std::sync::Arc;
	/// # use ort::{session::{Session, RunOptions}, value::{Value, ValueType, TensorRef, TensorElementType}};
	/// # fn main() -> ort::Result<()> { tokio::runtime::Builder::new_current_thread().enable_all().build().unwrap().block_on(async {
	/// # let env = ort_test_util::test_env().clone();
	/// let mut session = Session::builder(&env)?.with_intra_threads(2)?.commit_from_file("tests/data/upsample.onnx")?;
	/// let input = ndarray::Array4::<f32>::zeros((1, 64, 64, 3));
	/// let options = RunOptions::new()?;
	/// let outputs = session.run_async(ort::inputs![TensorRef::from_array_view(&input)?], &options)?.await?;
	/// # 	Ok(())
	/// # }) }
	/// ```
	#[cfg(all(target_family = "wasm", target_os = "unknown"))]
	pub async fn run_async['r, 's: 'r, 'i, O: SelectedOutputMarker, const N: usize](
		&'s mut self,
		input_values: impl Into<SessionInputs<'i, 'static, N>>,
		run_options: &'r RunOptions<O>
	) -> Result<SessionOutputs<'r>> {
		match input_values.into() {
			SessionInputs::ValueSlice(input_values) => {
				self.run_inner_async(self.inputs.iter().map(|input| input.name()).collect(), input_values.iter().collect(), &run_options.inner).await
			}
			SessionInputs::ValueArray(input_values) => {
				self.run_inner_async(self.inputs.iter().map(|input| input.name()).collect(), input_values.iter().collect(), &run_options.inner).await
			}
			SessionInputs::ValueMap(input_values) => {
				self.run_inner_async(input_values.iter().map(|(k, _)| k.as_ref()).collect(), input_values.iter().map(|(_, v)| v).collect(), &run_options.inner).await
			}
		}
	}
}

impl Session {
	#[cfg(not(all(target_family = "wasm", target_os = "unknown")))]
	fn run_inner<'i, 'r, 's: 'r, 'v: 'i>(
		// Yes, the internal run functions take `&self`. In a perfect world, the public functions would take `&self`
		// too. But we don't live in a perfect world, and ONNX Runtime's own `Run` is **not thread safe** (despite
		// Microsoft saying it should be years ago!). You may modify those functions to take `&self` and run your models
		// from a bunch of threads without a care in the world, and everything may *seem* fine, but that's the beauty of
		// undefined behavior - it's undefined! You have no idea what could be going wrong behind the scenes. At least
		// EPs like CUDA have the decency to outright crash the process most of the time. The internal run functions
		// will stay `&self` on the off chance that MS stumbles their way into asking Copilot to fix the thread safety
		// of `Run`; if, by some miracle, it actually manages to do that, we can then make the other functions `&self`
		// with minimal changes.
		//
		// If you decide to change the run functions to take `&self` before then, you forfeit your rights to complain to
		// me when your app crashes or data gets corrupted or your machine blows up. If you submit that change in a PR,
		// you give me the right to repeatedly hit you over the head with a cartoon caveman's club. This comment is
		// legally binding.
		&'s self,
		input_names: SmallVec<[&str; STACK_SESSION_INPUTS]>,
		input_values: SmallVec<[&'i SessionInputValue<'v>; STACK_SESSION_INPUTS]>,
		run_options: Option<&'r UntypedRunOptions>
	) -> Result<SessionOutputs<'r>> {
		self.inner.wait_for_async_run();

		if input_values.len() > input_names.len() {
			// If we provide more inputs than the model expects with `ort::inputs![a, b, c]`, then we get an
			// `input_names` shorter than `inputs`. ONNX Runtime will attempt to look up the name of all
			// inputs before doing any checks, thus going out of bounds of `input_names` and triggering a
			// segfault, so we check that condition here. This will never trip for `ValueMap` inputs since
			// the number of names & values is always equal as it's a vec of tuples.
			return Err(Error::new_with_code(
				ErrorCode::InvalidArgument,
				format!("{} inputs were provided, but the model only accepts {}.", input_values.len(), input_names.len())
			));
		}

		let (output_names, mut output_tensors) = match run_options {
			Some(r) => r.outputs.resolve_outputs(&self.outputs)?,
			None => (self.outputs.iter().map(|o| o.name()).collect(), iter::repeat_with(|| None).take(self.outputs.len()).collect())
		};
		let mut output_value_ptrs: SmallVec<[*mut ort_sys::OrtValue; STACK_SESSION_OUTPUTS]> = output_tensors
			.iter_mut()
			.map(|c| match c {
				Some(v) => v.ptr_mut(),
				None => ptr::null_mut()
			})
			.collect();
		let input_value_ptrs: SmallVec<[*const ort_sys::OrtValue; STACK_SESSION_INPUTS]> = input_values.iter().map(|c| c.ptr()).collect();

		let mut alias_guard = OutputAliasGuard::new();
		for value in input_values
			.iter()
			.map(|input| &input.inner)
			.chain(output_tensors.iter().flatten().map(|output| &output.inner))
		{
			alias_guard.add(value);
		}

		let run_options_ptr = if let Some(run_options) = &run_options { run_options.ptr.as_ptr() } else { ptr::null() };

		with_cstr_ptr_array(&input_names, &mut |input_name_ptrs| {
			with_cstr_ptr_array(&output_names, &mut |output_name_ptrs| {
				ortsys![
					unsafe Run(
						self.inner.session_ptr.as_ptr(),
						run_options_ptr,
						input_name_ptrs.as_ptr(),
						input_value_ptrs.as_ptr(),
						input_value_ptrs.len(),
						output_name_ptrs.as_ptr(),
						output_name_ptrs.len(),
						output_value_ptrs.as_mut_ptr()
					)?
				];
				Ok(())
			})
		})?;

		let outputs: SmallVec<[(DynValue, bool); STACK_SESSION_OUTPUTS]> = output_tensors
			.into_iter()
			.enumerate()
			.map(|(i, v)| match v {
				Some(value) => (value, true),
				None => (
					unsafe {
						DynValue::from_session_output_ptr(
							NonNull::new(output_value_ptrs[i]).expect("OrtValue ptr returned from session Run should not be null"),
							&self.inner
						)
					},
					false
				)
			})
			.collect();
		// split so we take ownership before doing anything fallible
		let outputs = outputs
			.into_iter()
			.map(|(value, preallocated)| if preallocated { Ok(value) } else { alias_guard.unalias(value) })
			.collect::<Result<_>>()?;

		Ok(SessionOutputs::new(output_names, outputs))
	}

	#[cfg(not(all(target_family = "wasm", target_os = "unknown")))]
	pub(crate) fn run_binding_inner<'r, 'b, 's: 'b>(
		&'s self, // `RunWithBinding` is also not thread safe.
		binding: &'b IoBinding,
		run_options: Option<&'r RunOptions<NoSelectedOutputs>>,
		unalias_outputs: bool
	) -> Result<SessionOutputs<'b>> {
		use crate::util::run_on_drop;

		self.inner.wait_for_async_run();
		binding.rebind_dirty_inputs()?;
		binding.prepare_outputs()?;

		let run_options_ptr = if let Some(run_options) = run_options { run_options.ptr() } else { ptr::null() };
		ortsys![unsafe RunWithBinding(self.inner.ptr().cast_mut(), run_options_ptr, binding.ptr())?];

		let mut count = binding.output_values.len();
		if count > 0 {
			let mut output_values_ptr: *mut *mut ort_sys::OrtValue = ptr::null_mut();
			ortsys![unsafe GetBoundOutputValues(binding.ptr(), self.inner.allocator.ptr().cast_mut(), &mut output_values_ptr, &mut count)?; nonNull(output_values_ptr)];

			let _guard = run_on_drop(|| unsafe {
				self.inner.allocator.free(output_values_ptr.as_ptr());
			});
			let output_values: SmallVec<[DynValue; STACK_SESSION_OUTPUTS]> = unsafe { slice::from_raw_parts(output_values_ptr.as_ptr(), count) }
				.iter()
				.zip(binding.output_values.iter())
				.map(|(ptr, (_, bound_value))| {
					let mut value = unsafe {
						DynValue::from_session_output_ptr(
							NonNull::new(*ptr).expect("OrtValue ptrs returned by GetBoundOutputValues should not be null"),
							&self.inner
						)
					};
					if let BoundOutput::Value(bound_value) = bound_value {
						value.share_allocator_of(bound_value);
					}
					value
				})
				.collect();
			let output_values = if unalias_outputs {
				let mut alias_guard = OutputAliasGuard::new();
				for input in binding.bound_inputs() {
					alias_guard.add(input);
				}
				output_values.into_iter().map(|value| alias_guard.unalias(value)).collect::<Result<_>>()?
			} else {
				output_values
			};

			binding.track_outputs(output_values.iter().map(|value| &value.inner));

			Ok(SessionOutputs::new(binding.output_values.iter().map(|(k, _)| k.as_str()).collect(), output_values))
		} else {
			Ok(SessionOutputs::new_empty())
		}
	}

	#[cfg(all(feature = "std", not(all(target_family = "wasm", target_os = "unknown"))))]
	fn run_inner_async<'i, 'r, 's: 'r>(
		&'s self, // Yes, `RunAsync` is also not thread safe. That doesn't make a whole lot of sense.
		input_names: SmallVec<[&str; STACK_SESSION_INPUTS]>,
		input_values: SmallVec<[&SessionInputValue<'static>; STACK_SESSION_INPUTS]>,
		run_options: &'r Arc<UntypedRunOptions>
	) -> Result<InferenceFut<'r>> {
		// An abandoned run still holds onto its preallocated outputs until it finishes.
		self.inner.wait_for_async_run();

		if input_values.len() > input_names.len() {
			return Err(Error::new_with_code(
				ErrorCode::InvalidArgument,
				format!("{} inputs were provided, but the model only accepts {}.", input_values.len(), input_names.len())
			));
		}

		// This can fail, so do it before leaking anything.
		let (output_names, mut output_tensors) = run_options.outputs.resolve_outputs(&self.outputs)?;

		// Convert every name before leaking any of them, so an invalid name doesn't leak the ones before it.
		let input_name_ptrs = input_names
			.into_iter()
			.map(|name| CString::new(name.as_bytes()))
			.collect::<Result<SmallVec<[CString; STACK_SESSION_INPUTS]>, _>>()?
			.into_iter()
			.map(|s| s.into_raw().cast_const())
			.collect::<SmallVec<[*const c_char; STACK_SESSION_INPUTS]>>();

		let mut input_inner_holders = SmallVec::with_capacity(input_values.len());
		let mut input_ort_values = SmallVec::with_capacity(input_values.len());
		for input in input_values {
			input_ort_values.push(input.ptr());
			input_inner_holders.push(Arc::clone(match input {
				SessionInputValue::ViewMut(v) => &(**v).inner,
				SessionInputValue::View(v) => &(**v).inner,
				SessionInputValue::Owned(v) => &v.inner
			}));
		}

		let output_name_ptrs = output_names
			.iter()
			.map(|n| CString::new(*n).unwrap_or_else(|_| unreachable!()))
			.map(|n| n.into_raw().cast_const())
			.collect();
		let output_tensor_ptrs = output_tensors
			.iter_mut()
			.map(|c| match c {
				Some(v) => v.ptr_mut(),
				None => ptr::null_mut()
			})
			.collect();

		let async_inner = Arc::new(InferenceFutInner::new(Arc::clone(run_options)));

		// Avoid creating AsyncInferenceContext on the stack since it is a very large struct. Instead, create it on the
		// heap and then fill it with values.
		let mut ctx = Box::<AsyncInferenceContext>::new_uninit();
		unsafe {
			use core::ptr::write;

			let ctx = ctx.as_mut_ptr();
			write(&raw mut (*ctx).inner, Arc::clone(&async_inner));
			// everything allocated within `run_inner_async` needs to be kept alive until we are certain inference has
			// completed and ONNX Runtime no longer needs the data - i.e. when `async_callback` is called.
			// `async_callback` will free all of this data just like we do in `run_inner`
			write(&raw mut (*ctx).input_ort_values, input_ort_values);
			write(&raw mut (*ctx)._input_inner_holders, input_inner_holders);
			write(&raw mut (*ctx).input_name_ptrs, input_name_ptrs);
			write(&raw mut (*ctx).output_name_ptrs, output_name_ptrs);
			write(&raw mut (*ctx).output_names, output_names);
			write(&raw mut (*ctx).output_value_ptrs, output_tensor_ptrs);
			write(&raw mut (*ctx).output_values, output_tensors);
			write(&raw mut (*ctx).session_inner, Arc::clone(&self.inner));
		};
		let ctx = Box::leak(unsafe { ctx.assume_init() });
		crate::logging::create!(AsyncInferenceContext, ctx);

		self.inner.async_gate.begin();

		let res = ortsys![@ort:
			unsafe RunAsync(
				self.inner.session_ptr.as_ptr(),
				run_options.ptr.as_ptr(),
				ctx.input_name_ptrs.as_ptr(),
				ctx.input_ort_values.as_ptr(),
				ctx.input_ort_values.len(),
				ctx.output_name_ptrs.as_ptr(),
				ctx.output_name_ptrs.len(),
				ctx.output_value_ptrs.as_mut_ptr(),
				Some(async_callback),
				ctx as *mut _ as *mut ort_sys::c_void
			) as Result
		];
		if let Err(e) = res {
			// The callback is never called if `RunAsync` fails, so we have to free the context ourselves.
			self.inner.async_gate.end();

			let ctx = unsafe { Box::from_raw(ctx as *mut AsyncInferenceContext<'_>) };
			crate::logging::drop!(AsyncInferenceContext, &*ctx);
			ctx.free_name_ptrs();
			return Err(e);
		}

		Ok(InferenceFut::new(async_inner))
	}

	#[cfg(all(target_family = "wasm", target_os = "unknown"))]
	async fn run_inner_async<'i, 'r, 's: 'r>(
		&'s self,
		input_names: SmallVec<[&str; STACK_SESSION_INPUTS]>,
		input_values: SmallVec<[&SessionInputValue<'static>; STACK_SESSION_INPUTS]>,
		run_options: &'r UntypedRunOptions
	) -> Result<SessionOutputs<'r>> {
		if input_values.len() > input_names.len() {
			return Err(Error::new_with_code(
				ErrorCode::InvalidArgument,
				format!("{} inputs were provided, but the model only accepts {}.", input_values.len(), input_names.len())
			));
		}

		let (output_names, mut output_tensors) = run_options.outputs.resolve_outputs(&self.outputs)?;
		let mut output_value_ptrs: SmallVec<[*mut ort_sys::OrtValue; STACK_SESSION_OUTPUTS]> = output_tensors
			.iter_mut()
			.map(|c| match c {
				Some(v) => v.ptr_mut(),
				None => ptr::null_mut()
			})
			.collect();
		let input_value_ptrs: SmallVec<[*const ort_sys::OrtValue; STACK_SESSION_INPUTS]> = input_values.iter().map(|c| c.ptr()).collect();

		let status = ortsys![
			unsafe RunAsync(
				self.inner.session_ptr.as_ptr(),
				run_options.ptr.as_ptr(),
				&input_names,
				&input_value_ptrs,
				&output_names,
				&mut output_value_ptrs
			)
		]
		.await;
		unsafe { Error::result_from_status(status) }?;

		let outputs = output_tensors
			.into_iter()
			.enumerate()
			.map(|(i, v)| match v {
				Some(value) => value,
				None => unsafe {
					DynValue::from_session_output_ptr(
						NonNull::new(output_value_ptrs[i]).expect("OrtValue ptr returned from session Run should not be null"),
						&self.inner
					)
				}
			})
			.collect();

		Ok(SessionOutputs::new(output_names, outputs))
	}
}

#[cfg(all(test, not(all(target_family = "wasm", target_os = "unknown"))))]
mod tests {
	use alloc::sync::Arc;
	use core::hint::black_box;
	use std::collections::HashMap;

	use crate::{
		ErrorCode, Result,
		memory::{AllocationDevice, Allocator, AllocatorType, MemoryInfo, MemoryType},
		session::{OutputSelector, RunOptions, Session, SessionInputValue, SessionOutputs},
		test_util::test_env,
		value::{DynTensorValueType, DynValue, Sequence, SequenceValueType, Tensor, TensorRef, TensorValueType}
	};

	const PASSTHROUGH_MODEL: &str = "tests/data/passthrough.onnx";
	const SEQUENCE_PASSTHROUGH_MODEL: &str = "tests/data/sequence_passthrough.onnx";
	const MUL_ADD_MODEL: &str = "tests/data/mul_add.onnx";

	#[test]
	fn test_passthrough_output_noalias() -> Result<()> {
		let mut session = Session::builder(test_env())?.commit_from_file(PASSTHROUGH_MODEL)?;

		let data = vec![1.0_f32, 2.0, 3.0, 4.0];
		let (mut x, y) = {
			let mut outputs = session.run(crate::inputs![TensorRef::from_array_view(([4_usize], &*data))?])?;
			(outputs.remove("x").expect(""), outputs.remove("y").expect(""))
		};

		let (_, x_data) = x.try_extract_tensor_mut::<f32>()?;
		assert_ne!(x_data.as_ptr(), data.as_ptr());
		assert_eq!(x_data, data);
		x_data[0] = 42.0;
		assert_eq!(data[0], 1.0);

		drop(data);
		assert_eq!(x.try_extract_tensor::<f32>()?.1, [42.0, 2.0, 3.0, 4.0]);
		assert_eq!(y.try_extract_tensor::<f32>()?.1, [-1.0, -2.0, -3.0, -4.0]);

		Ok(())
	}

	#[test]
	fn test_duplicate_output_requested_once() -> Result<()> {
		let mut session = Session::builder(test_env())?.commit_from_file(PASSTHROUGH_MODEL)?;

		// y is already selected by default
		let options = RunOptions::new()?.with_outputs(OutputSelector::default().without("x").with("y"));
		let outputs = session.run_with_options(crate::inputs![Tensor::<f32>::from_array(([2_usize], vec![1.0, 2.0]))?], &options)?;
		assert_eq!(outputs.len(), 1);
		assert_eq!(outputs["y"].try_extract_tensor::<f32>()?.1, [-1.0, -2.0]);

		Ok(())
	}

	#[test]
	fn test_preallocated_output_in_use() -> Result<()> {
		let mut session = Session::builder(test_env())?.commit_from_file(PASSTHROUGH_MODEL)?;
		let input = |value: f32| Tensor::<f32>::from_array(([2_usize], vec![value; 2]));

		let options = RunOptions::new()?.with_outputs(OutputSelector::default().preallocate("y", Tensor::<f32>::new(&Allocator::default(), [2_usize])?));
		let first = session.run_with_options(crate::inputs![input(1.0)?], &options)?.remove("y").expect("");
		let (_, first_data) = first.try_extract_tensor::<f32>()?;
		assert_eq!(first_data, [-1.0, -1.0]);

		let err = session
			.run_with_options(crate::inputs![input(2.0)?], &options)
			.expect_err("should fail while the preallocated output is still in use");
		assert!(err.message().contains("still in use"), "{err}");
		assert_eq!(first_data, [-1.0, -1.0]);

		let copy = first.downcast::<DynTensorValueType>()?.clone();
		let second = session.run_with_options(crate::inputs![input(2.0)?], &options)?.remove("y").expect("");
		assert_eq!(second.try_extract_tensor::<f32>()?.1, [-2.0, -2.0]);
		assert_eq!(copy.try_extract_tensor::<f32>()?.1, [-1.0, -1.0]);

		assert!(session.run_with_options(crate::inputs![input(3.0)?], &options).is_err());
		drop(second);
		assert!(
			session
				.run_with_options(crate::inputs![Tensor::<i64>::from_array(([2_usize], vec![0; 2]))?], &options)
				.is_err()
		);
		session.run_with_options(crate::inputs![input(3.0)?], &options)?;

		Ok(())
	}

	#[test]
	#[cfg(feature = "std")]
	fn test_preallocated_output_after_abandoned_async_run() -> Result<()> {
		let mut session = Session::builder(test_env())?.with_intra_threads(2)?.commit_from_file(PASSTHROUGH_MODEL)?;
		let input = |value: f32| Tensor::<f32>::from_array(([2_usize], vec![value; 2]));

		let options = RunOptions::new()?.with_outputs(OutputSelector::default().preallocate("y", Tensor::<f32>::new(&Allocator::default(), [2_usize])?));
		for _ in 0..16 {
			drop(session.run_async(crate::inputs![input(1.0)?], &options)?);
			options.unterminate()?;
			let outputs = session.run_with_options(crate::inputs![input(2.0)?], &options)?;
			assert_eq!(outputs["y"].try_extract_tensor::<f32>()?.1, [-2.0, -2.0]);
		}

		Ok(())
	}

	#[test]
	fn test_bound_passthrough_output_noalias() -> Result<()> {
		let mut session = Session::builder(test_env())?.commit_from_file(PASSTHROUGH_MODEL)?;

		let cpu = MemoryInfo::new(AllocationDevice::CPU, 0, AllocatorType::Device, MemoryType::Default)?;
		let mut binding = session.create_binding()?;
		binding.bind_input("x", Tensor::<f32>::from_array(([3_usize], vec![1.0, 2.0, 3.0]))?)?;
		binding.bind_output_to_device("x", &cpu)?;
		binding.bind_output_to_device("y", &cpu)?;

		let mut x = session.run_binding(&binding)?.remove("x").expect("");
		let input_ptr = binding.input("x").expect("").try_extract_tensor::<f32>()?.1.as_ptr();
		assert_ne!(x.try_extract_tensor::<f32>()?.1.as_ptr(), input_ptr);

		x.try_extract_tensor_mut::<f32>()?.1[0] = 42.0;
		assert_eq!(binding.input("x").expect("").try_extract_tensor::<f32>()?.1, [1.0, 2.0, 3.0]);
		drop(binding);
		assert_eq!(x.try_extract_tensor::<f32>()?.1, [42.0, 2.0, 3.0]);

		Ok(())
	}

	#[test]
	#[cfg(feature = "std")]
	fn test_async_passthrough_output_noalias() -> Result<()> {
		let mut session = Session::builder(test_env())?.with_intra_threads(2)?.commit_from_file(PASSTHROUGH_MODEL)?;

		let input = Tensor::<f32>::from_array(([3_usize], vec![1.0, 2.0, 3.0]))?;
		let input_ptr = input.extract_tensor().1.as_ptr();

		let options = RunOptions::new()?;
		let rt = tokio::runtime::Builder::new_current_thread()
			.enable_all()
			.build()
			.expect("failed to build runtime");
		let mut outputs = rt.block_on(session.run_async(crate::inputs![input], &options)?)?;
		let x = outputs.remove("x").expect("");
		drop(outputs);

		assert_ne!(x.try_extract_tensor::<f32>()?.1.as_ptr(), input_ptr);
		assert_eq!(x.try_extract_tensor::<f32>()?.1, [1.0, 2.0, 3.0]);

		Ok(())
	}

	fn check_mul_add(outputs: &SessionOutputs<'_>) -> Result<()> {
		assert_eq!(outputs.len(), 2);
		assert_eq!(outputs["y"].try_extract_tensor::<f32>()?.1, [2.0, 4.0, 6.0]);
		assert_eq!(outputs["z"].try_extract_tensor::<f32>()?.1, [2.0, 4.0, 6.0]);
		Ok(())
	}

	#[test]
	fn test_run_input_forms() -> Result<()> {
		let mut session = Session::builder(test_env())?.commit_from_file(MUL_ADD_MODEL)?;
		let x = Tensor::<f32>::from_array(([1_usize, 3], vec![1.0, 2.0, 3.0]))?;
		let options = RunOptions::new()?;

		let slice: [SessionInputValue<'_>; 1] = [(&x).into()];
		check_mul_add(&session.run(slice.as_slice())?)?;
		check_mul_add(&session.run_with_options(slice.as_slice(), &options)?)?;

		check_mul_add(&session.run(vec![("x", SessionInputValue::from(&x))])?)?;
		check_mul_add(&session.run_with_options(vec![("x", SessionInputValue::from(x.view()))], &options)?)?;

		let map: HashMap<&str, SessionInputValue<'_>> = HashMap::from([("x", (&x).into())]);
		check_mul_add(&session.run(map)?)?;

		check_mul_add(&session.run_with_options(crate::inputs!["x" => &x], &options)?)?;
		Ok(())
	}

	#[test]
	#[cfg(feature = "std")]
	fn test_run_async_input_forms() -> Result<()> {
		let mut session = Session::builder(test_env())?.with_intra_threads(2)?.commit_from_file(MUL_ADD_MODEL)?;
		let x = || Tensor::<f32>::from_array(([1_usize, 3], vec![1.0, 2.0, 3.0]));
		let options = RunOptions::new()?;
		let rt = tokio::runtime::Builder::new_current_thread()
			.enable_all()
			.build()
			.expect("failed to build runtime");

		let slice: [SessionInputValue<'static>; 1] = [x()?.into()];
		check_mul_add(&rt.block_on(session.run_async(slice.as_slice(), &options)?)?)?;
		check_mul_add(&rt.block_on(session.run_async(crate::inputs!["x" => x()?], &options)?)?)?;
		check_mul_add(&rt.block_on(session.run_async(vec![("x", SessionInputValue::from(x()?))], &options)?)?)?;

		let err = rt
			.block_on(session.run_async(crate::inputs!["not_an_input" => x()?], &options)?)
			.expect_err("unknown input should be rejected");
		assert!(!err.message().is_empty());

		assert!(session.run_async(crate::inputs!["x\0" => x()?], &options).is_err());

		Ok(())
	}

	#[test]
	fn test_run_rejects_bad_inputs() -> Result<()> {
		let mut session = Session::builder(test_env())?.commit_from_file(MUL_ADD_MODEL)?;
		let x = Tensor::<f32>::from_array(([1_usize, 3], vec![1.0, 2.0, 3.0]))?;
		let options = RunOptions::new()?;

		let err = session.run(crate::inputs![&x, &x]).expect_err("extra inputs should be rejected");
		assert_eq!(err.code(), ErrorCode::InvalidArgument);
		let err = session
			.run_with_options(crate::inputs![&x, &x], &options)
			.expect_err("extra inputs should be rejected");
		assert_eq!(err.code(), ErrorCode::InvalidArgument);

		assert!(session.run(crate::inputs!["not_an_input" => &x]).is_err());

		assert!(
			session
				.run(crate::inputs![Tensor::<i64>::from_array(([1_usize, 3], vec![1, 2, 3]))?])
				.is_err()
		);
		assert!(
			session
				.run(crate::inputs![Tensor::<f32>::from_array(([1_usize, 4], vec![1.0; 4]))?])
				.is_err()
		);

		check_mul_add(&session.run(crate::inputs![&x])?)?;

		Ok(())
	}

	#[test]
	fn test_run_with_selected_outputs() -> Result<()> {
		let mut session = Session::builder(test_env())?.commit_from_file(MUL_ADD_MODEL)?;
		let x = Tensor::<f32>::from_array(([1_usize, 3], vec![1.0, 2.0, 3.0]))?;

		let options = RunOptions::new()?.with_outputs(OutputSelector::no_default().with("z"));
		let outputs = session.run_with_options(crate::inputs![&x], &options)?;
		assert_eq!(outputs.len(), 1);
		assert!(!outputs.contains_key("y"));
		assert_eq!(outputs["z"].try_extract_tensor::<f32>()?.1, [2.0, 4.0, 6.0]);
		drop(outputs);

		let options = RunOptions::new()?.with_outputs(OutputSelector::default().without("y"));
		let outputs = session.run_with_options(crate::inputs![&x], &options)?;
		assert_eq!(outputs.keys().collect::<Vec<_>>(), ["z"]);
		drop(outputs);

		let options = RunOptions::new()?.with_outputs(OutputSelector::no_default().with("does_not_exist"));
		assert!(session.run_with_options(crate::inputs![&x], &options).is_err());

		Ok(())
	}

	#[test]
	fn test_run_binding_with_options() -> Result<()> {
		let mut session = Session::builder(test_env())?.commit_from_file(MUL_ADD_MODEL)?;
		let cpu = MemoryInfo::default();
		let mut binding = session.create_binding()?;
		binding.bind_input("x", Tensor::<f32>::from_array(([1_usize, 3], vec![1.0, 2.0, 3.0]))?)?;
		binding.bind_output_to_device("y", &cpu)?;
		binding.bind_output_to_device("z", &cpu)?;

		let mut options = RunOptions::new()?;
		options.set_tag("bound run")?;
		check_mul_add(&session.run_binding_with_options(&binding, &options)?)?;

		binding.clear_outputs();
		assert!(session.run_binding(&binding).is_err());
		Ok(())
	}

	fn sequence_input() -> Result<Sequence<TensorValueType<f32>>> {
		Sequence::new([Tensor::<f32>::from_array(([2_usize], vec![1.0, 2.0]))?, Tensor::<f32>::from_array(([3_usize], vec![3.0, 4.0, 5.0]))?])
	}

	fn churn() {
		for _ in 0..64 {
			black_box([vec![f32::NAN; 2], vec![f32::NAN; 3]]);
		}
	}

	fn check_sequence_outputs(x: &DynValue, y: &DynValue) -> Result<()> {
		let x = x.view().downcast::<SequenceValueType<TensorValueType<f32>>>()?;
		let x: Vec<Vec<f32>> = x.iter().map(|t| t.extract_tensor().1.to_vec()).collect();
		assert_eq!(x, [vec![1.0, 2.0], vec![3.0, 4.0, 5.0]]);
		let y = y.view().downcast::<SequenceValueType<TensorValueType<f32>>>()?;
		let y: Vec<Vec<f32>> = y.iter().map(|t| t.extract_tensor().1.to_vec()).collect();
		assert_eq!(y, [vec![1.0, 2.0]]);
		Ok(())
	}

	#[test]
	fn test_sequence_passthrough_keepalive() -> Result<()> {
		let mut session = Session::builder(test_env())?.commit_from_file(SEQUENCE_PASSTHROUGH_MODEL)?;

		let input = sequence_input()?;
		let input_inner = Arc::downgrade(&input.inner);
		let (x, y) = {
			let mut outputs = session.run(crate::inputs![input])?;
			(outputs.remove("x").expect(""), outputs.remove("y").expect(""))
		};

		assert!(input_inner.upgrade().is_some());
		churn();
		check_sequence_outputs(&x, &y)?;
		drop(x);
		churn();
		assert_eq!(
			y.view()
				.downcast::<SequenceValueType<TensorValueType<f32>>>()?
				.get(0)
				.expect("")
				.extract_tensor()
				.1,
			[1.0, 2.0]
		);
		drop(y);
		assert!(input_inner.upgrade().is_none());

		Ok(())
	}

	#[test]
	fn test_bound_sequence_passthrough_keepalive() -> Result<()> {
		let mut session = Session::builder(test_env())?.commit_from_file(SEQUENCE_PASSTHROUGH_MODEL)?;

		let cpu = MemoryInfo::default();
		let mut binding = session.create_binding()?;
		binding.bind_input("x", sequence_input()?)?;
		binding.bind_output_to_device("x", &cpu)?;
		binding.bind_output_to_device("y", &cpu)?;

		let (x, y) = {
			let mut outputs = session.run_binding(&binding)?;
			(outputs.remove("x").expect(""), outputs.remove("y").expect(""))
		};
		drop(binding);
		churn();
		check_sequence_outputs(&x, &y)
	}

	#[test]
	#[cfg(feature = "std")]
	fn test_async_sequence_passthrough_keepalive() -> Result<()> {
		let mut session = Session::builder(test_env())?
			.with_intra_threads(2)?
			.commit_from_file(SEQUENCE_PASSTHROUGH_MODEL)?;

		let input = sequence_input()?;
		let input_inner = Arc::downgrade(&input.inner);
		let options = RunOptions::new()?;
		let rt = tokio::runtime::Builder::new_current_thread()
			.enable_all()
			.build()
			.expect("failed to build runtime");
		let (x, y) = {
			let mut outputs = rt.block_on(session.run_async(crate::inputs![input], &options)?)?;
			(outputs.remove("x").expect(""), outputs.remove("y").expect(""))
		};

		assert!(input_inner.upgrade().is_some());
		churn();
		check_sequence_outputs(&x, &y)?;
		drop((x, y));
		assert!(input_inner.upgrade().is_none());

		Ok(())
	}
}
