#[cfg(all(target_family = "wasm", target_os = "unknown"))]
use alloc::{boxed::Box, sync::Arc};
use alloc::{ffi::CString, format};
#[cfg(not(all(target_family = "wasm", target_os = "unknown")))]
use alloc::{sync::Arc, vec::Vec};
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
use super::r#async::{self, AsyncInferenceContext, InferenceFut, InferenceFutInner};
#[cfg(not(all(target_family = "wasm", target_os = "unknown")))]
use super::io_binding::{BoundOutput, IoBinding};
use super::{
	InputName, Session, SessionInputValue, SessionInputs, SessionOutputs,
	run_options::{OutputSelector, RunOptions, RunOptionsInner}
};
#[cfg(any(feature = "std", all(target_family = "wasm", target_os = "unknown")))]
use crate::session::OwnedSessionInputs;
use crate::{
	AsPointer,
	error::{Error, ErrorCode, Result},
	ortsys,
	session::{hints::NamedType, input::check_input_count, list_names},
	util::{STACK_SESSION_INPUTS, STACK_SESSION_OUTPUTS, with_cstr_ptr_array},
	value::DynValue
};
#[cfg(not(all(target_family = "wasm", target_os = "unknown")))]
use crate::{
	session::hints::FailedRun,
	value::{DynTensor, ValueInner, ValueType}
};

/// Ensures each output doesn't share its data with an input or another output.
#[cfg(not(all(target_family = "wasm", target_os = "unknown")))]
pub(crate) struct OutputAliasGuard {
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

impl Session {
	/// Run input data through the ONNX graph, performing inference.
	///
	/// See [`crate::inputs!`] for a convenient macro which will help you create your session inputs from `ndarray`s or
	/// other data. You can also provide a `Vec`, array, or `HashMap` of [`Value`](crate::value::Value)s if you create your inputs
	/// dynamically.
	///
	/// ```
	/// # use std::sync::Arc;
	/// # use ort::{session::{RunOptions, Session}, value::{Value, ValueType, TensorRef, TensorElementType}};
	/// # fn main() -> ort::Result<()> {
	/// let session = Session::builder()?.commit_from_file("tests/data/upsample.onnx")?;
	/// let input = ndarray::Array4::<f32>::zeros((1, 64, 64, 3));
	/// let outputs = session.run(ort::inputs![TensorRef::from_array_view(&input)?])?;
	/// # 	Ok(())
	/// # }
	/// ```
	#[cfg(not(all(target_family = "wasm", target_os = "unknown")))]
	pub fn run<'i, 'v: 'i, const N: usize>(&self, inputs: impl Into<SessionInputs<'i, 'v, N>>) -> Result<SessionOutputs> {
		let inputs = inputs.into().0;
		self.run_inner(inputs.names(&self.inputs), inputs.values(), None, None)
	}

	/// Run input data through the ONNX graph, performing inference, with a [`RunOptions`] struct. The most common usage
	/// of `RunOptions` is to allow the session run to be terminated from a different thread.
	///
	/// ```no_run
	/// # // no_run because upsample.onnx is too simple of a model for the termination signal to be reliable enough
	/// # use std::sync::Arc;
	/// # use ort::{session::{Session, RunOptions, OutputSelector}, value::{Value, ValueType, TensorRef, TensorElementType}};
	/// # fn main() -> ort::Result<()> {
	/// # 	let session = Session::builder()?.commit_from_file("tests/data/upsample.onnx")?;
	/// # 	let input = Value::from_array(ndarray::Array4::<f32>::zeros((1, 64, 64, 3)))?;
	/// let options = Arc::new(RunOptions::new()?);
	///
	/// let options_ = Arc::clone(&options);
	/// std::thread::spawn(move || {
	/// 	let _ = options_.terminate();
	/// });
	///
	/// let res = session.run_with(ort::inputs![&input], &*options, &mut OutputSelector::default());
	/// // upon termination, the session will return an `Error::SessionRun` error.
	/// assert_eq!(
	/// 	&res.unwrap_err().to_string(),
	/// 	"Failed to run inference on model: Exiting due to terminate flag being set to true."
	/// );
	/// # 	Ok(())
	/// # }
	/// ```
	#[cfg(not(all(target_family = "wasm", target_os = "unknown")))]
	pub fn run_with<'i, 'v: 'i, const N: usize>(
		&self,
		inputs: impl Into<SessionInputs<'i, 'v, N>>,
		options: &RunOptions,
		outputs: &mut OutputSelector
	) -> Result<SessionOutputs> {
		let inputs = inputs.into().0;
		self.run_inner(inputs.names(&self.inputs), inputs.values(), Some(&options.inner), Some(outputs))
	}

	#[cfg(not(all(target_family = "wasm", target_os = "unknown")))]
	pub fn run_binding(&self, binding: &IoBinding) -> Result<SessionOutputs> {
		self.run_binding_inner(binding, None, true)
	}

	#[cfg(not(all(target_family = "wasm", target_os = "unknown")))]
	pub fn run_binding_with(&self, binding: &IoBinding, options: &RunOptions) -> Result<SessionOutputs> {
		options.inner.ensure_no_adapters()?;
		self.run_binding_inner(binding, Some(options), true)
	}

	/// Asynchronously run input data through the ONNX graph, performing inference.
	///
	/// Inference will be performed on a thread in the session's thread pool. **Thus, the session must have been
	/// configured to have multiple intra-op threads**; see [`SessionBuilder::with_intra_threads`](crate::session::builder::SessionBuilder::with_intra_threads).
	///
	/// See [`crate::inputs!`] for a convenient macro which will help you create your session inputs from `ndarray`s or
	/// other data. You can also provide a `Vec`, array, or `HashMap` of [`Value`](crate::value::Value)s if you create your inputs
	/// dynamically.
	///
	/// ```
	/// # use std::sync::Arc;
	/// # use ort::{session::{Session, RunOptions}, value::{Value, ValueType, Tensor, TensorElementType}};
	/// # fn main() -> ort::Result<()> { tokio::runtime::Builder::new_current_thread().enable_all().build().unwrap().block_on(async {
	/// let session = Session::builder()?.with_intra_threads(2)?.commit_from_file("tests/data/upsample.onnx")?;
	/// let input = ndarray::Array4::<f32>::zeros((1, 64, 64, 3));
	/// let outputs = session.run_async(ort::inputs![Tensor::from_array(input)?]).await?;
	/// # 	Ok(())
	/// # }) }
	/// ```
	///
	/// ## Cancellation safety
	/// This function is *cancel-safe*, though note that ONNX Runtime will not terminate execution immediately (only
	/// between kernel launches). It is for this reason that **only owned tensors** are accepted.
	#[cfg(any(feature = "std", all(target_family = "wasm", target_os = "unknown")))]
	#[cfg_attr(docsrs, doc(cfg(feature = "std")))]
	pub fn run_async<const N: usize>(&self, inputs: impl Into<OwnedSessionInputs<N>>) -> InferenceFut {
		InferenceFut::new(
			RunOptions::new()
				.and_then(|options| inputs.into().into_parts(&self.inputs).map(|(n, v)| (options, n, v)))
				.and_then(|(options, n, v)| self.run_async_inner(n, v, Arc::clone(&options.inner), None))
		)
	}

	#[cfg(any(feature = "std", all(target_family = "wasm", target_os = "unknown")))]
	#[cfg_attr(docsrs, doc(cfg(feature = "std")))]
	pub fn run_async_with<const N: usize>(&self, inputs: impl Into<OwnedSessionInputs<N>>, options: &RunOptions, outputs: &mut OutputSelector) -> InferenceFut {
		InferenceFut::new(
			inputs
				.into()
				.into_parts(&self.inputs)
				.and_then(|(n, v)| self.run_async_inner(n, v, Arc::clone(&options.inner), Some(outputs)))
		)
	}

	fn check_input_names(&self, names: &[InputName<'_>]) -> Result<()> {
		let is_input = |name: &str| self.inputs.iter().any(|i| &**i.name() == name);
		let Some(unknown) = names
			.iter()
			.find(|name| !is_input(name) && !self.overridable_initializers.iter().any(|i| **i.name() == ***name))
		else {
			return Ok(());
		};
		Err(Error::new_with_code(
			ErrorCode::InvalidArgument,
			format!("the model has no input named `{}`; its inputs are: {}", unknown.escape_debug(), list_names(self.inputs.iter().map(|i| &**i.name())))
		))
	}

	#[cfg(not(all(target_family = "wasm", target_os = "unknown")))]
	#[cold]
	fn explain_run_error<'a>(&self, err: Error, names: &[InputName<'_>], run: impl FnOnce() -> FailedRun<'a>) -> Error {
		// the name of an input is invalid if it contains a NUL, but ONNX Runtime wasn't even called in that case
		if (err.code() == ErrorCode::InvalidArgument || names.iter().any(|name| name.contains('\0')))
			&& let Err(e) = self.check_input_names(names)
		{
			return e;
		}
		crate::session::hints::explain_run_error(self, err, &run())
	}

	#[cfg(not(all(target_family = "wasm", target_os = "unknown")))]
	fn run_inner<'i, 'v: 'i>(
		&self,
		input_names: SmallVec<[InputName<'i>; STACK_SESSION_INPUTS]>,
		input_values: SmallVec<[&'i SessionInputValue<'v>; STACK_SESSION_INPUTS]>,
		options: Option<&RunOptionsInner>,
		outputs: Option<&mut OutputSelector>
	) -> Result<SessionOutputs> {
		let _run_guard = self.inner.lock_for_runs();

		check_input_count(input_values.len(), input_names.len(), &self.inputs)?;

		let (output_names, mut output_tensors) = match outputs {
			Some(outputs) => outputs.resolve_outputs(&self.outputs)?,
			None => (self.outputs.iter().map(|o| o.name().clone()).collect(), iter::repeat_with(|| None).take(self.outputs.len()).collect())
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

		let run_options_ptr = if let Some(run_options) = &options { run_options.ptr.as_ptr() } else { ptr::null() };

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
		})
		.map_err(|e| {
			self.explain_run_error(e, &input_names, || FailedRun {
				inputs: input_names
					.iter()
					.map(|name| &**name)
					.zip(input_values.iter().map(|v| v.dtype()))
					.collect(),
				outputs: preallocated_types(&output_names, &output_tensors),
				has_adapters: options.is_some_and(|options| options.ensure_no_adapters().is_err())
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
	pub(crate) fn run_binding_inner(&self, binding: &IoBinding, run_options: Option<&RunOptions>, unalias_outputs: bool) -> Result<SessionOutputs> {
		use crate::{memory::Allocator, util::run_on_drop};

		if !Arc::ptr_eq(&binding.session, &self.inner) {
			return Err(Error::new_with_code(ErrorCode::InvalidArgument, "This `IoBinding` was created by a different session"));
		}

		let _run_guard = self.inner.lock_for_runs();
		binding.rebind_dirty_inputs()?;
		binding.prepare_outputs()?;

		let run_options_ptr = if let Some(run_options) = run_options { run_options.ptr() } else { ptr::null() };
		ortsys![@ort: unsafe RunWithBinding(self.inner.ptr().cast_mut(), run_options_ptr, binding.ptr()) as Result].map_err(|e| {
			let names: Vec<InputName<'_>> = binding.bound_inputs().map(|(name, _)| name.into()).collect();
			self.explain_run_error(e, &names, || FailedRun {
				inputs: binding.bound_inputs().map(|(name, value)| (name, &value.dtype)).collect(),
				outputs: binding
					.output_values
					.iter()
					.filter_map(|(name, output)| match output {
						BoundOutput::Value(value) => Some((&**name, &value.dtype)),
						BoundOutput::Device(_) => None
					})
					.collect(),
				has_adapters: false
			})
		})?;

		let mut count = binding.output_values.len();
		if count > 0 {
			let mut allocator = Allocator::default();
			let mut output_values_ptr: *mut *mut ort_sys::OrtValue = ptr::null_mut();
			ortsys![unsafe GetBoundOutputValues(binding.ptr(), allocator.ptr_mut(), &mut output_values_ptr, &mut count)?; nonNull(output_values_ptr)];

			let _guard = run_on_drop(|| unsafe {
				allocator.free(output_values_ptr.as_ptr());
			});
			let output_values: SmallVec<[DynValue; STACK_SESSION_OUTPUTS]> = unsafe { slice::from_raw_parts(output_values_ptr.as_ptr(), count) }
				.iter()
				.zip(binding.output_values.iter())
				.map(|(ptr, (name, bound_value))| {
					let mut value = unsafe {
						DynValue::from_session_output_ptr(
							NonNull::new(*ptr).expect("OrtValue ptrs returned by GetBoundOutputValues should not be null"),
							&self.inner
						)
					};
					if let BoundOutput::Value(bound_value) = bound_value {
						value.share_allocator_of(bound_value);
					} else if !value.is_tensor() {
						return Err(Error::new_with_code(
							ErrorCode::InvalidArgument,
							format!("output `{name}` is not a tensor, but `bind_output_to_device` only supports tensor outputs")
						));
					}
					Ok(value)
				})
				.collect::<Result<_>>()?;
			let output_values = if unalias_outputs {
				let mut alias_guard = OutputAliasGuard::new();
				for (_, input) in binding.bound_inputs() {
					alias_guard.add(input);
				}
				output_values.into_iter().map(|value| alias_guard.unalias(value)).collect::<Result<_>>()?
			} else {
				output_values
			};

			binding.track_outputs(output_values.iter().map(|value| &value.inner));

			Ok(SessionOutputs::new(binding.output_values.iter().map(|(k, _)| k.clone()).collect(), output_values))
		} else {
			Ok(SessionOutputs::new_empty())
		}
	}

	#[cfg(all(feature = "std", not(all(target_family = "wasm", target_os = "unknown"))))]
	fn run_async_inner(
		&self,
		input_names: SmallVec<[InputName<'static>; STACK_SESSION_INPUTS]>,
		input_values: SmallVec<[SessionInputValue<'static>; STACK_SESSION_INPUTS]>,
		options: Arc<RunOptionsInner>,
		outputs: Option<&mut OutputSelector>
	) -> Result<Arc<InferenceFutInner>> {
		options.ensure_no_adapters()?;
		self.check_input_names(&input_names)?;

		// This can fail, so do it before leaking anything.
		let (output_names, mut output_tensors) = match outputs {
			Some(outputs) => outputs.resolve_outputs(&self.outputs)?,
			None => (self.outputs.iter().map(|o| o.name().clone()).collect(), iter::repeat_with(|| None).take(self.outputs.len()).collect())
		};

		// Convert every name before leaking any of them, so an invalid name doesn't leak the ones before it.
		let input_name_ptrs = input_names
			.into_iter()
			.map(|name| CString::new(name.as_bytes()))
			.collect::<Result<SmallVec<[CString; STACK_SESSION_INPUTS]>, _>>()?
			.into_iter()
			.map(|s| s.into_raw().cast_const())
			.collect::<SmallVec<[*const c_char; STACK_SESSION_INPUTS]>>();

		let input_ort_values = input_values.iter().map(|input| input.ptr()).collect();
		let input_inner_holders = input_values.into_iter().map(|input| input.into_inner()).collect();

		let output_name_ptrs = output_names
			.iter()
			.map(|n| CString::new(&**n).unwrap_or_else(|_| unreachable!()))
			.map(|n| n.into_raw().cast_const())
			.collect();
		let output_tensor_ptrs = output_tensors
			.iter_mut()
			.map(|c| match c {
				Some(v) => v.ptr_mut(),
				None => ptr::null_mut()
			})
			.collect();

		let async_inner = Arc::new(InferenceFutInner::new(options));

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
			write(&raw mut (*ctx).holds_run_queue, self.inner.exclusive_runs);
		};
		let ctx = NonNull::from(Box::leak(unsafe { ctx.assume_init() }));
		crate::logging::create!(AsyncInferenceContext, ctx);

		if !self.inner.exclusive_runs {
			async_inner.start_now();
			unsafe { r#async::launch(ctx) }?;
		} else if self.inner.run_queue.admit_or_defer(|| unsafe { r#async::defer(ctx) }) {
			async_inner.start_now();
			if let Err(e) = unsafe { r#async::launch(ctx) } {
				self.inner.run_queue.release();
				return Err(e);
			}
		}

		Ok(async_inner)
	}

	#[cfg(all(target_family = "wasm", target_os = "unknown"))]
	fn run_async_inner(
		&self,
		input_names: SmallVec<[InputName<'static>; STACK_SESSION_INPUTS]>,
		input_values: SmallVec<[SessionInputValue<'static>; STACK_SESSION_INPUTS]>,
		options: Arc<RunOptionsInner>,
		outputs: Option<&mut OutputSelector>
	) -> Result<impl Future<Output = Result<SessionOutputs>> + 'static> {
		options.ensure_no_adapters()?;
		self.check_input_names(&input_names)?;

		// This can fail, so do it before leaking anything.
		let (output_names, mut output_tensors) = match outputs {
			Some(outputs) => outputs.resolve_outputs(&self.outputs)?,
			None => (self.outputs.iter().map(|o| o.name().clone()).collect(), iter::repeat_with(|| None).take(self.outputs.len()).collect())
		};
		let session = Arc::clone(&self.inner);

		Ok(async move {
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
					session.session_ptr.as_ptr(),
					options.ptr.as_ptr(),
					input_names.iter().map(|c| &**c).collect::<SmallVec<[_; STACK_SESSION_INPUTS]>>().as_slice(),
					&input_value_ptrs,
					output_names.iter().map(|c| &**c).collect::<SmallVec<[_; STACK_SESSION_OUTPUTS]>>().as_slice(),
					&mut output_value_ptrs
				)
			]
			.await;
			unsafe { Error::result_from_status(status) }.map_err(|e| {
				crate::session::hints::explain_async_run_error(
					&session,
					e,
					&FailedRun {
						inputs: input_names
							.iter()
							.map(|name| &**name)
							.zip(input_values.iter().map(|v| v.dtype()))
							.collect(),
						outputs: preallocated_types(&output_names, &output_tensors),
						has_adapters: false
					}
				)
			})?;

			let outputs = output_tensors
				.into_iter()
				.enumerate()
				.map(|(i, v)| match v {
					Some(value) => value,
					None => unsafe {
						DynValue::from_session_output_ptr(
							NonNull::new(output_value_ptrs[i]).expect("OrtValue ptr returned from session Run should not be null"),
							&session
						)
					}
				})
				.collect();

			Ok(SessionOutputs::new(output_names, outputs))
		})
	}
}

pub(crate) fn preallocated_types<'a>(names: &'a [Arc<str>], values: &'a [Option<DynValue>]) -> Vec<NamedType<'a>> {
	names
		.iter()
		.zip(values)
		.filter_map(|(name, value)| Some((&**name, value.as_ref()?.dtype())))
		.collect()
}

#[cfg(all(target_family = "wasm", target_os = "unknown"))]
#[must_use = "the run will not start until the future is polled"]
pub struct InferenceFut(core::pin::Pin<Box<dyn Future<Output = Result<SessionOutputs>>>>);

#[cfg(all(target_family = "wasm", target_os = "unknown"))]
impl InferenceFut {
	fn new(run: Result<impl Future<Output = Result<SessionOutputs>> + 'static>) -> Self {
		Self(match run {
			Ok(run) => Box::pin(run),
			Err(e) => Box::pin(core::future::ready(Err(e)))
		})
	}
}

#[cfg(all(target_family = "wasm", target_os = "unknown"))]
impl core::future::Future for InferenceFut {
	type Output = Result<SessionOutputs>;

	fn poll(mut self: core::pin::Pin<&mut Self>, cx: &mut core::task::Context<'_>) -> core::task::Poll<Self::Output> {
		self.0.as_mut().poll(cx)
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
		value::{DynTensorValueType, DynValue, Sequence, SequenceValueType, Tensor, TensorRef, TensorValueType}
	};

	const PASSTHROUGH_MODEL: &str = "tests/data/passthrough.onnx";
	const SEQUENCE_PASSTHROUGH_MODEL: &str = "tests/data/sequence_passthrough.onnx";
	const MUL_ADD_MODEL: &str = "tests/data/mul_add.onnx";

	#[test]
	fn test_passthrough_output_noalias() -> Result<()> {
		let session = Session::builder()?.commit_from_file(PASSTHROUGH_MODEL)?;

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
		let session = Session::builder()?.commit_from_file(PASSTHROUGH_MODEL)?;

		// y is already selected by default
		let outputs = session.run_with(
			crate::inputs![Tensor::<f32>::from_array(([2_usize], vec![1.0, 2.0]))?],
			&RunOptions::new()?,
			&mut OutputSelector::default().without("x").with("y")
		)?;
		assert_eq!(outputs.len(), 1);
		assert_eq!(outputs["y"].try_extract_tensor::<f32>()?.1, [-1.0, -2.0]);

		Ok(())
	}

	#[test]
	fn test_preallocated_output_in_use() -> Result<()> {
		let session = Session::builder()?.commit_from_file(PASSTHROUGH_MODEL)?;
		let input = |value: f32| Tensor::<f32>::from_array(([2_usize], vec![value; 2]));

		let options = RunOptions::new()?;
		let mut output_selector = OutputSelector::default().preallocate("y", Tensor::<f32>::new(&Allocator::default(), [2_usize])?);
		let first = session
			.run_with(crate::inputs![input(1.0)?], &options, &mut output_selector)?
			.remove("y")
			.expect("");
		let (_, first_data) = first.try_extract_tensor::<f32>()?;
		assert_eq!(first_data, [-1.0, -1.0]);

		let err = session
			.run_with(crate::inputs![input(2.0)?], &options, &mut output_selector)
			.expect_err("should fail while the preallocated output is still in use");
		assert!(err.message().contains("still in use"), "{err}");
		assert_eq!(first_data, [-1.0, -1.0]);

		let copy = first.downcast::<DynTensorValueType>()?.try_clone()?;
		let second = session
			.run_with(crate::inputs![input(2.0)?], &options, &mut output_selector)?
			.remove("y")
			.expect("");
		assert_eq!(second.try_extract_tensor::<f32>()?.1, [-2.0, -2.0]);
		assert_eq!(copy.try_extract_tensor::<f32>()?.1, [-1.0, -1.0]);

		assert!(session.run_with(crate::inputs![input(3.0)?], &options, &mut output_selector).is_err());
		drop(second);
		assert!(
			session
				.run_with(crate::inputs![Tensor::<i64>::from_array(([2_usize], vec![0; 2]))?], &options, &mut output_selector)
				.is_err()
		);
		session.run_with(crate::inputs![input(3.0)?], &options, &mut output_selector)?;

		Ok(())
	}

	#[test]
	#[cfg(feature = "std")]
	fn test_preallocated_output_after_abandoned_async_run() -> Result<()> {
		let mut builder = Session::builder()?;
		builder.with_intra_threads(2)?;
		builder.exclusive_runs = true;
		let session = builder.commit_from_file(PASSTHROUGH_MODEL)?;
		let input = |value: f32| Tensor::<f32>::from_array(([2_usize], vec![value; 2]));

		let options = RunOptions::new()?;
		let mut output_selector = OutputSelector::default().preallocate("y", Tensor::<f32>::new(&Allocator::default(), [2_usize])?);
		for _ in 0..16 {
			drop(session.run_async_with(crate::inputs![input(1.0)?], &options, &mut output_selector));
			options.unterminate()?;
			let outputs = session.run_with(crate::inputs![input(2.0)?], &options, &mut output_selector)?;
			assert_eq!(outputs["y"].try_extract_tensor::<f32>()?.1, [-2.0, -2.0]);
		}

		Ok(())
	}

	#[test]
	fn test_bound_passthrough_output_noalias() -> Result<()> {
		let session = Session::builder()?.commit_from_file(PASSTHROUGH_MODEL)?;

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
		let session = Session::builder()?.with_intra_threads(2)?.commit_from_file(PASSTHROUGH_MODEL)?;

		let input = Tensor::<f32>::from_array(([3_usize], vec![1.0, 2.0, 3.0]))?;
		let input_ptr = input.extract_tensor().1.as_ptr();

		let rt = tokio::runtime::Builder::new_current_thread()
			.enable_all()
			.build()
			.expect("failed to build runtime");
		let mut outputs = rt.block_on(session.run_async(crate::inputs![input]))?;
		let x = outputs.remove("x").expect("");
		drop(outputs);

		assert_ne!(x.try_extract_tensor::<f32>()?.1.as_ptr(), input_ptr);
		assert_eq!(x.try_extract_tensor::<f32>()?.1, [1.0, 2.0, 3.0]);

		Ok(())
	}

	fn check_mul_add(outputs: &SessionOutputs) -> Result<()> {
		assert_eq!(outputs.len(), 2);
		assert_eq!(outputs["y"].try_extract_tensor::<f32>()?.1, [2.0, 4.0, 6.0]);
		assert_eq!(outputs["z"].try_extract_tensor::<f32>()?.1, [2.0, 4.0, 6.0]);
		Ok(())
	}

	#[test]
	fn test_run_input_forms() -> Result<()> {
		let session = Session::builder()?.commit_from_file(MUL_ADD_MODEL)?;
		let x = Tensor::<f32>::from_array(([1_usize, 3], vec![1.0, 2.0, 3.0]))?;
		let options = RunOptions::new()?;

		let slice: [SessionInputValue<'_>; 1] = [(&x).into()];
		check_mul_add(&session.run(slice.as_slice())?)?;
		check_mul_add(&session.run_with(slice.as_slice(), &options, &mut OutputSelector::default())?)?;

		check_mul_add(&session.run(vec![("x", SessionInputValue::from(&x))])?)?;
		check_mul_add(&session.run_with(vec![("x", SessionInputValue::from(x.view()))], &options, &mut OutputSelector::default())?)?;

		let map: HashMap<&str, SessionInputValue<'_>> = HashMap::from([("x", (&x).into())]);
		check_mul_add(&session.run(map)?)?;

		check_mul_add(&session.run_with(crate::inputs!["x" => &x], &options, &mut OutputSelector::default())?)?;
		Ok(())
	}

	#[test]
	#[cfg(feature = "std")]
	fn test_run_async_input_forms() -> Result<()> {
		let session = Session::builder()?.with_intra_threads(2)?.commit_from_file(MUL_ADD_MODEL)?;
		let x = || Tensor::<f32>::from_array(([1_usize, 3], vec![1.0, 2.0, 3.0]));
		let rt = tokio::runtime::Builder::new_current_thread()
			.enable_all()
			.build()
			.expect("failed to build runtime");

		check_mul_add(&rt.block_on(session.run_async([SessionInputValue::from(x()?)]))?)?;
		check_mul_add(&rt.block_on(session.run_async(vec![SessionInputValue::from(x()?)]))?)?;
		check_mul_add(&rt.block_on(session.run_async(HashMap::from([("x".to_string(), x()?)])))?)?;
		check_mul_add(&rt.block_on(session.run_async(crate::inputs!["x" => x()?]))?)?;
		check_mul_add(&rt.block_on(session.run_async(vec![("x", SessionInputValue::from(x()?))]))?)?;

		let err = rt
			.block_on(session.run_async(crate::inputs!["not_an_input" => x()?]))
			.expect_err("unknown input should be rejected");
		assert_eq!(err.message(), "the model has no input named `not_an_input`; its inputs are: `x`");

		let err = rt
			.block_on(session.run_async(crate::inputs!["x\0" => x()?]))
			.expect_err("input names can't contain NUL");
		assert_eq!(err.message(), "the model has no input named `x\\0`; its inputs are: `x`");

		Ok(())
	}

	#[test]
	fn test_run_rejects_bad_inputs() -> Result<()> {
		let session = Session::builder()?.commit_from_file(MUL_ADD_MODEL)?;
		let x = Tensor::<f32>::from_array(([1_usize, 3], vec![1.0, 2.0, 3.0]))?;

		let err = session.run(crate::inputs![&x, &x]).expect_err("extra inputs should be rejected");
		assert_eq!(err.code(), ErrorCode::InvalidArgument);

		assert_eq!(err.message(), "2 inputs were provided, but the model only takes 1: `x`");

		let err = session
			.run(crate::inputs!["x" => &x, "not_an_input" => &x])
			.expect_err("unknown inputs should be rejected");
		assert_eq!(err.code(), ErrorCode::InvalidArgument);
		assert_eq!(err.message(), "the model has no input named `not_an_input`; its inputs are: `x`");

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
		let session = Session::builder()?.commit_from_file(MUL_ADD_MODEL)?;
		let x = Tensor::<f32>::from_array(([1_usize, 3], vec![1.0, 2.0, 3.0]))?;
		let options = RunOptions::new()?;

		let outputs = session.run_with(crate::inputs![&x], &options, &mut OutputSelector::no_default().with("z"))?;
		assert_eq!(outputs.len(), 1);
		assert!(!outputs.contains_key("y"));
		assert_eq!(outputs["z"].try_extract_tensor::<f32>()?.1, [2.0, 4.0, 6.0]);
		drop(outputs);

		let outputs = session.run_with(crate::inputs![&x], &options, &mut OutputSelector::default().without("y"))?;
		assert_eq!(outputs.keys().collect::<Vec<_>>(), ["z"]);
		drop(outputs);

		let err = session
			.run_with(crate::inputs![&x], &options, &mut OutputSelector::no_default().with("does_not_exist"))
			.expect_err("unknown outputs should be rejected");
		assert_eq!(err.message(), "the model has no output named `does_not_exist`; its outputs are: `y`, `z`");

		let err = session
			.run_with(crate::inputs![&x], &options, &mut OutputSelector::no_default())
			.expect_err("at least one output should be selected");
		assert_eq!(err.message(), "no outputs were selected for this run; the model's outputs are: `y`, `z`");

		Ok(())
	}

	#[test]
	fn test_override_initializer_by_name() -> Result<()> {
		let session = Session::builder()?.commit_from_file("tests/data/overridable_initializer.onnx")?;
		let label = Tensor::from_array(([1_usize, 1], vec![true]))?;
		let f2 = Tensor::from_string_array(([1_usize, 1], ["hi"].as_slice()))?;
		let f1 = Tensor::<f32>::from_array(([1_usize, 1], vec![42.0]))?;

		let outputs = session.run(crate::inputs!["Label" => &label, "F2" => &f2, "F1" => &f1])?;
		assert_eq!(outputs["F11"].try_extract_tensor::<f32>()?.1, [42.0]);

		let err = session
			.run(crate::inputs!["Label" => &label, "F2" => &f2, "F1" => &f1, "F3" => &f1])
			.expect_err("unknown inputs should be rejected");
		assert_eq!(err.message(), "the model has no input named `F3`; its inputs are: `Label`, `F2`");
		Ok(())
	}

	#[test]
	fn test_run_binding_with_options() -> Result<()> {
		let session = Session::builder()?.commit_from_file(MUL_ADD_MODEL)?;
		let cpu = MemoryInfo::default();
		let mut binding = session.create_binding()?;
		binding.bind_input("x", Tensor::<f32>::from_array(([1_usize, 3], vec![1.0, 2.0, 3.0]))?)?;
		binding.bind_output_to_device("y", &cpu)?;
		binding.bind_output_to_device("z", &cpu)?;

		let mut options = RunOptions::new()?;
		options.set_tag("bound run")?;
		check_mul_add(&session.run_binding_with(&binding, &options)?)?;

		binding.clear_outputs();
		assert!(session.run_binding(&binding).is_err());
		Ok(())
	}

	#[test]
	fn test_run_binding_from_another_session() -> Result<()> {
		let session_a = Session::builder()?.commit_from_file("tests/data/upsample.onnx")?;
		let session_b = Session::builder()?.commit_from_file("tests/data/upsample.onnx")?;
		let binding = session_a.create_binding()?;
		let err = session_b.run_binding(&binding).expect_err("");
		assert_eq!(err.code(), ErrorCode::InvalidArgument);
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
		let x: Vec<Vec<f32>> = x.extract_sequence().iter().map(|t| t.extract_tensor().1.to_vec()).collect();
		assert_eq!(x, [vec![1.0, 2.0], vec![3.0, 4.0, 5.0]]);
		let y = y.view().downcast::<SequenceValueType<TensorValueType<f32>>>()?;
		let y: Vec<Vec<f32>> = y.extract_sequence().iter().map(|t| t.extract_tensor().1.to_vec()).collect();
		assert_eq!(y, [vec![1.0, 2.0]]);
		Ok(())
	}

	#[test]
	fn test_sequence_passthrough_keepalive() -> Result<()> {
		let session = Session::builder()?.commit_from_file(SEQUENCE_PASSTHROUGH_MODEL)?;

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
				.get(0)?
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
	#[cfg(feature = "std")]
	fn test_async_sequence_passthrough_keepalive() -> Result<()> {
		let session = Session::builder()?.with_intra_threads(2)?.commit_from_file(SEQUENCE_PASSTHROUGH_MODEL)?;

		let input = sequence_input()?;
		let input_inner = Arc::downgrade(&input.inner);
		let rt = tokio::runtime::Builder::new_current_thread()
			.enable_all()
			.build()
			.expect("failed to build runtime");
		let (x, y) = {
			let mut outputs = rt.block_on(session.run_async(crate::inputs![input]))?;
			(outputs.remove("x").expect(""), outputs.remove("y").expect(""))
		};

		assert!(input_inner.upgrade().is_some());
		churn();
		check_sequence_outputs(&x, &y)?;
		drop((x, y));
		assert!(input_inner.upgrade().is_none());

		Ok(())
	}

	#[test]
	fn test_unsupported_options() -> Result<()> {
		let session = Session::builder()?.with_intra_threads(2)?.commit_from_file(MUL_ADD_MODEL)?;
		let binding = session.create_binding()?;

		let mut options = RunOptions::new()?;
		options.add_adapter(&crate::session::Adapter::from_file("tests/data/adapter.orl", None)?)?;
		let err = session
			.run_binding_with(&binding, &options)
			.expect_err("adapters can't be used with a binding");
		assert_eq!(err.code(), ErrorCode::NotImplemented);
		Ok(())
	}
}
