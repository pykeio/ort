use alloc::sync::Arc;
use core::{
	any::Any,
	cell::Cell,
	fmt,
	marker::PhantomData,
	mem,
	ops::{Deref, DerefMut},
	ptr::{self, NonNull}
};
use std::{path::Path, sync::RwLock};

use ort_sys::c_char;
use smallvec::SmallVec;

use super::{Checkpoint, Optimizer, training_api};
use crate::{
	AsPointer, ErrorCode,
	environment::Environment,
	error::{Error, Result},
	memory::{Allocator, MemoryInfo},
	ortsys,
	session::{OutputAliasGuard, SessionInputs, SessionOutputs, builder::SessionBuilder},
	util::{char_p_to_string, run_on_drop, with_cstr_ptr_array},
	value::{IntoTensorElementType, Outlet, Tensor, Value, ValueFlags, ValueInner, ValueType}
};

#[derive(Debug)]
pub struct Trainer {
	inner: Arc<TrainingSessionInner>,
	train_output_names: Vec<Outlet>,
	eval_output_names: Vec<Outlet>,
	train_inputs: Vec<Outlet>,
	eval_inputs: Vec<Outlet>,
	// force !Sync because TrainingSession has zero internal synchronization
	_p: PhantomData<Cell<()>>
}

pub(crate) struct TrainingSessionInner {
	ptr: NonNull<ort_sys::OrtTrainingSession>,
	ckpt: RwLock<Checkpoint>,
	_environment: Arc<Environment>,
	// eval model bytes created from new_from_memory need to be kept alive later (training model is unaffected). its
	// small and not really worth adding a lifetime param to trainer so lets just copy
	_eval_model_bytes: Option<Box<[u8]>>,
	// hold onto operators/logger/thread manager/etc
	_extras: SmallVec<[Arc<dyn Any>; 4]>
}

unsafe impl Send for TrainingSessionInner {}
unsafe impl Sync for TrainingSessionInner {}

impl fmt::Debug for TrainingSessionInner {
	fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
		f.debug_struct("TrainingSessionInner").field("ptr", &self.ptr).finish_non_exhaustive()
	}
}

impl Drop for TrainingSessionInner {
	fn drop(&mut self) {
		crate::logging::drop!(Trainer, self.ptr);
		ortsys![@training: unsafe ReleaseTrainingSession(self.ptr.as_ptr())];
	}
}

impl Trainer {
	pub fn new(
		mut session_options: SessionBuilder,
		ckpt: Checkpoint,
		training_model_path: impl AsRef<Path>,
		eval_model_path: Option<&Path>,
		optimizer_model_path: Option<&Path>
	) -> Result<Self> {
		session_options.pre_commit()?;

		let training_model_path = crate::util::path_to_os_char(training_model_path);
		let eval_model_path = eval_model_path.map(crate::util::path_to_os_char);
		let optimizer_model_path = optimizer_model_path.map(crate::util::path_to_os_char);

		let mut ptr: *mut ort_sys::OrtTrainingSession = ptr::null_mut();
		let _guard = session_options.lock_operator_registration();
		ortsys![@training:
			unsafe CreateTrainingSession(
				session_options.environment.ptr(),
				session_options.ptr(),
				ckpt.ptr.as_ptr(),
				training_model_path.as_ptr(),
				eval_model_path.as_ref().map_or(ptr::null(), |path| path.as_ptr()),
				optimizer_model_path.as_ref().map_or(ptr::null(), |path| path.as_ptr()),
				&mut ptr
			)?;
			nonNull(ptr)
		];
		drop(_guard);
		Self::new_inner(ptr, session_options, ckpt, None)
	}

	pub fn new_from_artifacts(session_options: SessionBuilder, base_dir: impl AsRef<Path>, override_ckpt: Option<Checkpoint>) -> Result<Self> {
		let base_dir = base_dir.as_ref();
		let ckpt = if let Some(ckpt) = override_ckpt {
			ckpt
		} else {
			Checkpoint::load(base_dir.join("checkpoint"))?
		};
		let optional_model = |name| Some(base_dir.join(name)).filter(|path| path.exists());
		Self::new(
			session_options,
			ckpt,
			base_dir.join("training_model.onnx"),
			optional_model("eval_model.onnx").as_deref(),
			optional_model("optimizer_model.onnx").as_deref()
		)
	}

	pub fn new_from_memory(
		mut session_options: SessionBuilder,
		ckpt: Checkpoint,
		training_model: &[u8],
		eval_model: Option<&[u8]>,
		optimizer_model: Option<&[u8]>
	) -> Result<Self> {
		session_options.pre_commit()?;
		session_options.copy_model_bytes()?;

		let eval_model: Option<Box<[u8]>> = eval_model.map(Box::from);

		let mut ptr: *mut ort_sys::OrtTrainingSession = ptr::null_mut();
		let _guard = session_options.lock_operator_registration();
		ortsys![@training:
			unsafe CreateTrainingSessionFromBuffer(
				session_options.environment.ptr(),
				session_options.ptr(),
				ckpt.ptr.as_ptr(),
				training_model.as_ptr().cast(),
				training_model.len(),
				eval_model.as_ref().map_or(ptr::null(), |model| model.as_ptr().cast()),
				eval_model.as_ref().map_or(0, |model| model.len()),
				optimizer_model.map_or(ptr::null(), |model| model.as_ptr().cast()),
				optimizer_model.map_or(0, |model| model.len()),
				&mut ptr
			)?;
			nonNull(ptr)
		];
		drop(_guard);
		Self::new_inner(ptr, session_options, ckpt, eval_model)
	}

	fn new_inner(
		ptr: NonNull<ort_sys::OrtTrainingSession>,
		session_options: SessionBuilder,
		ckpt: Checkpoint,
		eval_model_bytes: Option<Box<[u8]>>
	) -> Result<Self> {
		let session_guard = run_on_drop(|| ortsys![@training: unsafe ReleaseTrainingSession(ptr.as_ptr())]);

		let api = training_api()?;
		let train_output_names = extract_outlets(ptr, api.TrainingSessionGetTrainingModelOutputCount, api.TrainingSessionGetTrainingModelOutputName)?;
		let eval_output_names = extract_outlets(ptr, api.TrainingSessionGetEvalModelOutputCount, api.TrainingSessionGetEvalModelOutputName)?;

		let train_input_names = extract_outlets(ptr, api.TrainingSessionGetTrainingModelInputCount, api.TrainingSessionGetTrainingModelInputName)?;
		let eval_input_names = extract_outlets(ptr, api.TrainingSessionGetEvalModelInputCount, api.TrainingSessionGetEvalModelInputName)?;

		mem::forget(session_guard);
		crate::logging::create!(Trainer, ptr);

		Ok(Self {
			inner: Arc::new(TrainingSessionInner {
				ptr,
				ckpt: RwLock::new(ckpt),
				_eval_model_bytes: eval_model_bytes,
				_extras: session_options.extras(),
				_environment: session_options.environment
			}),
			train_output_names,
			train_inputs: train_input_names,
			eval_output_names,
			eval_inputs: eval_input_names,
			_p: PhantomData
		})
	}

	pub fn step<'i, 'v: 'i, const N: usize>(&mut self, inputs: impl Into<SessionInputs<'i, 'v, N>>) -> Result<SessionOutputs> {
		self.run_step(Step::Train, &inputs.into())
	}

	pub fn eval_step<'i, 'v: 'i, const N: usize>(&mut self, inputs: impl Into<SessionInputs<'i, 'v, N>>) -> Result<SessionOutputs> {
		self.run_step(Step::Eval, &inputs.into())
	}

	fn run_step<'i, 'v: 'i, const N: usize>(&mut self, step: Step, inputs: &SessionInputs<'i, 'v, N>) -> Result<SessionOutputs> {
		if matches!(step, Step::Eval) && self.eval_output_names.is_empty() {
			return Err(Error::new_with_code(
				ErrorCode::InvalidArgument,
				"Can't evaluate because this `Trainer` was created without an evaluation model (usually named `eval_model.onnx`)"
			));
		}

		let mut alias_guard = OutputAliasGuard::new();

		let model_input_names = match step {
			Step::Train => &self.train_inputs,
			Step::Eval => &self.eval_inputs
		};
		let input_names: Vec<_> = inputs.0.names(model_input_names);
		let input_values: Vec<_> = inputs.0.values();
		let mut input_ort_values = Vec::with_capacity(input_values.len());
		'o: for outlet in model_input_names {
			for (name, value) in input_names.iter().zip(input_values.iter()) {
				if **outlet.name() == **name {
					alias_guard.add(&value.inner);
					input_ort_values.push(value.ptr());
					continue 'o;
				}
			}

			let expected: Vec<&str> = model_input_names.iter().map(|outlet| &**outlet.name()).collect();
			// positional inputs are zipped with the model's inputs, so only this many were actually provided
			let provided: Vec<&str> = input_names.iter().take(input_values.len()).map(|name| name.as_ref()).collect();
			return Err(Error::new_with_code(
				ErrorCode::InvalidArgument,
				format!(
					"Missing input `{}`. The {} model expects {expected:?}, but only {provided:?} were provided. Note that the targets for the loss function (like `labels` or `target`) are also inputs.",
					outlet.name(),
					match step {
						Step::Train => "training",
						Step::Eval => "evaluation"
					}
				)
			));
		}

		let outputs = match step {
			Step::Train => &self.train_output_names,
			Step::Eval => &self.eval_output_names
		};
		let mut output_tensor_ptrs: Vec<*mut ort_sys::OrtValue> = vec![ptr::null_mut(); outputs.len()];

		let api = training_api()?;
		let run = match step {
			Step::Train => api.TrainStep,
			Step::Eval => api.EvalStep
		};
		unsafe {
			Error::result_from_status(run(
				self.inner.ptr.as_ptr(),
				ptr::null(),
				input_ort_values.len(),
				input_ort_values.as_ptr(),
				output_tensor_ptrs.len(),
				output_tensor_ptrs.as_mut_ptr()
			))
		}?;

		let output_values = output_tensor_ptrs
			.into_iter()
			.map(|tensor_ptr| {
				let Some(ptr) = NonNull::new(tensor_ptr) else {
					panic!("ONNX Runtime returned a null output from a training or evaluation step");
				};

				let mut is_tensor = 0;
				ortsys![unsafe IsTensor(ptr.as_ptr(), &mut is_tensor).expect("infallible")];
				assert!(is_tensor != 0, "training and evaluation models can only output tensors");

				let (memory_info, dtype) = unsafe { (Some(MemoryInfo::from_tensor_value(ptr)), ValueType::from_tensor_value(ptr)) };

				alias_guard.unalias(Value {
					inner: ValueInner::new(ptr, dtype, memory_info, Some(self.inner.clone() as Arc<_>), ValueFlags::DROP | ValueFlags::UPGRADABLE, None),
					_markers: PhantomData
				})
			})
			.collect::<Result<_>>()?;

		Ok(SessionOutputs::new(outputs.iter().map(|c| Arc::clone(c.name())).collect(), output_values))
	}

	pub fn export<O: AsRef<str>>(&self, out_path: impl AsRef<Path>, output_names: impl AsRef<[O]>) -> Result<()> {
		let out_path = crate::util::path_to_os_char(out_path);
		with_cstr_ptr_array(output_names.as_ref(), &mut |output_name_ptrs| {
			ortsys![@training: unsafe ExportModelForInferencing(self.inner.ptr.as_ptr(), out_path.as_ptr(), output_name_ptrs.len(), output_name_ptrs.as_ptr())?];
			Ok(())
		})?;
		Ok(())
	}

	pub fn num_params(&self, trainable_only: bool) -> Result<usize> {
		let mut out = 0;
		ortsys![@training: unsafe GetParametersSize(self.inner.ptr.as_ptr(), &mut out, trainable_only)?];
		Ok(out)
	}

	pub fn copy_parameters_to<T: IntoTensorElementType + fmt::Debug>(&self, value: &mut Tensor<T>, trainable_only: bool) -> Result<()> {
		ortsys![@training: unsafe CopyParametersToBuffer(self.inner.ptr.as_ptr(), value.ptr_mut(), trainable_only)?];
		Ok(())
	}

	pub fn copy_parameters_from<T: IntoTensorElementType + fmt::Debug>(&mut self, value: &Tensor<T>, trainable_only: bool) -> Result<()> {
		ortsys![@training: unsafe CopyBufferToParameters(self.inner.ptr.as_ptr(), value.ptr().cast_mut(), trainable_only)?];
		Ok(())
	}

	pub fn optimizer(&mut self) -> Optimizer<'_> {
		Optimizer::new(self.inner.ptr)
	}

	pub fn checkpoint(&self) -> impl Deref<Target = Checkpoint> {
		self.inner.ckpt.read().unwrap_or_else(|e| e.into_inner())
	}

	pub fn checkpoint_mut(&mut self) -> impl DerefMut<Target = Checkpoint> {
		self.inner.ckpt.write().unwrap_or_else(|e| e.into_inner())
	}
}

impl AsPointer for Trainer {
	type Sys = ort_sys::OrtTrainingSession;
	fn ptr(&self) -> *const Self::Sys {
		self.inner.ptr.as_ptr()
	}
	private_impl!();
}

#[derive(Clone, Copy)]
enum Step {
	Train,
	Eval
}

fn extract_outlets(
	ptr: NonNull<ort_sys::OrtTrainingSession>,
	get_count: unsafe extern "system" fn(sess: *const ort_sys::OrtTrainingSession, out: *mut usize) -> ort_sys::OrtStatusPtr,
	get_name: unsafe extern "system" fn(
		sess: *const ort_sys::OrtTrainingSession,
		index: usize,
		allocator: *mut ort_sys::OrtAllocator,
		output: *mut *const c_char
	) -> ort_sys::OrtStatusPtr
) -> Result<Vec<Outlet>> {
	let allocator = Allocator::default();
	let mut count = 0;
	unsafe { Error::result_from_status(get_count(ptr.as_ptr(), &mut count)) }?;
	(0..count)
		.map(|i| {
			let mut name_bytes: *const c_char = ptr::null();
			unsafe { Error::result_from_status(get_name(ptr.as_ptr(), i, allocator.ptr().cast_mut(), &mut name_bytes)) }?;
			let name = match char_p_to_string(name_bytes) {
				Ok(name) => name,
				Err(e) => {
					unsafe { allocator.free(name_bytes.cast_mut()) };
					return Err(e);
				}
			};
			unsafe { allocator.free(name_bytes.cast_mut()) };
			Ok(Outlet::new(
				name,
				// training API doesn't tell us
				ValueType::Unknown
			))
		})
		.collect::<Result<Vec<Outlet>>>()
}
