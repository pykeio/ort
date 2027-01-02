use std::{env, fs, path::PathBuf, process};

use super::*;
use crate::{session::Session, value::Tensor};

pub(super) mod mock {
	use alloc::{boxed::Box, ffi::CString};
	use core::{
		cell::{Cell, RefCell},
		ffi::{CStr, c_char, c_void},
		ptr, slice
	};
	use std::{collections::HashMap, ffi::OsString, fs, path::PathBuf};

	use ort_sys::{
		ONNXTensorElementDataType, OrtAllocator, OrtCheckpointState, OrtEnv, OrtPropertyType, OrtRunOptions, OrtSessionOptions, OrtStatusPtr,
		OrtTensorTypeAndShapeInfo, OrtTrainingApi, OrtTrainingSession, OrtValue, os_char
	};

	use super::super::Property;
	use crate::{AsPointer, Error, Result, error::IntoStatus, memory::Allocator, ortsys};

	pub const NOMINAL: &[u8] = b"nominal";
	pub const NUM_PARAMS: usize = 3;

	pub struct Checkpoint {
		nominal: Cell<bool>,
		parameters: RefCell<[f32; NUM_PARAMS]>,
		properties: RefCell<HashMap<String, Property>>,
		pub log: RefCell<Vec<String>>
	}

	#[derive(Default)]
	struct OptimizerState {
		step: i64,
		initial_lr: f32,
		lr: f32
	}

	struct Session {
		checkpoint: *const Checkpoint,
		has_eval_model: bool,
		has_optimizer_model: bool,
		optimizer: RefCell<Option<OptimizerState>>,
		scheduler: Cell<Option<(i64, i64)>>
	}

	impl Session {
		fn optimizer<T>(&self, f: impl FnOnce(&mut OptimizerState) -> T) -> Result<T> {
			if !self.has_optimizer_model {
				return Err(Error::new("No optimizer session initialized."));
			}

			Ok(f(self
				.optimizer
				.borrow_mut()
				.as_mut()
				.expect("ONNX Runtime would have dereferenced a null pointer")))
		}

		fn step_scheduler(&self) -> Result<()> {
			let Some((warmup, total)) = self.scheduler.get() else {
				return Err(Error::new("No learning rate scheduler was registered."));
			};
			self.optimizer(|state| {
				state.lr = state.initial_lr
					* if state.step < warmup {
						state.step as f32 / (warmup as f32).max(1.0)
					} else {
						((total - state.step) as f32 / ((total - warmup) as f32).max(1.0)).max(0.0)
					}
			})
		}
	}

	unsafe fn checkpoint<'a>(ptr: *const OrtCheckpointState) -> &'a Checkpoint {
		unsafe { &*ptr.cast() }
	}

	unsafe fn session<'a>(ptr: *const OrtTrainingSession) -> (&'a Session, &'a Checkpoint) {
		let session: &Session = unsafe { &*ptr.cast() };
		(session, unsafe { &*session.checkpoint })
	}

	pub fn log(checkpoint: &super::Checkpoint) -> &RefCell<Vec<String>> {
		&unsafe { &*checkpoint.ptr().cast::<Checkpoint>() }.log
	}

	unsafe fn str<'a>(ptr: *const c_char) -> &'a str {
		unsafe { CStr::from_ptr(ptr) }.to_str().expect("should be UTF-8")
	}

	unsafe fn path(ptr: *const os_char) -> PathBuf {
		let len = (0..).take_while(|i| unsafe { *ptr.add(*i) } != 0).count();
		#[cfg(windows)]
		let path: OsString = std::os::windows::ffi::OsStringExt::from_wide(unsafe { slice::from_raw_parts(ptr, len) });
		#[cfg(not(windows))]
		let path = unsafe { OsString::from_encoded_bytes_unchecked(slice::from_raw_parts(ptr.cast::<u8>(), len).to_vec()) };
		path.into()
	}

	unsafe fn copy_to_allocator(bytes: &[u8], allocator: *mut OrtAllocator) -> *mut c_void {
		let out = unsafe { ((*allocator).Alloc.expect("always set"))(allocator, bytes.len()) };
		unsafe { ptr::copy_nonoverlapping(bytes.as_ptr(), out.cast(), bytes.len()) };
		out
	}

	unsafe fn data<'a>(value: *const OrtValue, len: usize) -> &'a mut [f32] {
		let mut data = ptr::null_mut();
		ortsys![unsafe GetTensorMutableData(value.cast_mut(), &mut data).expect("should be a tensor")];
		unsafe { slice::from_raw_parts_mut(data.cast(), len) }
	}

	unsafe fn tensor(allocator: *mut OrtAllocator, shape: &[i64], values: &[f32]) -> Result<*mut OrtValue> {
		let mut value = ptr::null_mut();
		ortsys![unsafe CreateTensorAsOrtValue(allocator, shape.as_ptr(), shape.len(), ONNXTensorElementDataType::ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &mut value)?];
		unsafe { data(value, values.len()) }.copy_from_slice(values);
		Ok(value)
	}

	fn load(nominal: bool, out: *mut *mut OrtCheckpointState) -> Result<()> {
		let checkpoint = Checkpoint {
			nominal: Cell::new(nominal),
			parameters: RefCell::new([1.0, 2.0, 3.0]),
			properties: RefCell::default(),
			log: RefCell::default()
		};
		unsafe { *out = Box::into_raw(Box::new(checkpoint)).cast() };
		Ok(())
	}

	fn create(checkpoint_state: *mut OrtCheckpointState, has_eval_model: bool, has_optimizer_model: bool, out: *mut *mut OrtTrainingSession) -> Result<()> {
		let session = Session {
			checkpoint: checkpoint_state.cast(),
			has_eval_model,
			has_optimizer_model,
			optimizer: RefCell::new((!unsafe { checkpoint(checkpoint_state) }.nominal.get()).then_some(OptimizerState {
				lr: 0.001,
				initial_lr: 0.001,
				step: 0
			})),
			scheduler: Cell::new(None)
		};
		unsafe { *out = Box::into_raw(Box::new(session)).cast() };
		Ok(())
	}

	unsafe fn run(name: &str, checkpoint: &Checkpoint, inputs: *const *const OrtValue, outputs: *mut *mut OrtValue) -> Result<()> {
		if checkpoint.nominal.get() {
			return Err(Error::new("Cannot perform a step with a nominal state."));
		}
		let loss = unsafe { data(*inputs, 1) }[0];
		checkpoint.log.borrow_mut().push(format!("{name} {loss}"));
		unsafe { *outputs = tensor(Allocator::default().ptr().cast_mut(), &[], &[loss])? };
		Ok(())
	}

	unsafe fn name(names: &[&str], index: usize, allocator: *mut OrtAllocator, out: *mut *const c_char) -> Result<()> {
		let name = CString::new(names[index]).expect("no NULs");
		unsafe { *out = copy_to_allocator(name.as_bytes_with_nul(), allocator).cast() };
		Ok(())
	}

	const INPUTS: &[&str] = &["x", "labels"];
	const OUTPUTS: &[&str] = &["loss"];

	macro_rules! training_api {
		($($name:ident($($arg:ident: $ty:ty),*) $body:block)*) => {
			$(
				#[allow(non_snake_case)]
				unsafe extern "system" fn $name($($arg: $ty),*) -> OrtStatusPtr {
					#[allow(clippy::redundant_closure_call)] // for `?` and `return`
					let result: Result<()> = (|| $body)();
					result.into_status()
				}
			)*

			pub static API: OrtTrainingApi = OrtTrainingApi {
				$($name,)*
				ReleaseTrainingSession,
				ReleaseCheckpointState
			};
		};
	}

	#[allow(non_snake_case)]
	unsafe extern "system" fn ReleaseTrainingSession(ptr: *mut OrtTrainingSession) {
		// `~Module` accesses the checkpoint, so it must still be there
		let (_, checkpoint) = unsafe { session(ptr) };
		checkpoint.log.borrow_mut().push("release".into());
		drop(unsafe { Box::from_raw(ptr.cast::<Session>()) });
	}

	#[allow(non_snake_case)]
	unsafe extern "system" fn ReleaseCheckpointState(ptr: *mut OrtCheckpointState) {
		drop(unsafe { Box::from_raw(ptr.cast::<Checkpoint>()) });
	}

	training_api! {
		LoadCheckpoint(_path: *const os_char, out: *mut *mut OrtCheckpointState) {
			load(false, out)
		}
		LoadCheckpointFromBuffer(buffer: *const (), len: usize, out: *mut *mut OrtCheckpointState) {
			load(unsafe { slice::from_raw_parts(buffer.cast::<u8>(), len) } == NOMINAL, out)
		}
		SaveCheckpoint(ptr: *mut OrtCheckpointState, out_path: *const os_char, _optimizer: bool) {
			let out_path = unsafe { path(out_path) };
			fs::write(&out_path, "checkpoint").map_err(Error::wrap)?;
			let name = out_path.file_name().expect("path should have a file name").to_string_lossy();
			unsafe { checkpoint(ptr) }.log.borrow_mut().push(format!("save {name}"));
			Ok(())
		}

		CreateTrainingSession(
			_env: *const OrtEnv, _options: *const OrtSessionOptions, checkpoint: *mut OrtCheckpointState,
			_train: *const os_char, eval: *const os_char, optimizer: *const os_char, out: *mut *mut OrtTrainingSession
		) {
			create(checkpoint, !eval.is_null(), !optimizer.is_null(), out)
		}
		CreateTrainingSessionFromBuffer(
			_env: *const OrtEnv, _options: *const OrtSessionOptions, checkpoint: *mut OrtCheckpointState,
			_train: *const (), _train_len: usize, eval: *const (), eval_len: usize, optimizer: *const (), optimizer_len: usize,
			out: *mut *mut OrtTrainingSession
		) {
			create(checkpoint, !eval.is_null() && eval_len != 0, !optimizer.is_null() && optimizer_len != 0, out)
		}

		TrainingSessionGetTrainingModelInputCount(_sess: *const OrtTrainingSession, out: *mut usize) {
			unsafe { *out = INPUTS.len() };
			Ok(())
		}
		TrainingSessionGetTrainingModelOutputCount(_sess: *const OrtTrainingSession, out: *mut usize) {
			unsafe { *out = OUTPUTS.len() };
			Ok(())
		}
		TrainingSessionGetEvalModelInputCount(sess: *const OrtTrainingSession, out: *mut usize) {
			unsafe { *out = if session(sess).0.has_eval_model { INPUTS.len() } else { 0 } };
			Ok(())
		}
		TrainingSessionGetEvalModelOutputCount(sess: *const OrtTrainingSession, out: *mut usize) {
			unsafe { *out = if session(sess).0.has_eval_model { OUTPUTS.len() } else { 0 } };
			Ok(())
		}
		TrainingSessionGetTrainingModelInputName(_sess: *const OrtTrainingSession, index: usize, allocator: *mut OrtAllocator, out: *mut *const c_char) {
			unsafe { name(INPUTS, index, allocator, out) }
		}
		TrainingSessionGetTrainingModelOutputName(_sess: *const OrtTrainingSession, index: usize, allocator: *mut OrtAllocator, out: *mut *const c_char) {
			unsafe { name(OUTPUTS, index, allocator, out) }
		}
		TrainingSessionGetEvalModelInputName(_sess: *const OrtTrainingSession, index: usize, allocator: *mut OrtAllocator, out: *mut *const c_char) {
			unsafe { name(INPUTS, index, allocator, out) }
		}
		TrainingSessionGetEvalModelOutputName(_sess: *const OrtTrainingSession, index: usize, allocator: *mut OrtAllocator, out: *mut *const c_char) {
			unsafe { name(OUTPUTS, index, allocator, out) }
		}

		TrainStep(
			sess: *mut OrtTrainingSession, _options: *const OrtRunOptions,
			_inputs_len: usize, inputs: *const *const OrtValue, _outputs_len: usize, outputs: *mut *mut OrtValue
		) {
			unsafe { run("train", session(sess).1, inputs, outputs) }
		}
		EvalStep(
			sess: *mut OrtTrainingSession, _options: *const OrtRunOptions,
			_inputs_len: usize, inputs: *const *const OrtValue, _outputs_len: usize, outputs: *mut *mut OrtValue
		) {
			unsafe { run("eval", session(sess).1, inputs, outputs) }
		}
		LazyResetGrad(_sess: *mut OrtTrainingSession) {
			Ok(())
		}

		SetLearningRate(sess: *mut OrtTrainingSession, lr: f32) {
			unsafe { session(sess) }.0.optimizer(|state| state.lr = lr)
		}
		GetLearningRate(sess: *mut OrtTrainingSession, out: *mut f32) {
			unsafe { *out = session(sess).0.optimizer(|state| state.lr)? };
			Ok(())
		}
		OptimizerStep(sess: *mut OrtTrainingSession, _options: *const OrtRunOptions) {
			let (session, checkpoint) = unsafe { session(sess) };
			if session.has_optimizer_model && checkpoint.nominal.get() {
				return Err(Error::new("The optimizer state cannot be constructed. Please load the model parameters first."));
			}

			let lr = session.optimizer(|state| {
				state.step += 1;
				state.lr
			})?;
			checkpoint.log.borrow_mut().push(format!("update lr={lr}"));
			Ok(())
		}
		RegisterLinearLRScheduler(sess: *mut OrtTrainingSession, warmup: i64, total: i64, initial_lr: f32) {
			let (session, _) = unsafe { session(sess) };
			session.scheduler.set(Some((warmup, total)));
			session.step_scheduler()?;
			session.optimizer(|state| {
				state.initial_lr = initial_lr;
				state.lr = initial_lr;
			})
		}
		SchedulerStep(sess: *mut OrtTrainingSession) {
			unsafe { session(sess) }.0.step_scheduler()
		}

		GetParametersSize(_sess: *mut OrtTrainingSession, out: *mut usize, _trainable_only: bool) {
			unsafe { *out = NUM_PARAMS };
			Ok(())
		}
		CopyParametersToBuffer(sess: *mut OrtTrainingSession, buffer: *mut OrtValue, _trainable_only: bool) {
			let (_, checkpoint) = unsafe { session(sess) };
			if checkpoint.nominal.get() {
				return Err(Error::new("Cannot copy parameters from a nominal checkpoint state."));
			}
			unsafe { data(buffer, NUM_PARAMS) }.copy_from_slice(&*checkpoint.parameters.borrow());
			Ok(())
		}
		CopyBufferToParameters(sess: *mut OrtTrainingSession, buffer: *mut OrtValue, trainable_only: bool) {
			let (session, checkpoint) = unsafe { session(sess) };
			let was_nominal = checkpoint.nominal.get();
			if was_nominal && trainable_only {
				return Err(Error::new("For nominal checkpoint state, all parameters need to be loaded into the model (trainable_only = false)."));
			}
			let mut info = ptr::null_mut();
			let mut len = 0;
			ortsys![unsafe GetTensorTypeAndShape(buffer, &mut info)?];
			ortsys![unsafe GetTensorShapeElementCount(info, &mut len)?];
			ortsys![unsafe ReleaseTensorTypeAndShapeInfo(info)];
			if len != NUM_PARAMS {
				return Err(Error::new("Parameters buffer size incorrect."));
			}
			checkpoint.parameters.borrow_mut().copy_from_slice(unsafe { data(buffer, NUM_PARAMS) });
			checkpoint.nominal.set(false);
			if was_nominal {
				assert!(session.has_optimizer_model, "ONNX Runtime would have dereferenced a null pointer");
				session.optimizer.replace(Some(OptimizerState { lr: 0.001, initial_lr: 0.001, step: 0 }));
			}
			Ok(())
		}
		ExportModelForInferencing(_sess: *mut OrtTrainingSession, _path: *const os_char, _len: usize, _names: *const *const c_char) {
			Err(Error::new("not implemented"))
		}
		SetSeed(_seed: i64) {
			Ok(())
		}

		AddProperty(ptr: *mut OrtCheckpointState, name: *const c_char, ty: OrtPropertyType, value: *const ()) {
			let value = unsafe {
				match ty {
					OrtPropertyType::OrtIntProperty => Property::Int(*value.cast()),
					OrtPropertyType::OrtFloatProperty => Property::Float(*value.cast()),
					OrtPropertyType::OrtStringProperty => Property::String(str(value.cast()).into())
				}
			};
			unsafe { checkpoint(ptr).properties.borrow_mut().insert(str(name).into(), value) };
			Ok(())
		}
		GetProperty(ptr: *mut OrtCheckpointState, name: *const c_char, allocator: *mut OrtAllocator, ty: *mut OrtPropertyType, value: *mut *const ()) {
			let name = unsafe { str(name) };
			let properties = unsafe { checkpoint(ptr) }.properties.borrow();
			let (out_ty, bytes) = match properties.get(name) {
				Some(Property::Int(x)) => (OrtPropertyType::OrtIntProperty, x.to_ne_bytes().to_vec()),
				Some(Property::Float(x)) => (OrtPropertyType::OrtFloatProperty, x.to_ne_bytes().to_vec()),
				Some(Property::String(x)) => (OrtPropertyType::OrtStringProperty, CString::new(x.as_str()).expect("no NULs").into_bytes_with_nul()),
				None => return Err(Error::new(format!("No property named {name}")))
			};
			unsafe {
				*ty = out_ty;
				*value = copy_to_allocator(&bytes, allocator).cast();
			}
			Ok(())
		}

		GetParameterTypeAndShape(ptr: *const OrtCheckpointState, name: *const c_char, out: *mut *mut OrtTensorTypeAndShapeInfo) {
			if unsafe { checkpoint(ptr) }.nominal.get() {
				return Err(Error::new("Parameter type and shape cannot be retrieved from nominal checkpoint state. Please load the parameter states first."));
			}
			let name = unsafe { str(name) };
			if name != "weight" {
				return Err(Error::new(format!("Parameter name {name} not found in checkpoint state.")));
			}
			let value = unsafe { tensor(Allocator::default().ptr().cast_mut(), &[NUM_PARAMS as i64], &[0.0; NUM_PARAMS]) }?;
			ortsys![unsafe GetTensorTypeAndShape(value, out)?];
			ortsys![unsafe ReleaseValue(value)];
			Ok(())
		}
		GetParameter(ptr: *const OrtCheckpointState, _name: *const c_char, allocator: *mut OrtAllocator, out: *mut *mut OrtValue) {
			unsafe { *out = tensor(allocator, &[NUM_PARAMS as i64], &*checkpoint(ptr).parameters.borrow())? };
			Ok(())
		}
		UpdateParameter(ptr: *mut OrtCheckpointState, _name: *const c_char, value: *mut OrtValue) {
			unsafe { checkpoint(ptr).parameters.borrow_mut().copy_from_slice(data(value, NUM_PARAMS)) };
			Ok(())
		}
	}
}

fn trainer() -> Trainer {
	let checkpoint = Checkpoint::load_from_buffer(b"checkpoint").unwrap();
	Trainer::new_from_memory(Session::builder().unwrap(), checkpoint, b"train", Some(b"eval"), Some(b"optimizer")).unwrap()
}

type Batch = Vec<(&'static str, Tensor<f32>)>;

fn batch(idx: usize) -> Result<Batch> {
	Ok(vec![("x", Tensor::from_array(([1], vec![idx as f32]))?), ("labels", Tensor::from_array(([1], vec![0.0]))?)])
}

fn batches(len: usize) -> impl DataLoader<Batch> + 'static {
	iterable_data_loader(0..len, |idx| batch(*idx))
}

struct LogCallbacks;
impl LogCallbacks {
	fn log(event: &str, state: &TrainerState, control: &mut TrainerControl<'_>) -> Result<()> {
		let epoch = state.epoch.map(|epoch| format!(" epoch={epoch}")).unwrap_or_default();
		mock::log(&control.checkpoint()).borrow_mut().push(format!("[{event}{epoch}]"));
		Ok(())
	}
}

impl TrainerCallbacks for LogCallbacks {
	fn epoch(&mut self, state: &TrainerState, control: &mut TrainerControl<'_>) -> Result<()> {
		Self::log("epoch", state, control)
	}
	fn eval_begin(&mut self, state: &TrainerState, control: &mut TrainerControl<'_>) -> Result<()> {
		Self::log("eval_begin", state, control)
	}
	fn eval_end(&mut self, eval_loss: f32, state: &TrainerState, control: &mut TrainerControl<'_>) -> Result<()> {
		Self::log(&format!("eval_end {eval_loss}"), state, control)
	}
	fn end(&mut self, state: &TrainerState, control: &mut TrainerControl<'_>) -> Result<()> {
		Self::log("end", state, control)
	}
}

struct TempDir(PathBuf);

impl TempDir {
	fn new(name: &str) -> Self {
		let path = env::temp_dir().join(format!("ort-training-{name}-{}", process::id()));
		let _ = fs::remove_dir_all(&path);
		Self(path)
	}

	fn files(&self) -> Vec<String> {
		let mut files: Vec<String> = fs::read_dir(&self.0)
			.map(|dir| dir.map(|entry| entry.unwrap().file_name().into_string().unwrap()).collect())
			.unwrap_or_default();
		files.sort();
		files
	}
}

impl Drop for TempDir {
	fn drop(&mut self) {
		let _ = fs::remove_dir_all(&self.0);
	}
}

#[track_caller]
fn train(args: TrainingArguments<Batch, 0>) -> Vec<String> {
	let mut trainer = trainer();
	trainer.train(args).unwrap();
	mock::log(&trainer.checkpoint()).take()
}

fn only(log: &[String], prefixes: &[&str]) -> Vec<String> {
	log.iter()
		.filter(|event| prefixes.iter().any(|prefix| event.starts_with(prefix)))
		.cloned()
		.collect()
}

#[test]
fn test_train_order_of_events() {
	let log = train(
		TrainingArguments::new(batches(4))
			.with_lr(0.5)
			.with_max_steps(4)
			.with_gradient_accumulation(2)
			.with_ckpt_strategy(CheckpointStrategy::None)
			.with_callbacks(LogCallbacks)
	);
	let log = only(&log, &["train", "update", "[epoch", "[end"]);
	assert_eq!(log[..5], ["[epoch epoch=0]", "train 0", "train 1", "update lr=0.5", "train 2"]);
	assert_eq!(log[5..7], ["train 3", "update lr=0.5"]);
	assert_eq!(log.len(), 8);
}

#[test]
fn test_trainer_release_order() {
	let mut trainer = trainer();
	let outputs = trainer.step(batch(3).unwrap()).unwrap();
	drop(trainer);
	assert_eq!(outputs["loss"].try_extract_scalar::<f32>().unwrap(), 3.0);
}

#[test]
fn test_halt_ends_training() {
	struct HaltAt(usize);
	impl TrainerCallbacks for HaltAt {
		fn train_step(&mut self, _: f32, state: &TrainerState, control: &mut TrainerControl<'_>) -> Result<()> {
			if state.iter_step == self.0 {
				control.halt();
			}
			Ok(())
		}
	}

	let log = train(TrainingArguments::new(batch).with_callbacks(HaltAt(1)).with_callbacks(LogCallbacks));
	assert_eq!(only(&log, &["train", "update", "[end"]), ["train 0", "update lr=0.0001", "train 1", "[end]"]);
}

#[test]
fn test_ckpt_epoch() {
	let dir = TempDir::new("epochs");
	let args = || TrainingArguments::new(batches(3)).with_ckpt_path(&dir.0).with_max_saved_ckpts(10);

	train(args().with_max_steps(3));
	assert_eq!(dir.files(), ["epoch=1,step=3.ortckpt"]);

	let log = train(args().with_max_steps(7));
	assert_eq!(
		only(&log, &["train", "save"]),
		[
			"train 0",
			"train 1",
			"train 2",
			"save epoch=1,step=3.ortckpt",
			"train 0",
			"train 1",
			"train 2",
			"save epoch=2,step=6.ortckpt",
			"train 0"
		]
	);

	let log = train(args().with_max_steps(12).with_ckpt_strategy(CheckpointStrategy::Epochs(2)));
	assert_eq!(only(&log, &["save"]), ["save epoch=2,step=6.ortckpt", "save epoch=4,step=12.ortckpt"]);
}

#[test]
fn test_ckpt_steps() {
	let dir = TempDir::new("steps");
	let log = train(
		TrainingArguments::new(batch)
			.with_max_steps(5)
			.with_ckpt_path(&dir.0)
			.with_ckpt_strategy(CheckpointStrategy::Steps(2))
	);
	assert_eq!(
		only(&log, &["train", "save"]),
		["train 0", "train 1", "save epoch=0,step=2.ortckpt", "train 2", "train 3", "save epoch=0,step=4.ortckpt", "train 4"]
	);
	// only the last one is kept by default
	assert_eq!(dir.files(), ["epoch=0,step=4.ortckpt"]);
}

#[test]
fn test_eval_steps() {
	let log = train(
		TrainingArguments::new(batches(4))
			.with_max_steps(4)
			.with_ckpt_strategy(CheckpointStrategy::None)
			.with_eval_loader(batches(3))
			.with_eval_strategy(EvaluationStrategy::Steps(2))
			.with_callbacks(LogCallbacks)
	);
	assert_eq!(
		only(&log, &["train", "eval", "[eval"]),
		[
			"train 0",
			"train 1",
			"[eval_begin epoch=0.5]",
			"eval 0",
			"eval 1",
			"eval 2",
			"[eval_end 1 epoch=0.5]",
			"train 2",
			"train 3",
			"[eval_begin epoch=1]",
			"eval 0",
			"eval 1",
			"eval 2",
			"[eval_end 1 epoch=1]"
		]
	);
}
