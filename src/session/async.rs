use alloc::{ffi::CString, sync::Arc};
use core::{
	ffi::{CStr, c_char, c_void},
	future::Future,
	mem,
	panic::AssertUnwindSafe,
	pin::Pin,
	ptr::NonNull,
	sync::atomic::{AtomicU8, Ordering},
	task::{Context, Poll, Waker}
};
use std::sync::{Condvar, Mutex};

use smallvec::SmallVec;

use crate::{
	AsPointer, Error, ErrorCode,
	error::Result,
	ortsys,
	session::{
		RunOptionsInner, SessionOutputs, SharedSessionInner,
		hints::{FailedRun, explain_async_run_error},
		run::{OutputAliasGuard, preallocated_types},
		run_queue::DeferredStart
	},
	util::{STACK_SESSION_INPUTS, STACK_SESSION_OUTPUTS, catch_unwind, run_on_drop},
	value::{DynValue, ValueInner}
};

const RUN_QUEUED: u8 = 0;
const RUN_STARTED: u8 = 1;
const RUN_CANCELLED: u8 = 2;

#[derive(Debug, Default)]
pub(crate) struct AsyncRunTracker {
	running: Mutex<usize>,
	idle: Condvar
}

impl AsyncRunTracker {
	fn begin(&self) {
		*self.running.lock().unwrap_or_else(|e| e.into_inner()) += 1;
	}

	fn end(&self) {
		let mut running = self.running.lock().unwrap_or_else(|e| e.into_inner());
		*running -= 1;
		if *running == 0 {
			self.idle.notify_all();
		}
	}

	pub(crate) fn wait_for_idle(&self) {
		let mut running = self.running.lock().unwrap_or_else(|e| e.into_inner());
		while *running > 0 {
			running = self.idle.wait(running).unwrap_or_else(|e| e.into_inner());
		}
	}
}

struct RunState {
	value: Option<Result<SessionOutputs>>,
	waker: Option<Waker>
}

pub(crate) struct InferenceFutInner {
	// The value and waker share one lock so the callback can't complete between `poll` checking the value and storing
	// its waker.
	state: Mutex<RunState>,
	options: Arc<RunOptionsInner>,
	status: AtomicU8
}

impl InferenceFutInner {
	pub(crate) fn new(options: Arc<RunOptionsInner>) -> Self {
		InferenceFutInner {
			state: Mutex::new(RunState { value: None, waker: None }),
			options,
			status: AtomicU8::new(RUN_QUEUED)
		}
	}

	/// Marks the run as started, unless it was cancelled while it was queued; returns whether it should start
	fn try_start(&self) -> bool {
		self.status
			.compare_exchange(RUN_QUEUED, RUN_STARTED, Ordering::AcqRel, Ordering::Acquire)
			.is_ok()
	}

	/// Cancels the run if it hasn't started yet, returns whether it was cancelled
	fn cancel_if_queued(&self) -> bool {
		self.status
			.compare_exchange(RUN_QUEUED, RUN_CANCELLED, Ordering::AcqRel, Ordering::Acquire)
			.is_ok()
	}

	pub(crate) fn start_now(&self) {
		let started = self.try_start();
		debug_assert!(started, "a run that was never queued couldnt have been cancelled");
	}

	pub(crate) fn complete(&self, value: Result<SessionOutputs>) {
		let waker = {
			let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
			state.value = Some(value);
			state.waker.take()
		};
		if let Some(waker) = waker {
			waker.wake();
		}
	}
}

unsafe impl Send for InferenceFutInner {}
unsafe impl Sync for InferenceFutInner {}

#[must_use = "dropping the future cancels the run"]
pub struct InferenceFut(InferenceFutState);

enum InferenceFutState {
	Started(Arc<InferenceFutInner>),
	/// The run could not be started.
	Failed(Error),
	Finished
}

impl InferenceFut {
	pub(crate) fn new(run: Result<Arc<InferenceFutInner>>) -> Self {
		Self(match run {
			Ok(inner) => InferenceFutState::Started(inner),
			Err(e) => InferenceFutState::Failed(e)
		})
	}
}

impl Future for InferenceFut {
	type Output = Result<SessionOutputs>;

	fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
		let this = Pin::into_inner(self);

		if let InferenceFutState::Started(inner) = &this.0 {
			let mut state = inner.state.lock().unwrap_or_else(|e| e.into_inner());
			let Some(value) = state.value.take() else {
				state.waker = Some(cx.waker().clone());
				return Poll::Pending;
			};
			drop(state);
			this.0 = InferenceFutState::Finished;
			return Poll::Ready(value);
		}

		match mem::replace(&mut this.0, InferenceFutState::Finished) {
			InferenceFutState::Failed(e) => Poll::Ready(Err(e)),
			_ => panic!("`InferenceFut` polled after completion")
		}
	}
}

impl Drop for InferenceFut {
	fn drop(&mut self) {
		if let InferenceFutState::Started(inner) = &self.0 {
			if !inner.cancel_if_queued() {
				let _ = inner.options.terminate();
			}

			inner.state.lock().unwrap_or_else(|e| e.into_inner()).waker = None;
		}
	}
}

pub(crate) struct AsyncInferenceContext {
	pub(crate) inner: Arc<InferenceFutInner>,
	pub(crate) input_ort_values: SmallVec<[*const ort_sys::OrtValue; STACK_SESSION_INPUTS]>,
	pub(crate) _input_inner_holders: SmallVec<[Arc<ValueInner>; STACK_SESSION_INPUTS]>,
	pub(crate) input_name_ptrs: SmallVec<[*const c_char; STACK_SESSION_INPUTS]>,
	pub(crate) output_name_ptrs: SmallVec<[*const c_char; STACK_SESSION_OUTPUTS]>,
	pub(crate) session_inner: Arc<SharedSessionInner>,
	pub(crate) holds_run_queue: bool,
	pub(crate) output_names: SmallVec<[Arc<str>; STACK_SESSION_OUTPUTS]>,
	pub(crate) output_value_ptrs: SmallVec<[*mut ort_sys::OrtValue; STACK_SESSION_OUTPUTS]>,
	/// Preallocated outputs, which already own their `OrtValue`s.
	pub(crate) output_values: SmallVec<[Option<DynValue>; STACK_SESSION_OUTPUTS]>
}

impl AsyncInferenceContext {
	#[cold]
	fn explain_error(&self, err: Error) -> Error {
		let name = |ptr: &*const c_char| unsafe { CStr::from_ptr(*ptr) }.to_str().unwrap_or_default();
		explain_async_run_error(
			&self.session_inner,
			err,
			&FailedRun {
				inputs: self
					.input_name_ptrs
					.iter()
					.map(name)
					.zip(self._input_inner_holders.iter().map(|value| &value.dtype))
					.collect(),
				outputs: preallocated_types(&self.output_names, &self.output_values),
				has_adapters: false
			}
		)
	}

	/// Frees the input & output names, which were leaked from `CString`s by `run_inner_async`.
	pub(crate) fn free_name_ptrs(&self) {
		for &p in self.input_name_ptrs.iter().chain(self.output_name_ptrs.iter()) {
			drop(unsafe { CString::from_raw(p.cast_mut()) });
		}
	}
}

unsafe fn free_context(ctx: NonNull<AsyncInferenceContext>) {
	let ctx = unsafe { Box::from_raw(ctx.as_ptr()) };
	crate::logging::drop!(AsyncInferenceContext, &*ctx);
	ctx.free_name_ptrs();
}

/// Caller must hold a run queue guard (which will be released  by `async_callback` if the run starts, or is handed back
/// if cancelled)
pub(crate) unsafe fn launch(ctx: NonNull<AsyncInferenceContext>) -> Result<()> {
	let session_inner = Arc::clone(&unsafe { ctx.as_ref() }.session_inner);
	session_inner.async_runs.begin();
	let res = {
		let ctx = unsafe { &mut *ctx.as_ptr() };
		ortsys![@ort:
			unsafe RunAsync(
				ctx.session_inner.ptr().cast_mut(),
				ctx.inner.options.ptr.as_ptr(),
				ctx.input_name_ptrs.as_ptr(),
				ctx.input_ort_values.as_ptr(),
				ctx.input_ort_values.len(),
				ctx.output_name_ptrs.as_ptr(),
				ctx.output_name_ptrs.len(),
				ctx.output_value_ptrs.as_mut_ptr(),
				Some(async_callback),
				ctx as *mut AsyncInferenceContext as *mut ort_sys::c_void
			) as Result
		]
	};
	res.map_err(|e| {
		let e = unsafe { ctx.as_ref() }.explain_error(e);
		unsafe { free_context(ctx) };
		session_inner.async_runs.end();
		e
	})
}

struct QueuedRun(NonNull<AsyncInferenceContext>);
unsafe impl Send for QueuedRun {}

impl QueuedRun {
	fn into_ptr(self) -> NonNull<AsyncInferenceContext> {
		self.0
	}
}

pub(crate) unsafe fn defer(ctx: NonNull<AsyncInferenceContext>) -> DeferredStart {
	let run = QueuedRun(ctx.cast());
	Box::new(move || {
		let ctx = run.into_ptr();
		let inner = Arc::clone(&unsafe { ctx.as_ref() }.inner);
		if !inner.try_start() {
			// future dropped
			unsafe { free_context(ctx) };
			return false;
		}

		match unsafe { launch(ctx) } {
			Ok(()) => true,
			Err(e) => {
				inner.complete(Err(e));
				false
			}
		}
	})
}

pub(crate) extern "C" fn async_callback(user_data: *mut c_void, _: *mut *mut ort_sys::OrtValue, _: usize, status: ort_sys::OrtStatusPtr) {
	let ctx = unsafe { Box::from_raw(user_data.cast::<AsyncInferenceContext>()) };

	let session_inner = Arc::clone(&ctx.session_inner);
	let holds_run_queue = ctx.holds_run_queue;
	let _release = run_on_drop(move || {
		session_inner.async_runs.end();
		if holds_run_queue {
			session_inner.run_queue.release();
		}
	});

	// ctx needs to be dropped before gate since it holds the output values. we cant define gate before ctx for obvious
	// reasons, and we partially move out of ctx so we cant explicitly drop(ctx). best we can do then is move the
	// whole ctx into another function's scope which gets dropped before ours
	// (plus we can do a convenient panic guard)
	let inner = Arc::clone(&ctx.inner);
	if catch_unwind(AssertUnwindSafe(|| async_callback_inner(ctx, user_data, status))).is_err() {
		inner.complete(Err(Error::new_with_code(ErrorCode::RuntimeException, "Panicked while receiving the results of an async run")));
	}
}

fn async_callback_inner(ctx: Box<AsyncInferenceContext>, user_data: *mut c_void, status: ort_sys::OrtStatusPtr) {
	let result = unsafe { Error::result_from_status(status) }.map_err(|e| ctx.explain_error(e));

	ctx.free_name_ptrs();

	crate::logging::drop!(AsyncInferenceContext, user_data);

	if let Err(e) = result {
		ctx.inner.complete(Err(e));
		return;
	}

	let mut alias_guard = OutputAliasGuard::new();
	for value in ctx
		._input_inner_holders
		.iter()
		.chain(ctx.output_values.iter().flatten().map(|output| &output.inner))
	{
		alias_guard.add(value);
	}

	let outputs: SmallVec<[(DynValue, bool); STACK_SESSION_OUTPUTS]> = ctx
		.output_value_ptrs
		.into_iter()
		.zip(ctx.output_values)
		.map(|(tensor_ptr, v)| match v {
			Some(value) => (value, true),
			None => (
				unsafe {
					DynValue::from_session_output_ptr(
						NonNull::new(tensor_ptr).expect("OrtValue ptr returned from session Run should not be null"),
						&ctx.session_inner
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
		.collect::<Result<_>>();

	let output_names = ctx.output_names;
	ctx.inner.complete(outputs.map(|outputs| SessionOutputs::new(output_names, outputs)));
}

#[cfg(test)]
mod tests {
	use alloc::sync::Arc;
	use core::{
		mem::{self, forget},
		sync::atomic::{AtomicUsize, Ordering},
		time::Duration
	};
	use std::{thread, time::Instant};

	use crate::{
		Error, Result,
		memory::Allocator,
		operator::{BoxedKernel, ComputeContext, KernelContext, Operator, OperatorDomain, OperatorInput, OperatorOutput},
		session::{Session, WorkloadType},
		value::{Tensor, TensorElementType}
	};

	#[derive(Default)]
	struct Activity {
		active: AtomicUsize,
		max_active: AtomicUsize,
		calls: AtomicUsize
	}

	struct SlowOp {
		name: &'static str,
		inputs: usize,
		output_type: TensorElementType,
		activity: Arc<Activity>
	}

	impl Operator for SlowOp {
		type Kernel = BoxedKernel;

		fn name(&self) -> &str {
			self.name
		}

		fn inputs(&self) -> impl IntoIterator<Item = OperatorInput> {
			(0..self.inputs).map(|_| OperatorInput::required(TensorElementType::Float32))
		}

		fn outputs(&self) -> impl IntoIterator<Item = OperatorOutput> {
			[OperatorOutput::required(self.output_type)]
		}

		fn create_kernel(&self, _: &KernelContext) -> Result<Self::Kernel> {
			let activity = Arc::clone(&self.activity);
			Ok(Box::new(move |ctx: &ComputeContext| {
				activity.calls.fetch_add(1, Ordering::SeqCst);
				let active = activity.active.fetch_add(1, Ordering::SeqCst) + 1;
				activity.max_active.fetch_max(active, Ordering::SeqCst);
				thread::sleep(Duration::from_millis(100));

				let shape = ctx
					.input(0)?
					.ok_or_else(|| Error::new("missing input"))?
					.dtype()
					.tensor_shape()
					.expect("input is a tensor")
					.to_vec();
				ctx.output(0, shape)?.ok_or_else(|| Error::new("missing output"))?;

				activity.active.fetch_sub(1, Ordering::SeqCst);
				Ok(())
			}))
		}
	}

	fn slow_session(activity: &Arc<Activity>, exclusive: bool) -> Result<Session> {
		let slow_op = |name, inputs, output_type| SlowOp {
			name,
			inputs,
			output_type,
			activity: Arc::clone(activity)
		};
		let mut builder = Session::builder()?;
		builder.with_intra_threads(2)?.with_operators(
			OperatorDomain::new("test.customop")?
				.add(slow_op("CustomOpOne", 2, TensorElementType::Float32))?
				.add(slow_op("CustomOpTwo", 1, TensorElementType::Int32))?
		)?;
		if exclusive {
			builder.exclusive_runs = true;
		}
		builder.commit_from_file("tests/data/custom_op_test.onnx")
	}

	fn input() -> Result<Tensor<f32>> {
		Tensor::<f32>::new(&Allocator::default(), [3_usize, 5])
	}

	#[test]
	fn test_abandoned_async_run_does_not_overlap() -> Result<()> {
		let activity = Arc::new(Activity::default());
		let session = slow_session(&activity, true)?;

		for forget in [false, true] {
			let fut = session.run_async(crate::inputs![input()?, input()?]);
			thread::sleep(Duration::from_millis(20));
			if forget {
				mem::forget(fut);
			} else {
				drop(fut);
			}

			session.run(crate::inputs![input()?, input()?])?;
			assert_eq!(activity.max_active.load(Ordering::SeqCst), 1);
		}

		Ok(())
	}

	#[test]
	fn test_queued_async_run_does_not_block() -> Result<()> {
		let activity = Arc::new(Activity::default());
		let session = slow_session(&activity, true)?;
		let rt = tokio::runtime::Builder::new_current_thread().enable_all().build().expect("");

		forget(session.run_async(crate::inputs![input()?, input()?]));
		thread::sleep(Duration::from_millis(20));

		let start = Instant::now();
		let fut = session.run_async(crate::inputs![input()?, input()?]);
		assert!(start.elapsed() < Duration::from_millis(100), "run_async blocked for {:?}", start.elapsed());

		let outputs = rt.block_on(fut)?;
		assert_eq!(outputs.len(), 1);
		assert_eq!(activity.calls.load(Ordering::SeqCst), 4);
		assert_eq!(activity.max_active.load(Ordering::SeqCst), 1);

		Ok(())
	}

	#[test]
	fn test_async_run_cancel_on_drop() -> Result<()> {
		let activity = Arc::new(Activity::default());
		let session = slow_session(&activity, true)?;

		forget(session.run_async(crate::inputs![input()?, input()?]));
		thread::sleep(Duration::from_millis(20));

		drop(session.run_async(crate::inputs![input()?, input()?]));

		session.run(crate::inputs![input()?, input()?])?;
		assert_eq!(activity.calls.load(Ordering::SeqCst), 4, "run shouldnt have started");
		assert_eq!(activity.max_active.load(Ordering::SeqCst), 1);

		session.run(crate::inputs![input()?, input()?])?;
		assert_eq!(activity.calls.load(Ordering::SeqCst), 6);

		Ok(())
	}

	#[test]
	fn test_concurrent_runs() -> Result<()> {
		for exclusive in [false, true] {
			let activity = Arc::new(Activity::default());
			let session = slow_session(&activity, exclusive)?;
			assert_eq!(session.inner.exclusive_runs, exclusive);

			thread::scope(|s| -> Result<()> {
				let runs: Vec<_> = (0..3)
					.map(|_| s.spawn(|| -> Result<usize> { Ok(session.run(crate::inputs![input()?, input()?])?.len()) }))
					.collect();
				for run in runs {
					assert_eq!(run.join().expect("run panicked")?, 1);
				}
				Ok(())
			})?;

			assert_eq!(activity.calls.load(Ordering::SeqCst), 6);
			let max_active = activity.max_active.load(Ordering::SeqCst);
			if exclusive {
				assert_eq!(max_active, 1);
			} else {
				assert!(max_active > 1);
			}
		}
		Ok(())
	}

	#[test]
	fn test_mut_methods_wait() -> Result<()> {
		let activity = Arc::new(Activity::default());
		let mut session = slow_session(&activity, false)?;
		mem::forget(session.run_async(crate::inputs![input()?, input()?]));
		thread::sleep(Duration::from_millis(20));
		session.set_workload_type(WorkloadType::Efficient)?;
		assert_eq!(activity.calls.load(Ordering::SeqCst), 2);
		assert_eq!(activity.active.load(Ordering::SeqCst), 0);
		Ok(())
	}
}
