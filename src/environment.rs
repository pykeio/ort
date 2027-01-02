//! The [`Environment`] is a process-global configuration under which [`Session`](crate::session::Session)s are created.
//!
//! With it, you can configure [default execution providers], enable/disable [telemetry], share a [global thread pool]
//! across all sessions, or add a [custom logger].
//!
//! Environments can be set up via [`ort::init`]:
//! ```no_run
//! # use ort::ep;
//! # fn main() -> ort::Result<()> {
//! let _ = ort::init()
//! 	.with_execution_providers([
//! 		#[cfg(feature = "cuda")]
//! 		ep::CUDA::default().build()
//! 	])
//! 	.commit();
//!
//! // ... do other ort things now that our environment is set up...
//! # Ok(())
//! # }
//! ```
//!
//! With the `load-dynamic` feature, you can also load the runtime from a direct path to a DLL with
//! [`ort::init_from`]:
//!
//! ```ignore
//! # use ort::ep;
//! # fn main() -> ort::Result<()> {
//! let lib_path = std::env::current_exe().unwrap().parent().unwrap().join("lib");
//! let _ = ort::init_from(lib_path.join("onnxruntime.dll"))?
//! 	.with_execution_providers([
//! 		#[cfg(feature = "cuda")]
//! 		ep::CUDA::default().build()
//! 	])
//! 	.commit();
//! # Ok(())
//! # }
//! ```
//!
//! If you don't configure an environment, one will be created with default settings at the first creation of a session.
//! The environment can't be re-configured after one is committed, so it's important `ort::init` comes before any other
//! `ort` API for the config to take effect. Authors of libraries using `ort` should **never** have the library
//! configure the environment itself; allow the application developer to do that themselves if they wish.
//!
//! [default execution providers]: EnvironmentBuilder::with_execution_providers
//! [telemetry]: EnvironmentBuilder::with_telemetry
//! [global thread pool]: EnvironmentBuilder::with_global_thread_pool
//! [custom logger]: EnvironmentBuilder::with_logger

use alloc::{boxed::Box, string::String, sync::Arc};
use core::{
	any::Any,
	ffi::c_void,
	fmt,
	mem::{ManuallyDrop, forget},
	panic::AssertUnwindSafe,
	ptr::{self, NonNull},
	sync::atomic::{AtomicBool, Ordering}
};
#[cfg(feature = "std")]
use std::path::Path;

use smallvec::SmallVec;

use crate::{
	AsPointer, Error, ErrorCode,
	ep::ExecutionProviderDispatch,
	error::Result,
	logging::{LogLevel, Logger, default_log_level, env_logger},
	ortsys,
	util::{Mutex, OnceLock, STACK_EXECUTION_PROVIDERS, catch_unwind, run_on_drop, with_cstr}
};

static CURRENT_ENV: OnceLock<Arc<Environment>> = OnceLock::new();
static BUILD_LOCK: Mutex<()> = Mutex::new(());

const ALREADY_EXISTS_MESSAGE: &str = "An environment already exists, so this configuration can't be applied. Either `commit()` was called more than once (by a library?), or something else (like creating a session) already created an environment with default settings. Configure the environment once, at the start of your program, before using any other `ort` API";

/// Holds shared global configuration for all [`Session`](crate::session::Session)s in the process.
///
/// See the [module-level documentation][self] for more information on environments. To create an environment, see
/// [`ort::init`](init) & [`ort::init_from`](init_from).
pub struct Environment {
	execution_providers: SmallVec<[ExecutionProviderDispatch; STACK_EXECUTION_PROVIDERS]>,
	ptr: NonNull<ort_sys::OrtEnv>,
	has_global_threadpool: bool,
	devices_lock: Mutex<()>,
	_thread_manager: Option<Arc<dyn Any>>,
	_logger: Option<Box<Arc<dyn Logger>>>
}

unsafe impl Send for Environment {}
unsafe impl Sync for Environment {}

impl Environment {
	/// Returns a handle to the currently active `Environment`. If one has not yet been [committed][commit] (or an old
	/// environment has fallen out of usage), a new environment will be created & committed.
	///
	/// [commit]: EnvironmentBuilder::commit
	pub fn current() -> Result<Arc<Environment>, Error> {
		pre_commit();

		CURRENT_ENV
			.get_or_try_init(|| EnvironmentBuilder::new().create_environment())
			.map(Arc::clone)
	}

	/// Sets the global log level.
	///
	/// ```
	/// # use ort::{environment::Environment, logging::LogLevel};
	/// # fn main() -> ort::Result<()> {
	/// let env = Environment::current()?;
	///
	/// env.set_log_level(LogLevel::Warning);
	/// # Ok(())
	/// # }
	/// ```
	pub fn set_log_level(&self, level: LogLevel) {
		// technically this method should take `&mut self`, but it isn't enough of an issue to warrant putting
		// environments behind a mutex and the performance hit that comes with that
		ortsys![unsafe UpdateEnvWithCustomLogLevel(self.ptr().cast_mut(), level.into()).expect("infallible")];
	}

	/// Returns the execution providers configured by [`EnvironmentBuilder::with_execution_providers`].
	pub fn execution_providers(&self) -> &[ExecutionProviderDispatch] {
		&self.execution_providers
	}

	/// Registers an execution provider plugin from the given `path`. Execution providers from the plugin can then be
	/// registered via [`SessionBuilder::with_devices`](crate::session::builder::SessionBuilder::with_devices).
	///
	/// `name` is semi-arbitrary - it should be unique per EP library. Adding the suffix `.virtual` to `name` allows the
	/// EP library to create virtual [devices](crate::device).
	///
	/// ```no_run
	/// # use ort::{environment::Environment, session::Session, memory::DeviceType};
	/// # fn main() -> ort::Result<()> {
	/// let env = Environment::current()?;
	/// env.register_ep_library("CUDA", "/path/to/onnxruntime_providers_cuda.dll")?;
	///
	/// let session = Session::builder()?
	/// 	// plugin EPs go through the device API, not the traditional `ort::ep` API
	/// 	.with_devices(env.devices().filter(|dev| dev.hardware_device().ty() == DeviceType::GPU), None)?
	/// 	.commit_from_file("tests/data/upsample.onnx")?;
	/// # Ok(())
	/// # }
	/// ```
	#[cfg(feature = "std")]
	#[cfg_attr(docsrs, doc(cfg(feature = "std")))]
	pub fn register_ep_library<P: AsRef<Path>>(&self, name: impl Into<String>, path: P) -> Result<()> {
		let name = name.into();
		let path = crate::util::path_to_os_char(path);
		let _devices_guard = self.devices_lock.lock();
		with_cstr(name.as_bytes(), &|name| {
			// this internally grabs a mutex so its fine for this function to take &self (but we still need
			// `_devices_guard` because *reading* devices doesn't lock)
			ortsys![unsafe RegisterExecutionProviderLibrary(self.ptr().cast_mut(), name.as_ptr(), path.as_ptr())?];
			Ok(())
		})?;
		Ok(())
	}

	/// Returns an iterator over all automatically discovered [hardware device](crate::device::Device)s.
	///
	/// ```
	/// # use ort::environment::Environment;
	/// # fn main() -> ort::Result<()> {
	/// let env = Environment::current()?;
	/// for device in env.devices() {
	/// 	let hardware_device = device.hardware_device();
	/// 	println!(
	/// 		"{ep}: {vendor} {ty:?} ({id})",
	/// 		id = hardware_device.id(),
	/// 		vendor = hardware_device.vendor()?,
	/// 		ty = hardware_device.ty(),
	/// 		ep = device.ep()?
	/// 	);
	/// 	// CPUExecutionProvider: Intel CPU (0)
	/// }
	/// # Ok(())
	/// # }
	/// ```
	pub fn devices(&self) -> impl DoubleEndedIterator<Item = crate::device::Device<'_>> + '_ {
		let mut ptrs = ptr::null();
		let mut len = 0;
		let devices = {
			let _devices_guard = self.devices_lock.lock();
			// returns an error in minimal build because its unsupported. ignore & return empty iterator in that case
			match ortsys![@ort: unsafe GetEpDevices(self.ptr().cast_mut(), &mut ptrs, &mut len) as Result] {
				Ok(()) if !ptrs.is_null() && len != 0 => unsafe { core::slice::from_raw_parts(ptrs, len) }.to_vec(),
				_ => alloc::vec::Vec::new()
			}
		};
		devices
			.into_iter()
			.filter_map(|c| NonNull::new(c.cast_mut()))
			.map(crate::device::Device::new)
	}

	#[inline]
	pub(crate) fn has_global_threadpool(&self) -> bool {
		self.has_global_threadpool
	}
}

impl fmt::Debug for Environment {
	fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
		f.debug_struct("Environment").field("ptr", &self.ptr).finish_non_exhaustive()
	}
}

impl AsPointer for Environment {
	type Sys = ort_sys::OrtEnv;
	fn ptr(&self) -> *const Self::Sys {
		self.ptr.as_ptr()
	}
	private_impl!();
}

impl Drop for Environment {
	fn drop(&mut self) {
		ortsys![unsafe ReleaseEnv(self.ptr_mut())];
		crate::logging::drop!(Environment, self.ptr());
	}
}

#[derive(Debug)]
pub struct GlobalThreadPoolOptions {
	ptr: *mut ort_sys::OrtThreadingOptions,
	thread_manager: Option<Arc<dyn Any>>
}

unsafe impl Send for GlobalThreadPoolOptions {}
unsafe impl Sync for GlobalThreadPoolOptions {}

impl Default for GlobalThreadPoolOptions {
	fn default() -> Self {
		let mut ptr = ptr::null_mut();
		ortsys![unsafe CreateThreadingOptions(&mut ptr).expect("failed to create global thread pool options; the backend in use may not support global thread pools")];
		crate::logging::create!(GlobalThreadPoolOptions, ptr);
		Self { ptr, thread_manager: None }
	}
}

impl GlobalThreadPoolOptions {
	/// Configure the number of threads used for parallelization *between operations*.
	///
	/// This only affects sessions created with [`with_parallel_execution(true)`][wpe], and models with
	/// parallelizable branches.
	///
	/// [wpe]: crate::session::builder::SessionBuilder::with_parallel_execution
	pub fn with_inter_threads(&mut self, num_threads: usize) -> Result<&mut Self> {
		ortsys![unsafe SetGlobalInterOpNumThreads(self.ptr_mut(), num_threads.try_into().unwrap_or(i32::MAX))?];
		Ok(self)
	}

	/// Configure the number of threads used for parallelization *within a single operation*.
	///
	/// A value of `0` will use the default thread count (likely determined by the logical core count of the system).
	pub fn with_intra_threads(&mut self, num_threads: usize) -> Result<&mut Self> {
		ortsys![unsafe SetGlobalIntraOpNumThreads(self.ptr_mut(), num_threads.try_into().unwrap_or(i32::MAX))?];
		Ok(self)
	}

	/// Allow/disallow threads in the pool to [spin](https://en.wikipedia.org/wiki/Busy_waiting) when their work queues
	/// are empty.
	///
	/// If there is always work to do (i.e. if sessions are constantly running inference non-stop), allowing spinning is
	/// faster. Otherwise, spinning increases CPU usage, so it is recommended to disable it when use is infrequent.
	pub fn with_spin_control(&mut self, spin_control: bool) -> Result<&mut Self> {
		ortsys![unsafe SetGlobalSpinControl(self.ptr_mut(), if spin_control { 1 } else { 0 })?];
		Ok(self)
	}

	pub fn with_intra_affinity(&mut self, affinity: impl AsRef<str>) -> Result<&mut Self> {
		let ptr = self.ptr_mut();
		with_cstr(affinity.as_ref().as_bytes(), &|affinity| {
			ortsys![unsafe SetGlobalIntraOpThreadAffinity(ptr, affinity.as_ptr())?];
			Ok(())
		})?;
		Ok(self)
	}

	/// Disables subnormal floats by enabling the denormals-are-zero and flush-to-zero flags for all threads in the
	/// pool.
	///
	/// [Subnormal floats](https://en.wikipedia.org/wiki/Subnormal_number) are extremely small numbers very close to zero.
	/// Operations involving subnormal numbers can be very slow; enabling this flag will instead treat them as `0.0`,
	/// giving faster & more consistent performance, but lower accuracy (in cases where subnormals are involved).
	pub fn with_flush_to_zero(&mut self) -> Result<&mut Self> {
		ortsys![unsafe SetGlobalDenormalAsZero(self.ptr_mut())?];
		Ok(self)
	}

	/// Use a custom [thread manager](ThreadManager) to spawn threads for the global thread pool.
	pub fn with_thread_manager<T: ThreadManager + Any + 'static>(&mut self, manager: T) -> Result<&mut Self> {
		let manager = Arc::new(manager);
		ortsys![unsafe SetGlobalCustomThreadCreationOptions(self.ptr_mut(), (Arc::into_raw(Arc::clone(&manager)) as *mut T).cast())?];
		ortsys![unsafe SetGlobalCustomCreateThreadFn(self.ptr_mut(), Some(thread_create::<T>))?];
		ortsys![unsafe SetGlobalCustomJoinThreadFn(self.ptr_mut(), Some(thread_join::<T>))?];
		self.thread_manager = Some(manager as Arc<dyn Any>);
		Ok(self)
	}
}

impl AsPointer for GlobalThreadPoolOptions {
	type Sys = ort_sys::OrtThreadingOptions;
	fn ptr(&self) -> *const Self::Sys {
		self.ptr
	}
	private_impl!();
}

impl Drop for GlobalThreadPoolOptions {
	fn drop(&mut self) {
		ortsys![unsafe ReleaseThreadingOptions(self.ptr)];
		crate::logging::drop!(GlobalThreadPoolOptions, self.ptr);
	}
}

/// Used for customizing the thread spawning process of a [global thread pool](GlobalThreadPoolOptions) or [session
/// thread pool][session]. Could be used to add additional initialization/cleanup code to inference threads for
/// better debugging/error handling.
///
/// Threads spawned by `ThreadManager` should be *real* threads, spawned directly via the operating system; they
/// shouldn't be spawned in another thread pool like [`rayon`](https://crates.io/crates/rayon) because sessions have
/// their own (interfering) thread pool logic.
///
/// A very simple thread manager would be:
/// ```
/// use std::thread::{self, JoinHandle};
///
/// use ort::environment::ThreadManager;
///
/// struct StdThreadManager;
///
/// impl ThreadManager for StdThreadManager {
/// 	type Thread = JoinHandle<()>;
///
/// 	fn create(&self, work: impl FnOnce() + Send + 'static) -> ort::Result<Self::Thread> {
/// 		Ok(thread::spawn(move || {
/// 			// ... maybe optional initialization code ...
///
/// 			// threads must call work() to actually do the work the runtime needs
/// 			work();
///
/// 			// ... maybe optional destructor code ...
/// 		}))
/// 	}
///
/// 	fn join(&self, thread: Self::Thread) -> ort::Result<()> {
/// 		let _ = thread.join();
/// 		Ok(())
/// 	}
/// }
/// ```
///
/// [session]: crate::session::builder::SessionBuilder::with_thread_manager
pub trait ThreadManager: Send + Sync {
	/// A handle to a spawned thread; used to [`join`](ThreadManager::join) it later.
	type Thread: Send;

	/// Spawns a thread.
	///
	/// The newly spawned thread must call `work()`.
	fn create(&self, work: impl FnOnce() + Send + 'static) -> crate::Result<Self::Thread>;

	/// Wait for the thread to finish, like [`std::thread::JoinHandle::join`].
	fn join(&self, thread: Self::Thread) -> crate::Result<()>;
}

struct ManagedThread<T: ThreadManager> {
	thread: T::Thread,
	manager: Arc<T>,
	finished: Arc<AtomicBool>
}

struct FinishOnDrop(Arc<AtomicBool>);

impl Drop for FinishOnDrop {
	fn drop(&mut self) {
		self.0.store(true, Ordering::Release);
	}
}

pub(crate) unsafe extern "C" fn thread_create<T: ThreadManager + Any>(
	ort_custom_thread_creation_options: *mut c_void,
	ort_thread_worker_fn: ort_sys::OrtThreadWorkerFn,
	ort_worker_fn_param: *mut c_void
) -> ort_sys::OrtCustomThreadHandle {
	struct SendablePtr(*mut c_void);
	unsafe impl Send for SendablePtr {}

	let ort_worker_fn_param = SendablePtr(ort_worker_fn_param);

	let finished = Arc::new(AtomicBool::new(false));
	let finish_guard = FinishOnDrop(Arc::clone(&finished));

	let manager = ManuallyDrop::new(unsafe { Arc::from_raw(ort_custom_thread_creation_options.cast::<T>()) });
	let runner = || {
		<T as ThreadManager>::create(&manager, move || {
			let _finish_guard = finish_guard;
			let p = ort_worker_fn_param;
			unsafe { (ort_thread_worker_fn)(p.0) }
		})
	};
	let res = catch_unwind(AssertUnwindSafe(runner));
	match res {
		Ok(Ok(thread)) => (Box::leak(Box::new(ManagedThread {
			thread,
			manager: Arc::clone(&manager),
			finished
		})) as *mut ManagedThread<T>)
			.cast_const()
			.cast::<ort_sys::OrtCustomHandleType>(),
		Ok(Err(e)) => {
			crate::error!("`ThreadManager::create` returned an error, so the thread pool can't be created: {e}");
			let _ = e;
			ptr::null()
		}
		Err(_) => {
			crate::error!("`ThreadManager::create` panicked, so the thread pool can't be created");
			ptr::null()
		}
	}
}

pub(crate) unsafe extern "C" fn thread_join<T: ThreadManager + Any>(ort_custom_thread_handle: ort_sys::OrtCustomThreadHandle) {
	let handle = unsafe { Box::from_raw(ort_custom_thread_handle.cast_mut().cast::<ManagedThread<T>>()) };
	let ManagedThread { thread, manager, finished } = *handle;

	if let Err(e) = catch_unwind(AssertUnwindSafe(|| <T as ThreadManager>::join(&manager, thread)))
		.map_err(|_| Error::new_with_code(ErrorCode::RuntimeException, "`ThreadManager::join` panicked"))
	{
		crate::error!("Failed to join a thread pool thread: {e}");
		let _ = e;
	}

	// dont trust `ThreadManager::join` to have actually waited for the thread to finish since it may have failed or the
	// thread may be detached; ONNX Runtime *needs* the thread to actually be finished by the time we return
	while !finished.load(Ordering::Acquire) {
		#[cfg(feature = "std")]
		std::thread::sleep(core::time::Duration::from_millis(1));
		#[cfg(not(feature = "std"))]
		core::hint::spin_loop();
	}
}

/// Struct used to build an [`Environment`]; see [`crate::init`].
pub struct EnvironmentBuilder {
	name: String,
	telemetry: bool,
	execution_providers: SmallVec<[ExecutionProviderDispatch; STACK_EXECUTION_PROVIDERS]>,
	global_thread_pool_options: Option<GlobalThreadPoolOptions>,
	logger: Option<Arc<dyn Logger>>
}

impl EnvironmentBuilder {
	pub(crate) fn new() -> Self {
		EnvironmentBuilder {
			name: String::from("default"),
			telemetry: true,
			execution_providers: SmallVec::new(),
			global_thread_pool_options: None,
			#[cfg(feature = "tracing")]
			logger: Some(Arc::new(crate::logging::TracingLogger)),
			#[cfg(not(feature = "tracing"))]
			logger: None
		}
	}

	/// Configure the environment with a given name for logging purposes.
	#[must_use = "commit() must be called in order for the environment to take effect"]
	pub fn with_name<S>(mut self, name: S) -> Self
	where
		S: Into<String>
	{
		self.name = name.into();
		self
	}

	/// Enable or disable sending telemetry data.
	///
	/// This is enabled by default in Microsoft-provided builds of ONNX Runtime. Pre-built binaries provided by pyke
	/// (the default downloaded by `ort`), binaries compiled from source, and most alternative backends won't have
	/// telemetry enabled by default.
	///
	/// The exact kind of telemetry data sent by ONNX Runtime can be found [here][etw].
	/// Currently, this includes (but is not limited to): ONNX graph version, model producer name & version, whether or
	/// not FP16 is used, operator domains & versions, model graph name & custom metadata, execution provider names,
	/// error messages, and the total number & time of session inference runs. The ONNX Runtime team uses this data to
	/// better understand how customers use ONNX Runtime and where performance can be improved.
	///
	/// ## `ort-web`
	///
	/// The `ort-web` alternative backend collects telemetry data by default. This telemetry data is sent to pyke.
	/// More details can be found in the `_telemetry.js` file in the root of the `ort-web` crate.
	///
	/// [etw]: https://github.com/microsoft/onnxruntime/blob/v1.32.0/onnxruntime/core/platform/windows/telemetry.cc
	#[must_use = "commit() must be called in order for the environment to take effect"]
	pub fn with_telemetry(mut self, enable: bool) -> Self {
		self.telemetry = enable;
		self
	}

	/// Sets a list of execution providers which all sessions created in this environment will register.
	///
	/// If a session is created in this environment with [`SessionBuilder::with_execution_providers`], those EPs
	/// will take precedence over the environment's EPs.
	///
	/// Execution providers will only work if the corresponding Cargo feature is enabled and ONNX Runtime was built
	/// with support for the corresponding execution provider. Execution providers that do not have their corresponding
	/// feature enabled will emit a warning.
	///
	/// [`SessionBuilder::with_execution_providers`]: crate::session::builder::SessionBuilder::with_execution_providers
	#[must_use = "commit() must be called in order for the environment to take effect"]
	pub fn with_execution_providers(mut self, execution_providers: impl IntoIterator<Item = ExecutionProviderDispatch>) -> Self {
		self.execution_providers = execution_providers.into_iter().collect();
		self
	}

	/// Enables the global thread pool for this environment.
	#[must_use = "commit() must be called in order for the environment to take effect"]
	pub fn with_global_thread_pool(mut self, options: GlobalThreadPoolOptions) -> Self {
		self.global_thread_pool_options = Some(options);
		self
	}

	/// Configures the environment to use a custom logger function.
	///
	/// ```
	/// # fn main() -> ort::Result<()> {
	/// use std::sync::Arc;
	///
	/// use ort::logging::{LogLevel, LogRecord, Logger};
	///
	/// struct MyLogger;
	///
	/// impl Logger for MyLogger {
	/// 	fn level(&self) -> LogLevel {
	/// 		LogLevel::Verbose
	/// 	}
	/// 	fn log(&self, record: &LogRecord<'_>) {
	/// 		println!("{}", record.message);
	/// 	}
	/// }
	///
	/// let _ = ort::init().with_logger(MyLogger).commit();
	/// # 	Ok(())
	/// # }
	/// ```
	pub fn with_logger<L: Logger + 'static>(mut self, logger: L) -> Self {
		self.logger = Some(Arc::new(logger) as _);
		self
	}

	pub(crate) fn create_environment(&self) -> Result<Arc<Environment>> {
		let _build_guard = BUILD_LOCK.lock();

		if CURRENT_ENV.get().is_some() {
			return Err(Error::new(ALREADY_EXISTS_MESSAGE));
		}

		let logger = self.logger.clone().map(Box::new);

		let env_ptr = with_cstr(self.name.as_bytes(), &|name| {
			let mut env_ptr: *mut ort_sys::OrtEnv = ptr::null_mut();
			#[allow(clippy::collapsible_else_if)]
			if let Some(thread_pool_options) = self.global_thread_pool_options.as_ref() {
				if let Some(logger) = &logger {
					ortsys![
						unsafe CreateEnvWithCustomLoggerAndGlobalThreadPools(
							env_logger,
							&**logger as *const Arc<dyn Logger> as *mut c_void,
							logger.level().into(),
							name.as_ptr(),
							thread_pool_options.ptr(),
							&mut env_ptr
						)?;
						nonNull(env_ptr)
					];
					Ok(env_ptr)
				} else {
					ortsys![
						unsafe CreateEnvWithGlobalThreadPools(
							default_log_level(),
							name.as_ptr(),
							thread_pool_options.ptr(),
							&mut env_ptr
						)?;
						nonNull(env_ptr)
					];
					Ok(env_ptr)
				}
			} else {
				if let Some(logger) = &logger {
					ortsys![
						unsafe CreateEnvWithCustomLogger(
							env_logger,
							&**logger as *const Arc<dyn Logger> as *mut c_void,
							logger.level().into(),
							name.as_ptr(),
							&mut env_ptr
						)?;
						nonNull(env_ptr)
					];
					Ok(env_ptr)
				} else {
					ortsys![
						unsafe CreateEnv(
							default_log_level(),
							name.as_ptr(),
							&mut env_ptr
						)?;
						nonNull(env_ptr)
					];
					Ok(env_ptr)
				}
			}
		})?;

		let _guard = run_on_drop(|| ortsys![unsafe ReleaseEnv(env_ptr.as_ptr())]);

		if self.telemetry {
			ortsys![unsafe EnableTelemetryEvents(env_ptr.as_ptr())?];
		} else {
			ortsys![unsafe DisableTelemetryEvents(env_ptr.as_ptr())?];
		}

		forget(_guard);

		crate::logging::create!(Environment, env_ptr);
		Ok(Arc::new(Environment {
			execution_providers: self.execution_providers.clone(),
			ptr: env_ptr,
			has_global_threadpool: self.global_thread_pool_options.is_some(),
			devices_lock: Mutex::new(()),
			_thread_manager: self
				.global_thread_pool_options
				.as_ref()
				.and_then(|options| options.thread_manager.clone()),
			_logger: logger
		}))
	}

	/// Commit the environment, returning it.
	///
	/// Errors if the environment couldn't be created or if an environment already exists.
	pub fn commit(&self) -> Result<Arc<Environment>, Error> {
		pre_commit();

		let mut container = Some(self);
		match CURRENT_ENV.get_or_try_init(|| {
			let builder = unsafe { container.take().unwrap_unchecked() };
			match builder.create_environment() {
				Ok(env) => Ok(env),
				Err(e) => {
					container = Some(builder);
					Err(e)
				}
			}
		}) {
			Ok(env) => {
				if container.is_some() {
					return Err(Error::new(ALREADY_EXISTS_MESSAGE));
				}
				Ok(Arc::clone(env))
			}
			Err(e) => Err(e)
		}
	}
}

fn pre_commit() {
	#[cfg(all(feature = "std", target_arch = "x86_64"))]
	{
		if ort_sys::USING_PYKE_BINARIES && !std::is_x86_feature_detected!("avx2") {
			eprintln!(
				"WARNING: This CPU does not support AVX2, which is required by the prebuilt ONNX Runtime binaries that `ort` downloads. The program will likely crash with an illegal instruction error. To support this CPU, compile ONNX Runtime from source and link to that build instead; see https://ort.pyke.io/setup/linking"
			);
		}
	}
}

/// Creates an ONNX Runtime environment.
///
/// ```
/// # use ort::ep;
/// # fn main() -> ort::Result<()> {
/// let _ = ort::init()
/// 	.with_execution_providers([
/// 		#[cfg(feature = "cuda")]
/// 		ep::CUDA::default().build()
/// 	])
/// 	.commit();
/// # Ok(())
/// # }
/// ```
///
/// # Notes
/// - It is not required to call this function. If this is not called by the time any other `ort` APIs are used, a
///   default environment will be created.
/// - **Library crates that use `ort` shouldn't create their own environment.** Let downstream applications create it.
/// - In order for environment settings to apply, this must be called **before** you use other APIs like [`Session`],
///   and you *must* call `.commit()` on the builder returned by this function.
///
/// [`Session`]: crate::session::Session
#[must_use = "commit() must be called in order for the environment to take effect"]
pub fn init() -> EnvironmentBuilder {
	EnvironmentBuilder::new()
}

/// Creates an ONNX Runtime environment, dynamically loading ONNX Runtime from the library file (`.dll`/`.so`/`.dylib`)
/// specified by `path`. Returns an error if the dylib fails to load.
///
/// This must be called before any other `ort` APIs are used in order for the correct dynamic library to be loaded.
///
/// ```no_run
/// # use ort::ep;
/// # fn main() -> Result<(), ort::LoadDynamicError> {
/// let lib_path = std::env::current_exe().unwrap().parent().unwrap().join("lib");
/// let _ = ort::init_from(lib_path.join("onnxruntime.dll"))?
/// 	.with_execution_providers([
/// 		#[cfg(feature = "cuda")]
/// 		ep::CUDA::default().build()
/// 	])
/// 	.commit();
/// # Ok(())
/// # }
/// ```
///
/// # Notes
/// - In order for environment settings to apply, this must be called **before** you use other APIs like [`Session`],
///   and you *must* call `.commit()` on the builder returned by this function.
///
/// [`Session`]: crate::session::Session
#[cfg(all(feature = "load-dynamic", not(all(target_family = "wasm", target_os = "unknown"))))]
#[cfg_attr(docsrs, doc(cfg(feature = "load-dynamic")))]
#[must_use = "commit() must be called in order for the environment to take effect"]
pub fn init_from<P: AsRef<std::path::Path>>(path: P) -> Result<EnvironmentBuilder, crate::LoadDynamicError> {
	if !crate::load_dynamic::init(path.as_ref())? {
		return Err(crate::LoadDynamicError::new(crate::LoadDynamicErrorKind::AlreadyInit, None));
	}
	Ok(EnvironmentBuilder::new())
}

#[cfg(all(test, feature = "std"))]
mod tests {
	use alloc::sync::Arc;
	use core::sync::atomic::{AtomicUsize, Ordering};
	use std::thread::{self, JoinHandle};

	use super::ThreadManager;
	use crate::{Error, Result, memory::Allocator, session::Session, value::Tensor};

	enum Behavior {
		FailCreate,
		PanicOnCreate,
		FailJoin
	}

	struct MisbehavingThreadManager {
		behavior: Behavior,
		joined: Arc<AtomicUsize>
	}

	impl ThreadManager for MisbehavingThreadManager {
		type Thread = JoinHandle<()>;

		fn create(&self, work: impl FnOnce() + Send + 'static) -> Result<Self::Thread> {
			match self.behavior {
				Behavior::FailCreate => Err(Error::new("no threads today")),
				Behavior::PanicOnCreate => panic!("no threads today"),
				Behavior::FailJoin => Ok(thread::spawn(work))
			}
		}

		fn join(&self, thread: Self::Thread) -> Result<()> {
			let _ = thread.join();
			self.joined.fetch_add(1, Ordering::AcqRel);
			Err(Error::new("joined but complaining about it"))
		}
	}

	fn commit(behavior: Behavior, joined: &Arc<AtomicUsize>) -> Result<Session> {
		Session::builder()?
			.with_intra_threads(2)?
			.with_thread_manager(MisbehavingThreadManager { behavior, joined: Arc::clone(joined) })?
			.commit_from_file("tests/data/upsample.onnx")
	}

	#[test]
	fn test_thread_manager_create_failure() {
		let joined = Arc::new(AtomicUsize::new(0));
		assert!(commit(Behavior::FailCreate, &joined).is_err());
		assert!(commit(Behavior::PanicOnCreate, &joined).is_err());
		assert_eq!(joined.load(Ordering::Acquire), 0);
	}

	#[test]
	fn test_thread_manager_join_failure() -> Result<()> {
		let joined = Arc::new(AtomicUsize::new(0));
		let session = commit(Behavior::FailJoin, &joined)?;
		session.run(crate::inputs![Tensor::<f32>::new(&Allocator::default(), [1_usize, 8, 8, 3])?])?;
		drop(session);
		assert_eq!(joined.load(Ordering::Acquire), 1);
		Ok(())
	}
}
