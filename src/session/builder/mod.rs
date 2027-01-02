use alloc::{
	boxed::Box,
	sync::{Arc, Weak},
	vec::Vec
};
use core::{
	any::Any,
	ptr::{self, NonNull}
};

use smallvec::SmallVec;

use crate::{AsPointer, environment::Environment, error::Result, logging::Logger, operator::OperatorDomain, ortsys, util::with_cstr, value::DynValue};

mod editable;
pub(crate) mod hints;
mod impl_commit;
mod impl_config_keys;
mod impl_options;

pub use self::{editable::*, impl_config_keys::GqaValueLayout, impl_options::*};

/// Creates a session using the builder pattern.
///
/// Once configured, use the
/// [`SessionBuilder::commit_from_file`](crate::session::builder::SessionBuilder::commit_from_file) method to 'commit'
/// the builder configuration into a [`Session`].
///
/// ```
/// # use ort::session::{builder::GraphOptimizationLevel, Session};
/// # fn main() -> ort::Result<()> {
/// let session = Session::builder()?
/// 	.with_optimization_level(GraphOptimizationLevel::Level1)?
/// 	.with_intra_threads(1)?
/// 	.commit_from_file("tests/data/upsample.onnx")?;
/// # Ok(())
/// # }
/// ```
///
/// [`Session`]: crate::session::Session
pub struct SessionBuilder {
	session_options_ptr: Arc<SessionOptionsPointer>,
	operator_domains: SmallVec<[Arc<OperatorDomain>; 1]>,
	has_operator_libraries: bool,
	initializers: Vec<Arc<DynValue>>,
	external_initializer_buffers: Vec<Arc<[u8]>>,
	prepacked_weights: Option<PrepackedWeights>,
	thread_manager: Option<Arc<dyn Any + Send + Sync>>,
	model_extras: Vec<Arc<dyn Any + Send + Sync>>,
	logger: Option<Arc<Arc<dyn Logger>>>,
	no_global_thread_pool: bool,
	no_env_eps: bool,
	pub(crate) registered_eps: SmallVec<[Box<str>; 2]>,
	pub(crate) exclusive_runs: bool,
	pub(crate) environment: Arc<Environment>
}

impl Clone for SessionBuilder {
	fn clone(&self) -> Self {
		let mut session_options_ptr = ptr::null_mut();
		ortsys![
			unsafe CloneSessionOptions(self.ptr(), ptr::addr_of_mut!(session_options_ptr))
				.expect("error cloning session options");
			nonNull(session_options_ptr)
		];
		Self {
			session_options_ptr: Arc::new(SessionOptionsPointer::new(session_options_ptr)),
			operator_domains: self.operator_domains.clone(),
			has_operator_libraries: self.has_operator_libraries,
			initializers: self.initializers.clone(),
			external_initializer_buffers: self.external_initializer_buffers.clone(),
			prepacked_weights: self.prepacked_weights.clone(),
			thread_manager: self.thread_manager.clone(),
			model_extras: self.model_extras.clone(),
			logger: self.logger.clone(),
			no_global_thread_pool: self.no_global_thread_pool,
			no_env_eps: self.no_env_eps,
			registered_eps: self.registered_eps.clone(),
			exclusive_runs: self.exclusive_runs,
			environment: self.environment.clone()
		}
	}
}

impl SessionBuilder {
	/// Creates a new session builder.
	///
	/// ```
	/// # use ort::session::{builder::GraphOptimizationLevel, Session};
	/// # fn main() -> ort::Result<()> {
	/// let session = Session::builder()?
	/// 	.with_optimization_level(GraphOptimizationLevel::Level1)?
	/// 	.with_intra_threads(1)?
	/// 	.commit_from_file("tests/data/upsample.onnx")?;
	/// # Ok(())
	/// # }
	/// ```
	pub fn new() -> Result<Self> {
		let environment = Environment::current()?;

		let mut session_options_ptr: *mut ort_sys::OrtSessionOptions = ptr::null_mut();
		ortsys![unsafe CreateSessionOptions(&mut session_options_ptr)?; nonNull(session_options_ptr)];

		Ok(Self {
			session_options_ptr: Arc::new(SessionOptionsPointer::new(session_options_ptr)),
			operator_domains: SmallVec::new(),
			has_operator_libraries: false,
			initializers: Vec::new(),
			external_initializer_buffers: Vec::new(),
			prepacked_weights: None,
			thread_manager: None,
			model_extras: Vec::new(),
			logger: None,
			no_global_thread_pool: false,
			no_env_eps: false,
			registered_eps: SmallVec::new(),
			exclusive_runs: false,
			environment
		})
	}

	#[inline]
	pub(crate) fn add_config_entry(&mut self, key: impl AsRef<str>, value: impl AsRef<str>) -> Result<()> {
		let ptr = self.ptr_mut();
		with_cstr(key.as_ref().as_bytes(), &|key| {
			with_cstr(value.as_ref().as_bytes(), &|value| {
				ortsys![unsafe AddSessionConfigEntry(ptr, key.as_ptr(), value.as_ptr())?];
				Ok(())
			})
		})
	}

	pub(crate) fn record_execution_provider(&mut self, name: &str, supports_concurrent_run: bool) {
		self.registered_eps.push(name.into());
		self.exclusive_runs |= !supports_concurrent_run;
	}

	/// Creates a signaler that can be used from another thread to cancel any in-progress commits.
	///
	/// ```
	/// # use ort::session::{builder::GraphOptimizationLevel, Session};
	/// # use std::{thread, time::Duration};
	/// # fn main() -> ort::Result<()> {
	/// let mut builder = Session::builder()?;
	/// builder.with_optimization_level(GraphOptimizationLevel::Level1)?.with_intra_threads(1)?;
	///
	/// let canceler = builder.canceler();
	/// thread::spawn(move || {
	/// 	thread::sleep(Duration::from_millis(500));
	/// 	// timeout if model hasn't loaded in 500ms
	/// 	let _ = canceler.cancel();
	/// });
	///
	/// let session = builder.commit_from_file("tests/data/upsample.onnx")?;
	/// # Ok(())
	/// # }
	/// ```
	pub fn canceler(&self) -> LoadCanceler {
		LoadCanceler(Arc::downgrade(&self.session_options_ptr))
	}

	/// Adds a custom configuration entry to the session.
	pub fn with_config_entry(&mut self, key: impl AsRef<str>, value: impl AsRef<str>) -> Result<&mut Self> {
		self.add_config_entry(key.as_ref(), value.as_ref())?;
		Ok(self)
	}
}

impl AsPointer for SessionBuilder {
	type Sys = ort_sys::OrtSessionOptions;
	fn ptr(&self) -> *const Self::Sys {
		self.session_options_ptr.as_ptr()
	}
	private_impl!();
}

/// A handle which can be used to remotely terminate an in-progress session load.
///
/// The cancellation signal is shared between a [`SessionBuilder`] and all of its clones, so canceling one will cancel
/// all the others too.
///
/// See [`SessionBuilder::canceler`].
#[derive(Debug, Clone)]
pub struct LoadCanceler(Weak<SessionOptionsPointer>);

unsafe impl Send for LoadCanceler {}
unsafe impl Sync for LoadCanceler {}

impl LoadCanceler {
	/// Cancels any active session commits.
	///
	/// The cancellation stays in effect until [`LoadCanceler::reset`] is called. Until then, any later commits will
	/// also fail with [`ErrorCode::ModelLoadCanceled`](crate::ErrorCode::ModelLoadCanceled).
	///
	/// ```
	/// # use ort::session::{builder::GraphOptimizationLevel, Session};
	/// # use std::{thread, time::Duration};
	/// # fn main() -> ort::Result<()> {
	/// let mut builder = Session::builder()?;
	/// builder.with_optimization_level(GraphOptimizationLevel::Level1)?.with_intra_threads(1)?;
	///
	/// let canceler = builder.canceler();
	/// thread::spawn(move || {
	/// 	thread::sleep(Duration::from_millis(500));
	/// 	// timeout if model hasn't loaded in 500ms
	/// 	let _ = canceler.cancel();
	/// });
	///
	/// let session = builder.commit_from_file("tests/data/upsample.onnx")?;
	/// # Ok(())
	/// # }
	/// ```
	pub fn cancel(&self) -> Result<()> {
		self.set(true)
	}

	/// Undoes [`LoadCanceler::cancel`], allowing the session builder to be used again.
	///
	/// ```
	/// # use ort::{ErrorCode, session::Session};
	/// # fn main() -> ort::Result<()> {
	/// let mut builder = Session::builder()?;
	/// let canceler = builder.canceler();
	///
	/// canceler.cancel()?;
	/// let err = builder.commit_from_file("tests/data/upsample.onnx").unwrap_err();
	/// assert_eq!(err.code(), ErrorCode::ModelLoadCanceled);
	///
	/// canceler.reset()?;
	/// let session = builder.commit_from_file("tests/data/upsample.onnx")?;
	/// # Ok(())
	/// # }
	/// ```
	pub fn reset(&self) -> Result<()> {
		self.set(false)
	}

	fn set(&self, canceled: bool) -> Result<()> {
		if let Some(ptr) = self.0.upgrade() {
			ortsys![unsafe SessionOptionsSetLoadCancellationFlag(ptr.as_ptr(), canceled)?];
		}
		Ok(())
	}
}

#[derive(Debug)]
#[repr(transparent)]
pub(crate) struct SessionOptionsPointer(NonNull<ort_sys::OrtSessionOptions>);

impl SessionOptionsPointer {
	#[inline]
	pub(crate) fn new(ptr: NonNull<ort_sys::OrtSessionOptions>) -> Self {
		crate::logging::create!(SessionBuilder, ptr);
		Self(ptr)
	}

	#[inline]
	pub(crate) fn as_ptr(&self) -> *mut ort_sys::OrtSessionOptions {
		self.0.as_ptr()
	}
}

impl Drop for SessionOptionsPointer {
	fn drop(&mut self) {
		ortsys![unsafe ReleaseSessionOptions(self.0.as_ptr())];
		crate::logging::drop!(SessionBuilder, self.0.as_ptr());
	}
}

#[cfg(test)]
mod tests {
	use alloc::sync::Arc;
	use core::sync::atomic::{AtomicBool, Ordering};

	use super::SessionBuilder;
	use crate::{
		AsPointer,
		logging::{LogLevel, LogRecord, Logger},
		ortsys
	};

	#[test]
	fn test_session_builder_clone() -> crate::Result<()> {
		struct TestLogger(Arc<AtomicBool>);
		impl Logger for TestLogger {
			fn level(&self) -> LogLevel {
				LogLevel::Verbose
			}
			fn log(&self, _: &LogRecord<'_>) {
				self.0.store(true, Ordering::Release);
			}
		}

		let was_called = Arc::new(AtomicBool::new(false));
		let mut builder = SessionBuilder::new()?;
		builder.with_logger(TestLogger(Arc::clone(&was_called)))?;
		let mut builder2 = builder.clone();
		drop(builder);
		let _session = builder2.commit_from_file("tests/data/upsample.onnx")?;
		assert!(was_called.load(Ordering::Acquire));
		Ok(())
	}

	#[test]
	fn test_commit_from_memory_directly_turns_zero_copy_off() -> crate::Result<()> {
		let model = std::fs::read("tests/data/upsample.ort").expect("failed to read model");
		let mut builder = SessionBuilder::new()?;
		let _session = builder.commit_from_memory_directly(&model)?;

		let mut value = [0u8; 2];
		let mut len = value.len();
		ortsys![unsafe GetSessionConfigEntry(builder.ptr(), c"session.use_ort_model_bytes_directly".as_ptr(), value.as_mut_ptr().cast(), &mut len)?];
		assert_eq!(&value, b"0\0");
		Ok(())
	}
}
