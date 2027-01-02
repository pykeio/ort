use alloc::{sync::Arc, vec::Vec};
use core::{
	any::Any,
	ffi::c_void,
	marker::PhantomData,
	mem,
	ptr::{self, NonNull}
};
#[cfg(feature = "std")]
use std::path::Path;

use smallvec::SmallVec;

use super::{
	EditableSession, SessionBuilder,
	hints::{ModelSource, explain_load_error}
};
#[cfg(any(all(target_family = "wasm", target_os = "unknown"), feature = "std"))]
use crate::error::{Error, ErrorCode};
#[cfg(all(feature = "std", not(all(target_family = "wasm", target_os = "unknown"))))]
use crate::util::OsCharArray;
use crate::{
	AsPointer,
	editor::Model,
	ep::apply_environment_execution_providers,
	error::Result,
	memory::Allocator,
	ortsys,
	session::{InMemorySession, Outlet, Session, SharedSessionInner, io},
	util::{Mutex, MutexGuard, run_on_drop}
};

const MODEL_BYTES_BORROWING_KEYS: [&str; 2] = ["session.use_ort_model_bytes_directly", "session.use_ort_model_bytes_for_initializers"];

impl SessionBuilder {
	/// Loads an ONNX model from a file and builds the session.
	#[cfg(all(feature = "std", not(all(target_family = "wasm", target_os = "unknown"))))]
	#[cfg_attr(docsrs, doc(cfg(feature = "std")))]
	pub fn commit_from_file<P>(&mut self, model_path: P) -> Result<Session>
	where
		P: AsRef<Path>
	{
		let model_path = model_path.as_ref();
		if !model_path.exists() {
			let mut message = format!("Model file `{}` does not exist.", model_path.display());
			if model_path.is_relative()
				&& let Ok(current_dir) = std::env::current_dir()
			{
				message.push_str(&format!(" (the path is relative to the current directory, which is `{}`)", current_dir.display()));
			}
			return Err(Error::new_with_code(ErrorCode::NoSuchFile, message));
		}

		let os_path = crate::util::path_to_os_char(model_path);
		self.commit_from_file_inner(os_path.as_ref())
			.map_err(|e| explain_load_error(e, ModelSource::File(model_path)))
	}

	#[cfg(all(feature = "std", not(all(target_family = "wasm", target_os = "unknown"))))]
	fn commit_from_file_inner(&mut self, model_path: &<OsCharArray as core::ops::Deref>::Target) -> Result<Session> {
		self.pre_commit()?;

		let _guard = self.lock_operator_registration();
		let session_ptr = if let Some(prepacked_weights) = self.prepacked_weights.as_ref() {
			let mut session_ptr = ptr::null_mut();
			ortsys![unsafe CreateSessionWithPrepackedWeightsContainer(self.environment.ptr(), model_path.as_ptr(), self.ptr(), prepacked_weights.ptr().cast_mut(), &mut session_ptr)?; nonNull(session_ptr)];
			session_ptr
		} else {
			let mut session_ptr = ptr::null_mut();
			ortsys![unsafe CreateSession(self.environment.ptr(), model_path.as_ptr(), self.ptr(), &mut session_ptr)?; nonNull(session_ptr)];
			session_ptr
		};
		drop(_guard);

		self.commit_finalize(session_ptr, true)
	}

	/// Load an ONNX graph from memory and commit the session
	/// For `.ort` models, we enable `session.use_ort_model_bytes_directly`.
	/// For more information, check [Load ORT format model from an in-memory byte array](https://onnxruntime.ai/docs/performance/model-optimizations/ort-format-models.html#load-ort-format-model-from-an-in-memory-byte-array).
	///
	/// If you wish to store the model bytes and the [`InMemorySession`] in the same struct, look for crates that
	/// facilitate creating self-referential structs, such as [`ouroboros`](https://github.com/joshua-maros/ouroboros).
	#[cfg(not(all(target_family = "wasm", target_os = "unknown")))]
	pub fn commit_from_memory_directly<'m>(&mut self, model_bytes: &'m [u8]) -> Result<InMemorySession<'m>> {
		// Enable zero-copy deserialization for models in `.ort` format, only for this commit; if left on, later
		// `commit_from_memory` calls would borrow the model bytes without a lifetime tying the session to them.
		for key in MODEL_BYTES_BORROWING_KEYS {
			let _ = self.add_config_entry(key, "1");
		}
		let session = self.commit_from_memory(model_bytes);
		for key in MODEL_BYTES_BORROWING_KEYS {
			let _ = self.add_config_entry(key, "0");
		}

		Ok(InMemorySession {
			session: session?,
			phantom: PhantomData
		})
	}

	/// Load an ONNX graph from memory and commit the session.
	#[cfg(not(all(target_family = "wasm", target_os = "unknown")))]
	pub fn commit_from_memory(&mut self, model_bytes: &[u8]) -> Result<Session> {
		self.commit_from_memory_inner(model_bytes)
			.map_err(|e| explain_load_error(e, ModelSource::Memory(model_bytes)))
	}

	#[cfg(not(all(target_family = "wasm", target_os = "unknown")))]
	fn commit_from_memory_inner(&mut self, model_bytes: &[u8]) -> Result<Session> {
		self.copy_model_bytes()?;

		self.pre_commit()?;

		let model_data = model_bytes.as_ptr().cast::<c_void>();
		let model_data_length = model_bytes.len();
		let _guard = self.lock_operator_registration();
		let session_ptr = if let Some(prepacked_weights) = self.prepacked_weights.as_ref() {
			let mut session_ptr = ptr::null_mut();
			ortsys![
				unsafe CreateSessionFromArrayWithPrepackedWeightsContainer(self.environment.ptr(), model_data, model_data_length, self.ptr(), prepacked_weights.ptr().cast_mut(), &mut session_ptr)?;
				nonNull(session_ptr)
			];
			session_ptr
		} else {
			let mut session_ptr = ptr::null_mut();
			ortsys![
				unsafe CreateSessionFromArray(self.environment.ptr(), model_data, model_data_length, self.ptr(), &mut session_ptr)?;
				nonNull(session_ptr)
			];
			session_ptr
		};
		drop(_guard);

		self.commit_finalize(session_ptr, true)
	}

	/// Downloads a pre-trained ONNX model from the given URL and builds the session.
	#[cfg(all(target_family = "wasm", target_os = "unknown"))]
	pub async fn commit_from_url(&mut self, model_url: impl AsRef<str>) -> Result<Session> {
		self.pre_commit()?;

		let mut session_ptr = ptr::null_mut();
		let status = ortsys![unsafe CreateSession(self.environment.ptr(), model_url.as_ref(), self.ptr(), &mut session_ptr)].await;
		unsafe { Error::result_from_status(status) }?;

		let Some(session_ptr) = NonNull::new(session_ptr) else {
			return Err(Error::new("ONNX Runtime Web did not return a session or an error. Check the browser console for details."));
		};

		self.commit_finalize(session_ptr, true)
	}

	/// Load an ONNX graph from memory and commit the session.
	#[cfg(all(target_family = "wasm", target_os = "unknown"))]
	pub async fn commit_from_memory(&mut self, model_bytes: &[u8]) -> Result<Session> {
		self.pre_commit()?;

		let mut session_ptr = ptr::null_mut();
		let status = ortsys![unsafe CreateSessionFromArray(self.environment.ptr(), model_bytes.as_ref(), self.ptr(), &mut session_ptr)].await;
		unsafe { Error::result_from_status(status) }?;

		let Some(session_ptr) = NonNull::new(session_ptr) else {
			return Err(Error::new("ONNX Runtime Web did not return a session or an error. Check the browser console for details."));
		};

		self.commit_finalize(session_ptr, true)
	}

	pub fn commit_from_model(&mut self, model: &Model) -> Result<Session> {
		self.pre_commit()?;

		model.ensure_has_graph()?;

		let mut session_ptr = ptr::null_mut();
		let _guard = self.lock_operator_registration();
		ortsys![@editor:
			unsafe CreateSessionFromModel(
				self.environment.ptr(),
				model.ptr(),
				self.ptr(),
				&mut session_ptr
			) as Result
		]
		.map_err(|e| explain_load_error(e, ModelSource::Editor))?;
		ortsys![@nonNull? CreateSessionFromModel; session_ptr];
		drop(_guard);
		self.model_extras.extend(model._extras.iter().cloned());
		self.commit_finalize(session_ptr, true)
	}

	/// Ensures that ONNX Runtime copies a model loaded from memory, overriding `use_ort_model_bytes_directly`
	/// or similar keys the user might have set.
	pub(crate) fn copy_model_bytes(&mut self) -> Result<()> {
		for key in MODEL_BYTES_BORROWING_KEYS {
			self.add_config_entry(key, "0")?;
		}
		Ok(())
	}

	/// Custom operator registration mutates a process-wide map (for whatever reason) without any synchronization, so we
	/// have to do that synchronization ourselves. This needs to be held while doing anything like creating a session
	pub(crate) fn lock_operator_registration(&self) -> Option<MutexGuard<'static, ()>> {
		static OPERATOR_REGISTRATION: Mutex<()> = Mutex::new(());
		if !self.operator_domains.is_empty() || self.has_operator_libraries {
			Some(OPERATOR_REGISTRATION.lock())
		} else {
			None
		}
	}

	pub(crate) fn pre_commit(&mut self) -> Result<()> {
		if !self.no_env_eps {
			let env = Arc::clone(&self.environment); // dumb borrowck hack
			apply_environment_execution_providers(self, env.execution_providers())?;
		}

		if self.environment.has_global_threadpool() && !self.no_global_thread_pool {
			ortsys![unsafe DisablePerSessionThreads(self.ptr_mut())?];
		}

		Ok(())
	}

	pub(crate) fn session_outlets(ptr: NonNull<ort_sys::OrtSession>) -> Result<(Vec<Outlet>, Vec<Outlet>, Vec<Outlet>)> {
		let allocator = Allocator::default();
		let num_inputs = io::extract_io_count(ortsys![SessionGetInputCount], ptr)?;
		let num_initializers = io::extract_io_count(ortsys![SessionGetOverridableInitializerCount], ptr)?;
		let num_outputs = io::extract_io_count(ortsys![SessionGetOutputCount], ptr)?;
		let inputs = (0..num_inputs)
			.map(|i| io::extract_input(ptr, &allocator, i))
			.collect::<Result<Vec<Outlet>>>()?;
		let initializers = (0..num_initializers)
			.map(|i| io::extract_initializer(ptr, &allocator, i))
			.collect::<Result<Vec<Outlet>>>()?;
		let outputs = (0..num_outputs)
			.map(|i| io::extract_output(ptr, &allocator, i))
			.collect::<Result<Vec<Outlet>>>()?;
		Ok((inputs, initializers, outputs))
	}

	pub(crate) fn commit_finalize(&self, ptr: NonNull<ort_sys::OrtSession>, initialized: bool) -> Result<Session> {
		// Release the session if anything below fails; `SharedSessionInner` takes over once it's built.
		let session_guard = run_on_drop(|| ortsys![unsafe ReleaseSession(ptr.as_ptr())]);

		let (inputs, initializers, outputs) = Self::session_outlets(ptr)?;
		let extras = self.extras();

		mem::forget(session_guard);
		crate::logging::create!(Session, ptr);

		Ok(Session {
			inner: Arc::new(SharedSessionInner {
				session_ptr: ptr,
				initialized,
				exclusive_runs: self.exclusive_runs,
				#[cfg(all(feature = "std", not(all(target_family = "wasm", target_os = "unknown"))))]
				run_queue: Default::default(),
				#[cfg(all(feature = "std", not(all(target_family = "wasm", target_os = "unknown"))))]
				async_runs: Default::default(),
				#[cfg(not(feature = "std"))]
				run_lock: crate::util::Mutex::new(()),
				_extras: extras,
				_environment: self.environment.clone()
			}),
			inputs,
			overridable_initializers: initializers,
			outputs
		})
	}

	pub(crate) fn extras(&self) -> SmallVec<[Arc<dyn Any>; 4]> {
		let mut extras: SmallVec<[Arc<dyn Any>; 4]> = SmallVec::new();
		for op_domain in self.operator_domains.iter().cloned() {
			extras.push(op_domain as Arc<dyn Any>);
		}
		for initializer in self.initializers.iter().cloned() {
			extras.push(initializer as Arc<dyn Any>);
		}
		if let Some(prepacked_weights) = self.prepacked_weights.clone() {
			extras.push(prepacked_weights.inner as Arc<dyn Any>);
		}
		if let Some(thread_manager) = self.thread_manager.clone() {
			extras.push(thread_manager as Arc<dyn Any>);
		}
		if let Some(logger) = self.logger.clone() {
			extras.push(logger as Arc<dyn Any>);
		}
		if !self.external_initializer_buffers.is_empty() {
			// needed in case the user sets `session.use_external_initializer_file_buffers_directly`
			extras.push(Arc::new(self.external_initializer_buffers.clone()) as Arc<dyn Any>);
		}
		for extra in self.model_extras.iter().cloned() {
			extras.push(extra);
		}
		extras
	}

	#[cfg(feature = "std")]
	#[cfg_attr(docsrs, doc(cfg(feature = "std")))]
	pub fn edit_from_file<P>(&mut self, model_filepath: P) -> Result<EditableSession<'_>>
	where
		P: AsRef<Path>
	{
		let mut session_ptr: *mut ort_sys::OrtSession = ptr::null_mut();
		let model_filepath = model_filepath.as_ref();
		let model_path = crate::util::path_to_os_char(model_filepath);

		let _guard = self.lock_operator_registration();
		ortsys![@editor:
			unsafe CreateModelEditorSession(
				self.environment.ptr(),
				model_path.as_ptr(),
				self.session_options_ptr.as_ptr(),
				&mut session_ptr
			) as Result
		]
		.map_err(|e| explain_load_error(e, ModelSource::File(model_filepath)))?;
		ortsys![@nonNull? CreateModelEditorSession; session_ptr];
		drop(_guard);

		EditableSession::new(session_ptr, self)
	}

	pub fn edit_from_memory(&mut self, model_bytes: &[u8]) -> Result<EditableSession<'_>> {
		self.copy_model_bytes()?;

		let mut session_ptr: *mut ort_sys::OrtSession = ptr::null_mut();

		let _guard = self.lock_operator_registration();
		ortsys![@editor:
			unsafe CreateModelEditorSessionFromArray(
				self.environment.ptr(),
				model_bytes.as_ptr().cast(),
				model_bytes.len() as _,
				self.session_options_ptr.as_ptr(),
				&mut session_ptr
			) as Result
		]
		.map_err(|e| explain_load_error(e, ModelSource::Memory(model_bytes)))?;
		ortsys![@nonNull? CreateModelEditorSessionFromArray; session_ptr];
		drop(_guard);

		EditableSession::new(session_ptr, self)
	}
}

#[cfg(all(test, feature = "std", not(all(target_family = "wasm", target_os = "unknown"))))]
mod tests {
	use std::fs;

	use crate::{ErrorCode, Result, session::Session, value::Tensor};

	#[test]
	fn test_commit_from_memory_copies() -> Result<()> {
		let mut model_bytes = fs::read("tests/data/add_constant.ort").expect("failed to read model");
		let input = Tensor::<f32>::from_array(([64_usize], vec![1.0; 64]))?;

		let session = Session::builder()?
			.with_config_entry("session.use_ort_model_bytes_directly", "1")?
			.with_config_entry("session.use_ort_model_bytes_for_initializers", "1")?
			.commit_from_memory(&model_bytes)?;
		model_bytes.fill(0);
		drop(model_bytes);

		let outputs = session.run(crate::inputs![&input])?;
		let expected = (1..=64).map(|x| x as f32).collect::<Vec<_>>();
		assert_eq!(outputs["y"].try_extract_tensor::<f32>()?.1, expected);

		Ok(())
	}

	#[test]
	fn test_commit_missing_file() -> Result<()> {
		let err = Session::builder()?
			.commit_from_file("tests/data/does_not_exist.onnx")
			.expect_err("committing a missing file should fail");
		assert_eq!(err.code(), ErrorCode::NoSuchFile);
		Ok(())
	}

	#[test]
	fn test_commit_invalid_model() -> Result<()> {
		let mut builder = Session::builder()?;
		assert!(builder.commit_from_memory(b"definitely not a model").is_err());
		assert!(builder.commit_from_memory_directly(b"definitely not a model").is_err());
		let model = fs::read("tests/data/upsample.onnx").expect("failed to read model");
		builder.commit_from_memory(&model)?;
		Ok(())
	}

	#[test]
	fn test_commit_canceled() -> Result<()> {
		let builder = Session::builder()?;
		let canceler = builder.canceler();
		canceler.cancel()?;
		let err = builder
			.clone()
			.commit_from_file("tests/data/upsample.onnx")
			.expect_err("commit should have been canceled");
		assert_eq!(err.code(), ErrorCode::ModelLoadCanceled);

		drop(builder);
		canceler.cancel()?;
		Ok(())
	}
}
