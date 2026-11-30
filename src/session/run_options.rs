#[cfg(feature = "api-23")]
use alloc::string::ToString;
use alloc::{format, string::String, sync::Arc, vec::Vec};
use core::{
	ffi::{CStr, c_char, c_int},
	marker::PhantomData,
	mem,
	ptr::{self, NonNull}
};

use smallvec::SmallVec;

#[cfg(feature = "api-20")]
use crate::session::adapter::{Adapter, AdapterInner};
use crate::{
	AsPointer, Error, ErrorCode,
	error::Result,
	logging::LogLevel,
	ortsys,
	session::Outlet,
	util::{MiniMap, STACK_SESSION_OUTPUTS, with_cstr},
	value::{DynValue, Value, ValueTypeMarker}
};

/// Allows selecting/deselecting/preallocating the outputs of a [`Session`] inference call.
///
/// ```
/// # use std::sync::Arc;
/// # use ort::{session::{Session, RunOptions, OutputSelector}, memory::Allocator, value::Tensor};
/// # fn main() -> ort::Result<()> {
/// # let env = ort_test_util::test_env().clone();
/// let mut session = Session::builder(&env)?.commit_from_file("tests/data/upsample.onnx")?;
/// let input = Tensor::<f32>::new(&Allocator::default(), [1_usize, 64, 64, 3])?;
///
/// let output0 = session.outputs()[0].name();
/// let options = RunOptions::new()?.with_outputs(
/// 	// Disable all outputs...
/// 	OutputSelector::no_default()
/// 		// except for the first one...
/// 		.with(output0)
/// 		// and since this is a 2x upsampler model, pre-allocate the output to be twice as large.
/// 		.preallocate(output0, Tensor::<f32>::new(&Allocator::default(), [1_usize, 128, 128, 3])?)
/// );
///
/// // `outputs[0]` will be the tensor we just pre-allocated.
/// let outputs = session.run_with_options(ort::inputs![input], &options)?;
/// # 	Ok(())
/// # }
/// ```
///
/// [`Session`]: crate::session::Session
#[derive(Debug)]
pub struct OutputSelector {
	use_defaults: bool,
	default_blocklist: Vec<String>,
	allowlist: Vec<String>,
	preallocated_outputs: MiniMap<String, Value>
}

impl Default for OutputSelector {
	/// Creates an [`OutputSelector`] that enables all outputs by default. Use [`OutputSelector::without`] to disable a
	/// specific output.
	fn default() -> Self {
		Self {
			use_defaults: true,
			allowlist: Vec::new(),
			default_blocklist: Vec::new(),
			preallocated_outputs: MiniMap::new()
		}
	}
}

impl OutputSelector {
	/// Creates an [`OutputSelector`] that does not enable any outputs. Use [`OutputSelector::with`] to enable a
	/// specific output.
	pub fn no_default() -> Self {
		Self {
			use_defaults: false,
			..Default::default()
		}
	}

	/// Mark the output specified by the `name` for inclusion.
	pub fn with(mut self, name: impl Into<String>) -> Self {
		self.allowlist.push(name.into());
		self
	}

	/// Mark the output specified by `name` to be **excluded**. ONNX Runtime may prune some of the output node's
	/// ancestor nodes.
	pub fn without(mut self, name: impl Into<String>) -> Self {
		self.default_blocklist.push(name.into());
		self
	}

	/// Pre-allocates an output. Assuming the type & shape of the value matches what is expected by the model, the
	/// output value corresponding to `name` returned by the inference call will be the exact same value as the
	/// pre-allocated value.
	///
	/// **The same value will be reused as long as this [`OutputSelector`] and its parent [`RunOptions`] is used**, so
	/// if you use the same `RunOptions` across multiple runs with a preallocated value, the preallocated value will be
	/// overwritten upon each run.
	///
	/// Since the value is overwritten, the output returned for it by one run has to be dropped before the next run can
	/// start; a run returns an error if the output of a previous run hasn't dropped. To hold onto the contents of an
	/// output for longer, [clone](crate::value::Tensor::clone) it.
	///
	/// This can improve performance if the size and type of the output is known, and does not change between runs, i.e.
	/// for an ODE or embeddings model.
	///
	/// ```
	/// # use std::sync::Arc;
	/// # use ort::{session::{Session, RunOptions, OutputSelector}, memory::Allocator, value::Tensor};
	/// # fn main() -> ort::Result<()> {
	/// # let env = ort_test_util::test_env().clone();
	/// let mut session = Session::builder(&env)?.commit_from_file("tests/data/upsample.onnx")?;
	/// let input = Tensor::<f32>::new(&Allocator::default(), [1_usize, 64, 64, 3])?;
	///
	/// let output0 = session.outputs()[0].name();
	/// let options = RunOptions::new()?.with_outputs(
	/// 	OutputSelector::default()
	/// 		.preallocate(output0, Tensor::<f32>::new(&Allocator::default(), [1_usize, 128, 128, 3])?)
	/// );
	///
	/// let outputs = session.run_with_options(ort::inputs![input], &options)?;
	/// # 	Ok(())
	/// # }
	/// ```
	pub fn preallocate<T: ValueTypeMarker>(mut self, name: impl Into<String>, value: Value<T>) -> Self {
		self.preallocated_outputs.insert(name.into(), value.into_dyn());
		self
	}

	#[allow(clippy::type_complexity)]
	pub(crate) fn resolve_outputs<'a, 's: 'a>(
		&'a self,
		outputs: &'s [Outlet]
	) -> Result<(SmallVec<[&'a str; STACK_SESSION_OUTPUTS]>, SmallVec<[Option<DynValue>; STACK_SESSION_OUTPUTS]>)> {
		let mut names: SmallVec<[&'a str; STACK_SESSION_OUTPUTS]> = SmallVec::new();
		let mut values: SmallVec<[Option<DynValue>; STACK_SESSION_OUTPUTS]> = SmallVec::new();
		for name in if self.use_defaults { outputs.iter() } else { [].iter() }
			.map(|o| o.name())
			.filter(|n| !self.default_blocklist.iter().any(|e| e == n))
			.chain(self.allowlist.iter().map(|x| x.as_str()))
		{
			if names.contains(&name) {
				continue;
			}

			let value = match self.preallocated_outputs.get(name) {
				Some(value) => {
					// We hold one handle; any other belongs to the outputs of a previous run (or something they were
					// given to)
					if Arc::strong_count(&value.inner) != 1 {
						return Err(Error::new_with_code(
							ErrorCode::InvalidArgument,
							format!(
								"The value preallocated for output '{name}' is still in use; every value returned for this output by a previous run must be dropped before it can be overwritten by another run (`.clone()` the value to keep its contents)"
							)
						));
					}
					Some(DynValue::clone_of(value))
				}
				None => None
			};
			names.push(name);
			values.push(value);
		}
		Ok((names, values))
	}
}

/// Types that specify whether a [`RunOptions`] was configured with an [`OutputSelector`].
pub trait SelectedOutputMarker {}
/// Marks that a [`RunOptions`] was not configured with an [`OutputSelector`].
pub struct NoSelectedOutputs;
impl SelectedOutputMarker for NoSelectedOutputs {}
/// Marks that a [`RunOptions`] was configured with an [`OutputSelector`].
pub struct HasSelectedOutputs;
impl SelectedOutputMarker for HasSelectedOutputs {}

#[derive(Debug)]
pub(crate) struct UntypedRunOptions {
	pub(crate) ptr: NonNull<ort_sys::OrtRunOptions>,
	pub(crate) outputs: OutputSelector,
	#[cfg(feature = "api-20")]
	adapters: Vec<Arc<AdapterInner>>
}

impl UntypedRunOptions {
	pub fn terminate(&self) -> Result<()> {
		ortsys![unsafe RunOptionsSetTerminate(self.ptr.as_ptr())?];
		Ok(())
	}
}

// https://onnxruntime.ai/docs/api/c/struct_ort_api.html#ac2a08cac0a657604bd5899e0d1a13675
unsafe impl Send for UntypedRunOptions {}

impl Drop for UntypedRunOptions {
	fn drop(&mut self) {
		ortsys![unsafe ReleaseRunOptions(self.ptr.as_ptr())];
		crate::logging::drop!(RunOptions, self.ptr);
	}
}

/// Allows for finer control over session inference.
///
/// [`RunOptions`] provides three main features:
/// - **Run tagging**: Each individual session run can have a uniquely identifiable tag attached with
///   [`RunOptions::set_tag`], which will show up in logs. This can be especially useful for debugging
///   performance/errors in inference servers.
/// - **Termination**: Allows for terminating an inference call from another thread; when [`RunOptions::terminate`] is
///   called, any sessions currently running under that [`RunOptions`] instance will halt graph execution as soon as the
///   termination signal is received. This allows for [`Session::run_async`]'s cancel-safety.
/// - **Output specification**: Certain session outputs can be [disabled](`OutputSelector::without`) or
///   [pre-allocated](`OutputSelector::preallocate`). Disabling an output might mean ONNX Runtime will not execute parts
///   of the graph that are only used by that output. Pre-allocation can reduce expensive re-allocations by allowing you
///   to use the same memory across runs.
///
/// [`RunOptions`] can be passed to most places where a session can be inferred, e.g.
/// [`Session::run_with_options`], [`Session::run_async`],
/// [`Session::run_binding_with_options`]. Some of these patterns (notably `IoBinding`) do not accept
/// [`OutputSelector`], hence [`RunOptions`] contains an additional type parameter that marks whether or not outputs
/// have been selected.
///
/// [`Session::run_async`]: crate::session::Session::run_async
/// [`Session::run_with_options`]: crate::session::Session::run_with_options
/// [`Session::run_binding_with_options`]: crate::session::Session::run_binding_with_options
#[derive(Debug)]
pub struct RunOptions<O: SelectedOutputMarker = NoSelectedOutputs> {
	pub(crate) inner: Arc<UntypedRunOptions>,
	_marker: PhantomData<O>
}

unsafe impl<O: SelectedOutputMarker> Send for RunOptions<O> {}
// Only allow `Sync` if we don't have (potentially pre-allocated) outputs selected.
// Allowing `Sync` here would mean a single pre-allocated `Value` could be mutated simultaneously in different threads -
// a brazen crime against crabkind.
unsafe impl Sync for RunOptions<NoSelectedOutputs> {}

impl RunOptions {
	/// Creates a new [`RunOptions`] struct.
	pub fn new() -> Result<RunOptions<NoSelectedOutputs>> {
		let mut ptr: *mut ort_sys::OrtRunOptions = ptr::null_mut();
		ortsys![unsafe CreateRunOptions(&mut ptr)?; nonNull(ptr)];
		crate::logging::create!(RunOptions, ptr);
		Ok(RunOptions {
			inner: Arc::new(UntypedRunOptions {
				ptr,
				outputs: OutputSelector::default(),
				#[cfg(feature = "api-20")]
				adapters: Vec::new()
			}),
			_marker: PhantomData
		})
	}
}

impl<O: SelectedOutputMarker> RunOptions<O> {
	/// Select/deselect/preallocate outputs for this run.
	///
	/// See [`OutputSelector`] for more details.
	///
	/// ```
	/// # use std::sync::Arc;
	/// # use ort::{session::{Session, RunOptions, OutputSelector}, memory::Allocator, value::Tensor};
	/// # fn main() -> ort::Result<()> {
	/// # let env = ort_test_util::test_env().clone();
	/// let mut session = Session::builder(&env)?.commit_from_file("tests/data/upsample.onnx")?;
	/// let input = Tensor::<f32>::new(&Allocator::default(), [1_usize, 64, 64, 3])?;
	///
	/// let output0 = session.outputs()[0].name();
	/// let options = RunOptions::new()?.with_outputs(
	/// 	// Disable all outputs...
	/// 	OutputSelector::no_default()
	/// 		// except for the first one...
	/// 		.with(output0)
	/// 		// and since this is a 2x upsampler model, pre-allocate the output to be twice as large.
	/// 		.preallocate(output0, Tensor::<f32>::new(&Allocator::default(), [1_usize, 128, 128, 3])?)
	/// );
	///
	/// // `outputs[0]` will be the tensor we just pre-allocated.
	/// let outputs = session.run_with_options(ort::inputs![input], &options)?;
	/// # 	Ok(())
	/// # }
	/// ```
	pub fn with_outputs(mut self, outputs: OutputSelector) -> RunOptions<HasSelectedOutputs> {
		let Some(inner) = Arc::get_mut(&mut self.inner) else {
			panic!("Expected RunOptions to have exclusive access");
		};
		inner.outputs = outputs;
		unsafe { mem::transmute(self) }
	}

	/// Sets a tag to identify this run in logs.
	pub fn with_tag(mut self, tag: impl AsRef<str>) -> Result<Self> {
		self.set_tag(tag).map(|_| self)
	}

	/// Sets a tag to identify this run in logs.
	pub fn set_tag(&mut self, tag: impl AsRef<str>) -> Result<()> {
		with_cstr(tag.as_ref().as_bytes(), &|tag| {
			ortsys![unsafe RunOptionsSetRunTag(self.inner.ptr.as_ptr(), tag.as_ptr())?];
			Ok(())
		})
	}

	pub fn tag(&self) -> Result<&str> {
		let mut tag_ptr: *const c_char = ptr::null();
		ortsys![unsafe RunOptionsGetRunTag(self.inner.ptr.as_ptr(), &mut tag_ptr)?];
		Ok(unsafe { CStr::from_ptr(tag_ptr) }.to_str()?)
	}

	/// Sets the termination flag for the runs associated with this [`RunOptions`].
	///
	/// This function returns immediately (it does not wait for the session run to terminate). The run will terminate as
	/// soon as it is able to.
	///
	/// ```no_run
	/// # // no_run because upsample.onnx is too simple of a model for the termination signal to be reliable enough
	/// # use std::sync::Arc;
	/// # use ort::{session::{Session, RunOptions, OutputSelector}, value::Value};
	/// # fn main() -> ort::Result<()> {
	/// # 	let mut session = Session::builder(ort_test_util::test_env())?.commit_from_file("tests/data/upsample.onnx")?;
	/// # 	let input = Value::from_array(ndarray::Array4::<f32>::zeros((1, 64, 64, 3)))?;
	/// let run_options = Arc::new(RunOptions::new()?);
	///
	/// let run_options_ = Arc::clone(&run_options);
	/// std::thread::spawn(move || {
	/// 	let _ = run_options_.terminate();
	/// });
	///
	/// let res = session.run_with_options(ort::inputs![input], &*run_options);
	/// // upon termination, the session will return an `Error::SessionRun` error.
	/// assert_eq!(
	/// 	&res.unwrap_err().to_string(),
	/// 	"Failed to run inference on model: Exiting due to terminate flag being set to true."
	/// );
	/// # 	Ok(())
	/// # }
	/// ```
	pub fn terminate(&self) -> Result<()> {
		self.inner.terminate()
	}

	/// Resets the termination flag for the runs associated with [`RunOptions`].
	///
	/// ```no_run
	/// # use std::sync::Arc;
	/// # use ort::{session::{Session, RunOptions, OutputSelector}, value::Value};
	/// # fn main() -> ort::Result<()> {
	/// # 	let mut session = Session::builder(ort_test_util::test_env())?.commit_from_file("tests/data/upsample.onnx")?;
	/// # 	let input = Value::from_array(ndarray::Array4::<f32>::zeros((1, 64, 64, 3)))?;
	/// let run_options = Arc::new(RunOptions::new()?);
	///
	/// let run_options_ = Arc::clone(&run_options);
	/// std::thread::spawn(move || {
	/// 	let _ = run_options_.terminate();
	/// 	// ...oops, didn't mean to do that
	/// 	let _ = run_options_.unterminate();
	/// });
	///
	/// let res = session.run_with_options(ort::inputs![input], &*run_options);
	/// assert!(res.is_ok());
	/// # 	Ok(())
	/// # }
	/// ```
	pub fn unterminate(&self) -> Result<()> {
		ortsys![unsafe RunOptionsUnsetTerminate(self.inner.ptr.as_ptr())?];
		Ok(())
	}

	/// Adds a custom configuration option to the `RunOptions`.
	///
	/// This can be used to, for example, configure the graph ID when using compute graphs with an execution provider
	/// like CUDA:
	/// ```no_run
	/// # use std::sync::Arc;
	/// # use ort::session::RunOptions;
	/// # fn main() -> ort::Result<()> {
	/// let mut run_options = RunOptions::new()?;
	/// run_options.set("gpu_graph_id", "1")?;
	/// # 	Ok(())
	/// # }
	/// ```
	pub fn set(&mut self, key: impl AsRef<str>, value: impl AsRef<str>) -> Result<()> {
		with_cstr(key.as_ref().as_bytes(), &|key| {
			with_cstr(value.as_ref().as_bytes(), &|value| {
				ortsys![unsafe AddRunConfigEntry(self.inner.ptr.as_ptr(), key.as_ptr(), value.as_ptr())?];
				Ok(())
			})
		})
	}

	/// Retrieves a custom configuration option set by [`RunOptions::set`].
	///
	/// ```no_run
	/// # use std::sync::Arc;
	/// # use ort::session::RunOptions;
	/// # fn main() -> ort::Result<()> {
	/// let mut run_options = RunOptions::new()?;
	/// run_options.set("foobar", "123")?;
	/// assert_eq!(run_options.get("foobar").as_deref(), Some("123"));
	/// # 	Ok(())
	/// # }
	/// ```
	#[cfg(feature = "api-23")]
	pub fn get(&mut self, key: impl AsRef<str>) -> Option<String> {
		let cstr =
			with_cstr(key.as_ref().as_bytes(), &|key| Ok(NonNull::new(ortsys![unsafe GetRunConfigEntry(self.inner.ptr.as_ptr(), key.as_ptr())].cast_mut())))
				.ok()??;

		Some(unsafe { CStr::from_ptr(cstr.as_ptr()) }.to_str().ok()?.to_string())
	}

	#[cfg(feature = "api-20")]
	#[cfg_attr(docsrs, doc(cfg(feature = "api-20")))]
	pub fn add_adapter(&mut self, adapter: &Adapter) -> Result<()> {
		let Some(inner) = Arc::get_mut(&mut self.inner) else {
			panic!("Expected RunOptions to have exclusive access");
		};
		ortsys![unsafe RunOptionsAddActiveLoraAdapter(inner.ptr.as_ptr(), adapter.ptr())?];
		inner.adapters.push(Arc::clone(&adapter.inner));
		Ok(())
	}

	pub fn set_log_level(&mut self, level: LogLevel) -> Result<()> {
		ortsys![unsafe RunOptionsSetRunLogSeverityLevel(self.ptr_mut(), ort_sys::OrtLoggingLevel::from(level) as _)?];
		Ok(())
	}

	pub fn log_level(&self) -> Option<LogLevel> {
		let mut log_level = 0;
		ortsys![unsafe RunOptionsGetRunLogSeverityLevel(self.ptr(), &mut log_level).expect("infallible")];
		match log_level {
			-1 => None,
			0 => Some(LogLevel::Verbose),
			1 => Some(LogLevel::Info),
			2 => Some(LogLevel::Warning),
			3 => Some(LogLevel::Error),
			_ => Some(LogLevel::Fatal)
		}
	}

	pub fn set_log_verbosity(&mut self, verbosity: c_int) -> Result<()> {
		ortsys![unsafe RunOptionsSetRunLogVerbosityLevel(self.ptr_mut(), verbosity)?];
		Ok(())
	}

	pub fn log_verbosity(&self) -> i32 {
		let mut verbosity = 0;
		ortsys![unsafe RunOptionsGetRunLogVerbosityLevel(self.ptr(), &mut verbosity).expect("infallible")];
		verbosity
	}

	pub fn disable_device_sync(&mut self) -> Result<()> {
		self.set("disable_synchronize_execution_providers", "1")
	}

	#[cfg(all(feature = "std", feature = "api-25"))]
	#[cfg_attr(docsrs, doc(cfg(all(feature = "std", feature = "api-25"))))]
	pub fn enable_profiling(&mut self, prefix: impl AsRef<std::path::Path>) -> Result<()> {
		let prefix = crate::util::path_to_os_char(prefix);
		ortsys![unsafe RunOptionsEnableProfiling(self.ptr_mut(), prefix.as_ptr())?];
		Ok(())
	}

	#[cfg(feature = "api-25")]
	#[cfg_attr(docsrs, doc(cfg(feature = "api-25")))]
	pub fn disable_profiling(&mut self) -> Result<()> {
		ortsys![unsafe RunOptionsDisableProfiling(self.ptr_mut())?];
		Ok(())
	}
}

impl<O: SelectedOutputMarker> AsPointer for RunOptions<O> {
	type Sys = ort_sys::OrtRunOptions;

	fn ptr(&self) -> *const Self::Sys {
		self.inner.ptr.as_ptr()
	}
}

#[cfg(test)]
mod tests {
	use super::RunOptions;
	use crate::{
		Result,
		logging::LogLevel,
		session::{OutputSelector, Session},
		test_util::test_env,
		value::Tensor
	};

	#[test]
	fn test_log_level() -> Result<()> {
		let mut options = RunOptions::new()?;
		assert!(options.log_level().is_none());

		for level in [LogLevel::Verbose, LogLevel::Info, LogLevel::Warning, LogLevel::Error, LogLevel::Fatal] {
			options.set_log_level(level)?;
			assert_eq!(options.log_level(), Some(level));
		}
		Ok(())
	}

	#[test]
	fn test_log_verbosity() -> Result<()> {
		let mut options = RunOptions::new()?;
		options.set_log_verbosity(3)?;
		assert_eq!(options.log_verbosity(), 3);
		Ok(())
	}

	#[test]
	fn test_tag() -> Result<()> {
		let options = RunOptions::new()?;
		assert_eq!(options.tag()?, "");

		let mut options = options.with_tag("first")?;
		assert_eq!(options.tag()?, "first");
		options.set_tag("second")?;
		assert_eq!(options.tag()?, "second");

		assert!(options.set_tag("nul\0byte").is_err());

		Ok(())
	}

	#[test]
	#[cfg(feature = "api-23")]
	fn test_config_entries() -> crate::Result<()> {
		let _env = crate::test_util::test_env(); // overwriting an entry logs a warning which expects an environment to be active

		let mut options = RunOptions::new()?;
		assert_eq!(options.get("foobar"), None);
		options.set("foobar", "123")?;
		assert_eq!(options.get("foobar").as_deref(), Some("123"));
		options.set("foobar", "456")?;
		assert_eq!(options.get("foobar").as_deref(), Some("456"));

		options.disable_device_sync()?;
		assert_eq!(options.get("disable_synchronize_execution_providers").as_deref(), Some("1"));

		assert!(options.set("bad\0key", "1").is_err());
		assert_eq!(options.get("bad\0key"), None);

		Ok(())
	}

	#[test]
	fn test_terminate() -> Result<()> {
		let mut session = Session::builder(test_env())?.commit_from_file("tests/data/mul_add.onnx")?;
		let x = Tensor::<f32>::from_array(([1_usize, 3], vec![1.0, 2.0, 3.0]))?;

		let options = RunOptions::new()?;
		options.terminate()?;
		assert!(session.run_with_options(crate::inputs![&x], &options).is_err());

		options.unterminate()?;
		assert!(session.run_with_options(crate::inputs![&x], &options).is_ok());

		Ok(())
	}

	#[test]
	#[cfg(feature = "api-25")]
	fn test_run_profiling() -> Result<()> {
		use std::fs;

		let dir = std::env::temp_dir().join(format!("ort-run-profiling-{}", std::process::id()));
		fs::create_dir_all(&dir).expect("failed to create profiling dir");

		let mut session = Session::builder(test_env())?.commit_from_file("tests/data/mul_add.onnx")?;
		let x = Tensor::<f32>::from_array(([1_usize, 3], vec![1.0, 2.0, 3.0]))?;

		let mut options = RunOptions::new()?;
		options.enable_profiling(dir.join("run"))?;
		session.run_with_options(crate::inputs![&x], &options)?;
		options.disable_profiling()?;
		session.run_with_options(crate::inputs![&x], &options)?;

		let profiles = fs::read_dir(&dir).expect("failed to read profiling dir").count();
		let _ = fs::remove_dir_all(&dir);
		assert_eq!(profiles, 1, "expected exactly one profile tp be generated");
		Ok(())
	}
}
