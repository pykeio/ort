//! [`ExecutionProvider`]s provide hardware acceleration to [`Session`](crate::session::Session)s.
//!
//! Sessions can be configured with execution providers via [`SessionBuilder::with_execution_providers`]:
//!
//! ```no_run
//! use ort::{ep, session::Session};
//!
//! fn main() -> ort::Result<()> {
//! 	let session = Session::builder()?
//! 		.with_execution_providers([
//! 			#[cfg(feature = "cuda")]
//! 			ep::CUDA::default().build()
//! 		])?
//! 		.commit_from_file("model.onnx")?;
//!
//! 	Ok(())
//! }
//! ```

use alloc::{ffi::CString, format, string::ToString, sync::Arc, vec::Vec};
use core::{
	ffi::c_char,
	fmt::{self, Debug},
	ptr
};

use crate::{
	AsPointer,
	error::{Error, ErrorCode, Result},
	ortsys,
	session::builder::SessionBuilder,
	util::{MiniMap, char_p_to_string, run_on_drop}
};

pub trait ExecutionProvider: Send + Sync + 'static {
	/// The identifier of this execution provider used internally by ONNX Runtime.
	///
	/// This is the same as what's used in ONNX Runtime's Python API to register this execution provider, i.e.
	/// [`TVM`]'s identifier is `TvmExecutionProvider`.
	const NAME: &'static str;

	/// Returns `Ok(true)` if ONNX Runtime was *compiled with support* for this execution provider, and `Ok(false)`
	/// otherwise.
	///
	/// An `Err` may be returned if a serious internal error occurs, in which case your application should probably
	/// just abort.
	///
	/// **Note that this does not always mean the execution provider is *usable* for a specific session.** A model may
	/// use operators not supported by an execution provider, or the EP may encounter an error while attempting to load
	/// dependencies during session creation. In most cases (i.e. showing the user an error message if CUDA could not be
	/// enabled), you'll instead want to manually register this EP via [`ExecutionProvider::register`] and detect
	/// and handle any errors returned by that function.
	fn is_available() -> Result<bool> {
		is_ep_available(Self::NAME)
	}

	/// Attempts to register this execution provider on the given session.
	fn register(&self, session_builder: &mut SessionBuilder) -> Result<()>;

	private_trait!();
}

/// Trait used for execution providers that can have arbitrary configuration keys applied.
///
/// Most execution providers have a small set of configuration options which don't change between ONNX Runtime releases;
/// others, like the CUDA execution provider, often have options added that go undocumented and thus unimplemented by
/// `ort`. This allows you to configure these options regardless.
pub trait ArbitrarilyConfigurableExecutionProvider: Sized {
	fn options_mut(&mut self) -> &mut ExecutionProviderOptions;

	/// Sets the option `key` to `value`.
	///
	/// # Safety
	/// Usage of this function is usually safe, but some EPs have options whose value is the address of something to be
	/// used by ONNX Runtime (e.g. a compute stream or device context). In those cases, you must ensure the object being
	/// pointed to outlives the environment/session configured to use this execution provider.
	unsafe fn with_arbitrary_config(mut self, key: impl ToString, value: impl ToString) -> Self {
		self.options_mut().set(key.to_string(), value.to_string());
		self
	}
}

pub(crate) trait SimpleExecutionProvider: ArbitrarilyConfigurableExecutionProvider + Send + Sync + 'static {
	const CANONICAL_NAME: &'static str;
	const SHORT_NAME: &'static str;

	fn options(&self) -> &ExecutionProviderOptions;
}

impl<E: SimpleExecutionProvider> ExecutionProvider for E {
	const NAME: &'static str = Self::CANONICAL_NAME;

	fn register(&self, session_builder: &mut SessionBuilder) -> Result<()> {
		let ffi_options = self.options().to_ffi();
		// 1.22 lets us use canonical EP names instead of the weird short names. Prefer those for clarity.
		let name = CString::new(Self::CANONICAL_NAME).expect("EP name has no NUL");
		ortsys![unsafe SessionOptionsAppendExecutionProvider(
			session_builder.ptr_mut(),
			name.as_ptr(),
			ffi_options.key_ptrs(),
			ffi_options.value_ptrs(),
			ffi_options.len(),
		)?];
		// TODO: check these
		session_builder.record_execution_provider(Self::NAME, false);
		Ok(())
	}

	private_impl!();
}

pub(crate) trait DynExecutionProvider: Send + Sync {
	fn name(&self) -> &str;
	fn register(&self, session_builder: &mut SessionBuilder) -> Result<()>;
}

impl<E: ExecutionProvider> DynExecutionProvider for E {
	fn name(&self) -> &str {
		E::NAME
	}
	fn register(&self, session_builder: &mut SessionBuilder) -> Result<()> {
		ExecutionProvider::register(self, session_builder).map_err(|e| explain_registration_error(E::NAME, e))
	}
}

const NOT_INCLUDED: &str = "is not included in the ONNX Runtime library being used";

#[cold]
fn explain_registration_error(name: &str, err: Error) -> Error {
	let message = err.message().trim();
	if message.contains(NOT_INCLUDED) {
		// `define_ep_register!` has already explained it
		return err;
	}
	match is_ep_available(name) {
		Ok(true) => err,
		Ok(false) => not_included_error(name, err.code(), message),
		// alternative backends dont implement `GetAvailableProviders`
		Err(e) if e.code() == ErrorCode::NotImplemented => {
			Error::new_with_code(err.code(), format!("`{name}` could not be registered with the current backend of `ort`, which may not support it: {message}"))
		}
		Err(_) => err
	}
}

#[cold]
#[allow(unused)]
pub(crate) fn missing_symbol_error(name: &str, symbol: &str) -> Error {
	not_included_error(name, ErrorCode::GenericFailure, &format!("the library has no symbol `{symbol}`"))
}

#[cold]
fn not_included_error(name: &str, code: ErrorCode, reason: &str) -> Error {
	let help = if cfg!(feature = "load-dynamic") {
		"set the `ORT_DYLIB_PATH` environment variable to a build which includes it"
	} else if cfg!(feature = "lax-feature-matching") {
		"the `lax-feature-matching` feature of `ort` may have selected binaries without it; disable it to see which combinations of EPs are available"
	} else {
		"the Cargo feature only enables the API in `ort`; you also need to link to a build which includes the EP (see https://ort.pyke.io/setup/linking)"
	};
	Error::new_with_code(code, format!("`{name}` {NOT_INCLUDED}: {reason}\nhelp: {help}"))
}

/// Dynamic execution provider container, used to provide a list of multiple types of execution providers when
/// configuring execution providers for a [`SessionBuilder`] or
/// [`EnvironmentBuilder`](crate::environment::EnvironmentBuilder).
///
/// See [`ExecutionProvider`] for more info on execution providers.
#[derive(Clone)]
pub struct ExecutionProviderDispatch {
	ep: Arc<dyn DynExecutionProvider>,
	fail_silently: bool
}

impl ExecutionProviderDispatch {
	pub(crate) fn new(ep: impl DynExecutionProvider + 'static) -> ExecutionProviderDispatch {
		ExecutionProviderDispatch {
			ep: Arc::new(ep),
			fail_silently: false
		}
	}

	/// Configures this execution provider to silently log an error if registration of the EP fails.
	pub fn fail_silently(mut self) -> Self {
		self.fail_silently = true;
		self
	}

	/// Configures this execution provider to return an error upon EP registration if registration of this EP fails.
	/// This is the default behavior; it can be overridden with [`ExecutionProviderDispatch::fail_silently`].
	pub fn error_on_failure(mut self) -> Self {
		self.fail_silently = false;
		self
	}

	#[inline(always)]
	pub fn name(&self) -> &str {
		self.ep.name()
	}

	#[inline(always)]
	pub fn register(&self, session_builder: &mut SessionBuilder) -> Result<()> {
		self.ep.register(session_builder)
	}
}

impl fmt::Debug for ExecutionProviderDispatch {
	fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
		f.debug_struct("ExecutionProviderDispatch")
			.field("name", &self.name())
			.field("fail_silently", &self.fail_silently)
			.finish()
	}
}

impl<E: ExecutionProvider + 'static> From<E> for ExecutionProviderDispatch {
	fn from(ep: E) -> Self {
		ExecutionProviderDispatch::new(ep)
	}
}

/// The strategy for extending the device memory arena.
#[derive(Debug, Default, Clone)]
pub enum ArenaExtendStrategy {
	/// (Default) Subsequent extensions extend by larger amounts (multiplied by powers of two)
	#[default]
	NextPowerOfTwo,
	/// Memory extends by the requested amount.
	SameAsRequested
}

impl fmt::Display for ArenaExtendStrategy {
	fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
		match self {
			Self::NextPowerOfTwo => f.write_str("kNextPowerOfTwo"),
			Self::SameAsRequested => f.write_str("kSameAsRequested")
		}
	}
}

#[derive(Default, Debug, Clone)]
pub struct ExecutionProviderOptions(MiniMap<CString, CString, 2>);

impl ExecutionProviderOptions {
	pub(crate) fn set(&mut self, key: impl Into<Vec<u8>>, value: impl Into<Vec<u8>>) {
		self.0
			.insert(CString::new(key).expect("unexpected nul in key string"), CString::new(value).expect("unexpected nul in value string"));
	}

	pub(crate) fn get(&self, key: &str) -> Option<&str> {
		self.0
			.iter()
			.find(|(k, _)| k.as_bytes() == key.as_bytes())
			.and_then(|(_, v)| v.to_str().ok())
	}

	#[allow(unused)]
	pub(crate) fn to_ffi(&self) -> ExecutionProviderOptionsFFI {
		let (key_ptrs, value_ptrs) = self.0.iter().map(|(k, v)| (k.as_ptr(), v.as_ptr())).unzip();
		ExecutionProviderOptionsFFI { key_ptrs, value_ptrs }
	}
}

#[allow(unused)]
pub(crate) struct ExecutionProviderOptionsFFI {
	key_ptrs: Vec<*const c_char>,
	value_ptrs: Vec<*const c_char>
}

#[allow(unused)]
impl ExecutionProviderOptionsFFI {
	pub fn key_ptrs(&self) -> *const *const c_char {
		self.key_ptrs.as_ptr()
	}

	pub fn value_ptrs(&self) -> *const *const c_char {
		self.value_ptrs.as_ptr()
	}

	pub fn len(&self) -> usize {
		self.key_ptrs.len()
	}
}

#[allow(unused)]
macro_rules! define_ep_register {
	($symbol:ident($($id:ident: $type:ty),*) -> $rt:ty) => {
		#[cfg(all(feature = "load-dynamic", not(all(target_family = "wasm", target_os = "unknown"))))]
		#[allow(non_snake_case)]
		let $symbol = unsafe {
			let dylib = $crate::load_dynamic::G_ORT_LIB.get().expect("dylib not yet initialized");
			let symbol: ::core::result::Result<
				::libloading::Symbol<unsafe extern "system" fn($($id: $type),*) -> $rt>,
				::libloading::Error
			> = dylib.get(stringify!($symbol).as_bytes());
			match symbol {
				Ok(symbol) => symbol.into_raw(),
				Err(_) => return ::core::result::Result::Err($crate::ep::missing_symbol_error(Self::NAME, stringify!($symbol)))
			}
		};
		#[cfg(not(all(feature = "load-dynamic", not(all(target_family = "wasm", target_os = "unknown")))))]
		unsafe extern "system" {
			fn $symbol($($id: $type),*) -> $rt;
		}
	};
}
#[allow(unused)]
pub(crate) use define_ep_register;

/// Registers an EP whose options go through a `Create*ProviderOptions` struct, filled via `Update*ProviderOptions`.
#[allow(unused)]
macro_rules! register_with_options_struct {
	($options:expr, $session_builder:expr, $ty:ty, $create:ident, $update:ident, $release:ident, $append:ident, $concurrent_runs:expr) => {{
		let mut options: *mut $ty = ::core::ptr::null_mut();
		$crate::ortsys![unsafe $create(&mut options)?];
		let _guard = $crate::util::run_on_drop(|| $crate::ortsys![unsafe $release(options)]);

		let ffi_options = $options.to_ffi();
		$crate::ortsys![unsafe $update(options, ffi_options.key_ptrs(), ffi_options.value_ptrs(), ffi_options.len())?];
		$crate::ortsys![unsafe $append($session_builder.ptr_mut(), options)?];
		$session_builder.record_execution_provider(Self::NAME, $concurrent_runs);
		Ok(())
	}};
}
#[allow(unused)]
pub(crate) use register_with_options_struct;

macro_rules! impl_ep {
	(arbitrary; $symbol:ident) => {
		$crate::ep::impl_ep!($symbol);

		impl $crate::ep::ArbitrarilyConfigurableExecutionProvider for $symbol {
			fn options_mut(&mut self) -> &mut $crate::ep::ExecutionProviderOptions {
				&mut self.0
			}
		}
	};
	($symbol:ident) => {
		impl $symbol {
			#[must_use]
			pub fn build(self) -> $crate::ep::ExecutionProviderDispatch {
				self.into()
			}
		}
	};
}
pub(crate) use impl_ep;

macro_rules! define_options {
	($(
        $(#[$attr:meta])*
		$vis:vis fn $fn_name:ident(mut self, $arg_name:ident: $($type:tt)*) -> Self = $opt_name:expr;
	)*) => {
		$(
			$(#[$attr])*
			#[must_use]
			$vis fn $fn_name(mut self, $arg_name: $($type)*) -> Self {
				self.0.set($opt_name, define_options!(@to_str($arg_name: $($type)*)));
				self
			}
		)*
	};

	(@to_str($v:ident: bool)) => { if $v { "1" } else { "0" } };
	(@to_str($v:ident: $ty:ty)) => { ::alloc::string::ToString::to_string(&($v)) };
}
pub(crate) use define_options;

pub(crate) fn apply_environment_execution_providers(session_builder: &mut SessionBuilder, eps: &[ExecutionProviderDispatch]) -> Result<()> {
	let new_eps = eps
		.iter()
		.filter(|ep| !session_builder.registered_eps.iter().any(|c| &**c == ep.name()))
		.cloned()
		.collect::<Vec<_>>();
	apply_execution_providers(session_builder, new_eps.iter().cloned(), "environment")
}

pub(crate) fn apply_execution_providers(
	session_builder: &mut SessionBuilder,
	eps: impl Iterator<Item = ExecutionProviderDispatch>,
	source: &'static str
) -> Result<()> {
	fn register_inner(session_builder: &mut SessionBuilder, ep: &ExecutionProviderDispatch, #[allow(unused)] source: &'static str) -> Result<bool> {
		if let Err(e) = ep.register(session_builder) {
			if !ep.fail_silently {
				return Err(e);
			}

			crate::warn!(%source, "Failed to register `{}`, continuing without it: {e}", ep.name());
			Ok(false)
		} else {
			crate::info!(%source, "Successfully registered `{}`", ep.name());
			Ok(true)
		}
	}

	let mut is_empty = true;
	let mut fallback_to_cpu = true;
	for ep in eps {
		is_empty = false;
		if register_inner(session_builder, &ep, source)? {
			fallback_to_cpu = false;
		}
	}
	if fallback_to_cpu && !is_empty {
		crate::warn!("No execution providers from {source} registered successfully; may fall back to CPU.");
	}
	Ok(())
}

fn is_ep_available(name: &str) -> Result<bool> {
	let mut providers: *mut *mut c_char = ptr::null_mut();
	let mut num_providers = 0;
	ortsys![unsafe GetAvailableProviders(&mut providers, &mut num_providers)?];
	if providers.is_null() {
		return Ok(false);
	}

	let _guard = run_on_drop(|| ortsys![unsafe ReleaseAvailableProviders(providers, num_providers).expect("infallible")]);

	for i in 0..num_providers {
		if name == char_p_to_string(unsafe { *providers.offset(i as isize) })? {
			return Ok(true);
		}
	}

	Ok(false)
}

#[diagnostic::on_unimplemented(
	message = "`{Self}` is not an execution provider resource",
	label = "not an execution provider resource",
	note = "resources are unit structs defined by each execution provider, like those in `ort::ep::cuda::resource`"
)]
pub trait ExecutionProviderResource {
	type Type;

	const VERSION: u32;

	fn id(&self) -> u32;

	#[doc(hidden)]
	unsafe fn convert(value: *const core::ffi::c_void) -> Self::Type;

	private_trait!();
}

pub mod cpu;
pub use self::cpu::CPU;

// I hope you like attributes!
#[cfg(feature = "cuda")]
#[cfg_attr(docsrs, doc(cfg(feature = "cuda")))]
pub mod cuda;
#[cfg(feature = "cuda")]
#[cfg_attr(docsrs, doc(cfg(feature = "cuda")))]
pub use self::cuda::CUDA;
#[cfg(feature = "tensorrt")]
#[cfg_attr(docsrs, doc(cfg(feature = "tensorrt")))]
pub mod tensorrt;
#[cfg(feature = "tensorrt")]
#[cfg_attr(docsrs, doc(cfg(feature = "tensorrt")))]
pub use self::tensorrt::TensorRT;
#[cfg(feature = "onednn")]
#[cfg_attr(docsrs, doc(cfg(feature = "onednn")))]
#[doc(alias = "dnnl")]
pub mod onednn;
#[cfg(feature = "onednn")]
#[cfg_attr(docsrs, doc(cfg(feature = "onednn")))]
#[doc(alias = "DNNL")]
pub use self::onednn::OneDNN;
#[cfg(feature = "acl")]
#[cfg_attr(docsrs, doc(cfg(feature = "acl")))]
pub mod acl;
#[cfg(feature = "acl")]
#[cfg_attr(docsrs, doc(cfg(feature = "acl")))]
pub use self::acl::ACL;
#[cfg(feature = "openvino")]
#[cfg_attr(docsrs, doc(cfg(feature = "openvino")))]
pub mod openvino;
#[cfg(feature = "openvino")]
#[cfg_attr(docsrs, doc(cfg(feature = "openvino")))]
pub use self::openvino::OpenVINO;
#[cfg(feature = "coreml")]
#[cfg_attr(docsrs, doc(cfg(feature = "coreml")))]
pub mod coreml;
#[cfg(feature = "coreml")]
#[cfg_attr(docsrs, doc(cfg(feature = "coreml")))]
pub use self::coreml::CoreML;
#[cfg(feature = "rocm")]
#[cfg_attr(docsrs, doc(cfg(feature = "rocm")))]
pub mod rocm;
#[cfg(feature = "rocm")]
#[cfg_attr(docsrs, doc(cfg(feature = "rocm")))]
pub use self::rocm::ROCm;
#[cfg(feature = "cann")]
#[cfg_attr(docsrs, doc(cfg(feature = "cann")))]
pub mod cann;
#[cfg(feature = "cann")]
#[cfg_attr(docsrs, doc(cfg(feature = "cann")))]
pub use self::cann::CANN;
#[cfg(feature = "directml")]
#[cfg_attr(docsrs, doc(cfg(feature = "directml")))]
pub mod directml;
#[cfg(feature = "directml")]
#[cfg_attr(docsrs, doc(cfg(feature = "directml")))]
pub use self::directml::DirectML;
#[cfg(feature = "tvm")]
#[cfg_attr(docsrs, doc(cfg(feature = "tvm")))]
pub mod tvm;
#[cfg(feature = "tvm")]
#[cfg_attr(docsrs, doc(cfg(feature = "tvm")))]
pub use self::tvm::TVM;
#[cfg(feature = "nnapi")]
#[cfg_attr(docsrs, doc(cfg(feature = "nnapi")))]
pub mod nnapi;
#[cfg(feature = "nnapi")]
#[cfg_attr(docsrs, doc(cfg(feature = "nnapi")))]
pub use self::nnapi::NNAPI;
#[cfg(feature = "qnn")]
#[cfg_attr(docsrs, doc(cfg(feature = "qnn")))]
pub mod qnn;
#[cfg(feature = "qnn")]
#[cfg_attr(docsrs, doc(cfg(feature = "qnn")))]
pub use self::qnn::QNN;
#[cfg(feature = "xnnpack")]
#[cfg_attr(docsrs, doc(cfg(feature = "xnnpack")))]
pub mod xnnpack;
#[cfg(feature = "xnnpack")]
#[cfg_attr(docsrs, doc(cfg(feature = "xnnpack")))]
pub use self::xnnpack::XNNPACK;
#[cfg(feature = "armnn")]
#[cfg_attr(docsrs, doc(cfg(feature = "armnn")))]
pub mod armnn;
#[cfg(feature = "armnn")]
#[cfg_attr(docsrs, doc(cfg(feature = "armnn")))]
#[allow(deprecated)]
pub use self::armnn::ArmNN;
#[cfg(feature = "migraphx")]
#[cfg_attr(docsrs, doc(cfg(feature = "migraphx")))]
pub mod migraphx;
#[cfg(feature = "migraphx")]
#[cfg_attr(docsrs, doc(cfg(feature = "migraphx")))]
pub use self::migraphx::MIGraphX;
#[cfg(feature = "vitis")]
#[cfg_attr(docsrs, doc(cfg(feature = "vitis")))]
pub mod vitis;
#[cfg(feature = "vitis")]
#[cfg_attr(docsrs, doc(cfg(feature = "vitis")))]
pub use self::vitis::Vitis;
#[cfg(feature = "rknpu")]
#[cfg_attr(docsrs, doc(cfg(feature = "rknpu")))]
pub mod rknpu;
#[cfg(feature = "rknpu")]
#[cfg_attr(docsrs, doc(cfg(feature = "rknpu")))]
pub use self::rknpu::RKNPU;
#[cfg(any(all(target_family = "wasm", target_os = "unknown"), feature = "webgpu"))]
#[cfg_attr(docsrs, doc(cfg(any(all(target_family = "wasm", target_os = "unknown"), feature = "webgpu"))))]
pub mod webgpu;
#[cfg(any(all(target_family = "wasm", target_os = "unknown"), feature = "webgpu"))]
#[cfg_attr(docsrs, doc(cfg(any(all(target_family = "wasm", target_os = "unknown"), feature = "webgpu"))))]
pub use self::webgpu::WebGPU;
#[cfg(feature = "azure")]
#[cfg_attr(docsrs, doc(cfg(feature = "azure")))]
pub mod azure;
#[cfg(feature = "azure")]
#[cfg_attr(docsrs, doc(cfg(feature = "azure")))]
pub use self::azure::Azure;
#[cfg(feature = "vsinpu")]
#[cfg_attr(docsrs, doc(cfg(feature = "vsinpu")))]
pub mod vsinpu;
#[cfg(feature = "vsinpu")]
#[cfg_attr(docsrs, doc(cfg(feature = "vsinpu")))]
pub use self::vsinpu::VSINPU;
#[cfg(feature = "nvrtx")]
#[cfg_attr(docsrs, doc(cfg(feature = "nvrtx")))]
pub mod nvrtx;
#[cfg(feature = "nvrtx")]
#[cfg_attr(docsrs, doc(cfg(feature = "nvrtx")))]
pub use self::nvrtx::NVRTX;
#[cfg(all(target_family = "wasm", target_os = "unknown"))]
pub mod wasm;
#[cfg(all(target_family = "wasm", target_os = "unknown"))]
pub mod webnn;
#[cfg(all(target_family = "wasm", target_os = "unknown"))]
pub use self::{wasm::WASM, webnn::WebNN};
pub mod plugin;
pub use self::plugin::Plugin;

#[cfg(test)]
mod tests {
	use alloc::sync::Arc;
	use core::sync::atomic::{AtomicUsize, Ordering};

	use super::{ExecutionProvider, ExecutionProviderDispatch, apply_environment_execution_providers};
	use crate::{Error, Result, session::builder::SessionBuilder};

	struct TestEp<const FAIL: bool>(Arc<AtomicUsize>);

	impl<const FAIL: bool> ExecutionProvider for TestEp<FAIL> {
		const NAME: &'static str = if FAIL { "FailingExecutionProvider" } else { "CountingExecutionProvider" };

		fn register(&self, session_builder: &mut SessionBuilder) -> Result<()> {
			self.0.fetch_add(1, Ordering::Relaxed);
			if FAIL {
				return Err(Error::new("nuh uh"));
			}
			session_builder.record_execution_provider(Self::NAME, true);
			Ok(())
		}

		private_impl!();
	}

	#[test]
	fn test_env_eps_registered_once() -> Result<()> {
		let (session_count, env_count, fail_count) = (Arc::default(), Arc::default(), Arc::default());
		let session_ep = ExecutionProviderDispatch::new(TestEp::<false>(Arc::clone(&session_count)));
		let env_eps = [
			ExecutionProviderDispatch::new(TestEp::<false>(Arc::clone(&env_count))).fail_silently(),
			ExecutionProviderDispatch::new(TestEp::<true>(Arc::clone(&fail_count))).fail_silently()
		];

		let mut builder = SessionBuilder::new()?;
		apply_environment_execution_providers(&mut builder, &env_eps)?;
		apply_environment_execution_providers(&mut builder, &env_eps)?;
		apply_environment_execution_providers(&mut builder.clone(), &env_eps)?;
		assert_eq!(env_count.load(Ordering::Relaxed), 1);
		assert_eq!(fail_count.load(Ordering::Relaxed), 3);

		let mut builder = SessionBuilder::new()?;
		builder.with_execution_providers([session_ep])?;
		apply_environment_execution_providers(&mut builder, &env_eps)?;
		assert_eq!(session_count.load(Ordering::Relaxed), 1);
		assert_eq!(env_count.load(Ordering::Relaxed), 1);
		Ok(())
	}

	#[test]
	fn test_unavailable_ep_message() -> Result<()> {
		let ep = ExecutionProviderDispatch::new(TestEp::<true>(Arc::default()));
		let err = SessionBuilder::new()?
			.with_execution_providers([ep])
			.map(|_| ())
			.expect_err("registration should fail");
		assert!(err.message().contains("`FailingExecutionProvider` is not included"), "{err}");
		assert!(err.message().contains("nuh uh"), "{err}");
		Ok(())
	}

	#[test]
	fn test_missing_symbol_message() {
		let name = "FailingExecutionProvider";
		let message = super::missing_symbol_error(name, "OrtFoo").message().to_string();
		assert!(message.starts_with("`FailingExecutionProvider` is not included") && message.contains("`OrtFoo`"), "{message}");
		// shouldn't be explained twice
		let err = super::explain_registration_error(name, super::missing_symbol_error(name, "OrtFoo"));
		assert_eq!(err.message(), message);
	}

	#[test]
	fn test_registration_failure() -> Result<()> {
		let count = Arc::default();
		let ep = ExecutionProviderDispatch::new(TestEp::<true>(Arc::clone(&count)));

		assert!(SessionBuilder::new()?.with_execution_providers([ep.clone()]).is_err());
		SessionBuilder::new()?.with_execution_providers([ep.clone().fail_silently()])?;
		assert_eq!(count.load(Ordering::Relaxed), 2);

		assert!(apply_environment_execution_providers(&mut SessionBuilder::new()?, &[ep]).is_err());
		Ok(())
	}
}
