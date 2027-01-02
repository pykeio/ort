#![doc(html_logo_url = "https://ort.pyke.io/assets/icon.png")]
#![cfg_attr(docsrs, feature(doc_cfg))]
#![allow(clippy::tabs_in_doc_comments, clippy::arc_with_non_send_sync)]
#![allow(clippy::macro_metavars_in_unsafe)]
#![warn(clippy::unwrap_used)]
#![deny(clippy::std_instead_of_alloc, clippy::std_instead_of_core)]
#![cfg_attr(all(not(test), not(feature = "std")), no_std)]
#![cfg_attr(feature = "nightly", feature(f16))]

//! <div align=center>
//! 	<img src="https://ort.pyke.io/assets/trend-banner.png" width="350px">
//! 	<hr />
//! </div>
//!
//! `ort` is a Rust binding for [ONNX Runtime](https://onnxruntime.ai/). For information on how to get started with `ort`,
//! see <https://ort.pyke.io/>.

extern crate alloc;
extern crate core;
extern crate self as ort;

#[doc(hidden)]
pub mod __private {
	pub extern crate alloc;
	pub extern crate core;
}
#[macro_use]
pub(crate) mod private;

pub mod compiler;
pub mod device;
pub mod editor;
pub mod environment;
pub mod ep;
pub mod error;
pub mod logging;
pub mod memory;
pub mod operator;
pub mod session;
#[cfg(all(feature = "unstable-training", not(all(target_family = "wasm", target_os = "unknown"))))]
#[cfg_attr(docsrs, doc(cfg(all(feature = "unstable-training", not(all(target_family = "wasm", target_os = "unknown"))))))]
pub mod training;
pub mod util;
pub mod value;
#[doc(hidden)]
pub mod api {
	#[cfg(all(feature = "unstable-training", not(all(target_family = "wasm", target_os = "unknown"))))]
	pub use super::training::training_api as training;
	pub use super::{api as ort, compiler::compile_api as compile, editor::editor_api as editor};
}

use alloc::boxed::Box;
use core::{ffi::CStr, ptr::NonNull, str};

/// ## Semver note
/// `ort-sys` types like `ort::sys` are exempt from semver and may change at any time.
pub use ort_sys as sys;

#[cfg(all(feature = "load-dynamic", not(all(target_family = "wasm", target_os = "unknown"))))]
pub use self::environment::init_from;
pub(crate) use self::logging::{debug, error, info, trace, warning as warn};
use self::util::OnceLock;
#[cfg(test)]
pub(crate) mod test_util;
pub use self::{
	environment::init,
	error::{Error, ErrorCode, Result}
};

/// The minor version of ONNX Runtime used by this version of `ort`.
///
/// This is equal to the version of the ONNX Runtime API used by `ort` (available in [`ort-sys`][ort_sys] as
/// [`ORT_API_VERSION`](ort_sys::ORT_API_VERSION)). `ort` requires that the backend supports *at least* this version of
/// the API.
pub const MINOR_VERSION: u32 = ort_sys::ORT_API_VERSION;

/// The oldest minor version of ONNX Runtime that `ort` can be configured to support (via the `api-*` features).
pub const OLDEST_MINOR_VERSION: u32 = 23;

#[allow(unused)]
pub(crate) fn minor_version(version: &str) -> Option<u32> {
	version.split('.').nth(1)?.parse().ok()
}

#[cfg(all(
	any(feature = "load-dynamic", feature = "preload-dylibs"),
	not(all(target_family = "wasm", target_os = "unknown"))
))]
mod libloading_common {
	use core::fmt;
	use std::path::{Path, PathBuf};

	#[derive(Debug, Clone, Copy, PartialEq, Eq)]
	#[non_exhaustive]
	pub enum LoadErrorKind {
		AlreadyInit,
		Dlopen,
		MissingApi,
		InvalidVersionString,
		UnsupportedVersion
	}

	#[derive(Debug)]
	pub struct LoadError {
		kind: LoadErrorKind,
		path: Option<PathBuf>,
		path_exists: bool,
		version: Option<Box<str>>,
		source: Option<libloading::Error>
	}

	impl LoadError {
		pub(crate) fn new(kind: LoadErrorKind, path: Option<PathBuf>) -> Self {
			Self {
				kind,
				path_exists: path.as_ref().is_some_and(|path| path.exists()),
				path,
				version: None,
				source: None
			}
		}
		pub(crate) fn with_version(mut self, version: Box<str>) -> Self {
			self.version = Some(version);
			self
		}
		pub(crate) fn with_source(mut self, source: libloading::Error) -> Self {
			self.source = Some(source);
			self
		}

		pub fn kind(&self) -> LoadErrorKind {
			self.kind
		}

		pub fn path(&self) -> Option<&Path> {
			self.path.as_deref()
		}
	}

	impl fmt::Display for LoadError {
		fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
			let path = self.path.as_deref().unwrap_or(Path::new("<unknown>")).display();
			match self.kind {
				LoadErrorKind::AlreadyInit => f.write_str(
					"ONNX Runtime has already been loaded, so `init_from` can't load another library; `init_from` must be called once, before any other `ort` API"
				),
				LoadErrorKind::Dlopen => {
					write!(f, "failed to load dynamic library `{path}`")?;
					// `libloading::Error` only displays as "dlopen failed"; the actual reason given by the OS is in
					// source
					let mut source = self.source.as_ref().map(|e| e as &dyn core::error::Error);
					while let Some(e) = source {
						write!(f, ": {e}")?;
						source = e.source();
					}
					if self.path_exists {
						f.write_str(" (the file exists, so a library it depends on may be missing, or it may be built for a different platform)")
					} else if self.path.as_deref().is_some_and(Path::is_absolute) {
						f.write_str(" (the file does not exist)")
					} else {
						f.write_str(" (try an absolute path if you know where the library is)")
					}
				}
				LoadErrorKind::MissingApi => write!(
					f,
					"`{path}` is not an ONNX Runtime library, because it does not export `OrtGetApiBase`; use the path of the main library ({}onnxruntime{}), not of an execution provider or another dependency",
					std::env::consts::DLL_PREFIX,
					std::env::consts::DLL_SUFFIX
				),
				LoadErrorKind::InvalidVersionString => {
					write!(f, "the ONNX Runtime library at `{path}` reported a version that isn't valid UTF-8; the file may be corrupted?")
				}
				LoadErrorKind::UnsupportedVersion => {
					let version = self.version.as_deref().unwrap_or("<unknown>");
					write!(
						f,
						"the ONNX Runtime library at `{path}` is version {version}, but ort {} is configured to require 1.{} or later",
						env!("CARGO_PKG_VERSION"),
						super::MINOR_VERSION
					)?;
					match super::minor_version(version) {
						Some(minor @ super::OLDEST_MINOR_VERSION..) => write!(
							f,
							"; use a newer library, or set `default-features = false` for `ort` in Cargo.toml and enable the `api-{minor}` feature along with any default features you still need, like `std` and `ndarray` (see https://ort.pyke.io/setup/multiversion)"
						),
						_ => write!(f, "; use a newer library (ort does not support versions older than 1.{})", super::OLDEST_MINOR_VERSION)
					}
				}
			}
		}
	}

	impl core::error::Error for LoadError {
		fn source(&self) -> Option<&(dyn core::error::Error + 'static)> {
			self.source.as_ref().map(|c| c as _)
		}
	}

	#[cfg(test)]
	mod tests {
		use alloc::string::ToString;
		use core::error::Error as _;
		use std::{env, path::PathBuf};

		use super::{LoadError, LoadErrorKind};

		#[test]
		fn test_dlopen_error_has_reason() {
			let path = env::temp_dir().join("ort-this-library-does-not-exist");
			let source = unsafe { libloading::Library::new(&path) }.expect_err("library should not exist");
			let reason = source.source().expect("the OS should give a reason").to_string();

			let err = LoadError::new(LoadErrorKind::Dlopen, Some(path.clone())).with_source(source);
			let message = err.to_string();
			assert!(message.contains(&path.display().to_string()), "{message}");
			assert!(message.contains(&reason), "{message}");
			assert!(message.contains("the file does not exist"), "{message}");
			assert!(err.source().is_some());
			assert_eq!(err.path(), Some(path.as_path()));
		}

		#[test]
		fn test_unsupported_version_suggests_feature() {
			let err = |version: &str| {
				LoadError::new(LoadErrorKind::UnsupportedVersion, Some(PathBuf::from("libonnxruntime.so")))
					.with_version(version.into())
					.to_string()
			};
			assert!(err("1.26.0").contains("`api-26`"), "{}", err("1.26.0"));
			assert!(!err("1.20.1").contains("api-"), "{}", err("1.20.1"));
			assert!(err("1.20.1").contains("1.20.1"), "{}", err("1.20.1"));
		}
	}
}
#[cfg(all(
	any(feature = "load-dynamic", feature = "preload-dylibs"),
	not(all(target_family = "wasm", target_os = "unknown"))
))]
pub use self::libloading_common::{LoadError as LoadDynamicError, LoadErrorKind as LoadDynamicErrorKind};

#[cfg(all(feature = "load-dynamic", not(all(target_family = "wasm", target_os = "unknown"))))]
pub(crate) mod load_dynamic {
	use core::ffi::CStr;
	use std::path::PathBuf;

	use crate::{LoadDynamicError, LoadDynamicErrorKind, MINOR_VERSION, util::OnceLock};

	pub(crate) static G_ORT_LIB: OnceLock<libloading::Library> = OnceLock::new();

	pub(crate) fn load_library(path: &std::path::Path) -> Result<(libloading::Library, PathBuf), LoadDynamicError> {
		let absolute_path = if path.is_absolute() {
			path.to_path_buf()
		} else {
			let exe = std::env::current_exe().unwrap_or_else(|e| {
				panic!("could not get the path of the current executable, which the relative ONNX Runtime library path `{}` is resolved against (use an absolute path instead): {e}", path.display())
			});
			let relative = exe.parent().expect("the path of an executable always has a parent").join(path);
			if relative.exists() { relative } else { path.to_path_buf() }
		};
		match unsafe { libloading::Library::new(&absolute_path) } {
			Ok(lib) => Ok((lib, absolute_path)),
			Err(e) => Err(LoadDynamicError::new(LoadDynamicErrorKind::Dlopen, Some(absolute_path)).with_source(e))
		}
	}

	pub(crate) fn version_string(lib: &libloading::Library, path: &std::path::Path) -> Result<&'static str, LoadDynamicError> {
		let base_getter: libloading::Symbol<unsafe extern "system" fn() -> *const ort_sys::OrtApiBase> =
			unsafe { lib.get(b"OrtGetApiBase") }.map_err(|_| LoadDynamicError::new(LoadDynamicErrorKind::MissingApi, Some(path.to_path_buf())))?;
		let base: *const ort_sys::OrtApiBase = unsafe { base_getter() };
		assert!(!base.is_null(), "`OrtGetApiBase` returned a null pointer; `{}` is not a functional ONNX Runtime library", path.display());

		let version_string = unsafe { ((*base).GetVersionString)() };
		unsafe { CStr::from_ptr(version_string) }
			.to_str()
			.map_err(|_| LoadDynamicError::new(LoadDynamicErrorKind::InvalidVersionString, Some(path.to_path_buf())))
	}

	pub(crate) fn init(path: &std::path::Path) -> Result<bool, LoadDynamicError> {
		let mut inserter = Some(|| -> Result<libloading::Library, LoadDynamicError> {
			use core::cmp::Ordering;

			let (lib, absolute_path) = load_library(path)?;
			let version_string = version_string(&lib, &absolute_path)?;

			let lib_minor_version = crate::minor_version(version_string).unwrap_or(0);
			match lib_minor_version.cmp(&MINOR_VERSION) {
				Ordering::Less => {
					return Err(LoadDynamicError::new(LoadDynamicErrorKind::UnsupportedVersion, Some(absolute_path)).with_version(version_string.into()));
				}
				Ordering::Greater => crate::info!(
					"the ONNX Runtime library at `{}` is version {version_string}, which is newer than the version ort {} was designed for (1.{MINOR_VERSION}); if you run into compatibility issues, try ONNX Runtime 1.{MINOR_VERSION} or a newer version of ort",
					absolute_path.display(),
					env!("CARGO_PKG_VERSION")
				),
				Ordering::Equal => {}
			};

			crate::info!("Loaded ONNX Runtime dylib from \"{}\"; version '{version_string}'", absolute_path.display());

			Ok(lib)
		});
		G_ORT_LIB.get_or_try_init(|| (unsafe { inserter.take().unwrap_unchecked() })())?;
		Ok(inserter.is_none())
	}
}

/// Returns information about the build of ONNX Runtime used, including version, Git commit, and compile flags.
///
/// ```
/// println!("{}", ort::info());
/// // ORT Build Info: git-branch=rel-1.19.0, git-commit-id=26250ae, build type=Release, cmake cxx flags: /DWIN32 /D_WINDOWS /EHsc /Zc:__cplusplus /EHsc /wd26812 -DEIGEN_HAS_C99_MATH -DCPUINFO_SUPPORTED
/// ```
pub fn info() -> &'static str {
	let str = unsafe { ortsys![GetBuildInfoString]() };
	unsafe { CStr::from_ptr(str) }
		.to_str()
		.expect("ONNX Runtime returned build info that isn't valid UTF-8")
}

struct ApiPointer(NonNull<ort_sys::OrtApi>);
unsafe impl Send for ApiPointer {}
unsafe impl Sync for ApiPointer {}

static G_ORT_API: OnceLock<ApiPointer> = OnceLock::new();

#[cfg(all(target_family = "wasm", target_os = "unknown"))]
const NO_BACKEND_MESSAGE: &str = "`ort` was used before a backend was set. ONNX Runtime can't be linked to `wasm32-unknown-unknown` programs, so you must call `ort::set_api` with the API of a backend like `ort-web` or `ort-tract` before using any other `ort` API. See https://ort.pyke.io/backends";
#[cfg(all(feature = "alternative-backend", not(all(target_family = "wasm", target_os = "unknown"))))]
const NO_BACKEND_MESSAGE: &str = "`ort` was used before a backend was set. The `alternative-backend` Cargo feature is enabled, so `ort` isn't linked to ONNX Runtime; you must call `ort::set_api` with the API of a backend like `ort-tract` before using any other `ort` API (see https://ort.pyke.io/backends). If you meant to use ONNX Runtime, disable `alternative-backend`; use `cargo tree -e features -i ort` to find out which crate enables it.";

/// Returns a reference to the global [`ort_sys::OrtApi`] object.
///
/// ## Panics
/// May panic if:
/// - The `alternative-backend` feature is enabled and [`set_api`] was not yet called.
/// - Getting the `OrtApi` struct fails, due to `ort` loading an unsupported version of ONNX Runtime.
/// - Loading the ONNX Runtime dynamic library fails if the `load-dynamic` feature is enabled.
///
/// ## Semver note
/// `ort-sys` types like [`ort_sys::OrtApi`] are exempt from semver and may change at any time.
#[inline]
pub fn api() -> &'static ort_sys::OrtApi {
	#[cfg(any(feature = "alternative-backend", all(target_family = "wasm", target_os = "unknown")))]
	let ptr = G_ORT_API.get().expect(NO_BACKEND_MESSAGE).0;
	#[cfg(not(any(feature = "alternative-backend", all(target_family = "wasm", target_os = "unknown"))))]
	let ptr = G_ORT_API.get_or_init(setup_api).0;
	unsafe { ptr.as_ref() }
}

#[cfg(not(any(feature = "alternative-backend", all(target_family = "wasm", target_os = "unknown"))))]
#[cold]
fn setup_api() -> ApiPointer {
	#[cfg(feature = "load-dynamic")]
	let base = unsafe {
		use crate::load_dynamic::G_ORT_LIB;

		let dylib = if let Some(handle) = G_ORT_LIB.get() {
			handle
		} else {
			match std::env::var("ORT_DYLIB_PATH") {
				Ok(path) if !path.is_empty() => load_dynamic::init(path.as_ref())
					.unwrap_or_else(|e| panic!("could not load ONNX Runtime from the path in the `ORT_DYLIB_PATH` environment variable: {e}")),
				_ => load_dynamic::init(format!("{}onnxruntime{}", std::env::consts::DLL_PREFIX, std::env::consts::DLL_SUFFIX).as_ref()).unwrap_or_else(|e| {
					panic!(
						"could not find a usable ONNX Runtime library in the executable's directory or the system's library search path. The `load-dynamic` Cargo feature is enabled, so ONNX Runtime must be available at runtime; set the `ORT_DYLIB_PATH` environment variable to the path of the library, or call `ort::init_from` before using any other `ort` API (see https://ort.pyke.io/setup/linking). {e}"
					)
				})
			};
			G_ORT_LIB.get_unchecked()
		};
		let base_getter: libloading::Symbol<unsafe extern "system" fn() -> *const ort_sys::OrtApiBase> = dylib
			.get(b"OrtGetApiBase")
			.expect("the ONNX Runtime library should export `OrtGetApiBase`");
		base_getter()
	};
	#[cfg(not(feature = "load-dynamic"))]
	let base = unsafe { ort_sys::OrtGetApiBase() };

	assert!(!base.is_null(), "`OrtGetApiBase` returned a null pointer; `ort` is not using a functional ONNX Runtime library");
	let api: *const ort_sys::OrtApi = unsafe { ((*base).GetApi)(ort_sys::ORT_API_VERSION) };
	ApiPointer(NonNull::new(api.cast_mut()).unwrap_or_else(|| {
		let version = unsafe { ((*base).GetVersionString)() };
		let version = if version.is_null() {
			"<unknown>".into()
		} else {
			unsafe { CStr::from_ptr(version) }.to_string_lossy()
		};
		panic!(
			"ort {} is configured to require ONNX Runtime 1.{MINOR_VERSION} or later, but the ONNX Runtime library in use is version {version}. Use a newer library, or set `default-features = false` for `ort` in Cargo.toml and enable the `api-*` feature for your version along with any default features you still need, like `std` and `ndarray` (see https://ort.pyke.io/setup/multiversion)",
			env!("CARGO_PKG_VERSION")
		)
	}))
}

/// Sets the global [`ort_sys::OrtApi`] interface used by `ort` in order to use alternative backends, or a custom
/// loading scheme.
///
/// When using an alternative backend, this must be called before using any other `ort` API.
///
/// Returns `true` if successful, meaning this API will take effect. If an API was already set prior, it will not be
/// overridden, and this function will return `false`.
///
/// ```no_run
/// # use ort_sys::stub as ort_tract;
/// unsafe { ort::set_api(ort_tract::api()) };
/// ```
///
/// # Safety
/// `ort` trusts the given API completely; it is assumed that every function in `api` behaves exactly the same way the
/// corresponding ONNX Runtime implementation does (memory safety-wise). The APIs provided by official alternative
/// backends (`ort-tract`, `ort-candle`, `ort-web`) do, but a flawed third-party backend can seriously mess up your
/// program!
pub unsafe fn set_api(api: ort_sys::OrtApi) -> bool {
	G_ORT_API
		.try_insert_with(|| ApiPointer(unsafe { NonNull::new_unchecked(Box::leak(Box::new(api))) }))
		.is_ok()
}

/// Trait to access raw pointers from safe types which wrap unsafe [`ort_sys`] types.
pub trait AsPointer {
	/// This safe type's corresponding [`ort_sys`] type.
	///
	/// ## Semver note
	/// `ort-sys` types are exempt from semver and may change at any time.
	type Sys;

	/// Returns the underlying [`ort_sys`] type pointer this safe type wraps. The pointer is guaranteed to be non-null.
	fn ptr(&self) -> *const Self::Sys;

	/// Returns the underlying [`ort_sys`] type pointer this safe type wraps as a mutable pointer. The pointer is
	/// guaranteed to be non-null.
	fn ptr_mut(&mut self) -> *mut Self::Sys {
		self.ptr().cast_mut()
	}

	private_trait!();
}

#[doc(hidden)]
#[macro_export]
macro_rules! ortsys {
	($method:ident) => {
		($crate::api().$method)
	};
	(unsafe $method:ident($($n:expr),* $(,)?)) => {
		ortsys![@ort: unsafe $method($($n),*)]
	};
	(unsafe $method:ident($($n:expr),* $(,)?).expect($e:expr)) => {
		ortsys![@ort: unsafe $method($($n),*) as Result].expect($e)
	};
	(unsafe $method:ident($($n:expr),* $(,)?).expect($e:expr); nonNull($($check:ident),+ $(,)?)$(;)?) => {
		ortsys![unsafe $method($($n),*).expect($e)];
		ortsys![@nonNull_panic $method; $($check),+];
	};
	(unsafe $method:ident($($n:expr),* $(,)?); nonNull($($check:ident),+ $(,)?)$(;)?) => {
		let _x = ortsys![unsafe $method($($n),*)];
		ortsys![@nonNull_panic $method; $($check),+];
		_x
	};
	(unsafe $method:ident($($n:expr),* $(,)?)?) => {{
		ortsys![@ort: unsafe $method($($n),+) as Result]?;
	}};
	(unsafe $method:ident($($n:expr),* $(,)?)?; nonNull($($check:ident),+)$(;)?) => {
		ortsys![unsafe $method($($n),*)?];
		ortsys![@nonNull? $method; $($check),+];
	};

	(@nonNull_panic $method:ident; $($check:ident),+) => {
		$(
			let Some($check) = $crate::__private::core::ptr::NonNull::new($check as *mut _) else {
				$crate::util::cold();
				$crate::__private::core::panic!(concat!("ONNX Runtime API `", stringify!($method), "` unexpectedly returned a null pointer (`", stringify!($check), "`)"));
			};
		)+
	};
	(@nonNull? $method:ident; $($check:ident),+) => {
		$(
			let Some($check) = $crate::__private::core::ptr::NonNull::new($check as *mut _) else {
				$crate::util::cold();
				return Err($crate::Error::new(concat!("ONNX Runtime API `", stringify!($method), "` unexpectedly returned a null pointer (`", stringify!($check), "`)")));
			};
		)+
	};

	(@ort: unsafe $method:ident($($n:expr),*)) => {
		unsafe { ($crate::api().$method)($($n),*) }
	};
	(@ort: unsafe $method:ident($($n:expr),*) as Result) => {
		unsafe { $crate::error::Error::result_from_status(($crate::api().$method)($($n),+)) }
	};
	(@$api:ident: unsafe $method:ident($($n:expr),*)) => {
		unsafe { ($crate::api::$api().unwrap().$method)($($n),+) }
	};
	(@$api:ident: unsafe $method:ident($($n:expr),*)?) => {
		$crate::api::$api().and_then(|api| unsafe { $crate::error::Error::result_from_status((api.$method)($($n),+)) })?
	};
	(@$api:ident: unsafe $method:ident($($n:expr),*)?; nonNull($($check:ident),+)$(;)?) => {
		$crate::api::$api().and_then(|api| unsafe { $crate::error::Error::result_from_status((api.$method)($($n),+)) })?;
		ortsys![@nonNull? $method; $($check),+];
	};
	(@$api:ident: unsafe $method:ident($($n:expr),*) as Result) => {
		$crate::api::$api().and_then(|api| unsafe { $crate::error::Error::result_from_status((api.$method)($($n),+)) })
	};
}
