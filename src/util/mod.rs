use alloc::{borrow::ToOwned, boxed::Box, format, string::String, vec::Vec};
use core::{
	any::Any,
	ffi::{CStr, c_char},
	mem::ManuallyDrop,
	ops::Deref,
	panic::UnwindSafe,
	ptr
};

use crate::{Result, memory::Allocator};

#[cfg(any(test, not(feature = "std")))]
mod mutex_spin;
#[cfg(any(test, feature = "std"))]
mod mutex_std;
mod once_lock;

#[cfg(not(feature = "std"))]
use mutex_spin as mutex;
#[cfg(feature = "std")]
use mutex_std as mutex;

pub(crate) mod c_enum;
mod map;
mod stack;
pub(crate) use self::{
	map::MiniMap,
	mutex::{Mutex, MutexGuard},
	once_lock::OnceLock,
	stack::*
};

/// Preloads the dynamic library at the given `path`.
///
/// Internally, some ONNX Runtime execution providers load DLLs with specific names (like `onnxruntime_providers_cuda`).
/// There is no dedicated API to configure where these libraries are loaded from; the `preload_dylib` function offers a
/// way to configure library paths without resorting to other tricks like `rpath`.
///
/// This is because most operating systems will keep a list of currently loaded dylibs in memory and fall back to
/// an already loaded dylib if its file name matches what is requested. If we explicitly load `libfoo.so` from an
/// absolute path, then any subsequent requests to load a library called `foo` will use the `libfoo.so` we already
/// loaded, instead of searching the system for a `foo` library.
///
/// See also [`crate::ep::cuda::preload_dylibs`], a helper that uses `preload_dylib` to load all required dependencies
/// of the [CUDA execution provider](crate::ep::CUDA).
///
/// ```
/// use std::env::current_exe;
///
/// // Use the DirectML DLL we ship alongside the application.
/// // This needs to come before we use any other `ort` API.
/// let application_dir = current_exe().unwrap();
/// let _ = ort::util::preload_dylib(application_dir.join("DirectML.dll"));
/// ```
#[cfg_attr(docsrs, doc(cfg(any(feature = "preload-dylibs", feature = "load-dynamic"))))]
#[cfg(all(feature = "preload-dylibs", not(all(target_family = "wasm", target_os = "unknown"))))]
pub fn preload_dylib(path: impl AsRef<std::path::Path>) -> Result<(), crate::LoadDynamicError> {
	let path = path.as_ref();
	let library = unsafe { libloading::Library::new(path) }
		.map_err(|e| crate::LoadDynamicError::new(crate::LoadDynamicErrorKind::Dlopen, Some(path.to_path_buf())).with_source(e))?;
	// Do not run `FreeLibrary` so the library remains in the loaded modules list.
	let _ = ManuallyDrop::new(library);
	Ok(())
}

/// Probes the minor version of an ONNX Runtime dylib.
///
/// Returns `None` if the library failed to load or if the major version is not `1`.
///
/// ```no_run
/// assert_eq!(ort::util::probe("libonnxruntime.so.1.26"), Some(26));
/// ```
#[cfg_attr(docsrs, doc(cfg(feature = "load-dynamic")))]
#[cfg(all(feature = "load-dynamic", not(all(target_family = "wasm", target_os = "unknown"))))]
pub fn probe<P: AsRef<std::path::Path>>(path: P) -> Option<u32> {
	use crate::load_dynamic;
	let (lib, absolute_path) = load_dynamic::load_library(path.as_ref()).ok()?;
	let version_string = load_dynamic::version_string(&lib, &absolute_path).ok()?;
	if version_string.starts_with("1.") { crate::minor_version(version_string) } else { None }
}

#[cfg(target_family = "windows")]
pub(crate) type OsCharArray = Vec<u16>;
#[cfg(not(target_family = "windows"))]
pub(crate) type OsCharArray = Vec<core::ffi::c_char>;

#[cfg(feature = "std")]
pub(crate) fn path_to_os_char(path: impl AsRef<std::path::Path>) -> OsCharArray {
	#[cfg(not(target_family = "windows"))]
	use core::ffi::c_char;
	#[cfg(target_family = "windows")]
	use std::os::windows::ffi::OsStrExt as _;

	let path = std::ffi::OsString::from(path.as_ref());
	#[cfg(target_family = "windows")]
	let path: Vec<u16> = path.encode_wide().chain(core::iter::once(0)).collect();
	#[cfg(not(target_family = "windows"))]
	let path: Vec<c_char> = path
		.as_encoded_bytes()
		.iter()
		.chain(core::iter::once(&b'\0'))
		.map(|b| *b as c_char)
		.collect();
	path
}

#[allow(unused)]
pub(crate) fn str_to_os_char(string: &str) -> OsCharArray {
	#[cfg(target_family = "windows")]
	let os_char = string.encode_utf16().chain(core::iter::once(0)).collect();
	#[cfg(not(target_family = "windows"))]
	let os_char = string
		.as_bytes()
		.iter()
		.copied()
		.chain(core::iter::once(0))
		.map(|b| b as c_char)
		.collect();
	os_char
}

#[cold]
#[inline]
#[doc(hidden)] // Used in the `ortsys!` macro, which is publicly exposed.
pub fn cold() {}

#[allow(unused)]
pub(crate) struct RunOnDrop<F: FnOnce()> {
	runner: ManuallyDrop<F>
}

impl<F: FnOnce()> Drop for RunOnDrop<F> {
	#[inline]
	fn drop(&mut self) {
		let runner = unsafe { ptr::read(&*self.runner) };
		runner()
	}
}

/// Runs the given closure at the end of the scope.
#[allow(unused)]
pub(crate) fn run_on_drop<F: FnOnce()>(f: F) -> RunOnDrop<F> {
	RunOnDrop { runner: ManuallyDrop::new(f) }
}

pub(crate) fn catch_unwind<F: FnOnce() -> R + UnwindSafe, R>(f: F) -> Result<R, Box<dyn Any + Send + 'static>> {
	#[cfg(feature = "std")]
	return std::panic::catch_unwind(f);
	#[cfg(not(feature = "std"))]
	Ok(f())
}

pub(crate) fn char_p_to_string(raw: *const c_char) -> Result<String> {
	if raw.is_null() {
		return Ok(String::new());
	}
	let c_string = unsafe { CStr::from_ptr(raw.cast_mut()).to_owned() };
	Ok(c_string.to_string_lossy().into())
}

/// A string allocated by an ONNX Runtime [`Allocator`].
pub(crate) struct AllocatedString<'a, 'p> {
	data: &'p str,
	allocator: &'a Allocator
}

static EMPTY_DANGLING: &str = "";

impl<'a, 'p> AllocatedString<'a, 'p> {
	pub unsafe fn from_ptr(ptr: *const c_char, allocator: &'a Allocator) -> Result<Self> {
		if ptr.is_null() {
			// string slices cannot have null pointers, so we use an empty string instead
			// (as a static so we can differentiate between allocated but zero-length and null pointer/non-allocated)
			return Ok(Self { data: EMPTY_DANGLING, allocator });
		}

		let c_string = unsafe { CStr::from_ptr(ptr.cast_mut()) };
		match c_string.to_str() {
			Ok(data) => Ok(Self { data, allocator }),
			Err(e) => {
				unsafe { allocator.free(ptr.cast_mut()) };
				Err(crate::Error::new(format!("ONNX Runtime returned a string that isn't valid UTF-8: {e}")))
			}
		}
	}
}

impl<'p> Deref for AllocatedString<'_, 'p> {
	type Target = str;
	fn deref(&self) -> &Self::Target {
		self.data
	}
}

impl<'a, 'p> Drop for AllocatedString<'a, 'p> {
	fn drop(&mut self) {
		let ptr = self.data.as_ptr();
		// strings originally created from null pointers don't need freeing since nothing was allocated
		if !ptr::eq(ptr, EMPTY_DANGLING.as_ptr()) {
			unsafe { self.allocator.free(ptr.cast_mut()) };
		}
	}
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
	use alloc::{ffi::CString, format};
	use core::{
		ffi::{CStr, c_char},
		ptr
	};

	use super::{AllocatedString, MiniMap, char_p_to_string, run_on_drop, with_cstr, with_cstr_ptr_array};
	use crate::{Result, memory::Allocator};

	#[test]
	fn test_run_on_drop() {
		let mut x = 0;
		{
			let _d = run_on_drop(|| {
				x = 42;
			});
		}
		assert_eq!(x, 42);
	}

	#[test]
	fn test_with_cstr() {
		let normal_str = "hello world";
		with_cstr(normal_str.as_bytes(), &|s| {
			assert_eq!(s.to_string_lossy(), normal_str);
			Ok(())
		})
		.unwrap();

		let longer_str = "HyperSuperUltraLongInputNameLikeAReallyLongNameSoLongInFactThatItDoesntFitOnTheStackAsSpecifiedInTheSTACK_CSTR_ARRAY_MAX_TOTAL_ConstantDefinedInUtilDotRsThisStringIsSoLongThatImStartingToRunOutOfThingsToSaySoIllJustPutZeros000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000hi0000000000000000000000000000000000000000000000000000000000000000000000000000000";
		with_cstr(longer_str.as_bytes(), &|s| {
			assert_eq!(s.to_string_lossy(), longer_str);
			Ok(())
		})
		.unwrap();
	}

	#[test]
	fn test_with_cstr_arr() {
		let normal_str = "hello world";
		let few_normal_strs = vec![normal_str; 4];
		with_cstr_ptr_array(&few_normal_strs, &mut |arr| {
			for &mut ptr in arr {
				let cstr = unsafe { CStr::from_ptr(ptr) };
				assert_eq!(cstr.to_string_lossy(), normal_str);
			}
			Ok(())
		})
		.unwrap();

		let many_normal_strs = vec![normal_str; 1000];
		with_cstr_ptr_array(&many_normal_strs, &mut |arr| {
			for &mut ptr in arr {
				let cstr = unsafe { CStr::from_ptr(ptr) };
				assert_eq!(cstr.to_string_lossy(), normal_str);
			}
			Ok(())
		})
		.unwrap();

		let longer_str = "HyperSuperUltraLongInputNameLikeAReallyLongNameSoLongInFactThatItDoesntFitOnTheStackAsSpecifiedInTheSTACK_CSTR_ARRAY_MAX_TOTAL_ConstantDefinedInUtilDotRsThisStringIsSoLongThatImStartingToRunOutOfThingsToSaySoIllJustPutZeros000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000hi0000000000000000000000000000000000000000000000000000000000000000000000000000000";
		let mut mixed_strs = vec![normal_str; 3];
		mixed_strs[1] = longer_str;
		with_cstr_ptr_array(&mixed_strs, &mut |arr| {
			for (i, &ptr) in arr.iter().enumerate() {
				let cstr = unsafe { CStr::from_ptr(ptr) };
				if i != 1 {
					assert_eq!(cstr.to_string_lossy(), normal_str);
				} else {
					assert_eq!(cstr.to_string_lossy(), longer_str);
				}
			}
			Ok(())
		})
		.unwrap();

		let many_longer_strs = vec![longer_str; 200];
		with_cstr_ptr_array(&many_longer_strs, &mut |arr| {
			for &mut ptr in arr {
				let cstr = unsafe { CStr::from_ptr(ptr) };
				assert_eq!(cstr.to_string_lossy(), longer_str);
			}
			Ok(())
		})
		.unwrap();
	}

	#[test]
	fn test_with_cstr_arr_nul() {
		let long = "x".repeat(2000);
		for strs in [vec!["a", "b\0c"], vec!["\0"], vec![&long, "b\0c"], vec!["b\0c", &long]] {
			let err = with_cstr_ptr_array(&strs, &mut |_| Ok(())).unwrap_err();
			assert!(err.message().contains("can't contain NUL"), "{err}");
		}
		with_cstr_ptr_array(&["", "b"], &mut |arr| {
			assert_eq!(unsafe { CStr::from_ptr(arr[0]) }, c"");
			assert_eq!(unsafe { CStr::from_ptr(arr[1]) }, c"b");
			Ok(())
		})
		.unwrap();
	}

	#[test]
	fn test_mini_map() {
		let mut map = MiniMap::<&'static str, u32>::new();
		map.insert("meaning", 42);
		assert_eq!(map.get("meaning"), Some(&42));
		assert_eq!(map.get("nothing"), None);

		for (k, v) in map.iter() {
			assert_eq!(*k, "meaning");
			assert_eq!(*v, 42);
		}

		map.insert("meaning", 24);
		map.insert("other", 21);
		assert_eq!(map.get("meaning"), Some(&24));
		assert_eq!(map.get("other"), Some(&21));
		assert_eq!(map.len(), 2);

		assert_eq!(map.drain().next(), Some(("meaning", 24)));
		assert_eq!(map.len(), 0);
	}

	#[test]
	fn test_mini_map_entries() {
		let mut map = MiniMap::<&'static str, u32>::default();
		assert_eq!(*map.get_or_insert_with("a", || 1), 1);
		*map.get_or_insert_with("a", || unreachable!()) += 10;
		assert_eq!(map.get("a"), Some(&11));

		*map.get_mut("a").expect("") += 1;
		assert_eq!(map.get_mut("b"), None);
		assert_eq!(format!("{map:?}"), r#"{"a": 12}"#);
		assert_eq!(map.clone(), map);
	}

	#[test]
	fn test_char_p_to_string() {
		let s = CString::new("foo").unwrap_or_else(|_| unreachable!());
		let ptr = s.as_c_str().as_ptr();
		assert_eq!("foo", char_p_to_string(ptr).expect("failed to convert string"));

		assert_eq!(char_p_to_string(ptr::null()).expect("null should convert to an empty string"), "");

		let s = CString::new(vec![b'a', 0xff, b'b']).unwrap_or_else(|_| unreachable!());
		assert_eq!(char_p_to_string(s.as_ptr()).expect("failed to convert string"), "a\u{fffd}b");
	}

	#[test]
	fn test_allocated_string() -> Result<()> {
		let allocator = Allocator::default();
		let alloc_str = |bytes: &[u8]| -> Result<*mut c_char> {
			let block = allocator.alloc::<u8>(bytes.len() + 1)?;
			let ptr = block.into_raw().cast::<u8>();
			unsafe {
				ptr::copy_nonoverlapping(bytes.as_ptr(), ptr, bytes.len());
				*ptr.add(bytes.len()) = 0;
			}
			Ok(ptr.cast())
		};

		let s = unsafe { AllocatedString::from_ptr(alloc_str(b"hello")?, &allocator) }?;
		assert_eq!(&*s, "hello");
		drop(s);

		let s = unsafe { AllocatedString::from_ptr(ptr::null(), &allocator) }?;
		assert_eq!(&*s, "");
		drop(s);

		assert!(unsafe { AllocatedString::from_ptr(alloc_str(&[0xff, 0xfe])?, &allocator) }.is_err());
		Ok(())
	}
}
