use alloc::{
	string::{String, ToString},
	vec::Vec
};
use core::{
	ffi::{CStr, c_char},
	ptr::{self, NonNull},
	slice
};

use crate::{
	AsPointer,
	error::Result,
	memory::Allocator,
	ortsys,
	util::{AllocatedString, run_on_drop}
};

/// Model metadata, including name & producer information.
///
/// Obtained with [`Session::metadata`](crate::session::Session::metadata).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelMetadata {
	name: String,
	description: String,
	graph_description: String,
	producer: String,
	domain: String,
	version: i64,
	custom: Vec<(String, String)>
}

impl ModelMetadata {
	pub(crate) unsafe fn from_ptr(ptr: NonNull<ort_sys::OrtModelMetadata>) -> Result<Self> {
		let allocator = Allocator::default();
		let ptr = ptr.as_ptr();

		macro_rules! read_string {
			($getter:ident) => {{
				let mut str_ptr: *mut c_char = ptr::null_mut();
				ortsys![unsafe $getter(ptr, allocator.ptr().cast_mut(), &mut str_ptr)?];
				unsafe { AllocatedString::from_ptr(str_ptr, &allocator) }?.to_string()
			}};
		}

		let mut version = 0;
		ortsys![unsafe ModelMetadataGetVersion(ptr, &mut version)?];

		Ok(Self {
			name: read_string!(ModelMetadataGetGraphName),
			description: read_string!(ModelMetadataGetDescription),
			graph_description: read_string!(ModelMetadataGetGraphDescription),
			producer: read_string!(ModelMetadataGetProducerName),
			domain: read_string!(ModelMetadataGetDomain),
			version,
			custom: unsafe { read_custom(ptr, &allocator) }?
		})
	}

	/// Returns the model name, or `None` if no name is present.
	pub fn name(&self) -> Option<&str> {
		non_empty(&self.name)
	}

	/// Returns the model description, or `None` if no description is present.
	pub fn description(&self) -> Option<&str> {
		non_empty(&self.description)
	}

	/// Returns the description of the graph, or `None` if no description is present.
	pub fn graph_description(&self) -> Option<&str> {
		non_empty(&self.graph_description)
	}

	/// Returns the model producer name, or `None` if no producer name is present.
	pub fn producer(&self) -> Option<&str> {
		non_empty(&self.producer)
	}

	/// Returns the model's domain, or `None` if no domain is present.
	pub fn domain(&self) -> Option<&str> {
		non_empty(&self.domain)
	}

	/// Returns the model version, or `None` if no version is present.
	pub fn version(&self) -> Option<i64> {
		// `kNoVersion` in ONNX Runtime
		(self.version != i64::MAX).then_some(self.version)
	}

	/// Returns the value of a custom metadata key, or `None` if the key is not present.
	pub fn custom(&self, key: impl AsRef<str>) -> Option<&str> {
		let key = key.as_ref();
		self.custom.iter().find(|(k, _)| k == key).map(|(_, v)| v.as_str())
	}

	/// Iterates over all custom metadata as `(key, value)` pairs in no particular order.
	pub fn custom_entries(&self) -> impl ExactSizeIterator<Item = (&str, &str)> + '_ {
		self.custom.iter().map(|(k, v)| (k.as_str(), v.as_str()))
	}
}

fn non_empty(value: &str) -> Option<&str> {
	// ONNX Runtime doesn't differentiate between missing & empty strings
	(!value.is_empty()).then_some(value)
}

unsafe fn read_custom(ptr: *const ort_sys::OrtModelMetadata, allocator: &Allocator) -> Result<Vec<(String, String)>> {
	let mut keys: *mut *mut c_char = ptr::null_mut();
	let mut num_keys = 0;
	ortsys![unsafe ModelMetadataGetCustomMetadataMapKeys(ptr, allocator.ptr().cast_mut(), &mut keys, &mut num_keys)?];
	if num_keys == 0 || keys.is_null() {
		return Ok(Vec::new());
	}

	let key_ptrs = unsafe { slice::from_raw_parts(keys, num_keys as usize) };
	let _guard = run_on_drop(|| unsafe {
		for key in key_ptrs {
			allocator.free(*key);
		}
		allocator.free(keys);
	});

	key_ptrs
		.iter()
		.map(|&key| {
			let mut value: *mut c_char = ptr::null_mut();
			ortsys![unsafe ModelMetadataLookupCustomMetadataMap(ptr, allocator.ptr().cast_mut(), key, &mut value)?];
			let value = unsafe { AllocatedString::from_ptr(value, allocator) }?.to_string();
			Ok((unsafe { CStr::from_ptr(key) }.to_str()?.to_string(), value))
		})
		.collect()
}

#[cfg(test)]
mod tests {
	use crate::{Result, session::Session};

	#[test]
	fn test_custom_missing_key() -> Result<()> {
		let session = Session::builder()?.commit_from_file("tests/data/upsample.onnx")?;
		assert_eq!(session.metadata()?.custom("does-not-exist"), None);
		Ok(())
	}

	#[test]
	fn test_metadata() -> Result<()> {
		let session = Session::builder()?.commit_from_file("tests/data/mul_add.onnx")?;
		let metadata = session.metadata()?;
		assert_eq!(metadata.name(), Some("mul_add"));
		assert_eq!(metadata.description(), Some("for testing"));
		assert_eq!(metadata.graph_description(), Some("multiplies & adds"));
		assert_eq!(metadata.producer(), Some("generate-models.py"));
		assert_eq!(metadata.domain(), Some("io.pyke.ort"));
		assert_eq!(metadata.version(), Some(42));
		assert_eq!(metadata.custom("author"), Some("pyke"));
		assert_eq!(metadata.custom("license"), Some("WTFPL"));
		assert_eq!(metadata.custom("bad\0key"), None);

		let mut entries = metadata.custom_entries().collect::<Vec<_>>();
		entries.sort();
		assert_eq!(entries, [("author", "pyke"), ("license", "WTFPL")]);
		Ok(())
	}

	#[test]
	fn test_empty_metadata() -> Result<()> {
		let session = Session::builder()?.commit_from_file("tests/data/upsample.onnx")?;
		let metadata = session.metadata()?;
		assert_eq!(metadata.custom_entries().len(), 0);
		assert_eq!(metadata.description(), None);
		Ok(())
	}
}
