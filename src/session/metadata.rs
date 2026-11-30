use alloc::{
	string::{String, ToString},
	vec::Vec
};
use core::{
	ffi::c_char,
	marker::PhantomData,
	ptr::{self, NonNull},
	slice
};

use crate::{
	AsPointer,
	error::Result,
	memory::Allocator,
	ortsys,
	util::{AllocatedString, char_p_to_string, with_cstr}
};

/// Container for model metadata, including name & producer information.
pub struct ModelMetadata<'s> {
	ptr: NonNull<ort_sys::OrtModelMetadata>,
	allocator: Allocator,
	_p: PhantomData<&'s ()>
}

impl ModelMetadata<'_> {
	pub(crate) unsafe fn new(ptr: NonNull<ort_sys::OrtModelMetadata>) -> Self {
		crate::logging::create!(ModelMetadata, ptr);
		ModelMetadata {
			ptr,
			allocator: Allocator::default(),
			_p: PhantomData
		}
	}

	/// Gets the model description, or `None` if no description is present.
	pub fn description(&self) -> Option<String> {
		let mut str_bytes: *mut c_char = ptr::null_mut();
		ortsys![@ort: unsafe ModelMetadataGetDescription(self.ptr.as_ptr(), self.allocator.ptr().cast_mut(), &mut str_bytes) as Result].ok()?;
		unsafe { AllocatedString::from_ptr(str_bytes, &self.allocator) }
			.ok()
			.map(|s| s.to_string())
	}

	/// Gets the description of the graph.
	pub fn graph_description(&self) -> Option<String> {
		let mut str_bytes: *mut c_char = ptr::null_mut();
		ortsys![@ort: unsafe ModelMetadataGetGraphDescription(self.ptr.as_ptr(), self.allocator.ptr().cast_mut(), &mut str_bytes) as Result].ok()?;
		unsafe { AllocatedString::from_ptr(str_bytes, &self.allocator) }
			.ok()
			.map(|s| s.to_string())
	}

	/// Gets the model producer name, or `None` if no producer name is present.
	pub fn producer(&self) -> Option<String> {
		let mut str_bytes: *mut c_char = ptr::null_mut();
		ortsys![@ort: unsafe ModelMetadataGetProducerName(self.ptr.as_ptr(), self.allocator.ptr().cast_mut(), &mut str_bytes) as Result].ok()?;
		unsafe { AllocatedString::from_ptr(str_bytes, &self.allocator) }
			.ok()
			.map(|s| s.to_string())
	}

	/// Gets the model name, or `None` if no name is present.
	pub fn name(&self) -> Option<String> {
		let mut str_bytes: *mut c_char = ptr::null_mut();
		ortsys![@ort: unsafe ModelMetadataGetGraphName(self.ptr.as_ptr(), self.allocator.ptr().cast_mut(), &mut str_bytes) as Result].ok()?;
		unsafe { AllocatedString::from_ptr(str_bytes, &self.allocator) }
			.ok()
			.map(|s| s.to_string())
	}

	/// Returns the model's domain, or `None` if no domain is present.
	pub fn domain(&self) -> Option<String> {
		let mut str_bytes: *mut c_char = ptr::null_mut();
		ortsys![@ort: unsafe ModelMetadataGetDomain(self.ptr.as_ptr(), self.allocator.ptr().cast_mut(), &mut str_bytes) as Result].ok()?;
		unsafe { AllocatedString::from_ptr(str_bytes, &self.allocator) }
			.ok()
			.map(|s| s.to_string())
	}

	/// Gets the model version, or `None` if no version is present.
	pub fn version(&self) -> Option<i64> {
		let mut ver = 0i64;
		ortsys![@ort: unsafe ModelMetadataGetVersion(self.ptr.as_ptr(), &mut ver) as Result].ok()?;
		Some(ver)
	}

	/// Fetch the value of a custom metadata key. Returns `None` if the key is not found.
	pub fn custom(&self, key: &str) -> Option<String> {
		let str_bytes = with_cstr(key.as_bytes(), &|key| {
			let mut str_bytes: *mut c_char = ptr::null_mut();
			ortsys![unsafe ModelMetadataLookupCustomMetadataMap(self.ptr.as_ptr(), self.allocator.ptr().cast_mut(), key.as_ptr(), &mut str_bytes)?];
			Ok(str_bytes)
		})
		.ok()?;
		// ONNX Runtime returns a null pointer when the key doesn't exist.
		if str_bytes.is_null() {
			return None;
		}
		unsafe { AllocatedString::from_ptr(str_bytes, &self.allocator) }
			.ok()
			.map(|s| s.to_string())
	}

	pub fn custom_keys(&self) -> Result<Vec<String>> {
		let mut keys: *mut *mut c_char = ptr::null_mut();
		let mut key_len = 0;
		ortsys![unsafe ModelMetadataGetCustomMetadataMapKeys(self.ptr.as_ptr(), self.allocator.ptr().cast_mut(), &mut keys, &mut key_len)?];
		if key_len != 0 && !keys.is_null() {
			let res = unsafe { slice::from_raw_parts(keys, key_len as usize) }
				.iter()
				.map(|c| {
					let res = char_p_to_string(*c);
					unsafe { self.allocator.free(*c) };
					res
				})
				.collect();
			unsafe { self.allocator.free(keys) };
			res
		} else {
			Ok(Vec::new())
		}
	}
}

impl AsPointer for ModelMetadata<'_> {
	type Sys = ort_sys::OrtModelMetadata;

	fn ptr(&self) -> *const Self::Sys {
		self.ptr.as_ptr()
	}
}

impl Drop for ModelMetadata<'_> {
	fn drop(&mut self) {
		ortsys![unsafe ReleaseModelMetadata(self.ptr.as_ptr())];
		crate::logging::drop!(ModelMetadata, self.ptr);
	}
}

#[cfg(test)]
mod tests {
	use crate::{Result, session::Session, test_util::test_env};

	#[test]
	fn test_custom_missing_key() -> Result<()> {
		let session = Session::builder(test_env())?.commit_from_file("tests/data/upsample.onnx")?;
		assert_eq!(session.metadata()?.custom("does-not-exist"), None);
		Ok(())
	}

	#[test]
	fn test_metadata() -> Result<()> {
		let session = Session::builder(test_env())?.commit_from_file("tests/data/mul_add.onnx")?;
		let metadata = session.metadata()?;
		assert_eq!(metadata.name().as_deref(), Some("mul_add"));
		assert_eq!(metadata.description().as_deref(), Some("for testing"));
		assert_eq!(metadata.graph_description().as_deref(), Some("multiplies & adds"));
		assert_eq!(metadata.producer().as_deref(), Some("generate-models.py"));
		assert_eq!(metadata.domain().as_deref(), Some("io.pyke.ort"));
		assert_eq!(metadata.version(), Some(42));
		assert_eq!(metadata.custom("author").as_deref(), Some("pyke"));
		assert_eq!(metadata.custom("license").as_deref(), Some("WTFPL"));
		assert_eq!(metadata.custom("bad\0key"), None);

		let mut keys = metadata.custom_keys()?;
		keys.sort();
		assert_eq!(keys, ["author", "license"]);
		Ok(())
	}

	#[test]
	fn test_empty_metadata() -> Result<()> {
		let session = Session::builder(test_env())?.commit_from_file("tests/data/upsample.onnx")?;
		let metadata = session.metadata()?;
		assert!(metadata.custom_keys()?.is_empty());
		assert_eq!(metadata.description().as_deref(), Some(""));
		Ok(())
	}
}
