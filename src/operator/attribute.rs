use alloc::{ffi::CString, format, string::String, vec, vec::Vec};
use core::{
	any::type_name,
	ffi::c_char,
	ptr::{self, NonNull}
};

use crate::{
	AsPointer, Error, ErrorCode, Result,
	memory::Allocator,
	ortsys,
	util::{with_cstr, with_cstr_ptr_array},
	value::{DefiniteTensorValueTypeMarker, DowncastableTarget, DynValue, Value}
};

#[derive(Debug)]
#[repr(transparent)] // required for `editor::Node::new`
pub struct Attribute(NonNull<ort_sys::OrtOpAttr>);

impl Attribute {
	pub fn new(name: impl AsRef<str>, value: impl ToAttribute) -> Result<Self> {
		with_cstr(name.as_ref().as_bytes(), &|name| {
			let ptr = unsafe { value.to_attribute(name.as_ptr()) }?;
			crate::logging::create!(Attribute, ptr);
			Ok(Self(ptr))
		})
	}
}

impl Drop for Attribute {
	fn drop(&mut self) {
		ortsys![unsafe ReleaseOpAttr(self.0.as_ptr())];
		crate::logging::drop!(Attribute, self.0);
	}
}

impl AsPointer for Attribute {
	type Sys = ort_sys::OrtOpAttr;
	fn ptr(&self) -> *const Self::Sys {
		self.0.as_ptr()
	}
	private_impl!();
}

#[diagnostic::on_unimplemented(
	message = "operator attributes can't be read as `{Self}` in a kernel",
	label = "not an attribute type",
	note = "ONNX attributes are read as `f32`, `i64`, `String`, `Vec<f32>`, `Vec<i64>`, `Vec<String>` (with the `api-25` feature), or `Tensor<T>`",
	note = "for any other type, read one of those and convert it: an integer or boolean is always stored as `i64`, and a float as `f32`"
)]
pub trait FromKernelContext {
	/// Reads the value of the attribute from an [`ort_sys::OrtKernelInfo`] given its C name.
	#[doc(hidden)]
	unsafe fn from_info(info: *mut ort_sys::OrtKernelInfo, name: *const ort_sys::c_char) -> Result<Self>
	where
		Self: Sized;

	private_trait!();
}

#[diagnostic::on_unimplemented(
	message = "operator attributes can't be read as `{Self}` during shape inference",
	label = "not an attribute type supported by `ShapeInferenceContext::attr`",
	note = "during shape inference, attributes are read as `f32`, `i64`, `String`, `Vec<f32>`, `Vec<i64>`, or `Vec<String>`",
	note = "for any other type, read one of these and convert it: an integer or boolean is always stored as `i64`, and a float as `f32`",
	note = "tensor attributes can only be read in `Operator::create_kernel`, using `KernelContext::attr`"
)]
pub trait FromOpAttr {
	#[doc(hidden)]
	fn attr_type() -> ort_sys::OrtOpAttrType;

	/// Reads the value of the attribute via [`ort_sys::OrtApi::ReadOpAttr`] using the known `len`gth of the value.
	#[doc(hidden)]
	unsafe fn from_op_attr(attr: *const ort_sys::OrtOpAttr, len: usize) -> Result<Self>
	where
		Self: Sized;

	private_trait!();
}

#[diagnostic::on_unimplemented(
	message = "`{Self}` can't be used as the value of an operator attribute",
	label = "not a supported attribute type",
	note = "ONNX attributes are created from `f32`, `i64`, `&str`, `String`, or a `Vec` or slice of `f32`, `i64`, `String`, or `&str`",
	note = "convert other types first: arrays with `.to_vec()`, `f64` with `as f32`, and `bool` & other integers with `as i64`"
)]
pub trait ToAttribute {
	#[doc(hidden)]
	unsafe fn to_attribute(&self, name: *const ort_sys::c_char) -> Result<NonNull<ort_sys::OrtOpAttr>>
	where
		Self: Sized;

	private_trait!();
}

#[cold]
pub(super) fn read_error<T>(name: &str, err: Error) -> Error {
	Error::new_with_code(err.code(), format!("Failed to read operator attribute `{}` as `{}`: {err}", name.escape_debug(), type_name::<T>()))
}

impl FromKernelContext for f32 {
	unsafe fn from_info(info: *mut ort_sys::OrtKernelInfo, name: *const ort_sys::c_char) -> Result<Self>
	where
		Self: Sized
	{
		let mut value = Self::default();
		ortsys![unsafe KernelInfoGetAttribute_float(info, name, &mut value)?];
		Ok(value)
	}

	private_impl!();
}

impl FromOpAttr for f32 {
	fn attr_type() -> ort_sys::OrtOpAttrType {
		ort_sys::OrtOpAttrType::ORT_OP_ATTR_FLOAT
	}

	unsafe fn from_op_attr(attr: *const ort_sys::OrtOpAttr, mut len: usize) -> Result<Self>
	where
		Self: Sized
	{
		let mut out = 0.0_f32;
		ortsys![unsafe ReadOpAttr(attr, ort_sys::OrtOpAttrType::ORT_OP_ATTR_FLOAT, (&mut out as *mut f32).cast(), size_of::<f32>(), &mut len)?];
		debug_assert_eq!(len, size_of::<f32>(), "float attribute is smaller/larger than expected");
		Ok(out)
	}

	private_impl!();
}

impl ToAttribute for f32 {
	unsafe fn to_attribute(&self, name: *const ort_sys::c_char) -> Result<NonNull<ort_sys::OrtOpAttr>>
	where
		Self: Sized
	{
		let mut out = ptr::null_mut();
		ortsys![
			unsafe CreateOpAttr(
				name,
				(self as *const f32).cast(),
				1,
				ort_sys::OrtOpAttrType::ORT_OP_ATTR_FLOAT,
				&mut out
			)?;
			nonNull(out)
		];
		Ok(out)
	}

	private_impl!();
}

impl FromKernelContext for i64 {
	unsafe fn from_info(info: *mut ort_sys::OrtKernelInfo, name: *const ort_sys::c_char) -> Result<Self>
	where
		Self: Sized
	{
		let mut value = Self::default();
		ortsys![unsafe KernelInfoGetAttribute_int64(info, name, &mut value)?];
		Ok(value)
	}

	private_impl!();
}

impl FromOpAttr for i64 {
	fn attr_type() -> ort_sys::OrtOpAttrType {
		ort_sys::OrtOpAttrType::ORT_OP_ATTR_INT
	}

	unsafe fn from_op_attr(attr: *const ort_sys::OrtOpAttr, mut len: usize) -> Result<Self>
	where
		Self: Sized
	{
		let mut out = 0_i64;
		ortsys![unsafe ReadOpAttr(attr, ort_sys::OrtOpAttrType::ORT_OP_ATTR_INT, (&mut out as *mut i64).cast(), size_of::<i64>(), &mut len)?];
		debug_assert_eq!(len, size_of::<i64>(), "int attribute is smaller/larger than expected");
		Ok(out)
	}

	private_impl!();
}

impl ToAttribute for i64 {
	unsafe fn to_attribute(&self, name: *const ort_sys::c_char) -> Result<NonNull<ort_sys::OrtOpAttr>>
	where
		Self: Sized
	{
		let mut out = ptr::null_mut();
		ortsys![
			unsafe CreateOpAttr(
				name,
				(self as *const i64).cast(),
				1,
				ort_sys::OrtOpAttrType::ORT_OP_ATTR_INT,
				&mut out
			)?;
			nonNull(out)
		];
		Ok(out)
	}

	private_impl!();
}

impl FromKernelContext for String {
	unsafe fn from_info(info: *mut ort_sys::OrtKernelInfo, name: *const ort_sys::c_char) -> Result<Self>
	where
		Self: Sized
	{
		let mut size = 0;
		ortsys![unsafe KernelInfoGetAttribute_string(info, name, ptr::null_mut(), &mut size)?];
		let mut out = vec![0u8; size];
		ortsys![unsafe KernelInfoGetAttribute_string(info, name, out.as_mut_ptr().cast::<c_char>(), &mut size)?];

		let string = CString::from_vec_with_nul(out)?;
		Ok(string.into_string()?)
	}

	private_impl!();
}

impl FromOpAttr for String {
	fn attr_type() -> ort_sys::OrtOpAttrType {
		ort_sys::OrtOpAttrType::ORT_OP_ATTR_STRING
	}

	unsafe fn from_op_attr(attr: *const ort_sys::OrtOpAttr, mut len: usize) -> Result<Self>
	where
		Self: Sized
	{
		let mut out = vec![0_u8; len + 1];
		ortsys![unsafe ReadOpAttr(attr, ort_sys::OrtOpAttrType::ORT_OP_ATTR_STRING, out.as_mut_ptr().cast(), len + 1, &mut len)?];
		debug_assert_eq!(out.len(), len + 1, "string attribute is smaller/larger than expected");
		CString::from_vec_with_nul(out)
			.map_err(|_| Error::new("the string contains a NUL byte"))
			.and_then(|f| f.into_string().map_err(|_| Error::new("the string is not valid UTF-8")))
	}

	private_impl!();
}

impl ToAttribute for &str {
	unsafe fn to_attribute(&self, name: *const ort_sys::c_char) -> Result<NonNull<ort_sys::OrtOpAttr>>
	where
		Self: Sized
	{
		// ONNX Runtime reads exactly `len` bytes, so no null terminator is needed.
		let mut out = ptr::null_mut();
		ortsys![
			unsafe CreateOpAttr(
				name,
				self.as_ptr().cast(),
				self.len() as _,
				ort_sys::OrtOpAttrType::ORT_OP_ATTR_STRING,
				&mut out
			)?;
			nonNull(out)
		];
		Ok(out)
	}

	private_impl!();
}

impl ToAttribute for String {
	unsafe fn to_attribute(&self, name: *const ort_sys::c_char) -> Result<NonNull<ort_sys::OrtOpAttr>>
	where
		Self: Sized
	{
		unsafe { <&str as ToAttribute>::to_attribute(&&**self, name) }
	}

	private_impl!();
}

impl FromKernelContext for Vec<f32> {
	unsafe fn from_info(info: *mut ort_sys::OrtKernelInfo, name: *const ort_sys::c_char) -> Result<Self>
	where
		Self: Sized
	{
		let mut size = 0;
		ortsys![unsafe KernelInfoGetAttributeArray_float(info, name, ptr::null_mut(), &mut size)?];
		let mut out = vec![0f32; size];
		ortsys![unsafe KernelInfoGetAttributeArray_float(info, name, out.as_mut_ptr(), &mut size)?];
		Ok(out)
	}

	private_impl!();
}

impl FromOpAttr for Vec<f32> {
	fn attr_type() -> ort_sys::OrtOpAttrType {
		ort_sys::OrtOpAttrType::ORT_OP_ATTR_FLOATS
	}

	unsafe fn from_op_attr(attr: *const ort_sys::OrtOpAttr, mut len: usize) -> Result<Self>
	where
		Self: Sized
	{
		let num_els = len / size_of::<f32>();
		let mut out = vec![0.0_f32; num_els];
		ortsys![unsafe ReadOpAttr(attr, ort_sys::OrtOpAttrType::ORT_OP_ATTR_FLOATS, out.as_mut_ptr().cast(), len, &mut len)?];
		debug_assert_eq!(out.len(), num_els, "float array attribute is smaller/larger than expected");
		Ok(out)
	}

	private_impl!();
}

impl ToAttribute for &[f32] {
	unsafe fn to_attribute(&self, name: *const ort_sys::c_char) -> Result<NonNull<ort_sys::OrtOpAttr>>
	where
		Self: Sized
	{
		let mut out = ptr::null_mut();
		ortsys![
			unsafe CreateOpAttr(
				name,
				self.as_ptr().cast(),
				self.len() as _,
				ort_sys::OrtOpAttrType::ORT_OP_ATTR_FLOATS,
				&mut out
			)?;
			nonNull(out)
		];
		Ok(out)
	}

	private_impl!();
}

impl ToAttribute for Vec<f32> {
	unsafe fn to_attribute(&self, name: *const ort_sys::c_char) -> Result<NonNull<ort_sys::OrtOpAttr>>
	where
		Self: Sized
	{
		unsafe { self.as_slice().to_attribute(name) }
	}

	private_impl!();
}

impl FromKernelContext for Vec<i64> {
	unsafe fn from_info(info: *mut ort_sys::OrtKernelInfo, name: *const ort_sys::c_char) -> Result<Self>
	where
		Self: Sized
	{
		let mut size = 0;
		ortsys![unsafe KernelInfoGetAttributeArray_int64(info, name, ptr::null_mut(), &mut size)?];
		let mut out = vec![0i64; size];
		ortsys![unsafe KernelInfoGetAttributeArray_int64(info, name, out.as_mut_ptr(), &mut size)?];
		Ok(out)
	}

	private_impl!();
}

impl FromOpAttr for Vec<i64> {
	fn attr_type() -> ort_sys::OrtOpAttrType {
		ort_sys::OrtOpAttrType::ORT_OP_ATTR_INTS
	}

	unsafe fn from_op_attr(attr: *const ort_sys::OrtOpAttr, mut len: usize) -> Result<Self>
	where
		Self: Sized
	{
		let num_els = len / size_of::<i64>();
		let mut out = vec![0_i64; num_els];
		ortsys![unsafe ReadOpAttr(attr, ort_sys::OrtOpAttrType::ORT_OP_ATTR_INTS, out.as_mut_ptr().cast(), len, &mut len)?];
		debug_assert_eq!(out.len(), num_els, "int array attribute is smaller/larger than expected");
		Ok(out)
	}

	private_impl!();
}

impl ToAttribute for &[i64] {
	unsafe fn to_attribute(&self, name: *const ort_sys::c_char) -> Result<NonNull<ort_sys::OrtOpAttr>>
	where
		Self: Sized
	{
		let mut out = ptr::null_mut();
		ortsys![
			unsafe CreateOpAttr(
				name,
				self.as_ptr().cast(),
				self.len() as _,
				ort_sys::OrtOpAttrType::ORT_OP_ATTR_INTS,
				&mut out
			)?;
			nonNull(out)
		];
		Ok(out)
	}

	private_impl!();
}

impl ToAttribute for Vec<i64> {
	unsafe fn to_attribute(&self, name: *const ort_sys::c_char) -> Result<NonNull<ort_sys::OrtOpAttr>>
	where
		Self: Sized
	{
		unsafe { self.as_slice().to_attribute(name) }
	}

	private_impl!();
}

impl ToAttribute for &[String] {
	unsafe fn to_attribute(&self, name: *const ort_sys::c_char) -> Result<NonNull<ort_sys::OrtOpAttr>>
	where
		Self: Sized
	{
		with_cstr_ptr_array(self, &mut |strings| {
			let mut out = ptr::null_mut();
			ortsys![
				unsafe CreateOpAttr(
					name,
					strings.as_ptr().cast(),
					strings.len() as _,
					ort_sys::OrtOpAttrType::ORT_OP_ATTR_STRINGS,
					&mut out
				)?;
				nonNull(out)
			];
			Ok(out)
		})
	}

	private_impl!();
}

impl ToAttribute for &[&str] {
	unsafe fn to_attribute(&self, name: *const ort_sys::c_char) -> Result<NonNull<ort_sys::OrtOpAttr>>
	where
		Self: Sized
	{
		with_cstr_ptr_array(self, &mut |strings| {
			let mut out = ptr::null_mut();
			ortsys![
				unsafe CreateOpAttr(
					name,
					strings.as_ptr().cast(),
					strings.len() as _,
					ort_sys::OrtOpAttrType::ORT_OP_ATTR_STRINGS,
					&mut out
				)?;
				nonNull(out)
			];
			Ok(out)
		})
	}

	private_impl!();
}

impl ToAttribute for Vec<String> {
	unsafe fn to_attribute(&self, name: *const ort_sys::c_char) -> Result<NonNull<ort_sys::OrtOpAttr>>
	where
		Self: Sized
	{
		unsafe { self.as_slice().to_attribute(name) }
	}

	private_impl!();
}

impl ToAttribute for Vec<&str> {
	unsafe fn to_attribute(&self, name: *const ort_sys::c_char) -> Result<NonNull<ort_sys::OrtOpAttr>>
	where
		Self: Sized
	{
		unsafe { self.as_slice().to_attribute(name) }
	}

	private_impl!();
}

#[cfg(feature = "api-25")]
#[cfg_attr(docsrs, doc(cfg(feature = "api-25")))]
impl FromKernelContext for Vec<String> {
	unsafe fn from_info(info: *mut ort_sys::OrtKernelInfo, name: *const ort_sys::c_char) -> Result<Self>
	where
		Self: Sized
	{
		let mut allocator = Allocator::default();
		let mut size = 0;
		let mut out = ptr::null_mut();

		// double call is required...
		ortsys![unsafe KernelInfoGetAttributeArray_string(info, name, allocator.ptr_mut(), &mut out, &mut size)?; nonNull(out)];

		let strings = unsafe { core::slice::from_raw_parts(out.as_ptr(), size) };
		let _guard = crate::util::run_on_drop(|| unsafe {
			for string in strings {
				allocator.free::<c_char>(*string);
			}

			allocator.free(out.as_ptr());
		});

		Ok(strings
			.iter()
			.map(|p| unsafe { core::ffi::CStr::from_ptr(*p as *mut _) })
			.map(|r| r.to_str().map(String::from))
			.collect::<Result<Vec<String>, core::str::Utf8Error>>()?)
	}

	private_impl!();
}

impl FromOpAttr for Vec<String> {
	fn attr_type() -> ort_sys::OrtOpAttrType {
		ort_sys::OrtOpAttrType::ORT_OP_ATTR_STRINGS
	}

	unsafe fn from_op_attr(attr: *const ort_sys::OrtOpAttr, mut len: usize) -> Result<Self>
	where
		Self: Sized
	{
		let mut buf = vec![0_u8; len];
		ortsys![unsafe ReadOpAttr(attr, ort_sys::OrtOpAttrType::ORT_OP_ATTR_STRINGS, buf.as_mut_ptr().cast(), len, &mut len)?];
		debug_assert_eq!(buf.len(), len, "string array attribute is smaller/larger than expected");
		buf.split(|b| *b == 0)
			.filter(|s| !s.is_empty())
			.map(|s| String::from_utf8(s.to_vec()).map_err(|_| Error::new_with_code(ErrorCode::RuntimeException, "a string in the list is not valid UTF-8")))
			.collect::<Result<_>>()
	}

	private_impl!();
}

impl<T: DowncastableTarget + DefiniteTensorValueTypeMarker> FromKernelContext for Value<T> {
	unsafe fn from_info(info: *mut ort_sys::OrtKernelInfo, name: *const ort_sys::c_char) -> Result<Self>
	where
		Self: Sized
	{
		// probably no need to make this customizable, it must be CPU-accessible anyway
		let allocator = Allocator::default();

		let mut value_ptr: *mut ort_sys::OrtValue = ptr::null_mut();
		ortsys![unsafe KernelInfoGetAttribute_tensor(info, name, allocator.ptr().cast_mut(), &mut value_ptr)?; nonNull(value_ptr)];
		unsafe { DynValue::from_ptr(value_ptr, Some(&allocator)) }.downcast()
	}

	private_impl!();
}

#[cfg(test)]
mod tests {
	use alloc::string::{String, ToString};
	use core::ptr;

	use super::{Attribute, FromOpAttr};
	use crate::{Result, ortsys};

	fn read<T: FromOpAttr>(attr: &Attribute) -> Result<T> {
		let mut len = 0;
		let _ = ortsys![@ort: unsafe ReadOpAttr(attr.0.as_ptr(), T::attr_type(), ptr::null_mut(), 0, &mut len) as Result];
		unsafe { T::from_op_attr(attr.0.as_ptr(), len) }
	}

	#[test]
	fn test_scalar_attributes() -> Result<()> {
		assert_eq!(read::<f32>(&Attribute::new("alpha", 0.25_f32)?)?, 0.25);
		assert_eq!(read::<i64>(&Attribute::new("axis", -3_i64)?)?, -3);
		assert_eq!(read::<String>(&Attribute::new("mode", "linear".to_string())?)?, "linear");
		assert_eq!(read::<String>(&Attribute::new("empty", String::new())?)?, "");
		Ok(())
	}

	#[test]
	fn test_array_attributes() -> Result<()> {
		assert_eq!(read::<Vec<f32>>(&Attribute::new("scales", vec![1.0_f32, 2.0, 0.5])?)?, [1.0, 2.0, 0.5]);
		assert_eq!(read::<Vec<f32>>(&Attribute::new("scales", [4.0_f32].as_slice())?)?, [4.0]);
		assert_eq!(read::<Vec<i64>>(&Attribute::new("pads", vec![0_i64, 1, 2, 3])?)?, [0, 1, 2, 3]);
		assert_eq!(read::<Vec<i64>>(&Attribute::new("pads", [-1_i64, i64::MAX].as_slice())?)?, [-1, i64::MAX]);
		Ok(())
	}

	#[test]
	fn test_string_array_attributes() -> Result<()> {
		let expected = ["a", "bc", "def"];
		let owned: Vec<String> = expected.iter().map(|s| s.to_string()).collect();
		assert_eq!(read::<Vec<String>>(&Attribute::new("strings", owned.clone())?)?, expected);
		assert_eq!(read::<Vec<String>>(&Attribute::new("strings", owned.as_slice())?)?, expected);
		assert_eq!(read::<Vec<String>>(&Attribute::new("strings", expected.to_vec())?)?, expected);
		assert_eq!(read::<Vec<String>>(&Attribute::new("strings", expected.as_slice())?)?, expected);
		Ok(())
	}

	#[test]
	fn test_wrong_attribute_type() -> Result<()> {
		let attr = Attribute::new("axis", 1_i64)?;
		assert!(unsafe { f32::from_op_attr(attr.0.as_ptr(), size_of::<f32>()) }.is_err());
		Ok(())
	}

	#[test]
	fn test_attribute_name_with_nul() {
		assert!(Attribute::new("a\0b", 1_i64).is_err());
	}
}
