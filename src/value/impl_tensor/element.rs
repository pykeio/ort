use alloc::{borrow::Cow, string::String, sync::Arc};
use core::fmt;

/// Enum mapping ONNX Runtime's supported tensor data types.
#[derive(Debug, PartialEq, Eq, Clone, Copy, Hash)]
#[non_exhaustive]
pub enum TensorElementType {
	/// 32-bit floating point number, equivalent to Rust's `f32`.
	Float32,
	/// Unsigned 8-bit integer, equivalent to Rust's `u8`.
	Uint8,
	/// Signed 8-bit integer, equivalent to Rust's `i8`.
	Int8,
	/// Unsigned 16-bit integer, equivalent to Rust's `u16`.
	Uint16,
	/// Signed 16-bit integer, equivalent to Rust's `i16`.
	Int16,
	/// Signed 32-bit integer, equivalent to Rust's `i32`.
	Int32,
	/// Signed 64-bit integer, equivalent to Rust's `i64`.
	Int64,
	/// String, equivalent to Rust's `String`.
	String,
	/// Boolean, equivalent to Rust's `bool`.
	Bool,
	/// 16-bit floating point number, equivalent to [`half::f16`] (with the `half` feature).
	Float16,
	/// 64-bit floating point number, equivalent to Rust's `f64`. Also known as `double`.
	Float64,
	/// Unsigned 32-bit integer, equivalent to Rust's `u32`.
	Uint32,
	/// Unsigned 64-bit integer, equivalent to Rust's `u64`.
	Uint64,
	/// Brain 16-bit floating point number, equivalent to [`half::bf16`] (with the `half` feature).
	Bfloat16,
	Complex64,
	Complex128,
	/// 8-bit floating point number with 4 exponent bits and 3 mantissa bits, with only NaN values and no infinite
	/// values.
	Float8E4M3FN,
	/// 8-bit floating point number with 4 exponent bits and 3 mantissa bits, with only NaN values, no infinite
	/// values, and no negative zero.
	Float8E4M3FNUZ,
	/// 8-bit floating point number with 5 exponent bits and 2 mantissa bits.
	Float8E5M2,
	/// 8-bit floating point number with 5 exponent bits and 2 mantissa bits, with only NaN values, no infinite
	/// values, and no negative zero.
	Float8E5M2FNUZ,
	/// 4-bit unsigned integer.
	Uint4,
	/// 4-bit signed integer.
	Int4,
	/// 4-bit floating point number with 2 exponent bits and 1 mantissa bit.
	Float4E2M1,
	/// 2-bit unsigned integer.
	Uint2,
	/// 2-bit signed integer.
	Int2,
	/// 8-bit floating point number with 8 exponent bits and no mantissa bits.
	Float8E8M0, // what could this possibly even be used for?
	Undefined
}

impl TensorElementType {
	/// Returns the size in bytes that a container of this type occupies according to its total capacity.
	pub fn byte_size(&self, container_capacity: usize) -> Option<usize> {
		Some(match self {
			TensorElementType::Uint2 | TensorElementType::Int2 => container_capacity.div_ceil(4),
			TensorElementType::Uint4 | TensorElementType::Int4 | TensorElementType::Float4E2M1 => container_capacity.div_ceil(2),
			TensorElementType::Bool | TensorElementType::Int8 | TensorElementType::Uint8 => container_capacity,
			TensorElementType::Int16 | TensorElementType::Uint16 => container_capacity.checked_mul(2)?,
			TensorElementType::Int32 | TensorElementType::Uint32 => container_capacity.checked_mul(4)?,
			TensorElementType::Int64 | TensorElementType::Uint64 => container_capacity.checked_mul(8)?,
			TensorElementType::Float8E4M3FN
			| TensorElementType::Float8E4M3FNUZ
			| TensorElementType::Float8E5M2
			| TensorElementType::Float8E5M2FNUZ
			| TensorElementType::Float8E8M0 => container_capacity,
			TensorElementType::Float16 | TensorElementType::Bfloat16 => container_capacity.checked_mul(2)?,
			TensorElementType::Float32 => container_capacity.checked_mul(4)?,
			TensorElementType::Float64 => container_capacity.checked_mul(8)?,
			TensorElementType::Complex64 => container_capacity.checked_mul(8)?,
			TensorElementType::Complex128 => container_capacity.checked_mul(16)?,
			TensorElementType::String | TensorElementType::Undefined => {
				// ONNX Runtime doesn't support `GetTensorSizeInBytes` for string tensors either
				return None;
			}
		})
	}
}

impl fmt::Display for TensorElementType {
	fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
		f.write_str(match self {
			TensorElementType::Bool => "bool",
			TensorElementType::Bfloat16 => "bf16",
			TensorElementType::Float16 => "f16",
			TensorElementType::Float32 => "f32",
			TensorElementType::Float64 => "f64",
			TensorElementType::Int16 => "i16",
			TensorElementType::Int32 => "i32",
			TensorElementType::Int64 => "i64",
			TensorElementType::Int8 => "i8",
			TensorElementType::Int4 => "i4",
			TensorElementType::Int2 => "i2",
			TensorElementType::String => "String",
			TensorElementType::Uint16 => "u16",
			TensorElementType::Uint32 => "u32",
			TensorElementType::Uint64 => "u64",
			TensorElementType::Uint8 => "u8",
			TensorElementType::Uint4 => "u4",
			TensorElementType::Uint2 => "u2", // songs of innocence was NOT good enough to put it on everyones iphones. im still mad about that
			TensorElementType::Complex64 => "c64",
			TensorElementType::Complex128 => "c128",
			// these really need more memorable (and easier to type) names. like Gerald or perhaps Alexa
			TensorElementType::Float8E4M3FN => "f8_e4m3fn",
			TensorElementType::Float8E4M3FNUZ => "f8_e4m3fnuz",
			TensorElementType::Float8E5M2 => "f8_e5m2",
			TensorElementType::Float8E5M2FNUZ => "f8_e5m2fnuz",
			TensorElementType::Float4E2M1 => "f4_e2m1",
			TensorElementType::Float8E8M0 => "f8_e8m0",
			TensorElementType::Undefined => "undefined"
		})
	}
}

impl From<TensorElementType> for ort_sys::ONNXTensorElementDataType {
	fn from(val: TensorElementType) -> Self {
		match val {
			TensorElementType::Undefined => ort_sys::ONNXTensorElementDataType::ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED,
			TensorElementType::Float32 => ort_sys::ONNXTensorElementDataType::ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT,
			TensorElementType::Uint8 => ort_sys::ONNXTensorElementDataType::ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8,
			TensorElementType::Int8 => ort_sys::ONNXTensorElementDataType::ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8,
			TensorElementType::Uint16 => ort_sys::ONNXTensorElementDataType::ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT16,
			TensorElementType::Int16 => ort_sys::ONNXTensorElementDataType::ONNX_TENSOR_ELEMENT_DATA_TYPE_INT16,
			TensorElementType::Int32 => ort_sys::ONNXTensorElementDataType::ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32,
			TensorElementType::Int64 => ort_sys::ONNXTensorElementDataType::ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64,
			TensorElementType::String => ort_sys::ONNXTensorElementDataType::ONNX_TENSOR_ELEMENT_DATA_TYPE_STRING,
			TensorElementType::Bool => ort_sys::ONNXTensorElementDataType::ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL,
			TensorElementType::Float16 => ort_sys::ONNXTensorElementDataType::ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16,
			TensorElementType::Float64 => ort_sys::ONNXTensorElementDataType::ONNX_TENSOR_ELEMENT_DATA_TYPE_DOUBLE,
			TensorElementType::Uint32 => ort_sys::ONNXTensorElementDataType::ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT32,
			TensorElementType::Uint64 => ort_sys::ONNXTensorElementDataType::ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT64,
			TensorElementType::Bfloat16 => ort_sys::ONNXTensorElementDataType::ONNX_TENSOR_ELEMENT_DATA_TYPE_BFLOAT16,
			TensorElementType::Int4 => ort_sys::ONNXTensorElementDataType::ONNX_TENSOR_ELEMENT_DATA_TYPE_INT4,
			TensorElementType::Uint4 => ort_sys::ONNXTensorElementDataType::ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT4,
			TensorElementType::Complex64 => ort_sys::ONNXTensorElementDataType::ONNX_TENSOR_ELEMENT_DATA_TYPE_COMPLEX64,
			TensorElementType::Complex128 => ort_sys::ONNXTensorElementDataType::ONNX_TENSOR_ELEMENT_DATA_TYPE_COMPLEX128,
			TensorElementType::Float8E4M3FN => ort_sys::ONNXTensorElementDataType::ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT8E4M3FN,
			TensorElementType::Float8E4M3FNUZ => ort_sys::ONNXTensorElementDataType::ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT8E4M3FNUZ,
			TensorElementType::Float8E5M2 => ort_sys::ONNXTensorElementDataType::ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT8E5M2,
			TensorElementType::Float8E5M2FNUZ => ort_sys::ONNXTensorElementDataType::ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT8E5M2FNUZ,
			TensorElementType::Float4E2M1 => ort_sys::ONNXTensorElementDataType::ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT4E2M1,
			TensorElementType::Uint2 => ort_sys::ONNXTensorElementDataType::ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT2,
			TensorElementType::Int2 => ort_sys::ONNXTensorElementDataType::ONNX_TENSOR_ELEMENT_DATA_TYPE_INT2,
			TensorElementType::Float8E8M0 => ort_sys::ONNXTensorElementDataType::ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT8E8M0
		}
	}
}
impl From<ort_sys::ONNXTensorElementDataType> for TensorElementType {
	fn from(val: ort_sys::ONNXTensorElementDataType) -> Self {
		match val {
			ort_sys::ONNXTensorElementDataType::ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED => TensorElementType::Undefined,
			ort_sys::ONNXTensorElementDataType::ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT => TensorElementType::Float32,
			ort_sys::ONNXTensorElementDataType::ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8 => TensorElementType::Uint8,
			ort_sys::ONNXTensorElementDataType::ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8 => TensorElementType::Int8,
			ort_sys::ONNXTensorElementDataType::ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT16 => TensorElementType::Uint16,
			ort_sys::ONNXTensorElementDataType::ONNX_TENSOR_ELEMENT_DATA_TYPE_INT16 => TensorElementType::Int16,
			ort_sys::ONNXTensorElementDataType::ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32 => TensorElementType::Int32,
			ort_sys::ONNXTensorElementDataType::ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64 => TensorElementType::Int64,
			ort_sys::ONNXTensorElementDataType::ONNX_TENSOR_ELEMENT_DATA_TYPE_STRING => TensorElementType::String,
			ort_sys::ONNXTensorElementDataType::ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL => TensorElementType::Bool,
			ort_sys::ONNXTensorElementDataType::ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16 => TensorElementType::Float16,
			ort_sys::ONNXTensorElementDataType::ONNX_TENSOR_ELEMENT_DATA_TYPE_DOUBLE => TensorElementType::Float64,
			ort_sys::ONNXTensorElementDataType::ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT32 => TensorElementType::Uint32,
			ort_sys::ONNXTensorElementDataType::ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT64 => TensorElementType::Uint64,
			ort_sys::ONNXTensorElementDataType::ONNX_TENSOR_ELEMENT_DATA_TYPE_BFLOAT16 => TensorElementType::Bfloat16,
			ort_sys::ONNXTensorElementDataType::ONNX_TENSOR_ELEMENT_DATA_TYPE_INT4 => TensorElementType::Int4,
			ort_sys::ONNXTensorElementDataType::ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT4 => TensorElementType::Uint4,
			ort_sys::ONNXTensorElementDataType::ONNX_TENSOR_ELEMENT_DATA_TYPE_COMPLEX64 => TensorElementType::Complex64,
			ort_sys::ONNXTensorElementDataType::ONNX_TENSOR_ELEMENT_DATA_TYPE_COMPLEX128 => TensorElementType::Complex128,
			ort_sys::ONNXTensorElementDataType::ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT8E4M3FN => TensorElementType::Float8E4M3FN,
			ort_sys::ONNXTensorElementDataType::ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT8E4M3FNUZ => TensorElementType::Float8E4M3FNUZ,
			ort_sys::ONNXTensorElementDataType::ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT8E5M2 => TensorElementType::Float8E5M2,
			ort_sys::ONNXTensorElementDataType::ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT8E5M2FNUZ => TensorElementType::Float8E5M2FNUZ,
			ort_sys::ONNXTensorElementDataType::ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT4E2M1 => TensorElementType::Float4E2M1,
			ort_sys::ONNXTensorElementDataType::ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT2 => TensorElementType::Uint2,
			ort_sys::ONNXTensorElementDataType::ONNX_TENSOR_ELEMENT_DATA_TYPE_INT2 => TensorElementType::Int2,
			ort_sys::ONNXTensorElementDataType::ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT8E8M0 => TensorElementType::Float8E8M0
		}
	}
}

/// Trait used to map Rust types (for example `f32`) to ONNX tensor element data types (for example `Float`).
#[diagnostic::on_unimplemented(
	message = "`{Self}` is not a supported tensor element type",
	note = "supported types are `f32`, `f64`, `i8`, `i16`, `i32`, `i64`, `u8`, `u16`, `u32`, `u64`, `bool`, and `String`",
	note = "for 16-bit floats, enable `ort`'s `half` feature and use `half::f16` or `half::bf16`",
	note = "`usize` and `isize` have no ONNX equivalent; models usually expect `i64` for indices and token IDs"
)]
pub trait IntoTensorElementType: Send + Sync {
	/// The ONNX tensor element data type corresponding to the given Rust type.
	const ELEMENT_TYPE: TensorElementType;

	private_trait!();
}

/// A superset of [`IntoTensorElementType`] that represents traits whose underlying memory is identical between Rust and
/// C++ (i.e., every type except `String`).
#[diagnostic::on_unimplemented(
	message = "`{Self}` is not a supported tensor element type here",
	note = "expected `f32`, `f64`, `i8`, `i16`, `i32`, `i64`, `u8`, `u16`, `u32`, `u64`, or `bool`; or `half::f16` or `half::bf16` with `ort`'s `half` feature",
	note = "`usize` and `isize` have no ONNX equivalent; models usually expect `i64` for indices and token IDs",
	note = "for tensors of strings, use `Tensor::from_string_array` and `try_extract_strings`"
)]
pub trait PrimitiveTensorElementType: IntoTensorElementType {
	private_trait!();
}

macro_rules! impl_type_trait {
	($(#[$m:meta])* $type_:ty, $variant:ident) => {
		$(#[$m])*
		impl IntoTensorElementType for $type_ {
			const ELEMENT_TYPE: TensorElementType = TensorElementType::$variant;

			private_impl!();
		}

		$(#[$m])*
		impl PrimitiveTensorElementType for $type_ {
			private_impl!();
		}
	};
}

impl_type_trait!(f32, Float32);
impl_type_trait!(u8, Uint8);
impl_type_trait!(i8, Int8);
impl_type_trait!(u16, Uint16);
impl_type_trait!(i16, Int16);
impl_type_trait!(i32, Int32);
impl_type_trait!(i64, Int64);
impl_type_trait!(bool, Bool);
impl_type_trait!(
	#[cfg(feature = "half")]
	#[cfg_attr(docsrs, doc(cfg(feature = "half")))]
	half::f16,
	Float16
);
impl_type_trait!(
	#[cfg(feature = "nightly")]
	#[cfg_attr(docsrs, doc(cfg(feature = "nightly")))]
	f16,
	Float16
);
impl_type_trait!(f64, Float64);
impl_type_trait!(u32, Uint32);
impl_type_trait!(u64, Uint64);
impl_type_trait!(
	#[cfg(feature = "half")]
	#[cfg_attr(docsrs, doc(cfg(feature = "half")))]
	half::bf16,
	Bfloat16
);
impl_type_trait!(
	#[cfg(feature = "num-complex")]
	#[cfg_attr(docsrs, doc(cfg(feature = "num-complex")))]
	num_complex::Complex32,
	Complex64
);
impl_type_trait!(
	#[cfg(feature = "num-complex")]
	#[cfg_attr(docsrs, doc(cfg(feature = "num-complex")))]
	num_complex::Complex64,
	Complex128
);

impl IntoTensorElementType for String {
	const ELEMENT_TYPE: TensorElementType = TensorElementType::String;

	private_impl!();
}

/// Adapter for common Rust string types to ONNX strings.
#[diagnostic::on_unimplemented(
	message = "`{Self}` is not a supported string tensor element type",
	note = "supported types are `String`, `&str`, `Cow<str>`, and `Arc<str>`"
)]
pub trait Utf8Data {
	/// Returns the contents of this value as a slice of UTF-8 bytes.
	fn as_utf8_bytes(&self) -> &[u8];
}

impl Utf8Data for String {
	fn as_utf8_bytes(&self) -> &[u8] {
		self.as_bytes()
	}
}

impl Utf8Data for &str {
	fn as_utf8_bytes(&self) -> &[u8] {
		self.as_bytes()
	}
}

impl Utf8Data for Cow<'_, str> {
	fn as_utf8_bytes(&self) -> &[u8] {
		self.as_bytes()
	}
}

impl Utf8Data for Arc<str> {
	fn as_utf8_bytes(&self) -> &[u8] {
		self.as_bytes()
	}
}

#[cfg(test)]
mod tests {
	use alloc::{borrow::Cow, sync::Arc};
	use core::ptr::NonNull;

	use super::TensorElementType;
	use crate::{
		Result,
		value::{Shape, SymbolicDimensions, Tensor, TensorRef, TensorValueType, ValueType, r#type::extract_data_type_from_tensor_info}
	};

	const ALL_TYPES: [TensorElementType; 27] = {
		use TensorElementType::*;
		[
			Float32,
			Uint8,
			Int8,
			Uint16,
			Int16,
			Int32,
			Int64,
			String,
			Bool,
			Float16,
			Float64,
			Uint32,
			Uint64,
			Complex64,
			Complex128,
			Bfloat16,
			Float8E4M3FN,
			Float8E4M3FNUZ,
			Float8E5M2,
			Float8E5M2FNUZ,
			Uint4,
			Int4,
			Float4E2M1,
			Uint2,
			Int2,
			Float8E8M0,
			Undefined
		]
	};

	#[test]
	fn test_value_types() -> Result<()> {
		for ty in ALL_TYPES {
			let value_type = ValueType::Tensor {
				ty,
				shape: Shape::default(),
				dimension_symbols: SymbolicDimensions::empty(0)
			};
			assert_eq!(unsafe { extract_data_type_from_tensor_info(NonNull::new(value_type.to_tensor_type_info().expect("")).expect("")) }, value_type);
		}
		Ok(())
	}

	#[test]
	fn test_create_extract_types() -> Result<()> {
		use TensorElementType::*;

		macro_rules! do_test {
			($name:ident, $ty:ty, $value:expr) => {{
				let data: [$ty; 5] = [$value; 5];
				let value = TensorRef::<$ty>::from_array_view((vec![5i64], data.as_slice()))?;
				assert_eq!(value.dtype().tensor_element_type(), Some($name));
				let value = value.into_dyn().downcast::<TensorValueType<$ty>>()?;
				assert_eq!(value.dtype().tensor_element_type(), Some($name));
				assert_eq!(value.extract_tensor().1, &data);
			}};
		}

		do_test!(Float32, f32, 2.7f32);
		do_test!(Float64, f64, -2.10378189023f64);
		do_test!(Uint8, u8, 91);
		do_test!(Int8, i8, 67);
		do_test!(Uint16, u16, 1738);
		do_test!(Int16, i16, -22777);
		do_test!(Uint32, u32, 9218);
		do_test!(Int32, i32, -3790123);
		do_test!(Uint64, u64, 231187912839);
		do_test!(Int64, i64, i32::MAX as i64 + 1);
		do_test!(Bool, bool, true);
		#[cfg(feature = "half")]
		{
			do_test!(Float16, half::f16, half::f16::from_f32(1.037813));
			do_test!(Bfloat16, half::bf16, half::bf16::from_f32(39.18381));
		}
		#[cfg(feature = "nightly")]
		{
			do_test!(Float16, f16, 2.7);
		}
		#[cfg(feature = "num-complex")]
		{
			do_test!(Complex64, num_complex::Complex32, num_complex::Complex32::new(120.192, -31.748));
			do_test!(Complex128, num_complex::Complex64, num_complex::Complex64::new(391.2039, 8493.0));
		}

		Ok(())
	}

	#[test]
	fn test_element_type_round_trip() {
		for ty in ALL_TYPES {
			assert_eq!(TensorElementType::from(ort_sys::ONNXTensorElementDataType::from(ty)), ty);
		}
	}

	#[test]
	fn test_element_type_display() {
		let mut names = ALL_TYPES[..ALL_TYPES.len() - 1].iter().map(|ty| ty.to_string()).collect::<Vec<_>>();
		assert!(names.iter().all(|n| !n.is_empty()));
		names.sort();
		names.dedup();
		assert_eq!(names.len(), ALL_TYPES.len() - 1, "element types should have unique displays");

		assert_eq!(TensorElementType::Float32.to_string(), "f32");
		assert_eq!(TensorElementType::Uint2.to_string(), "u2");
		assert_eq!(TensorElementType::Float8E4M3FN.to_string(), "f8_e4m3fn");
	}

	#[test]
	fn test_byte_size() {
		use TensorElementType::*;
		for (ty, size) in [
			(Uint2, Some(2)),
			(Int2, Some(2)),
			(Uint4, Some(3)),
			(Float4E2M1, Some(3)),
			(Bool, Some(5)),
			(Uint8, Some(5)),
			(Float8E5M2, Some(5)),
			(Float8E8M0, Some(5)),
			(Int16, Some(10)),
			(Float16, Some(10)),
			(Bfloat16, Some(10)),
			(Uint32, Some(20)),
			(Float32, Some(20)),
			(Int64, Some(40)),
			(Float64, Some(40)),
			(Complex64, Some(40)),
			(Complex128, Some(80)),
			(String, None),
			(Undefined, None)
		] {
			assert_eq!(ty.byte_size(5), size, "{ty}");
		}
		assert_eq!(Int64.byte_size(usize::MAX), None);
		assert_eq!(Complex128.byte_size(usize::MAX / 8), None);
		assert_eq!(Uint2.byte_size(usize::MAX), Some(usize::MAX.div_ceil(4)));
	}

	#[test]
	fn test_utf8_data() -> Result<()> {
		let expected = ["a", "bc"];

		let strs = Tensor::from_string_array(([2_usize], expected.as_slice()))?;
		assert_eq!(strs.try_extract_strings()?.1, expected);

		let cows = [Cow::Borrowed("a"), Cow::Owned("bc".to_string())];
		let cows = Tensor::from_string_array(([2_usize], cows.as_slice()))?;
		assert_eq!(cows.try_extract_strings()?.1, expected);

		let arcs: [Arc<str>; 2] = [Arc::from("a"), Arc::from("bc")];
		let arcs = Tensor::from_string_array(([2_usize], arcs.as_slice()))?;
		assert_eq!(arcs.try_extract_strings()?.1, expected);

		let err = Tensor::from_string_array(([2_usize], &["a", "b\0c"])).expect_err("NUL bytes aren't allowed");
		assert!(err.message().contains("index 1") && err.message().contains("position 1"), "{err}");
		Ok(())
	}
}
