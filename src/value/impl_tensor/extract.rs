use alloc::{
	format,
	string::{FromUtf8Error, String},
	vec,
	vec::Vec
};
use core::{
	ffi::c_void,
	ptr::{self, NonNull},
	slice
};

use super::{DynTensor, PrimitiveTensorElementType, Shape, Tensor, TensorElementType, TensorValueTypeMarker};
use crate::{
	AsPointer,
	error::{Error, ErrorCode, Result},
	ortsys,
	value::{DefiniteTensorValueTypeMarker, IntoTensorElementType, TensorValueType, Value, ValueType, ref_mut::mut_methods}
};

impl<Type: TensorValueTypeMarker + ?Sized> Value<Type> {
	/// Attempt to extract the underlying data of type `T` into a read-only [`ndarray::ArrayView`].
	///
	/// See also:
	/// - the mutable counterpart of this function, [`Tensor::try_extract_array_mut`].
	/// - the infallible counterpart, [`Tensor::extract_array`], for typed [`Tensor<T>`]s.
	/// - the alternative function for strings, [`Tensor::try_extract_string_array`].
	///
	/// ```
	/// # use std::sync::Arc;
	/// # use ort::value::TensorRef;
	/// # fn main() -> ort::Result<()> {
	/// let array = ndarray::Array4::<f32>::ones((1, 16, 16, 3));
	/// let value = TensorRef::from_array_view(array.view())?.into_dyn();
	///
	/// let extracted = value.try_extract_array::<f32, ndarray::Ix4>()?;
	/// assert_eq!(array.view(), extracted);
	/// # 	Ok(())
	/// # }
	/// ```
	///
	/// # Errors
	/// May return an error if:
	/// - This is a [`DynValue`], and the value is not actually a tensor. *(for typed [`Tensor`]s, use the infallible
	///   [`Tensor::extract_array`] instead)*
	/// - The provided type `T` does not match the tensor's element type.
	/// - The tensor's data is not allocated in CPU memory.
	///
	/// [`DynValue`]: crate::value::DynValue
	#[cfg(feature = "ndarray")]
	#[cfg_attr(docsrs, doc(cfg(feature = "ndarray")))]
	pub fn try_extract_array<T: PrimitiveTensorElementType, D: ndarray::Dimension>(&self) -> Result<ndarray::ArrayView<'_, T, D>> {
		extract_tensor(self, T::ELEMENT_TYPE).and_then(|(ptr, shape)| {
			unsafe { ndarray::ArrayView::from_shape_ptr(array_dim::<T>(shape)?, data_ptr(ptr, num_elements(shape)?)?) }
				.into_dimensionality()
				.map_err(|_| dimensionality_error::<D>(shape))
		})
	}

	/// Attempt to extract the singular value from a scalar tensor of type `T`.
	///
	/// ```
	/// # use std::sync::Arc;
	/// # use ort::value::Tensor;
	/// # fn main() -> ort::Result<()> {
	/// let value = Tensor::from_array(((), vec![3.14_f32]))?.into_dyn();
	///
	/// let extracted = value.try_extract_scalar::<f32>()?;
	/// assert_eq!(extracted, 3.14);
	/// # 	Ok(())
	/// # }
	/// ```
	///
	/// # Errors
	/// May return an error if:
	/// - The tensor has more or less than 1 element.
	/// - The provided type `T` does not match the tensor's element type.
	/// - This is a [`DynValue`], and the value is not actually a tensor.
	/// - The tensor's data is not allocated in CPU memory.
	///
	/// [`DynValue`]: crate::value::DynValue
	pub fn try_extract_scalar<T: PrimitiveTensorElementType + Copy>(&self) -> Result<T> {
		extract_tensor(self, T::ELEMENT_TYPE).and_then(|(ptr, shape)| {
			if shape.num_elements() != Some(1) {
				return Err(Error::new_with_code(
					ErrorCode::InvalidArgument,
					format!("Cannot extract scalar {} from a tensor with shape {shape:?}; the tensor must have exactly 1 element", T::ELEMENT_TYPE)
				));
			}

			Ok(unsafe { *data_ptr(ptr, 1)? })
		})
	}

	/// Attempt to extract the underlying data into a view tuple, consisting of the tensor's [`Shape`] and an
	/// immutable view into its data.
	///
	/// See also:
	/// - the mutable counterpart of this function, [`Tensor::try_extract_tensor_mut`].
	/// - the infallible counterpart, [`Tensor::extract_tensor`], for typed [`Tensor<T>`]s.
	/// - the alternative function for strings, [`Tensor::try_extract_strings`].
	///
	/// ```
	/// # use ort::value::Tensor;
	/// # fn main() -> ort::Result<()> {
	/// let array = vec![1_i64, 2, 3, 4, 5];
	/// let value = Tensor::from_array(([array.len()], array.clone().into_boxed_slice()))?.into_dyn();
	///
	/// let (extracted_shape, extracted_data) = value.try_extract_tensor::<i64>()?;
	/// assert_eq!(extracted_data, &array);
	/// assert_eq!(**extracted_shape, [5]);
	/// # 	Ok(())
	/// # }
	/// ```
	///
	/// # Errors
	/// May return an error if:
	/// - This is a [`DynValue`], and the value is not actually a tensor. *(for typed [`Tensor`]s, use the infallible
	///   [`Tensor::extract_tensor`] instead)*
	/// - The provided type `T` does not match the tensor's element type.
	///
	/// [`DynValue`]: crate::value::DynValue
	pub fn try_extract_tensor<T: PrimitiveTensorElementType>(&self) -> Result<(&Shape, &[T])> {
		extract_tensor(self, T::ELEMENT_TYPE).and_then(|(ptr, shape)| {
			let numel = num_elements(shape)?;
			Ok((shape, unsafe { slice::from_raw_parts(data_ptr(ptr, numel)?, numel) }))
		})
	}

	/// Attempt to extract the underlying data into a Rust `ndarray`.
	///
	/// ```
	/// # use ort::value::Tensor;
	/// # fn main() -> ort::Result<()> {
	/// let array = ndarray::Array1::from_vec(vec!["hello", "world"]);
	/// let tensor = Tensor::from_string_array(&array)?.into_dyn();
	///
	/// let extracted = tensor.try_extract_string_array()?;
	/// assert_eq!(array.into_dyn(), extracted);
	/// # 	Ok(())
	/// # }
	/// ```
	#[cfg(feature = "ndarray")]
	#[cfg_attr(docsrs, doc(cfg(feature = "ndarray")))]
	pub fn try_extract_string_array<D: ndarray::Dimension>(&self) -> Result<ndarray::Array<String, D>> {
		extract_tensor(self, TensorElementType::String).and_then(|(ptr, shape)| {
			let strings = extract_strings(ptr, shape)?;
			ndarray::Array::from_shape_vec(array_dim::<String>(shape)?, strings)
				.expect("Shape extracted from tensor didn't match tensor contents")
				.into_dimensionality()
				.map_err(|_| dimensionality_error::<D>(shape))
		})
	}

	/// Attempt to extract the underlying string data into a tuple, consisting of the tensor's shape and
	/// an owned `Vec` of its data.
	///
	/// ```
	/// # use ort::value::Tensor;
	/// # fn main() -> ort::Result<()> {
	/// let array = vec!["hello", "world"];
	/// let tensor = Tensor::from_string_array(([array.len()], &*array))?.into_dyn();
	///
	/// let (extracted_shape, extracted_data) = tensor.try_extract_strings()?;
	/// assert_eq!(extracted_data, array);
	/// assert_eq!(**extracted_shape, [2]);
	/// # 	Ok(())
	/// # }
	/// ```
	pub fn try_extract_strings(&self) -> Result<(&Shape, Vec<String>)> {
		extract_tensor(self, TensorElementType::String).and_then(|(ptr, shape)| {
			let strings = extract_strings(ptr, shape)?;
			Ok((shape, strings))
		})
	}
}

impl<Type: DefiniteTensorValueTypeMarker + ?Sized> Value<Type> {
	/// Returns the shape of the tensor.
	///
	/// ```
	/// # use ort::{memory::Allocator, value::Tensor};
	/// # fn main() -> ort::Result<()> {
	/// # 	let allocator = Allocator::default();
	/// let tensor = Tensor::<f32>::new(&allocator, [1_usize, 128, 128, 3])?;
	///
	/// assert_eq!(**tensor.shape(), [1, 128, 128, 3]);
	/// # 	Ok(())
	/// # }
	/// ```
	pub fn shape(&self) -> &Shape {
		match self.dtype() {
			ValueType::Tensor { shape, .. } => shape,
			_ => unreachable!()
		}
	}

	pub fn element_type(&self) -> TensorElementType {
		match self.dtype() {
			ValueType::Tensor { ty, .. } => *ty,
			_ => unreachable!()
		}
	}
}

mut_methods! {
	impl[Type: TensorValueTypeMarker + ?Sized] Type {
		/// Attempt to extract the underlying data of type `T` into a mutable [`ndarray::ArrayViewMut`].
		///
		/// See also the infallible counterpart, [`Tensor::extract_array_mut`], for typed [`Tensor<T>`]s.
		///
		/// ```
		/// # use std::sync::Arc;
		/// # use ort::value::TensorRefMut;
		/// # fn main() -> ort::Result<()> {
		/// let mut array = ndarray::Array4::<f32>::ones((1, 16, 16, 3));
		/// {
		/// 	let mut value = TensorRefMut::from_array_view_mut(array.view_mut())?.into_dyn();
		/// 	let mut extracted = value.try_extract_array_mut::<f32, ndarray::Ix4>()?;
		/// 	extracted[[0, 0, 0, 1]] = 0.0;
		/// }
		///
		/// assert_eq!(array[[0, 0, 0, 1]], 0.0);
		/// # 	Ok(())
		/// # }
		/// ```
		///
		/// # Errors
		/// May return an error if:
		/// - This is a [`DynValue`], and the value is not actually a tensor. *(for typed [`Tensor`]s, use the infallible
		///   [`Tensor::extract_array_mut`] instead)*
		/// - The provided type `T` does not match the tensor's element type.
		///
		/// [`DynValue`]: crate::value::DynValue
		#[cfg(feature = "ndarray")]
		#[cfg_attr(docsrs, doc(cfg(feature = "ndarray")))]
		pub fn try_extract_array_mut[T: PrimitiveTensorElementType, D: ndarray::Dimension](&mut self) -> Result<ndarray::ArrayViewMut<'_, T, D>> {
			extract_tensor::<Type>(self, T::ELEMENT_TYPE).and_then(|(ptr, shape)| {
				unsafe { ndarray::ArrayViewMut::from_shape_ptr(array_dim::<T>(shape)?, data_ptr(ptr, num_elements(shape)?)?) }
					.into_dimensionality()
					.map_err(|_| dimensionality_error::<D>(shape))
			})
		}

		/// Attempt to extract the underlying data into a view tuple, consisting of the tensor's shape and a
		/// mutable view into its data.
		///
		/// See also the infallible counterpart, [`Tensor::extract_tensor_mut`], for typed [`Tensor<T>`]s.
		///
		/// ```
		/// # use ort::value::Tensor;
		/// # fn main() -> ort::Result<()> {
		/// let array = vec![1_i64, 2, 3, 4, 5];
		/// let mut value = Tensor::from_array(([array.len()], array.clone().into_boxed_slice()))?.into_dyn();
		///
		/// let (extracted_shape, extracted_data) = value.try_extract_tensor_mut::<i64>()?;
		/// assert_eq!(extracted_data, &array);
		/// assert_eq!(**extracted_shape, [5]);
		/// # 	Ok(())
		/// # }
		/// ```
		///
		/// # Errors
		/// May return an error if:
		/// - This is a [`DynValue`], and the value is not actually a tensor. *(for typed [`Tensor`]s, use the infallible
		///   [`Tensor::extract_tensor_mut`] instead)*
		/// - The provided type `T` does not match the tensor's element type.
		///
		/// [`DynValue`]: crate::value::DynValue
		pub fn try_extract_tensor_mut[T: PrimitiveTensorElementType](&mut self) -> Result<(&Shape, &mut [T])> {
			extract_tensor(self, T::ELEMENT_TYPE)
				.and_then(|(ptr, shape)| {
					let numel = num_elements(shape)?;
					Ok((shape, unsafe { slice::from_raw_parts_mut(data_ptr(ptr, numel)?, numel) }))
				})
		}
	}
}

fn extract_tensor<Type: TensorValueTypeMarker + ?Sized>(value: &Value<Type>, expected_ty: TensorElementType) -> Result<(*mut ort_sys::OrtValue, &Shape)> {
	match value.dtype() {
		ValueType::Tensor { ty, shape, .. } => {
			let value: &DynTensor = unsafe { value.transmute_type_ref() };
			// With `ort-web`, non-CPU tensors can still be extracted. `GetTensorMutableData` will throw an error if
			// there is a problem; this check is not needed.
			#[cfg(not(all(target_family = "wasm", target_os = "unknown")))]
			{
				let memory_info = value.memory_info();
				if !memory_info.is_cpu_accessible() {
					return Err(Error::new(format!(
						"Cannot extract from value on device `{}`, which is not CPU accessible; copy the tensor to the CPU with `Tensor::to` first{}",
						memory_info.allocation_device().as_str(),
						if Type::IS_DYN_VALUE {
							" (this is a `DynValue`, so downcast it to a tensor: `value.view().downcast::<DynTensorValueType>()?.to(AllocationDevice::CPU, 0)?`)"
						} else {
							""
						}
					)));
				}
			}

			if *ty == expected_ty {
				Ok((value.ptr().cast_mut(), shape))
			} else {
				Err(element_type_error(expected_ty, *ty, Type::IS_DYN_VALUE))
			}
		}
		t => {
			let hint = match t {
				ValueType::Map { .. } => "; use `try_extract_map` or `try_extract_key_values` instead",
				ValueType::Sequence(_) => "; use `try_extract_sequence` instead",
				_ => ""
			};
			Err(Error::new_with_code(ErrorCode::InvalidArgument, format!("Cannot extract a Tensor<{expected_ty}> from {t}{hint}")))
		}
	}
}

#[cold]
fn element_type_error(expected: TensorElementType, actual: TensorElementType, is_dyn_value: bool) -> Error {
	let hint = match actual {
		TensorElementType::String => "read string tensors with `try_extract_strings` instead".into(),
		TensorElementType::Float16 | TensorElementType::Bfloat16 => {
			format!("extract it as `half::{actual}` (requires the `half` feature), then convert the elements")
		}
		TensorElementType::Complex64 | TensorElementType::Complex128 => {
			format!("extract it as `num_complex::Complex{}` (requires the `num-complex` feature)", if actual == TensorElementType::Complex64 { 32 } else { 64 })
		}
		TensorElementType::Bool
		| TensorElementType::Float32
		| TensorElementType::Float64
		| TensorElementType::Int8
		| TensorElementType::Int16
		| TensorElementType::Int32
		| TensorElementType::Int64
		| TensorElementType::Uint8
		| TensorElementType::Uint16
		| TensorElementType::Uint32
		| TensorElementType::Uint64 => {
			format!("`ort` never converts between types, so extract it as `{actual}`, then convert the elements")
		}
		_ => format!(
			"Rust has no equivalent for `{actual}`, so its data can only be read with `DynTensor::data_ptr`{}",
			if is_dyn_value {
				" (this is a `DynValue`, so downcast it to a tensor: `value.view().downcast::<DynTensorValueType>()?.data_ptr()`)"
			} else {
				""
			}
		)
	};
	Error::new_with_code(ErrorCode::InvalidArgument, format!("Cannot extract Tensor<{expected}> from Tensor<{actual}>; {hint}"))
}

#[cfg(feature = "ndarray")]
#[cold]
fn dimensionality_error<D: ndarray::Dimension>(shape: &Shape) -> Error {
	Error::new(format!(
		"Cannot extract a tensor with shape {shape:?} ({} dimension(s)) as an array with {} dimension(s); use a matching dimension type, or `ndarray::IxDyn` to accept any number of dimensions",
		shape.len(),
		D::NDIM.unwrap_or_default()
	))
}

pub(crate) fn num_elements(shape: &Shape) -> Result<usize> {
	shape.num_elements().ok_or_else(|| {
		Error::new_with_code(
			ErrorCode::InvalidArgument,
			format!("Shape {shape:?} is invalid; its dimensions must not be negative, and its number of elements must fit in a `usize`")
		)
	})
}

#[cfg(feature = "ndarray")]
fn array_dim<T>(shape: &Shape) -> Result<ndarray::IxDyn> {
	// ndarray requires that the size of the array fits in an `isize`, *ignoring axes of length zero*, i.e. a shape
	// like `[0, isize::MAX, isize::MAX]` isn't allowed even though it's technically empty
	let size = shape
		.iter()
		.filter(|dim| **dim != 0)
		.try_fold(size_of::<T>().max(1), |size, dim| size.checked_mul(usize::try_from(*dim).ok()?));
	match size {
		Some(size) if isize::try_from(size).is_ok() => shape.to_ixdyn(),
		_ => None
	}
	.ok_or_else(|| {
		Error::new_with_code(
			ErrorCode::InvalidArgument,
			format!("Shape {shape:?} is too large for `ndarray`; the product of its non-zero dimensions, in bytes, must fit in an `isize`")
		)
	})
}

pub(crate) unsafe fn data_ptr<T: IntoTensorElementType>(ptr: *mut ort_sys::OrtValue, numel: usize) -> Result<*mut T> {
	let mut data_ptr: *mut c_void = ptr::null_mut();
	ortsys![unsafe GetTensorMutableData(ptr, &mut data_ptr)?];

	// An empty tensor doesn't necessarily have a usable data pointer; it might be null or a dangling pointer that
	// isn't aligned for `T`.
	if numel == 0 {
		return Ok(NonNull::dangling().as_ptr());
	}

	let data_ptr = data_ptr.cast::<T>();
	if data_ptr.is_null() {
		return Err(Error::new("Tensor has no data"));
	}
	if !data_ptr.is_aligned() {
		return Err(Error::new(format!("Tensor data is not sufficiently aligned to be accessed as `{}`", core::any::type_name::<T>())));
	}

	// ONNX Runtime copies the bytes from a bool initializer as-is, without verifying if they're all 0 or 1, so we have
	// to do that ourselves. Yay.
	if T::ELEMENT_TYPE == TensorElementType::Bool {
		let bytes = unsafe { slice::from_raw_parts(data_ptr.cast::<u8>(), numel) };
		if bytes.iter().any(|byte| *byte > 1) {
			return Err(Error::new("Boolean tensor contains values other than 0 or 1"));
		}
	}

	Ok(data_ptr)
}

fn extract_strings(ptr: *mut ort_sys::OrtValue, shape: &Shape) -> Result<Vec<String>> {
	let len = num_elements(shape)?;
	// Total length of string data, not including \0 suffix
	let mut total_length = 0;
	ortsys![unsafe GetStringTensorDataLength(ptr, &mut total_length)?];

	// In the JNI impl of this, tensor_element_len was included in addition to total_length,
	// but that seems contrary to the docs of GetStringTensorDataLength, and those extra bytes
	// don't seem to be written to in practice either.
	// If the string data actually did go farther, it would panic below when using the offset
	// data to get slices for each string.
	let mut string_contents = vec![0u8; total_length];
	// one extra slot so that the total length can go in the last one, making all per-string
	// length calculations easy
	let mut offsets = vec![0; len + 1];

	ortsys![unsafe GetStringTensorContent(ptr, string_contents.as_mut_ptr().cast(), total_length, offsets.as_mut_ptr(), len)?];

	// final offset = overall length so that per-string length calculations work for the last string
	debug_assert_eq!(0, offsets[len]);
	offsets[len] = total_length;

	let strings = offsets
		// offsets has 1 extra offset past the end so that all windows work
		.windows(2)
		.map(|w| {
			let slice = &string_contents[w[0]..w[1]];
			String::from_utf8(slice.into())
		})
		.collect::<Result<Vec<String>, FromUtf8Error>>()
		.map_err(Error::wrap)?;
	Ok(strings)
}

impl<T: PrimitiveTensorElementType> Tensor<T> {
	/// Extracts the underlying data into a read-only [`ndarray::ArrayView`].
	///
	/// ```
	/// # use std::sync::Arc;
	/// # use ort::value::TensorRef;
	/// # fn main() -> ort::Result<()> {
	/// let array = ndarray::Array4::<f32>::ones((1, 16, 16, 3));
	/// let tensor = TensorRef::from_array_view(&array)?;
	///
	/// let extracted = tensor.extract_array::<ndarray::Ix4>();
	/// assert_eq!(array.view(), extracted);
	/// # 	Ok(())
	/// # }
	/// ```
	#[cfg(feature = "ndarray")]
	#[cfg_attr(docsrs, doc(cfg(feature = "ndarray")))]
	pub fn extract_array<D: ndarray::Dimension>(&self) -> ndarray::ArrayView<'_, T, D> {
		self.try_extract_array().expect("Failed to extract tensor")
	}

	/// Extracts the underlying data into a view tuple, consisting of the tensor's [`Shape`] and an immutable
	/// view into its data.
	///
	/// ```
	/// # use ort::value::TensorRef;
	/// # fn main() -> ort::Result<()> {
	/// let array = vec![1_i64, 2, 3, 4, 5];
	/// let tensor = TensorRef::from_array_view(([array.len()], &*array))?;
	///
	/// let (extracted_shape, extracted_data) = tensor.extract_tensor();
	/// assert_eq!(extracted_data, &array);
	/// assert_eq!(**extracted_shape, [5]);
	/// # 	Ok(())
	/// # }
	/// ```
	pub fn extract_tensor(&self) -> (&Shape, &[T]) {
		self.try_extract_tensor().expect("Failed to extract tensor")
	}
}

impl Tensor<String> {
	/// Extracts the underlying strings into a tuple, consisting of the tensor's [`Shape`] and an owned `Vec` of its
	/// data.
	///
	/// ```
	/// # use ort::value::Tensor;
	/// # fn main() -> ort::Result<()> {
	/// let tensor = Tensor::from_string_array(([2], &["hello", "world"]))?;
	///
	/// let (shape, data) = tensor.extract_strings();
	/// assert_eq!(data, ["hello", "world"]);
	/// assert_eq!(**shape, [2]);
	/// # 	Ok(())
	/// # }
	/// ```
	pub fn extract_strings(&self) -> (&Shape, Vec<String>) {
		self.try_extract_strings().expect("Failed to extract strings")
	}
}

mut_methods! {
	impl[T: PrimitiveTensorElementType] TensorValueType<T> {
		/// Extracts the underlying data into a mutable [`ndarray::ArrayViewMut`].
		///
		/// ```
		/// # use std::sync::Arc;
		/// # use ort::value::TensorRefMut;
		/// # fn main() -> ort::Result<()> {
		/// let mut array = ndarray::Array4::<f32>::ones((1, 16, 16, 3));
		/// {
		/// 	let mut tensor = TensorRefMut::from_array_view_mut(array.view_mut())?;
		/// 	let mut extracted = tensor.extract_array_mut::<ndarray::Ix4>();
		/// 	extracted[[0, 0, 0, 1]] = 0.0;
		/// }
		///
		/// assert_eq!(array[[0, 0, 0, 1]], 0.0);
		/// # 	Ok(())
		/// # }
		/// ```
		#[cfg(feature = "ndarray")]
		#[cfg_attr(docsrs, doc(cfg(feature = "ndarray")))]
		pub fn extract_array_mut[D: ndarray::Dimension](&mut self) -> ndarray::ArrayViewMut<'_, T, D> {
			self.try_extract_array_mut().expect("Failed to extract tensor")
		}

		/// Extracts the underlying data into a view tuple, consisting of the tensor's shape and a mutable view
		/// into its data.
		///
		/// ```
		/// # use ort::value::TensorRefMut;
		/// # fn main() -> ort::Result<()> {
		/// let mut original_array = vec![1_i64, 2, 3, 4, 5];
		/// {
		/// 	let mut tensor = TensorRefMut::from_array_view_mut(([original_array.len()], &mut *original_array))?;
		/// 	let (extracted_shape, extracted_data) = tensor.extract_tensor_mut();
		/// 	extracted_data[2] = 42;
		/// }
		/// assert_eq!(original_array, [1, 2, 42, 4, 5]);
		/// # 	Ok(())
		/// # }
		/// ```
		pub fn extract_tensor_mut(&mut self) -> (&Shape, &mut [T]) {
			self.try_extract_tensor_mut().expect("Failed to extract tensor")
		}
	}
}

#[cfg(test)]
mod tests {
	use core::panic::AssertUnwindSafe;

	use crate::{
		ErrorCode, Result,
		memory::{AllocationDevice, Allocator, AllocatorType, MemoryInfo, MemoryType},
		util::catch_unwind,
		value::{Map, Shape, Tensor, TensorRefMut}
	};

	#[test]
	fn test_extract_scalar() -> Result<()> {
		let tensor = Tensor::<f32>::new(&Allocator::default(), Shape::new([2i64]))?;
		assert!(tensor.try_extract_scalar::<f32>().is_err());

		let tensor = Tensor::<f32>::new(&Allocator::default(), Shape::new([1i64]))?;
		assert!(tensor.try_extract_scalar::<f32>().is_ok());
		let tensor = Tensor::<f32>::new(&Allocator::default(), Shape::default())?;
		assert!(tensor.try_extract_scalar::<f32>().is_ok());

		Ok(())
	}

	#[test]
	fn test_bad_extract() -> Result<()> {
		let tensor = Tensor::<f32>::new(&Allocator::default(), Shape::new([5i64]))?;
		let err = tensor.try_extract_scalar::<f64>().expect_err("element type should not match");
		assert_eq!(err.code(), ErrorCode::InvalidArgument);
		assert!(err.message().contains("Tensor<f64> from Tensor<f32>") && err.message().contains("extract it as `f32`"), "{err}");

		let strings = Tensor::from_string_array(([1], &["hi"]))?;
		let err = strings.try_extract_tensor::<f32>().expect_err("element type should not match");
		assert!(err.message().contains("try_extract_strings"), "{err}");
		Ok(())
	}

	#[test]
	#[cfg(feature = "ndarray")]
	fn test_extract_bad_dimensionality() -> Result<()> {
		let mut tensor = Tensor::<f32>::new(&Allocator::default(), [2, 3])?;
		let err = tensor
			.try_extract_array::<f32, ndarray::Ix4>()
			.expect_err("tensor should have 2 dimensions");
		assert!(err.message().contains("[2, 3] (2 dimension(s))") && err.message().contains("4 dimension(s)"), "{err}");
		assert!(tensor.try_extract_array_mut::<f32, ndarray::Ix1>().is_err());

		let strings = Tensor::from_string_array(([1], &["hi"]))?;
		assert!(strings.try_extract_string_array::<ndarray::Ix2>().is_err());
		assert_eq!(strings.try_extract_string_array::<ndarray::Ix1>()?[0], "hi");
		Ok(())
	}

	#[test]
	#[cfg(feature = "ndarray")]
	fn test_extract_oversized_empty_array() -> Result<()> {
		use ndarray::IxDyn;

		let Ok(mut tensor) = Tensor::<f32>::new(&Allocator::default(), Shape::new([0, i64::MAX / 2, i64::MAX / 2])) else {
			return Ok(());
		};
		assert!(tensor.try_extract_array::<f32, IxDyn>().is_err());
		assert!(tensor.try_extract_array_mut::<f32, IxDyn>().is_err());
		assert_eq!(tensor.try_extract_tensor::<f32>()?.1.len(), 0);
		Ok(())
	}

	#[test]
	fn test_extract_invalid_bool() -> Result<()> {
		let mut tensor = Tensor::<bool>::new(&Allocator::default(), Shape::new([4i64]))?;
		assert_eq!(tensor.try_extract_tensor::<bool>()?.1, [false; 4]);
		tensor[[1]] = true;
		assert_eq!(tensor.try_extract_tensor::<bool>()?.1, [false, true, false, false]);

		unsafe { tensor.data_ptr_mut().cast::<u8>().add(2).write(2) };
		assert!(tensor.try_extract_tensor::<bool>().is_err());
		assert!(tensor.try_extract_tensor_mut::<bool>().is_err());
		#[cfg(feature = "ndarray")]
		assert!(tensor.try_extract_array::<bool, ndarray::IxDyn>().is_err());
		assert!(!tensor[[0]]);
		assert!(catch_unwind(AssertUnwindSafe(|| tensor[[2]])).is_err());

		let scalar = Tensor::<bool>::new(&Allocator::default(), Shape::default())?;
		assert!(!scalar.try_extract_scalar::<bool>()?);

		Ok(())
	}

	#[test]
	fn test_extract_non_tensor() -> Result<()> {
		let map = Map::<i64, f32>::new([(1, 1.0)])?.into_dyn();
		let err = map.try_extract_tensor::<f32>().expect_err("a map isnt a tensor");
		assert_eq!(err.code(), ErrorCode::InvalidArgument);
		assert!(err.message().contains("from Map<i64, f32>"), "{err}");
		assert!(map.try_extract_strings().is_err());
		Ok(())
	}

	#[test]
	fn test_extract_non_cpu_tensor() -> Result<()> {
		// yes onnxruntime this is totally cuda data nothing to see here
		let mut data = [0.0_f32; 4];
		let mut tensor = unsafe {
			TensorRefMut::<f32>::from_raw(&MemoryInfo::new(AllocationDevice::CUDA, 0, AllocatorType::Device, MemoryType::Default)?, data.as_mut_ptr(), [4])?
		};
		let err = tensor.try_extract_tensor::<f32>().expect_err("CUDA memory is not CPU accessible");
		assert!(err.message().contains("not CPU accessible"), "{err}");
		assert!(err.message().ends_with("with `Tensor::to` first"), "{err}");
		let err = tensor
			.view()
			.into_dyn()
			.try_extract_tensor::<f32>()
			.expect_err("CUDA memory is not CPU accessible");
		assert!(err.message().contains("downcast::<DynTensorValueType>()?.to("), "{err}");
		assert!(tensor.try_extract_tensor_mut::<f32>().is_err());
		assert!(catch_unwind(AssertUnwindSafe(|| tensor[[0]])).is_err());
		Ok(())
	}
}
