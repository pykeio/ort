#[cfg(not(all(target_family = "wasm", target_os = "unknown")))] // `ort-web` does not support synchronous `Run`, which `.clone()` depends on.
mod copy;
mod create;
mod element;
mod extract;
mod shape;

use alloc::sync::Arc;
use core::{
	fmt::{self, Debug},
	marker::PhantomData,
	ops::{Index, IndexMut},
	ptr::{self}
};

pub use self::{
	create::{OwnedTensorArrayData, TensorArrayData, TensorArrayDataMut, TensorArrayDataParts},
	element::{IntoTensorElementType, PrimitiveTensorElementType, TensorElementType, Utf8Data},
	shape::{Shape, SymbolicDimensions, ToShape}
};
use super::{DowncastableTarget, DynValue, Value, ValueInner, ValueRef, ValueRefMut, ValueType, ValueTypeMarker};
use crate::{
	AsPointer, Error, ErrorCode,
	error::Result,
	memory::{Allocator, MemoryInfo},
	ortsys,
	value::ValueFlags
};

pub trait TensorValueTypeMarker: ValueTypeMarker {
	private_trait!();
}
/// Represents a type that is either a [`DynTensor`] or [`Tensor`].
pub trait DefiniteTensorValueTypeMarker: TensorValueTypeMarker {}

#[derive(Debug)]
pub struct DynTensorValueType;
impl ValueTypeMarker for DynTensorValueType {
	fn fmt(f: &mut fmt::Formatter) -> fmt::Result {
		f.write_str("DynTensor")
	}

	private_impl!();
}
impl TensorValueTypeMarker for DynTensorValueType {
	private_impl!();
}
impl DefiniteTensorValueTypeMarker for DynTensorValueType {}

#[derive(Debug)]
pub struct TensorValueType<T: IntoTensorElementType>(PhantomData<T>);
impl<T: IntoTensorElementType> ValueTypeMarker for TensorValueType<T> {
	fn fmt(f: &mut fmt::Formatter) -> fmt::Result {
		f.write_str("Tensor<")?;
		<TensorElementType as fmt::Display>::fmt(&T::ELEMENT_TYPE, f)?;
		f.write_str(">")
	}

	private_impl!();
}
impl<T: IntoTensorElementType> TensorValueTypeMarker for TensorValueType<T> {
	private_impl!();
}
impl<T: IntoTensorElementType> DefiniteTensorValueTypeMarker for TensorValueType<T> {}

/// A tensor [`Value`] whose data type is unknown.
pub type DynTensor = Value<DynTensorValueType>;
/// A strongly-typed tensor [`Value`].
pub type Tensor<T> = Value<TensorValueType<T>>;

/// A reference to a tensor [`Value`] whose data type is unknown.
pub type DynTensorRef<'v> = ValueRef<'v, DynTensorValueType>;
/// A mutable reference to a tensor [`Value`] whose data type is unknown.
pub type DynTensorRefMut<'v> = ValueRefMut<'v, DynTensorValueType>;
/// A reference to a strongly-typed tensor [`Value`].
pub type TensorRef<'v, T> = ValueRef<'v, TensorValueType<T>>;
/// A mutable reference to a strongly-typed tensor [`Value`].
pub type TensorRefMut<'v, T> = ValueRefMut<'v, TensorValueType<T>>;

impl DowncastableTarget for DynTensorValueType {
	fn can_downcast(dtype: &ValueType) -> bool {
		matches!(dtype, ValueType::Tensor { .. })
	}

	private_impl!();
}

impl DynTensor {
	/// Construct a tensor via a given allocator with a given shape and datatype. The data in the tensor will be
	/// **uninitialized**.
	///
	/// This can be used to create a tensor with data on a certain device. For example, to create a tensor with pinned
	/// (CPU) memory for use with CUDA:
	/// ```no_run
	/// # use ort::{memory::{Allocator, MemoryInfo, MemoryType, AllocationDevice, AllocatorType}, session::Session, value::{DynTensor, TensorElementType}};
	/// # fn main() -> ort::Result<()> {
	/// # let session = Session::builder()?.commit_from_file("tests/data/upsample.onnx")?;
	/// let allocator = Allocator::new(
	/// 	&session,
	/// 	&MemoryInfo::new(AllocationDevice::CUDA_PINNED, 0, AllocatorType::Device, MemoryType::CPUInput)?
	/// )?;
	///
	/// let mut img_input = DynTensor::new(&allocator, TensorElementType::Float32, [1_usize, 128, 128, 3])?;
	/// # Ok(())
	/// # }
	/// ```
	pub fn new(allocator: &Allocator, data_type: TensorElementType, shape: impl ToShape) -> Result<DynTensor> {
		Self::new_inner(allocator, data_type, shape.to_shape()?)
	}

	fn new_inner(allocator: &Allocator, data_type: TensorElementType, shape: Shape) -> Result<DynTensor> {
		let mut value_ptr: *mut ort_sys::OrtValue = ptr::null_mut();

		let shape_ptr: *const i64 = shape.as_ptr();
		let shape_len = shape.len();

		let data_len = match data_type {
			TensorElementType::String | TensorElementType::Undefined => None,
			_ => Some(shape.num_elements().and_then(|numel| data_type.byte_size(numel)).ok_or_else(|| {
				Error::new_with_code(
					ErrorCode::InvalidArgument,
					alloc::format!("Cannot create a Tensor<{data_type}> with shape {shape:?}, because its size in bytes would overflow `usize`")
				)
			})?)
		};

		ortsys![
			unsafe CreateTensorAsOrtValue(
				allocator.ptr().cast_mut(),
				shape_ptr,
				shape_len,
				data_type.into(),
				&mut value_ptr
			)?;
			nonNull(value_ptr)
		];

		// `CreateTensorAsOrtValue` actually does not guarantee that the data allocated is zero'd out, so if we can, we
		// should do it manually.
		let memory_info = unsafe { MemoryInfo::from_tensor_value(value_ptr) };
		#[cfg(not(all(target_family = "wasm", target_os = "unknown")))] // Data is not available at this point with `ort-web`, so this would just instantly fail
		if memory_info.is_cpu_accessible()
			&& let Some(data_len) = data_len
		{
			let mut buffer_ptr: *mut ort_sys::c_void = ptr::null_mut();
			ortsys![unsafe GetTensorMutableData(value_ptr.as_ptr(), &mut buffer_ptr)?];
			if !buffer_ptr.is_null() {
				unsafe { buffer_ptr.write_bytes(0, data_len) };
			}
		}

		let inner = ValueInner::new(
			value_ptr,
			ValueType::Tensor {
				ty: data_type,
				shape,
				dimension_symbols: SymbolicDimensions::empty(shape_len)
			},
			Some(memory_info),
			Some(allocator.handle.clone()),
			ValueFlags::DROP | ValueFlags::UPGRADABLE,
			None
		);
		Ok(Value { inner, _markers: PhantomData })
	}
}

impl<Type: DefiniteTensorValueTypeMarker + ?Sized> Value<Type> {
	/// Returns a mutable pointer to the tensor's data. The pointer may be null in the case of zero-sized tensors.
	///
	/// It's important to note that the resulting pointer may not point to CPU-accessible memory. In the case of a
	/// tensor created on a different EP device, e.g. via [`Tensor::new`], the pointer returned by this function may be
	/// a CUDA pointer, which would require a separate crate (like [`cudarc`](https://crates.io/crates/cudarc)) to access.
	/// Use [`Tensor::memory_info`] & [`MemoryInfo::allocation_device`] to check which device the data resides on before
	/// accessing it.
	///
	/// ```
	/// # use ort::value::Tensor;
	/// # fn main() -> ort::Result<()> {
	/// let mut tensor = Tensor::<i64>::from_array((vec![5], vec![0, 1, 2, 3, 4]))?;
	/// let ptr = tensor.data_ptr_mut().cast::<i64>();
	/// unsafe {
	/// 	*ptr.add(3) = 42;
	/// };
	///
	/// let (_, extracted) = tensor.extract_tensor();
	/// assert_eq!(&extracted, &[0, 1, 2, 42, 4]);
	/// # Ok(())
	/// # }
	/// ```
	pub fn data_ptr_mut(&mut self) -> *mut ort_sys::c_void {
		let mut buffer_ptr: *mut ort_sys::c_void = ptr::null_mut();
		ortsys![unsafe GetTensorMutableData(self.ptr_mut(), &mut buffer_ptr).expect("failed to get tensor data")]; // infallible
		buffer_ptr
	}

	/// Returns an immutable pointer to the tensor's underlying data. The pointer may be null in the case of zero-sized
	/// tensors.
	///
	/// It's important to note that the resulting pointer may not point to CPU-accessible memory. In the case of a
	/// tensor created on a different EP device, e.g. via [`Tensor::new`], the pointer returned by this function may be
	/// a CUDA pointer, which would require a separate crate (like [`cudarc`](https://crates.io/crates/cudarc)) to access.
	/// Use [`Tensor::memory_info`] & [`MemoryInfo::allocation_device`] to check which device the data resides on before
	/// accessing it.
	///
	/// ```
	/// # use ort::value::Tensor;
	/// # fn main() -> ort::Result<()> {
	/// let tensor = Tensor::<i64>::from_array((vec![5], vec![0, 1, 2, 3, 4]))?;
	/// let ptr = tensor.data_ptr().cast::<i64>();
	/// assert_eq!(unsafe { *ptr.add(3) }, 3);
	/// # Ok(())
	/// # }
	/// ```
	pub fn data_ptr(&self) -> *const ort_sys::c_void {
		let mut buffer_ptr: *mut ort_sys::c_void = ptr::null_mut();
		ortsys![unsafe GetTensorMutableData(self.ptr().cast_mut(), &mut buffer_ptr).expect("failed to get tensor data")]; // infallible
		buffer_ptr
	}

	/// Returns information about the device this tensor is allocated on.
	///
	/// ```
	/// # use ort::{memory::{Allocator, AllocatorType, AllocationDevice, MemoryInfo, MemoryType}, session::Session, value::Tensor};
	/// # fn main() -> ort::Result<()> {
	/// let tensor = Tensor::<f32>::new(&Allocator::default(), [1_usize, 3, 224, 224])?;
	/// // Tensors are allocated on CPU by default.
	/// assert_eq!(tensor.memory_info().allocation_device(), AllocationDevice::CPU);
	///
	/// # if false {
	/// # let session = Session::builder()?.commit_from_file("tests/data/upsample.onnx")?;
	/// let cuda_allocator = Allocator::new(
	/// 	&session,
	/// 	&MemoryInfo::new(AllocationDevice::CUDA, 0, AllocatorType::Device, MemoryType::Default)?
	/// )?;
	/// let tensor = Tensor::<f32>::new(&cuda_allocator, [1_usize, 3, 224, 224])?;
	/// assert_eq!(tensor.memory_info().allocation_device(), AllocationDevice::CUDA);
	/// # }
	/// # Ok(())
	/// # }
	/// ```
	pub fn memory_info(&self) -> &MemoryInfo<'_> {
		unsafe { self.inner.memory_info.as_ref().unwrap_unchecked() }
	}

	/// Returns the size of the tensor's data in bytes, or `None` if the shape is invalid or the tensor is a string
	/// tensor.
	///
	/// ```
	/// # use ort::{memory::{Allocator, AllocatorType, AllocationDevice, MemoryInfo, MemoryType}, session::Session, value::Tensor};
	/// # fn main() -> ort::Result<()> {
	/// let tensor = Tensor::<f32>::new(&Allocator::default(), [1_usize, 3, 224, 224])?;
	/// assert_eq!(tensor.size(), Some(602_112)); // (1 * 3 * 224 * 224) * size_of::<f32>()
	/// # Ok(())
	/// # }
	pub fn size(&self) -> Option<usize> {
		let mut size = 0;
		ortsys![@ort: unsafe GetTensorSizeInBytes(self.ptr(), &mut size) as Result].ok()?;
		Some(size)
	}
}

impl<Type: DefiniteTensorValueTypeMarker + ?Sized> Value<Type> {
	/// Converts from a strongly-typed [`Tensor<T>`] to a type-erased [`DynTensor`].
	///
	/// ```
	/// # use ort::{memory::Allocator, value::Tensor};
	/// # fn main() -> ort::Result<()> {
	/// let tensor = Tensor::<f32>::new(&Allocator::default(), [1_usize, 3, 224, 224])?;
	/// let tensor_dyn = tensor.upcast();
	/// assert!(tensor_dyn.try_extract_tensor::<f32>().is_ok());
	/// assert!(tensor_dyn.try_extract_tensor::<i64>().is_err());
	/// # Ok(())
	/// # }
	/// ```
	#[inline]
	pub fn upcast(self) -> DynTensor {
		unsafe { self.transmute_type() }
	}

	/// Creates a type-erased [`DynTensorRef`] from a strongly-typed [`Tensor<T>`].
	///
	/// ```
	/// # use ort::{memory::Allocator, value::Tensor};
	/// # fn main() -> ort::Result<()> {
	/// let tensor = Tensor::<f32>::new(&Allocator::default(), [1_usize, 3, 224, 224])?;
	/// let tensor_dyn = tensor.upcast_ref();
	///
	/// let (_, original_extract) = tensor.extract_tensor();
	/// let (_, ref_extract) = tensor_dyn.try_extract_tensor::<f32>()?;
	/// assert_eq!(original_extract, ref_extract);
	/// # Ok(())
	/// # }
	/// ```
	#[inline]
	pub fn upcast_ref(&self) -> DynTensorRef<'_> {
		DynTensorRef::new(Value {
			inner: Arc::clone(&self.inner),
			_markers: PhantomData
		})
	}

	/// Converts from a strongly-typed [`Tensor<T>`] to a mutable reference to a type-erased [`DynTensor`].
	///
	/// ```
	/// # use ort::value::Tensor;
	/// # fn main() -> ort::Result<()> {
	/// let mut tensor = Tensor::<i64>::from_array((vec![5], vec![1, 2, 3, 4, 5]))?;
	/// let mut tensor_dyn = tensor.upcast_mut();
	///
	/// let (_, mut_view) = tensor_dyn.try_extract_tensor_mut::<i64>()?;
	/// mut_view[3] = 0;
	///
	/// let (_, original_view) = tensor.extract_tensor();
	/// assert_eq!(original_view, &[1, 2, 3, 0, 5]);
	/// # Ok(())
	/// # }
	/// ```
	#[inline]
	pub fn upcast_mut(&mut self) -> DynTensorRefMut<'_> {
		DynTensorRefMut::new(Value {
			inner: Arc::clone(&self.inner),
			_markers: PhantomData
		})
	}
}

impl<T: IntoTensorElementType> DowncastableTarget for TensorValueType<T> {
	fn can_downcast(dtype: &ValueType) -> bool {
		match dtype {
			ValueType::Tensor { ty, .. } => *ty == T::ELEMENT_TYPE,
			_ => false
		}
	}

	private_impl!();
}

impl<T: IntoTensorElementType> From<Value<TensorValueType<T>>> for DynValue {
	fn from(value: Value<TensorValueType<T>>) -> Self {
		value.into_dyn()
	}
}
impl From<Value<DynTensorValueType>> for DynValue {
	fn from(value: Value<DynTensorValueType>) -> Self {
		value.into_dyn()
	}
}

#[cold]
fn index_panic(shape: &Shape, index: &[i64], err: crate::Error) -> ! {
	if shape.len() != index.len() {
		panic!("Cannot index a tensor with shape {shape:?} with {} coordinate(s) {index:?}; exactly {} must be given", index.len(), shape.len());
	}
	if index.iter().zip(shape.iter()).any(|(i, dim)| !(0..*dim).contains(i)) {
		panic!("Index {index:?} is out of bounds for a tensor with shape {shape:?}");
	}
	panic!("Failed to index tensor: {err}");
}

impl<T: PrimitiveTensorElementType + Clone, const N: usize> Index<[i64; N]> for Tensor<T> {
	type Output = T;
	fn index(&self, index: [i64; N]) -> &Self::Output {
		// Interestingly, the `TensorAt` API doesn't check if the tensor is on CPU, so we have to perform the check
		// ourselves.
		if !self.memory_info().is_cpu_accessible() {
			panic!(
				"Cannot index a tensor on device `{}`, which is not CPU accessible; copy it to the CPU with `Tensor::to` first",
				self.memory_info().allocation_device().as_str()
			);
		}

		let mut out: *mut ort_sys::c_void = ptr::null_mut();
		ortsys![@ort: unsafe TensorAt(self.ptr().cast_mut(), index.as_ptr(), N, &mut out) as Result].unwrap_or_else(|e| index_panic(self.shape(), &index, e));
		ortsys![@nonNull_panic TensorAt; out];
		if T::ELEMENT_TYPE == TensorElementType::Bool {
			assert!(unsafe { *out.cast::<u8>().as_ptr() } < 2, "Boolean tensor contains values other than 0 or 1");
		}
		unsafe { out.cast::<T>().as_ref() }
	}
}
impl<T: PrimitiveTensorElementType + Clone, const N: usize> IndexMut<[i64; N]> for Tensor<T> {
	fn index_mut(&mut self, index: [i64; N]) -> &mut Self::Output {
		if !self.memory_info().is_cpu_accessible() {
			panic!(
				"Cannot index a tensor on device `{}`, which is not CPU accessible; copy it to the CPU with `Tensor::to` first",
				self.memory_info().allocation_device().as_str()
			);
		}

		let mut out: *mut ort_sys::c_void = ptr::null_mut();
		ortsys![@ort: unsafe TensorAt(self.ptr_mut(), index.as_ptr(), N, &mut out) as Result].unwrap_or_else(|e| index_panic(self.shape(), &index, e));
		ortsys![@nonNull_panic TensorAt; out];
		if T::ELEMENT_TYPE == TensorElementType::Bool {
			assert!(unsafe { *out.cast::<u8>().as_ptr() } < 2, "Boolean tensor contains values other than 0 or 1");
		}
		unsafe { out.cast::<T>().as_mut() }
	}
}

#[cfg(test)]
mod tests {
	use alloc::sync::Arc;
	use core::panic::AssertUnwindSafe;
	use std::panic::catch_unwind;

	#[cfg(feature = "ndarray")]
	use ndarray::{ArcArray1, Array1, Array2, ArrayView2, ArrayViewMut2, CowArray, ShapeBuilder};

	use super::{Shape, SymbolicDimensions, Tensor, TensorElementType};
	use crate::{
		ErrorCode, Result,
		memory::{AllocationDevice, Allocator, AllocatorType, MemoryInfo, MemoryType},
		value::{DynTensor, DynTensorRef, DynTensorRefMut, DynTensorValueType, DynValue, TensorRef, TensorRefMut, TensorValueType, ValueType}
	};

	#[test]
	fn test_tensor_value() -> Result<()> {
		let v: Vec<f32> = vec![1., 2., 3., 4., 5.];
		let value = Tensor::from_array(Array1::from_vec(v.clone()))?;
		assert_eq!(value.dtype().tensor_element_type(), Some(TensorElementType::Float32));
		assert_eq!(
			value.dtype(),
			&ValueType::Tensor {
				ty: TensorElementType::Float32,
				shape: Shape::new([v.len() as i64]),
				dimension_symbols: SymbolicDimensions::empty(1)
			}
		);

		let (shape, data) = value.extract_tensor();
		assert_eq!(&**shape, [v.len() as i64]);
		assert_eq!(data, &v);

		Ok(())
	}

	#[test]
	fn test_tensor_from_bad_shapes() -> Result<()> {
		let v: Vec<f32> = vec![1., 2., 3., 4., 5.];

		assert!(Tensor::from_array((Vec::<i64>::new(), vec![0.0])).is_ok());

		let err = TensorRef::from_array_view((vec![4i64], &*v)).expect_err("shape should not match");
		assert!(err.message().contains("[4] has 4 element(s)") && err.message().contains("has 5 element(s)"), "{err}");
		assert!(TensorRef::from_array_view((vec![67i64], &*v)).is_err());
		assert!(TensorRef::from_array_view((vec![1i64, 5, -1], &*v)).is_err());
		assert!(TensorRef::from_array_view(((), [0.0f32, 1.0].as_slice())).is_err());

		Ok(())
	}

	#[test]
	fn test_tensor_from_raw() -> Result<()> {
		let mut v: Vec<f32> = vec![1., 2., 3., 4., 5.];

		let value = unsafe {
			TensorRefMut::<f32>::from_raw(
				&MemoryInfo::new(AllocationDevice::CPU, 0, AllocatorType::Device, MemoryType::Default)?,
				v.as_mut_ptr().cast(),
				Shape::new(vec![5i64])
			)?
		};
		assert_eq!(value.dtype().tensor_element_type(), Some(TensorElementType::Float32));
		assert_eq!(
			value.dtype(),
			&ValueType::Tensor {
				ty: TensorElementType::Float32,
				shape: Shape::new([v.len() as i64]),
				dimension_symbols: SymbolicDimensions::empty(1)
			}
		);

		let (shape, data) = value.extract_tensor();
		assert_eq!(&**shape, [v.len() as i64]);
		assert_eq!(data, &v);

		assert!(value.try_upgrade().is_err());

		Ok(())
	}

	#[test]
	fn test_tensor_ref_from_raw() -> Result<()> {
		let info = MemoryInfo::default();
		let data = vec![1_i32, 2, 3, 4];

		let tensor = unsafe { TensorRef::from_raw(&info, data.as_ptr(), [2, 2]) }?;
		assert_eq!(&**tensor.shape(), [2, 2]);
		assert_eq!(tensor.extract_tensor().1, data);

		let tensor = unsafe { DynTensorRef::from_raw(&info, data.as_ptr().cast(), TensorElementType::Int32, [4]) }?;
		assert_eq!(tensor.try_extract_tensor::<i32>()?.1, data);

		let mut packed = [0x21_u8, 0x03];
		let tensor = unsafe { DynTensorRefMut::from_raw(&info, packed.as_mut_ptr().cast(), TensorElementType::Int4, [3]) }?;
		assert_eq!(tensor.element_type(), TensorElementType::Int4);
		assert_eq!(tensor.size(), Some(2));

		let strings = unsafe { DynTensorRef::from_raw(&info, data.as_ptr().cast(), TensorElementType::String, [1]) };
		assert_eq!(strings.map(|_| ()).map_err(|e| e.code()), Err(ErrorCode::InvalidArgument));
		let negative = unsafe { TensorRef::from_raw(&info, data.as_ptr(), [-1]) };
		assert_eq!(negative.map(|_| ()).map_err(|e| e.code()), Err(ErrorCode::InvalidArgument));
		Ok(())
	}

	#[test]
	fn test_empty_tensor() -> Result<()> {
		let value = Tensor::<f32>::new(&Allocator::default(), Shape::scalar())?;
		let _ = value.try_extract_tensor::<f32>()?;

		let value = Tensor::<f32>::new(&Allocator::default(), Shape::zeros(4))?;
		let _ = value.try_extract_tensor::<f32>()?;

		let value = Tensor::<f32>::new(&Allocator::default(), Shape::new([1, 0, 512]))?;
		let _ = value.try_extract_tensor::<f32>()?;

		Ok(())
	}

	#[test]
	#[cfg(feature = "ndarray")]
	fn test_tensor_lifetimes() -> Result<()> {
		let v: Vec<f32> = vec![1., 2., 3., 4., 5.];

		let arc1 = ArcArray1::from_vec(v.clone());
		let arc2 = ArcArray1::clone(&arc1);
		let value = TensorRef::from_array_view(arc2.clone())?;
		drop((arc1, arc2));

		assert_eq!(value.extract_tensor().1, &v);

		let cow = CowArray::from(Array1::from_vec(v.clone()));
		let value = TensorRef::from_array_view(&cow)?;
		assert_eq!(value.extract_tensor().1, &v);

		Ok(())
	}

	#[test]
	fn test_tensor_raw_lifetimes() -> Result<()> {
		let v: Vec<f32> = vec![1., 2., 3., 4., 5.];

		let arc = Arc::new(v.clone().into_boxed_slice());
		let shape = vec![v.len() as i64];
		let value = TensorRef::from_array_view((shape, Arc::clone(&arc)))?;
		drop(arc);
		assert_eq!(value.try_extract_tensor::<f32>()?.1, &v);

		Ok(())
	}

	#[test]
	#[cfg(feature = "ndarray")]
	fn test_string_tensor_ndarray() -> Result<()> {
		let v = Array1::from_vec(vec!["hello world".to_string(), "こんにちは世界".to_string()]);

		let value = Tensor::from_string_array(v.view())?;
		let extracted = value.try_extract_string_array()?;
		assert_eq!(extracted, v.into_dyn());

		Ok(())
	}

	#[test]
	fn test_string_tensor_raw() -> Result<()> {
		let v = vec!["hello world".to_string(), "こんにちは世界".to_string()];

		let value = Tensor::from_string_array((vec![v.len() as i64], &*v))?;
		let (extracted_shape, extracted_view) = value.try_extract_strings()?;
		assert_eq!(&**extracted_shape, [v.len() as i64]);
		assert_eq!(extracted_view, v);

		Ok(())
	}

	#[test]
	fn test_tensor_raw_inputs() -> Result<()> {
		let v: Vec<f32> = vec![1., 2., 3., 4., 5.];

		let shape = [v.len()];
		let value_arc_box = TensorRef::from_array_view((shape, Arc::new(v.clone().into_boxed_slice())))?;
		let value_box = Tensor::from_array((shape, v.clone().into_boxed_slice()))?;
		let value_vec = Tensor::from_array((shape, v.clone()))?;
		let value_slice = TensorRef::from_array_view((shape, &v[..]))?;

		assert_eq!(value_arc_box.extract_tensor().1, &v);
		assert_eq!(value_box.extract_tensor().1, &v);
		assert_eq!(value_vec.extract_tensor().1, &v);
		assert_eq!(value_slice.extract_tensor().1, &v);

		Ok(())
	}

	#[test]
	fn test_tensor_index() -> Result<()> {
		let mut tensor = Tensor::new(&Allocator::default(), Shape::new([1, 3, 224, 224]))?;

		tensor[[0, 2, 42, 42]] = 1.0;
		assert_eq!(tensor[[0, 2, 42, 42]], 1.0);

		for y in 0..224 {
			for x in 0..224 {
				tensor[[0, 1, y, x]] = -1.0;
			}
		}
		assert_eq!(tensor[[0, 1, 0, 0]], -1.0);
		assert_eq!(tensor[[0, 1, 223, 223]], -1.0);

		assert_eq!(tensor[[0, 2, 42, 42]], 1.0);

		Ok(())
	}

	#[test]
	fn test_tensor_index_panics() -> Result<()> {
		let tensor = Tensor::from_array(([2, 3], vec![0.0_f32; 6]))?;
		let panic_message = |f: &dyn Fn()| {
			let payload = catch_unwind(AssertUnwindSafe(f)).expect_err("index should panic");
			payload.downcast_ref::<String>().cloned().expect("panic message should be a string")
		};

		let message = panic_message(&|| drop(tensor[[2, 0]]));
		assert!(message.contains("[2, 0]") && message.contains("out of bounds") && message.contains("[2, 3]"), "{message}");
		let message = panic_message(&|| drop(tensor[[0, -1]]));
		assert!(message.contains("out of bounds"), "{message}");
		let message = panic_message(&|| drop(tensor[[1]]));
		assert!(message.contains("exactly 2 must be given"), "{message}");
		Ok(())
	}

	#[test]
	fn test_tensor_into_dyn_value() -> Result<()> {
		let tensor = Tensor::from_array(([2_usize], vec![1_u8, 2]))?;
		let value: DynValue = tensor.try_clone()?.into();
		assert_eq!(value.try_extract_tensor::<u8>()?.1, [1, 2]);
		let value: DynValue = DynTensor::from(tensor.upcast()).into();
		assert_eq!(value.try_extract_tensor::<u8>()?.1, [1, 2]);

		Ok(())
	}

	#[test]
	fn test_dyn_tensor_new() -> Result<()> {
		let allocator = Allocator::default();
		let strings = DynTensor::new(&allocator, TensorElementType::String, [2_usize])?;
		assert_eq!(strings.try_extract_strings()?.1, ["", ""]);

		let bools = DynTensor::new(&allocator, TensorElementType::Bool, [3_usize])?;
		assert_eq!(bools.try_extract_tensor::<bool>()?.1, [false; 3]);

		let err = DynTensor::new(&allocator, TensorElementType::Float32, [i64::MAX, i64::MAX]).expect_err("shape should be too large");
		assert_eq!(err.code(), ErrorCode::InvalidArgument);
		assert!(DynTensor::new(&allocator, TensorElementType::Float32, [-1_i64]).is_err());

		Ok(())
	}

	#[test]
	fn test_value_ref_casts() -> Result<()> {
		let mut tensor = Tensor::from_array(([2_usize], vec![1.0_f32, 2.0]))?;

		let err = tensor
			.view()
			.into_dyn()
			.downcast::<TensorValueType<i64>>()
			.expect_err("not an i64 tensor");
		assert!(err.message().starts_with("Cannot downcast &"), "{err}");
		let err = tensor
			.view_mut()
			.into_dyn()
			.downcast::<TensorValueType<i64>>()
			.expect_err("not an i64 tensor");
		assert!(err.message().starts_with("Cannot downcast &mut"), "{err}");

		assert!(tensor.view().try_upgrade().is_err());
		assert!(tensor.view_mut().try_upgrade().is_err());

		let view_mut = tensor.view_mut().into_dyn().downcast::<DynTensorValueType>()?;
		let view: DynTensorRef<'_> = view_mut.into();
		assert_eq!(view.try_extract_tensor::<f32>()?.1, [1.0, 2.0]);

		Ok(())
	}

	#[test]
	#[cfg(feature = "ndarray")]
	fn test_tensor_from_ndarray_layouts() -> Result<()> {
		let data = Array2::from_shape_vec((2, 3), vec![1.0_f32, 2.0, 3.0, 4.0, 5.0, 6.0]).expect("");

		let transposed = data.t().to_owned();
		assert!(!transposed.is_standard_layout());
		let tensor = Tensor::from_array(transposed)?;
		assert_eq!(&**tensor.shape(), [3, 2]);
		assert_eq!(tensor.extract_tensor().1, [1.0, 4.0, 2.0, 5.0, 3.0, 6.0]);

		let fortran = Array2::<f32>::zeros((2, 2).f());
		assert!(Tensor::from_array(fortran)?.extract_tensor().1.iter().all(|x| *x == 0.0));

		let err = TensorRef::from_array_view(data.t()).expect_err("layout should be non-contiguous");
		assert!(err.message().contains("shape [3, 2] and strides [1, 3]"), "{err}");
		let strided: ArrayView2<'_, f32> = data.slice(ndarray::s![.., ..;2]);
		assert!(TensorRef::from_array_view(strided).is_err());
		assert!(TensorRef::from_array_view(&data)?.extract_tensor().1.len() == 6);

		let mut data = data;
		assert_eq!(TensorRef::from_array_view(&mut data)?.extract_tensor().1.len(), 6);
		{
			let view: ArrayViewMut2<'_, f32> = data.view_mut();
			assert_eq!(TensorRef::from_array_view(view)?.extract_tensor().1.len(), 6);
		}
		{
			let mut tensor = TensorRefMut::from_array_view_mut(&mut data)?;
			tensor.extract_tensor_mut().1[0] = 100.0;
		}
		{
			let mut tensor = TensorRefMut::from_array_view_mut(data.view_mut())?;
			tensor.extract_tensor_mut().1[1] = 200.0;
		}
		assert_eq!(data[[0, 0]], 100.0);
		assert_eq!(data[[0, 1]], 200.0);

		let mut transposed = data.view_mut().reversed_axes();
		assert!(TensorRefMut::from_array_view_mut(transposed.view_mut()).is_err());
		Ok(())
	}

	#[test]
	fn test_tensor_from_raw_slices() -> Result<()> {
		let mut v = vec![1_i32, 2, 3, 4];
		assert_eq!(TensorRef::from_array_view(([4_usize], v.as_mut_slice()))?.extract_tensor().1, [1, 2, 3, 4]);
		{
			let mut tensor = TensorRefMut::from_array_view_mut(([2_usize, 2], v.as_mut_slice()))?;
			tensor.extract_tensor_mut().1[3] = 40;
		}
		assert_eq!(v[3], 40);
		assert!(TensorRefMut::from_array_view_mut(([3_usize], v.as_mut_slice())).is_err());

		let arc: Arc<[i32]> = Arc::from(v.clone());
		assert_eq!(TensorRef::from_array_view(([4_usize], arc))?.extract_tensor().1, [1, 2, 3, 40]);

		let scalar = Tensor::from_array(((), vec![7_i32]))?;
		assert_eq!(scalar.shape().len(), 0);
		assert!(Tensor::from_array(((), vec![1_i32, 2])).is_err());

		assert_eq!(TensorRef::from_array_view(([4], &v))?.extract_tensor().1, v);
		assert_eq!(TensorRef::from_array_view(([1, 2], &[3_i64, 4]))?.extract_tensor().1, [3, 4]);

		Ok(())
	}
}
