use alloc::{boxed::Box, ffi::CString, format, string::String, sync::Arc, vec::Vec};
use core::{
	any::Any,
	ffi::c_void,
	marker::PhantomData,
	mem,
	ptr::{self, NonNull}
};

#[cfg(feature = "ndarray")]
use ndarray::{ArcArray, Array, ArrayView, ArrayViewMut, CowArray, Dimension};

use super::{DynTensor, PrimitiveTensorElementType, Shape, SymbolicDimensions, Tensor, TensorElementType, TensorRef, TensorRefMut, Utf8Data};
use crate::{
	AsPointer,
	error::{Error, ErrorCode, Result},
	memory::{Allocator, MemoryInfo},
	ortsys,
	util::run_on_drop,
	value::{DynTensorRef, DynTensorRefMut, ToShape, Value, ValueFlags, ValueInner, ValueType, impl_tensor::extract::num_elements}
};

impl Tensor<String> {
	/// Construct a [`Tensor`] from an array of strings.
	///
	/// String tensors can be created from:
	/// - (with feature `ndarray`) a shared reference to a [`ndarray::CowArray`] (`&CowArray<'_, T, D>`) or
	///   [`ndarray::Array`] (`&Array<T, D>`);
	/// - (with feature `ndarray`) an [`ndarray::ArcArray`] or [`ndarray::ArrayView`];
	/// - a tuple of `(shape, data)` where:
	///   * `shape` is one of `Vec<I>`, `[I; N]` or `&[I]`, where `I` is `i64` or `usize`, and
	///   * `data` is one of `&[T]`, `Arc<[T]>`, or `Arc<Box<[T]>>`.
	///
	/// ```
	/// # use ort::{session::Session, value::Tensor};
	/// # fn main() -> ort::Result<()> {
	/// // Create a string tensor from a raw data vector
	/// let data = vec!["hello", "world"];
	/// let value = Tensor::from_string_array(([data.len()], &*data))?;
	///
	/// // Create a string tensor from an `ndarray::Array`
	/// #[cfg(feature = "ndarray")]
	/// let value = Tensor::from_string_array(&ndarray::Array::from_shape_vec((1,), vec!["document".to_owned()]).unwrap())?;
	/// # 	Ok(())
	/// # }
	/// ```
	pub fn from_string_array<T: Utf8Data>(input: impl TensorArrayData<T>) -> Result<Tensor<String>> {
		let mut value_ptr: *mut ort_sys::OrtValue = ptr::null_mut();
		let mut allocator = Allocator::default();

		let (shape, data, _guard) = input.ref_parts()?;
		let shape_ptr: *const i64 = shape.as_ptr();
		let shape_len = shape.len();

		// create null-terminated copies of each string, as per `FillStringTensor` docs
		let null_terminated_copies: Vec<CString> = data
			.iter()
			.enumerate()
			.map(|(i, elt)| {
				CString::new(elt.as_utf8_bytes()).map_err(|e| {
					Error::new(format!(
						"Cannot create a string tensor; the string at index {i} contains a NUL byte at position {}, which ONNX Runtime would treat as the end of the string",
						e.nul_position()
					))
				})
			})
			.collect::<Result<Vec<_>>>()?;
		let string_pointers = null_terminated_copies.iter().map(|cstring| cstring.as_ptr()).collect::<Vec<_>>();

		// create tensor without data -- data is filled in later
		ortsys![
			unsafe CreateTensorAsOrtValue(allocator.ptr_mut(), shape_ptr, shape_len, TensorElementType::String.into(), &mut value_ptr)?;
			nonNull(value_ptr)
		];

		let guard = run_on_drop(|| ortsys![unsafe ReleaseValue(value_ptr.as_ptr())]);
		ortsys![unsafe FillStringTensor(value_ptr.as_ptr(), string_pointers.as_ptr(), string_pointers.len())?];
		mem::forget(guard);

		let memory_info = allocator.memory_info().to_owned();
		Ok(Value {
			inner: ValueInner::new(
				value_ptr,
				ValueType::Tensor {
					ty: TensorElementType::String,
					shape,
					dimension_symbols: SymbolicDimensions::empty(shape_len)
				},
				Some(memory_info),
				Some(allocator.handle),
				ValueFlags::DROP | ValueFlags::UPGRADABLE,
				None
			),
			_markers: PhantomData
		})
	}
}

impl<T: PrimitiveTensorElementType> Tensor<T> {
	/// Construct a tensor via a given allocator with a given shape and datatype. The data in the tensor will be
	/// **uninitialized**.
	///
	/// This can be used to create a tensor with data on a certain device. For example, to create a tensor with pinned
	/// (CPU) memory for use with CUDA:
	/// ```no_run
	/// # use ort::{memory::{Allocator, MemoryInfo, MemoryType, AllocationDevice, AllocatorType}, session::Session, value::Tensor};
	/// # fn main() -> ort::Result<()> {
	/// # let session = Session::builder()?.commit_from_file("tests/data/upsample.onnx")?;
	/// let allocator = Allocator::new(
	/// 	&session,
	/// 	&MemoryInfo::new(AllocationDevice::CUDA_PINNED, 0, AllocatorType::Device, MemoryType::CPUInput)?
	/// )?;
	///
	/// let mut img_input = Tensor::<f32>::new(&allocator, [1_usize, 128, 128, 3])?;
	/// # Ok(())
	/// # }
	/// ```
	pub fn new(allocator: &Allocator, shape: impl ToShape) -> Result<Tensor<T>> {
		let tensor = DynTensor::new(allocator, T::ELEMENT_TYPE, shape)?;
		Ok(unsafe { tensor.transmute_type() })
	}

	/// Construct an owned tensor from an array of data.
	///
	/// Owned tensors can be created from:
	/// - (with feature `ndarray`) an owned [`ndarray::Array`], or
	/// - a tuple of `(shape, data)` where:
	///   * `shape` is one of `Vec<I>`, `[I]` or `&[I]`, where `I` is `i64` or `usize`, and
	///   * `data` is one of `Vec<T>` or `Box<[T]>`.
	///
	/// ```
	/// # use ort::value::Tensor;
	/// # fn main() -> ort::Result<()> {
	/// // Create a tensor from a raw data vector
	/// let tensor = Tensor::from_array(([1usize, 2, 3], vec![1.0_f32, 2.0, 3.0, 4.0, 5.0, 6.0].into_boxed_slice()))?;
	///
	/// // Create a tensor from an `ndarray::Array`
	/// #[cfg(feature = "ndarray")]
	/// let tensor = Tensor::from_array(ndarray::Array4::<f32>::zeros((1, 16, 16, 3)))?;
	/// # 	Ok(())
	/// # }
	/// ```
	///
	/// When passing an [`ndarray::Array`], the array may be copied in order to convert it to a contiguous layout if it
	/// is not already. When creating a tensor from a `Vec` or boxed slice, the data is assumed to already be in
	/// contiguous layout.
	///
	/// Creating string tensors requires a separate method; see [`Tensor::from_string_array`].
	pub fn from_array(input: impl OwnedTensorArrayData<T>) -> Result<Tensor<T>> {
		let TensorArrayDataParts { shape, ptr, guard } = input.into_parts()?;
		tensor_from_array(&MemoryInfo::default(), shape, true, ptr.as_ptr().cast(), T::ELEMENT_TYPE, guard).map(|tensor| unsafe { tensor.transmute_type() })
	}
}

fn tensor_from_array(
	memory_info: &MemoryInfo<'_>,
	shape: Shape,
	owned: bool,
	data: *mut c_void,
	element_type: TensorElementType,
	guard: Option<Box<dyn Any + Send + Sync>>
) -> Result<DynTensor> {
	let mut value_ptr: *mut ort_sys::OrtValue = ptr::null_mut();

	let Some(byte_len) = shape.num_elements().and_then(|numel| element_type.byte_size(numel)) else {
		return Err(Error::new_with_code(
			ErrorCode::InvalidArgument,
			match element_type {
				TensorElementType::String => String::from("Cannot create a string tensor from raw data; use `Tensor::from_string_array` instead"),
				TensorElementType::Undefined => String::from("Cannot create a tensor with an undefined element type"),
				_ => format!("Cannot create a Tensor<{element_type}> with shape {shape:?}, because its size in bytes would overflow `usize`")
			}
		));
	};

	ortsys![
		unsafe CreateTensorWithDataAsOrtValue(
			memory_info.ptr(),
			data,
			byte_len,
			shape.as_ptr(),
			shape.len(),
			element_type.into(),
			&mut value_ptr
		)?;
		nonNull(value_ptr)
	];

	let dtype = ValueType::Tensor {
		ty: element_type,
		dimension_symbols: SymbolicDimensions::empty(shape.len()),
		shape
	};

	let mut flags = ValueFlags::DROP;
	if owned {
		flags = flags | ValueFlags::UPGRADABLE;
	}

	Ok(DynTensor {
		inner: ValueInner::new(value_ptr, dtype, Some(unsafe { MemoryInfo::from_tensor_value(value_ptr) }), None, flags, guard),
		_markers: PhantomData
	})
}

impl<'a, T: PrimitiveTensorElementType> TensorRef<'a, T> {
	/// Construct a tensor from borrowed data.
	///
	/// Borrowed tensors can be created from:
	/// - (with feature `ndarray`) a shared reference to a [`ndarray::CowArray`] (`&CowArray<'_, T, D>`) or
	///   [`ndarray::Array`] (`&Array<T, D>`);
	/// - (with feature `ndarray`) an [`ndarray::ArcArray`] or [`ndarray::ArrayView`];
	/// - a tuple of `(shape, data)` where:
	///   * `shape` is one of `Vec<I>`, `[I; N]` or `&[I]`, where `I` is `i64` or `usize`, and
	///   * `data` is one of `&[T]`, `Arc<[T]>`, or `Arc<Box<[T]>>`.
	///
	/// ```
	/// # use ort::value::TensorRef;
	/// # fn main() -> ort::Result<()> {
	/// // Create a tensor from a raw data vector
	/// let data = vec![1.0_f32, 2.0, 3.0, 4.0, 5.0, 6.0];
	/// let tensor = TensorRef::from_array_view(([1usize, 2, 3], &*data))?;
	///
	/// // Create a tensor from an `ndarray::Array`
	/// # #[cfg(feature = "ndarray")]
	/// # {
	/// let array = ndarray::Array4::<f32>::zeros((1, 16, 16, 3));
	/// let tensor = TensorRef::from_array_view(array.view())?;
	/// # }
	/// # 	Ok(())
	/// # }
	/// ```
	///
	/// When passing an [`ndarray`] type, the data **must** have a contiguous memory layout, or else an error will be
	/// returned. See [`ndarray::ArrayRef::as_standard_layout`] to convert an array to a contiguous layout.
	pub fn from_array_view(input: impl TensorArrayData<T> + 'a) -> Result<TensorRef<'a, T>> {
		let (shape, data, guard) = input.ref_parts()?;
		tensor_from_array(&MemoryInfo::default(), shape, false, data.as_ptr() as *mut _, T::ELEMENT_TYPE, guard)
			.map(|tensor| TensorRef::new(unsafe { tensor.transmute_type() }))
	}

	/// Create a tensor view from a raw pointer and shape.
	///
	/// The size of the data is determined by `T` and the given shape, so the given buffer must be at least
	/// `shape.num_elements() * size_of::<T>()` bytes.
	///
	/// See [`TensorRefMut::from_raw`] for more information.
	///
	/// # Safety
	/// - `data` must point to memory on the device described by `info`, valid for reads of the size described above,
	///   and be properly aligned for the element type.
	/// - The memory must contain initialized, valid values of the element type.
	/// - The memory must stay valid for the lifetime `'a` of the returned view, and must not be written to during that
	///   time.
	pub unsafe fn from_raw(info: &MemoryInfo, data: *const T, shape: impl ToShape) -> Result<TensorRef<'a, T>> {
		tensor_from_array(info, shape.to_shape()?, false, data.cast_mut().cast(), T::ELEMENT_TYPE, None)
			.map(|tensor| TensorRef::new(unsafe { tensor.transmute_type() }))
	}
}

impl<'a, T: PrimitiveTensorElementType> TensorRefMut<'a, T> {
	/// Construct a mutable tensor view from borrowed data. Modifying data through this view will modify the
	/// underlying buffer as well.
	///
	/// Mutably borrowed tensors can be created from:
	/// - (with feature `ndarray`) an exclusive reference to an [`ndarray::Array`] (`&mut Array<T, D>`);
	/// - (with feature `ndarray`) an [`ndarray::ArrayViewMut`];
	/// - a tuple of `(shape, &mut [T])`, where `shape` is one of `Vec<I>`, `[I; N]` or `&[I]`, where `I` is `i64` or
	///   `usize`.
	///
	/// ```
	/// # use ort::value::TensorRefMut;
	/// # fn main() -> ort::Result<()> {
	/// // Create a tensor from a raw data vector
	/// let mut data = vec![1.0_f32, 2.0, 3.0, 4.0, 5.0, 6.0];
	/// let tensor = TensorRefMut::from_array_view_mut(([1usize, 2, 3], &mut *data))?;
	///
	/// // Create a tensor from an `ndarray::Array`
	/// # #[cfg(feature = "ndarray")]
	/// # {
	/// let mut array = ndarray::Array4::<f32>::zeros((1, 16, 16, 3));
	/// let tensor = TensorRefMut::from_array_view_mut(array.view_mut())?;
	/// # }
	/// # 	Ok(())
	/// # }
	/// ```
	///
	/// When passing an [`ndarray`] type, the data **must** have a contiguous memory layout, or else an error will be
	/// returned. See [`ndarray::ArrayRef::as_standard_layout`] to convert an array to a contiguous layout.
	pub fn from_array_view_mut(mut input: impl TensorArrayDataMut<T> + 'a) -> Result<TensorRefMut<'a, T>> {
		let (shape, data, guard) = input.ref_parts_mut()?;
		tensor_from_array(&MemoryInfo::default(), shape, false, data.as_ptr() as *mut _, T::ELEMENT_TYPE, guard)
			.map(|tensor| TensorRefMut::new(unsafe { tensor.transmute_type() }))
	}

	/// Create a mutable tensor view from a raw pointer and shape.
	///
	/// The length of data is determined by `T` and the given shape, so the given buffer must be at least
	/// `shape.num_elements() * size_of::<T>()` bytes.
	///
	/// This function can be used to create data from raw device memory, e.g. to directly provide data to an execution
	/// provider. For instance, to create a tensor from a raw CUDA buffer using [`cudarc`](https://docs.rs/cudarc):
	/// ```ignore
	/// let device = CudaDevice::new(0)?;
	/// let device_data = device.htod_sync_copy(&input_data)?;
	///
	/// let tensor: TensorRefMut<'_, f32> = unsafe {
	/// 	TensorRefMut::from_raw(
	/// 		&MemoryInfo::new(AllocationDevice::CUDA, 0, AllocatorType::Device, MemoryType::Default)?,
	/// 		(*device_data.device_ptr() as usize as *mut ()).cast(),
	/// 		Shape::new([1, 3, 512, 512])
	/// 	)?
	/// };
	/// ```
	///
	/// # Safety
	/// - `data` must point to memory on the device described by `info`, valid for reads & writes of the size described
	///   above, and be properly aligned for the element type.
	/// - The memory must contain initialized, valid values of the element type.
	/// - The memory must stay valid for the lifetime `'a` of the returned view, and must not be accessed through any
	///   other pointer during that time.
	pub unsafe fn from_raw(info: &MemoryInfo, data: *mut T, shape: impl ToShape) -> Result<TensorRefMut<'a, T>> {
		tensor_from_array(info, shape.to_shape()?, false, data.cast(), T::ELEMENT_TYPE, None)
			.map(|tensor| TensorRefMut::new(unsafe { tensor.transmute_type() }))
	}
}

impl<'a> DynTensorRef<'a> {
	/// Create a tensor view from a raw pointer, shape, and element type.
	///
	/// The given buffer must be at least as large as [`element_type.byte_size(shape.num_elements())`]. String tensors
	/// cannot be created with this function.
	///
	/// See [`TensorRefMut::from_raw`] for more information.
	///
	/// # Safety
	/// - `data` must point to memory on the device described by `info`, valid for reads of the size described above,
	///   and be properly aligned for the element type.
	/// - The memory must contain initialized, valid values of the element type.
	/// - The memory must stay valid for the lifetime `'a` of the returned view, and must not be written to during that
	///   time.
	///
	/// [`element_type.byte_size(shape.num_elements())`]: TensorElementType::byte_size
	pub unsafe fn from_raw(info: &MemoryInfo, data: *const c_void, element_type: TensorElementType, shape: impl ToShape) -> Result<DynTensorRef<'a>> {
		tensor_from_array(info, shape.to_shape()?, false, data.cast_mut(), element_type, None).map(DynTensorRef::new)
	}
}

impl<'a> DynTensorRefMut<'a> {
	/// Create a mutable tensor view from a raw pointer, shape, and element type.
	///
	/// The given buffer must be at least as large as [`element_type.byte_size(shape.num_elements())`]. String tensors
	/// can't be created with this function.
	///
	/// See [`TensorRefMut::from_raw`] for more information.
	///
	/// # Safety
	/// - `data` must point to memory on the device described by `info`, valid for reads & writes of the size described
	///   above, and be properly aligned for the element type.
	/// - The memory must contain initialized, valid values of the element type.
	/// - The memory must stay valid for the lifetime `'a` of the returned view, and must not be accessed through any
	///   other pointer during that time.
	///
	/// [`element_type.byte_size(shape.num_elements())`]: TensorElementType::byte_size
	pub unsafe fn from_raw(info: &MemoryInfo, data: *mut c_void, element_type: TensorElementType, shape: impl ToShape) -> Result<DynTensorRefMut<'a>> {
		tensor_from_array(info, shape.to_shape()?, false, data, element_type, None).map(DynTensorRefMut::new)
	}
}

#[diagnostic::on_unimplemented(
	message = "`{Self}` can't be borrowed as tensor data",
	label = "expected a reference to or view of an `ndarray` array, or a tuple of `(shape, &[T])`",
	note = "accepted types are `&Array`, `ArrayView`, `ArcArray`, `&CowArray`, and `(shape, data)` where `data` is `&[T]`, `&Vec<T>`, `&[T; N]`, or `Arc<[T]>`",
	note = "to give the tensor ownership of an `Array` or `Vec`, use `Tensor::from_array` instead",
	note = "if this is an `ndarray` type, make sure your crate depends on the same version of `ndarray` as `ort` (0.17), and that `ort`'s `ndarray` feature is enabled"
)]
pub trait TensorArrayData<I> {
	#[allow(clippy::type_complexity)]
	#[doc(hidden)]
	fn ref_parts(&self) -> Result<(Shape, &[I], Option<Box<dyn Any + Send + Sync>>)>;

	private_trait!();
}

#[diagnostic::on_unimplemented(
	message = "`{Self}` can't be mutably borrowed as tensor data",
	label = "expected `&mut Array`, `ArrayViewMut`, or a tuple of `(shape, &mut [T])`",
	note = "to use a `Vec` or array, convert it to a slice first: `(shape, vec.as_mut_slice())`",
	note = "if this is an `ndarray` type, make sure your crate depends on the same version of `ndarray` as `ort` (0.17), and that `ort`'s `ndarray` feature is enabled"
)]
pub trait TensorArrayDataMut<I>: TensorArrayData<I> {
	#[allow(clippy::type_complexity)]
	#[doc(hidden)]
	fn ref_parts_mut(&mut self) -> Result<(Shape, &mut [I], Option<Box<dyn Any + Send + Sync>>)>;

	private_trait!();
}

#[diagnostic::on_unimplemented(
	message = "an owned tensor can't be created from `{Self}`",
	label = "expected an owned `ndarray::Array`, or a tuple of `(shape, Vec<T>)` or `(shape, Box<[T]>)`",
	note = "the shape comes first, and all elements go in one flat `Vec`: `([2, 3], vec![1.0_f32, 2.0, 3.0, 4.0, 5.0, 6.0])`",
	note = "to borrow data instead of taking ownership of it, use `TensorRef::from_array_view`",
	note = "if this is an `ndarray` type, make sure your crate depends on the same version of `ndarray` as `ort` (0.17), and that `ort`'s `ndarray` feature is enabled"
)]
pub trait OwnedTensorArrayData<I> {
	#[doc(hidden)]
	fn into_parts(self) -> Result<TensorArrayDataParts<I>>;

	private_trait!();
}

#[doc(hidden)]
pub struct TensorArrayDataParts<I> {
	pub(crate) shape: Shape,
	pub(crate) ptr: NonNull<I>,
	pub(crate) guard: Option<Box<dyn Any + Send + Sync>>
}

fn shape_for_data(shape: &impl ToShape, len: usize) -> Result<Shape> {
	let shape = shape.to_shape()?;
	let numel = num_elements(&shape)?;
	if numel != len {
		return Err(Error::new_with_code(
			ErrorCode::InvalidArgument,
			format!("Cannot create a tensor from raw data; a tensor with shape {shape:?} has {numel} element(s), but the data provided has {len} element(s)")
		));
	}
	Ok(shape)
}

#[cfg(feature = "ndarray")]
#[cold]
fn non_contiguous_error(shape: &[usize], strides: &[isize]) -> Error {
	Error::new(format!(
		"Cannot borrow an array with shape {shape:?} and strides {strides:?} as a tensor, because its elements are not contiguous in row-major order (the array may have been transposed, sliced, reversed, or broadcast); copy it to a contiguous array with `array.as_standard_layout().into_owned()` first, or pass an owned array to `Tensor::from_array`"
	))
}

#[cfg(feature = "ndarray")]
#[cfg_attr(docsrs, doc(cfg(feature = "ndarray")))]
impl<T: Clone + Send + Sync + 'static, D: Dimension + 'static> TensorArrayData<T> for &CowArray<'_, T, D> {
	fn ref_parts(&self) -> Result<(Shape, &[T], Option<Box<dyn Any + Send + Sync>>)> {
		let shape = self.shape().iter().map(|d| *d as i64).collect();
		let data = self.as_slice().ok_or_else(|| non_contiguous_error(self.shape(), self.strides()))?;
		Ok((shape, data, None))
	}

	private_impl!();
}

#[cfg(feature = "ndarray")]
#[cfg_attr(docsrs, doc(cfg(feature = "ndarray")))]
impl<T: Clone + Send + Sync + 'static, D: Dimension + 'static> TensorArrayData<T> for ArcArray<T, D> {
	fn ref_parts(&self) -> Result<(Shape, &[T], Option<Box<dyn Any + Send + Sync>>)> {
		let shape = self.shape().iter().map(|d| *d as i64).collect();
		let data = self.as_slice().ok_or_else(|| non_contiguous_error(self.shape(), self.strides()))?;
		Ok((shape, data, Some(Box::new(self.clone()))))
	}

	private_impl!();
}

#[cfg(feature = "ndarray")]
#[cfg_attr(docsrs, doc(cfg(feature = "ndarray")))]
impl<T: Clone + Send + Sync + 'static, D: Dimension + 'static> TensorArrayData<T> for &Array<T, D> {
	fn ref_parts(&self) -> Result<(Shape, &[T], Option<Box<dyn Any + Send + Sync>>)> {
		let shape = self.shape().iter().map(|d| *d as i64).collect();
		let data = self.as_slice().ok_or_else(|| non_contiguous_error(self.shape(), self.strides()))?;
		Ok((shape, data, None))
	}

	private_impl!();
}

#[cfg(feature = "ndarray")]
#[cfg_attr(docsrs, doc(cfg(feature = "ndarray")))]
impl<T: Clone + 'static, D: Dimension + 'static> TensorArrayData<T> for &mut Array<T, D> {
	fn ref_parts(&self) -> Result<(Shape, &[T], Option<Box<dyn Any + Send + Sync>>)> {
		let shape = self.shape().iter().map(|d| *d as i64).collect();
		let data = self.as_slice().ok_or_else(|| non_contiguous_error(self.shape(), self.strides()))?;
		Ok((shape, data, None))
	}

	private_impl!();
}

#[cfg(feature = "ndarray")]
#[cfg_attr(docsrs, doc(cfg(feature = "ndarray")))]
impl<T: Clone + Send + Sync + 'static, D: Dimension + 'static> OwnedTensorArrayData<T> for Array<T, D> {
	fn into_parts(self) -> Result<TensorArrayDataParts<T>> {
		if self.is_standard_layout() {
			// We can avoid the copy here and use the data as is
			let mut this = Box::new(self);
			let shape: Shape = this.shape().iter().map(|d| *d as i64).collect();
			// SAFETY: ndarrays internally store their pointer as NonNull
			let ptr = unsafe { NonNull::new_unchecked(this.as_mut_ptr()) };
			assert_eq!(Some(this.len()), shape.num_elements());
			Ok(TensorArrayDataParts { shape, ptr, guard: Some(this) })
		} else {
			// Need to do a copy here to get data in to standard layout
			let mut contiguous_array = self.as_standard_layout().into_owned();
			let shape: Shape = contiguous_array.shape().iter().map(|d| *d as i64).collect();
			// SAFETY: ndarrays internally store their pointer as NonNull
			let ptr = unsafe { NonNull::new_unchecked(contiguous_array.as_mut_ptr()) };
			assert_eq!(Some(contiguous_array.len()), shape.num_elements());
			Ok(TensorArrayDataParts {
				shape,
				ptr,
				guard: Some(Box::new(contiguous_array))
			})
		}
	}

	private_impl!();
}

#[cfg(feature = "ndarray")]
#[cfg_attr(docsrs, doc(cfg(feature = "ndarray")))]
impl<T: Clone + Send + Sync + 'static, D: Dimension + 'static> TensorArrayData<T> for ArrayView<'_, T, D> {
	fn ref_parts(&self) -> Result<(Shape, &[T], Option<Box<dyn Any + Send + Sync>>)> {
		let shape = self.shape().iter().map(|d| *d as i64).collect();
		let data = self.as_slice().ok_or_else(|| non_contiguous_error(self.shape(), self.strides()))?;
		Ok((shape, data, None))
	}

	private_impl!();
}

#[cfg(feature = "ndarray")]
#[cfg_attr(docsrs, doc(cfg(feature = "ndarray")))]
impl<T: Clone + Send + Sync + 'static, D: Dimension + 'static> TensorArrayData<T> for ArrayViewMut<'_, T, D> {
	fn ref_parts(&self) -> Result<(Shape, &[T], Option<Box<dyn Any + Send + Sync>>)> {
		let shape = self.shape().iter().map(|d| *d as i64).collect();
		let data = self.as_slice().ok_or_else(|| non_contiguous_error(self.shape(), self.strides()))?;
		Ok((shape, data, None))
	}

	private_impl!();
}

#[cfg(feature = "ndarray")]
#[cfg_attr(docsrs, doc(cfg(feature = "ndarray")))]
impl<T: Clone + Send + Sync + 'static, D: Dimension + 'static> TensorArrayDataMut<T> for ArrayViewMut<'_, T, D> {
	fn ref_parts_mut(&mut self) -> Result<(Shape, &mut [T], Option<Box<dyn Any + Send + Sync>>)> {
		if !self.is_standard_layout() {
			return Err(non_contiguous_error(self.shape(), self.strides()));
		}
		let shape = self.shape().iter().map(|d| *d as i64).collect();
		let data = self.as_slice_mut().expect("array should be in standard layout");
		Ok((shape, data, None))
	}

	private_impl!();
}

#[cfg(feature = "ndarray")]
#[cfg_attr(docsrs, doc(cfg(feature = "ndarray")))]
impl<T: Clone + Send + Sync + 'static, D: Dimension + 'static> TensorArrayDataMut<T> for &mut Array<T, D> {
	fn ref_parts_mut(&mut self) -> Result<(Shape, &mut [T], Option<Box<dyn Any + Send + Sync>>)> {
		if !self.is_standard_layout() {
			return Err(non_contiguous_error(self.shape(), self.strides()));
		}
		let shape = self.shape().iter().map(|d| *d as i64).collect();
		let data = self.as_slice_mut().expect("array should be in standard layout");
		Ok((shape, data, None))
	}

	private_impl!();
}

impl<T: Clone + Send + Sync, D: ToShape> TensorArrayData<T> for (D, &[T]) {
	fn ref_parts(&self) -> Result<(Shape, &[T], Option<Box<dyn Any + Send + Sync>>)> {
		let shape = shape_for_data(&self.0, self.1.len())?;
		Ok((shape, self.1, None))
	}

	private_impl!();
}

impl<T: Clone + Send + Sync, D: ToShape> TensorArrayData<T> for (D, &Vec<T>) {
	fn ref_parts(&self) -> Result<(Shape, &[T], Option<Box<dyn Any + Send + Sync>>)> {
		let shape = shape_for_data(&self.0, self.1.len())?;
		Ok((shape, self.1, None))
	}

	private_impl!();
}

impl<T: Clone + Send + Sync, D: ToShape, const N: usize> TensorArrayData<T> for (D, &[T; N]) {
	fn ref_parts(&self) -> Result<(Shape, &[T], Option<Box<dyn Any + Send + Sync>>)> {
		let shape = shape_for_data(&self.0, N)?;
		Ok((shape, self.1, None))
	}

	private_impl!();
}

impl<T: Clone + Send + Sync, D: ToShape> TensorArrayData<T> for (D, &mut [T]) {
	fn ref_parts(&self) -> Result<(Shape, &[T], Option<Box<dyn Any + Send + Sync>>)> {
		let shape = shape_for_data(&self.0, self.1.len())?;
		Ok((shape, self.1, None))
	}

	private_impl!();
}

impl<T: Clone + Send + Sync + 'static, D: ToShape> TensorArrayDataMut<T> for (D, &mut [T]) {
	fn ref_parts_mut(&mut self) -> Result<(Shape, &mut [T], Option<Box<dyn Any + Send + Sync>>)> {
		let shape = shape_for_data(&self.0, self.1.len())?;
		Ok((shape, self.1, None))
	}

	private_impl!();
}

impl<T: Clone + Send + Sync + 'static, D: ToShape> OwnedTensorArrayData<T> for (D, Vec<T>) {
	fn into_parts(mut self) -> Result<TensorArrayDataParts<T>> {
		let shape = shape_for_data(&self.0, self.1.len())?;
		// SAFETY: A `Vec` always has a non-null pointer.
		let ptr = unsafe { NonNull::new_unchecked(self.1.as_mut_ptr()) };
		assert_eq!(shape.num_elements(), Some(self.1.len()));
		Ok(TensorArrayDataParts {
			shape,
			ptr,
			guard: Some(Box::new(self.1))
		})
	}

	private_impl!();
}

impl<T: Clone + Send + Sync + 'static, D: ToShape> OwnedTensorArrayData<T> for (D, Box<[T]>) {
	fn into_parts(mut self) -> Result<TensorArrayDataParts<T>> {
		let shape = shape_for_data(&self.0, self.1.len())?;
		// SAFETY: A `Box` always has a non-null pointer.
		let ptr = unsafe { NonNull::new_unchecked(self.1.as_mut_ptr()) };
		assert_eq!(shape.num_elements(), Some(self.1.len()));
		Ok(TensorArrayDataParts {
			shape,
			ptr,
			guard: Some(Box::new(self.1))
		})
	}

	private_impl!();
}

impl<T: Clone + Send + Sync + 'static, D: ToShape> TensorArrayData<T> for (D, Arc<[T]>) {
	fn ref_parts(&self) -> Result<(Shape, &[T], Option<Box<dyn Any + Send + Sync>>)> {
		let shape = shape_for_data(&self.0, self.1.len())?;
		let data = &*self.1;
		Ok((shape, data, Some(Box::new(self.1.clone()))))
	}

	private_impl!();
}

impl<T: Clone + Send + Sync + 'static, D: ToShape> TensorArrayData<T> for (D, Arc<Box<[T]>>) {
	fn ref_parts(&self) -> Result<(Shape, &[T], Option<Box<dyn Any + Send + Sync>>)> {
		let shape = shape_for_data(&self.0, self.1.len())?;
		let data = &*self.1;
		Ok((shape, data, Some(Box::new(self.1.clone()))))
	}

	private_impl!();
}
