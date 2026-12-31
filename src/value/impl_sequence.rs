use alloc::{boxed::Box, format, sync::Arc, vec::Vec};
use core::{
	fmt::{self, Debug, Display},
	marker::PhantomData,
	ptr::{self, NonNull}
};

use super::{DowncastableTarget, Value, ValueInner, ValueRef, ValueRefMut, ValueType, ValueTypeMarker, format_value_type};
use crate::{
	AsPointer, ErrorCode,
	error::{Error, Result},
	memory::Allocator,
	ortsys,
	value::{DynValue, TensorElementType, ValueFlags}
};

pub(crate) struct SequenceBacking(pub(crate) Vec<Arc<ValueInner>>);

pub trait SequenceValueTypeMarker: ValueTypeMarker {
	private_trait!();
}

#[derive(Debug)]
pub struct DynSequenceValueType;
impl ValueTypeMarker for DynSequenceValueType {
	fn fmt(f: &mut fmt::Formatter) -> fmt::Result {
		f.write_str("DynSequence")
	}

	private_impl!();
}
impl SequenceValueTypeMarker for DynSequenceValueType {
	private_impl!();
}

impl DowncastableTarget for DynSequenceValueType {
	fn can_downcast(dtype: &ValueType) -> bool {
		matches!(dtype, ValueType::Sequence { .. })
	}

	private_impl!();
}

#[derive(Debug)]
pub struct SequenceValueType<T: ValueTypeMarker + DowncastableTarget + Debug + ?Sized>(PhantomData<T>);
impl<T: ValueTypeMarker + DowncastableTarget + Debug + ?Sized> ValueTypeMarker for SequenceValueType<T> {
	fn fmt(f: &mut fmt::Formatter) -> fmt::Result {
		f.write_str("Sequence<")?;
		format_value_type::<T>().fmt(f)?;
		f.write_str(">")
	}

	private_impl!();
}
impl<T: ValueTypeMarker + DowncastableTarget + Debug + ?Sized> SequenceValueTypeMarker for SequenceValueType<T> {
	private_impl!();
}

impl<T: ValueTypeMarker + DowncastableTarget + Debug + ?Sized> DowncastableTarget for SequenceValueType<T> {
	fn can_downcast(dtype: &ValueType) -> bool {
		match dtype {
			ValueType::Sequence(ty) => T::can_downcast(ty),
			_ => false
		}
	}

	private_impl!();
}

pub type DynSequence = Value<DynSequenceValueType>;
pub type Sequence<T> = Value<SequenceValueType<T>>;

pub type DynSequenceRef<'v> = ValueRef<'v, DynSequenceValueType>;
pub type DynSequenceRefMut<'v> = ValueRefMut<'v, DynSequenceValueType>;
pub type SequenceRef<'v, T> = ValueRef<'v, SequenceValueType<T>>;
pub type SequenceRefMut<'v, T> = ValueRefMut<'v, SequenceValueType<T>>;

impl<Type: SequenceValueTypeMarker + Sized> Value<Type> {
	pub fn try_extract_sequence<OtherType: ValueTypeMarker + DowncastableTarget + Debug + Sized>(&self) -> Result<Vec<Value<OtherType>>> {
		match self.dtype() {
			ValueType::Sequence(_) => {
				ensure_elements_accessible(&self.inner)?;

				let allocator = Allocator::default();

				let mut len = 0;
				ortsys![unsafe GetValueCount(self.ptr(), &mut len)?];

				let mut vec = Vec::with_capacity(len);
				for i in 0..len {
					let value = extract_from_sequence(self.ptr(), element_index(i)?, &allocator)?;

					let element_type = value.dtype();
					if !OtherType::can_downcast(value.dtype()) {
						return Err(Error::new_with_code(
							ErrorCode::InvalidArgument,
							format!("Cannot extract Sequence<{}> from Sequence<{element_type}>", format_value_type::<OtherType>())
						));
					}

					vec.push(value.downcast()?);
				}
				Ok(vec)
			}
			t => Err(Error::new(format!("Cannot extract Sequence<{}> from {t}", format_value_type::<OtherType>())))
		}
	}
}

impl<T: ValueTypeMarker + DowncastableTarget + Debug + Sized + 'static> Value<SequenceValueType<T>> {
	/// Creates a [`Sequence`] from an array of [`Value<T>`].
	///
	/// This `Value<T>` must be either a [`Tensor`] or [`Map`].
	///
	/// ```
	/// # use ort::{memory:: Allocator, value::{Sequence, Tensor}};
	/// # fn main() -> ort::Result<()> {
	/// # let allocator = Allocator::default();
	/// let tensor1 = Tensor::<f32>::new(&allocator, [1_usize, 128, 128, 3])?;
	/// let tensor2 = Tensor::<f32>::new(&allocator, [1_usize, 224, 224, 3])?;
	/// let value = Sequence::new([tensor1, tensor2])?;
	///
	/// for tensor in value.extract_sequence() {
	/// 	println!("{:?}", tensor.shape());
	/// }
	/// # 	Ok(())
	/// # }
	/// ```
	///
	/// [`Tensor`]: crate::value::Tensor
	/// [`Map`]: crate::value::Map
	pub fn new(values: impl IntoIterator<Item = Value<T>>) -> Result<Self> {
		let values: Vec<Value<T>> = values.into_iter().collect();
		let value_ptrs: Vec<*const ort_sys::OrtValue> = values.iter().map(|c| c.ptr()).collect();
		let create = || -> Result<NonNull<ort_sys::OrtValue>> {
			let mut value_ptr = ptr::null_mut();
			ortsys![
				unsafe CreateValue(value_ptrs.as_ptr(), values.len(), ort_sys::ONNXType::ONNX_TYPE_SEQUENCE, &mut value_ptr)?;
				nonNull(value_ptr)
			];
			Ok(value_ptr)
		};
		let value_ptr = create().map_err(|e| explain_create_error(e, &values))?;
		Ok(Value {
			inner: ValueInner::new(
				value_ptr,
				// 1. `CreateValue` enforces that we have at least 1 value
				// 2. `CreateValue` internally uses the first value to determine the element type, so we do the same
				//    here
				ValueType::Sequence(Box::new(values[0].inner.dtype.clone())),
				None,
				None,
				ValueFlags::DROP | ValueFlags::UPGRADABLE,
				Some(Box::new(SequenceBacking(values.into_iter().map(|x| x.inner).collect())))
			),
			_markers: PhantomData
		})
	}
}

impl<T: ValueTypeMarker + DowncastableTarget + Debug + Sized> Value<SequenceValueType<T>> {
	pub fn extract_sequence(&self) -> Vec<Value<T>> {
		self.try_extract_sequence().expect("Failed to extract sequence")
	}

	#[inline]
	pub fn len(&self) -> usize {
		let mut len = 0;
		ortsys![unsafe GetValueCount(self.ptr(), &mut len).expect("infallible")];
		len
	}

	#[inline]
	pub fn is_empty(&self) -> bool {
		let mut len = 0;
		ortsys![unsafe GetValueCount(self.ptr(), &mut len).expect("infallible")];
		len == 0
	}

	pub fn get(&self, index: usize) -> Result<Option<Value<T>>> {
		if index >= self.len() {
			return Ok(None);
		}
		ensure_elements_accessible(&self.inner)?;
		extract_from_sequence(self.ptr(), element_index(index)?, &Allocator::default())?
			.downcast()
			.map(Some)
	}

	pub fn iter(&self) -> impl ExactSizeIterator<Item = Result<Value<T>>> {
		(0..self.len()).map(|i| self.get(i).map(|value| value.expect("infallible")))
	}

	/// Converts from a strongly-typed [`Sequence<T>`] to a type-erased [`DynSequence`].
	#[inline]
	pub fn upcast(self) -> DynSequence {
		unsafe { self.transmute_type() }
	}

	/// Converts from a strongly-typed [`Sequence<T>`] to a reference to a type-erased [`DynSequence`].
	#[inline]
	pub fn upcast_ref(&self) -> DynSequenceRef<'_> {
		DynSequenceRef::new(Value {
			inner: Arc::clone(&self.inner),
			_markers: PhantomData
		})
	}

	/// Converts from a strongly-typed [`Sequence<T>`] to a mutable reference to a type-erased [`DynSequence`].
	#[inline]
	pub fn upcast_mut(&mut self) -> DynSequenceRefMut<'_> {
		DynSequenceRefMut::new(Value {
			inner: Arc::clone(&self.inner),
			_markers: PhantomData
		})
	}
}

fn ensure_elements_accessible(sequence: &ValueInner) -> Result<()> {
	let Some(device) = sequence.inaccessible_element_device() else {
		return Ok(());
	};
	Err(Error::new(format!(
		"Cannot extract elements of a sequence on device `{}`, which is not CPU accessible; copy the tensors to the CPU with `Tensor::to` before creating the sequence",
		device.as_str()
	)))
}

fn element_index(index: usize) -> Result<i32> {
	index
		.try_into()
		.map_err(|_| Error::new(format!("Cannot access element {index} of a sequence; ONNX Runtime only supports indices up to {}", i32::MAX)))
}

#[cold]
fn explain_create_error<Type: ValueTypeMarker + ?Sized>(error: Error, values: &[Value<Type>]) -> Error {
	if error.code() == ErrorCode::NotImplemented {
		return error;
	}

	let same_type = |a: &ValueType, b: &ValueType| match (a, b) {
		// shapes can be different
		(ValueType::Tensor { ty: a, .. }, ValueType::Tensor { ty: b, .. }) => a == b,
		(a, b) => a == b
	};
	let message = match values.first().map(|value| value.dtype()) {
		None => "Cannot create an empty sequence; ONNX Runtime needs at least 1 element to determine its type".into(),
		Some(first) => {
			if let Some((i, other)) = values.iter().map(|value| value.dtype()).enumerate().find(|(_, ty)| !same_type(first, ty)) {
				format!("All elements of a sequence must have the same type, but element 0 is {first} and element {i} is {other}")
			} else {
				match first {
					ValueType::Map { value, .. } if *value != TensorElementType::Float32 => {
						format!("Cannot create a sequence of {first}; ONNX Runtime only supports sequences of maps with f32 values")
					}
					ValueType::Tensor { .. } | ValueType::Map { .. } => return error,
					_ => format!("Cannot create a sequence of {first}; ONNX Runtime only supports sequences of tensors or maps")
				}
			}
		}
	};
	Error::new_with_code(error.code(), message)
}

fn extract_from_sequence(ptr: *const ort_sys::OrtValue, i: i32, allocator: &Allocator) -> Result<DynValue> {
	let mut value_ptr = ptr::null_mut();
	ortsys![unsafe GetValue(ptr, i, allocator.ptr().cast_mut(), &mut value_ptr)?; nonNull(value_ptr)];
	Ok(unsafe { DynValue::from_ptr(value_ptr, Some(allocator)) })
}

pub struct IntoIter<T: ValueTypeMarker + DowncastableTarget + Debug + Sized> {
	value: Value<SequenceValueType<T>>,
	i: usize
}

impl<T: ValueTypeMarker + DowncastableTarget + Debug + Sized> Iterator for IntoIter<T> {
	type Item = Result<Value<T>>;

	fn next(&mut self) -> Option<Self::Item> {
		let val = self.value.get(self.i).transpose()?;
		self.i += 1;
		Some(val)
	}

	fn size_hint(&self) -> (usize, Option<usize>) {
		let len = self.len();
		(len, Some(len))
	}
}

impl<T: ValueTypeMarker + DowncastableTarget + Debug + Sized> ExactSizeIterator for IntoIter<T> {
	fn len(&self) -> usize {
		self.value.len().saturating_sub(self.i)
	}
}

impl<T: ValueTypeMarker + DowncastableTarget + Debug + Sized> IntoIterator for Value<SequenceValueType<T>> {
	type Item = Result<Value<T>>;
	type IntoIter = IntoIter<T>;

	fn into_iter(self) -> Self::IntoIter {
		IntoIter { value: self, i: 0 }
	}
}

#[cfg(test)]
mod tests {
	use crate::{
		memory::{AllocationDevice, AllocatorType, MemoryInfo, MemoryType},
		value::{Map, Sequence, Shape, Tensor, TensorRefMut}
	};

	#[test]
	fn test_device_elements() -> crate::Result<()> {
		let info = MemoryInfo::new(AllocationDevice::CUDA, 0, AllocatorType::Device, MemoryType::Default)?;
		let mut data = [1_i64, 2, 3];
		let mut tensor = || unsafe { TensorRefMut::from_raw(&info, data.as_mut_ptr(), [3]) }.map(|tensor| tensor.inner);

		let sequence = Sequence::new([tensor()?])?;
		assert_eq!(sequence.len(), 1);
		let err = sequence.get(0).expect_err("not CPU accessible");
		assert!(err.message().contains("not CPU accessible"), "{err}");
		assert!(sequence.iter().all(|value| value.is_err()));
		assert!(sequence.upcast().try_extract_sequence::<crate::value::DynTensorValueType>().is_err());

		let err = Map::<i64, i64>::new_kv(tensor()?, Tensor::from_array(([3], vec![1_i64, 2, 3]))?).expect_err("not CPU accessible");
		assert!(err.message().contains("not CPU accessible"), "{err}");
		Ok(())
	}

	#[test]
	fn test_sequence_basic() -> crate::Result<()> {
		let tensor1 = Tensor::from_array((Shape::new([5]), vec![1i32, 2, 3, 4, 5]))?;
		let tensor2 = Tensor::from_array((Shape::new([5]), vec![5i32, 4, 3, 2, 1]))?;
		let tensor3 = Tensor::from_array((Shape::new([5]), vec![10i32, 2, 30, 4, 50]))?;
		let tensors = [tensor1, tensor2, tensor3];
		let sequence = || Sequence::new(tensors.iter().map(|t| t.try_clone()).collect::<crate::Result<Vec<_>>>()?);

		let seq = sequence()?;
		assert_eq!(seq.len(), 3);
		assert_eq!(seq.iter().len(), 3);

		for (i, tensor) in seq.iter().enumerate() {
			assert_eq!(tensors[i].extract_tensor(), tensor?.extract_tensor());
		}
		let mut iter = sequence()?.into_iter();
		assert_eq!(iter.len(), 3);
		iter.next();
		assert_eq!(iter.len(), 2);
		assert_eq!(iter.by_ref().count(), 2);
		assert_eq!(iter.len(), 0);

		assert!(!seq.is_empty());
		assert!(seq.get(3)?.is_none());
		assert!(seq.get(1 << 32)?.is_none());

		for (i, tensor) in seq.into_iter().enumerate() {
			assert_eq!(tensors[i].extract_tensor(), tensor?.extract_tensor());
		}

		Ok(())
	}
}
