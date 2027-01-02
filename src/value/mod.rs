//! [`Value`]s are data containers used as inputs/outputs in ONNX Runtime graphs.
//!
//! The most common type of value is [`Tensor`]:
//! ```
//! # use ort::value::Tensor;
//! # fn main() -> ort::Result<()> {
//! // Create a tensor from a raw data vector
//! let tensor = Tensor::from_array(([1usize, 2, 3], vec![1.0_f32, 2.0, 3.0, 4.0, 5.0, 6.0].into_boxed_slice()))?;
//!
//! // Create a tensor from an `ndarray::Array`
//! #[cfg(feature = "ndarray")]
//! let tensor = Tensor::from_array(ndarray::Array4::<f32>::zeros((1, 16, 16, 3)))?;
//! # 	Ok(())
//! # }
//! ```
//!
//! ONNX Runtime also supports [`Sequence`]s and [`Map`]s, though they are less commonly used.

use alloc::{boxed::Box, format, sync::Arc, vec::Vec};
use core::{
	any::Any,
	ffi::c_void,
	fmt::{self, Debug},
	marker::PhantomData,
	mem::transmute,
	ops::BitOr,
	ptr::{self, NonNull}
};

mod impl_map;
mod impl_sequence;
mod impl_tensor;
mod r#ref;
mod ref_mut;
pub(crate) mod r#type;

pub use self::{
	impl_map::{DynMap, DynMapRef, DynMapRefMut, DynMapValueType, Map, MapRef, MapRefMut, MapValueType, MapValueTypeMarker},
	impl_sequence::{
		DynSequence, DynSequenceRef, DynSequenceRefMut, DynSequenceValueType, Sequence, SequenceRef, SequenceRefMut, SequenceValueType, SequenceValueTypeMarker
	},
	impl_tensor::{
		DefiniteTensorValueTypeMarker, DynTensor, DynTensorRef, DynTensorRefMut, DynTensorValueType, IntoTensorElementType, OwnedTensorArrayData,
		PrimitiveTensorElementType, Shape, SymbolicDimensions, Tensor, TensorArrayData, TensorArrayDataMut, TensorArrayDataParts, TensorElementType, TensorRef,
		TensorRefMut, TensorValueType, TensorValueTypeMarker, ToShape, Utf8Data
	},
	r#ref::{DynValueRef, ValueRef},
	ref_mut::{AsValueMut, DynValueRefMut, ValueRefMut},
	r#type::{Outlet, ValueType}
};
use crate::{
	AsPointer,
	error::{Error, ErrorCode, Result},
	memory::{AllocationDevice, Allocator, AllocatorHandle, MemoryInfo},
	ortsys,
	session::SharedSessionInner,
	value::impl_sequence::SequenceBacking
};

#[derive(Default, Debug)]
pub(crate) struct ValueFlags(u8);

impl ValueFlags {
	pub const DROP: ValueFlags = ValueFlags(1 << 0);
	pub const UPGRADABLE: ValueFlags = ValueFlags(1 << 1);

	pub const fn drop(&self) -> bool {
		self.0 & Self::DROP.0 != 0
	}
	pub const fn upgradable(&self) -> bool {
		self.0 & Self::UPGRADABLE.0 != 0
	}
}

impl BitOr for ValueFlags {
	type Output = ValueFlags;
	fn bitor(self, rhs: Self) -> Self::Output {
		ValueFlags(self.0 | rhs.0)
	}
}

pub(crate) struct ValueInner {
	pub(crate) ptr: NonNull<ort_sys::OrtValue>,
	pub(crate) dtype: ValueType,
	pub(crate) flags: ValueFlags,
	pub(crate) memory_info: Option<MemoryInfo<'static>>,
	/// the value needs whatever allocated it to stay alive so it can drop its memory. maps/sequences don't use their
	/// own allocators, though, hence this is optional
	pub(crate) _allocator_handle: Option<Arc<dyn Any + Send + Sync>>,
	// additional things like element `Value` handles for `Sequence`s
	_backing: Option<Box<dyn Any + Send + Sync>>
}

unsafe impl Send for ValueInner {}
unsafe impl Sync for ValueInner {}

impl fmt::Debug for ValueInner {
	fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
		f.debug_struct("ValueInner")
			.field("ptr", &self.ptr)
			.field("dtype", &self.dtype)
			.field("flags", &self.flags)
			.field("memory_info", &self.memory_info)
			.finish_non_exhaustive()
	}
}

impl ValueInner {
	pub fn new(
		ptr: NonNull<ort_sys::OrtValue>,
		dtype: ValueType,
		memory_info: Option<MemoryInfo<'static>>,
		allocator_handle: Option<Arc<dyn Any + Send + Sync>>,
		flags: ValueFlags,
		backing: Option<Box<dyn Any + Send + Sync>>
	) -> Arc<Self> {
		crate::logging::create!(Value, ptr);
		Arc::new(Self {
			ptr,
			dtype,
			memory_info,
			flags,
			_allocator_handle: allocator_handle,
			_backing: backing
		})
	}

	pub(crate) fn is_backed(&self) -> bool {
		self._backing.is_some()
	}

	pub(crate) fn data_ptr(&self) -> Option<*const c_void> {
		let ValueType::Tensor { shape, .. } = &self.dtype else {
			return None;
		};
		if self.memory_info.is_none() || shape.num_elements() == Some(0) {
			return None;
		}

		let mut data_ptr: *mut c_void = ptr::null_mut();
		ortsys![@ort: unsafe GetTensorMutableData(self.ptr().cast_mut(), &mut data_ptr) as Result].ok()?;
		if !data_ptr.is_null() { Some(data_ptr.cast_const()) } else { None }
	}

	pub(crate) fn has_borrowed_elements(&self) -> bool {
		matches!(self.dtype, ValueType::Sequence(_)) && self.is_backed()
	}

	/// if this is a sequence with an element known to be in memory which the CPU can't access, returns the element's
	/// device
	pub(crate) fn inaccessible_element_device(&self) -> Option<AllocationDevice<'_>> {
		// session outputs aren't backed but are always copied to CPU
		let SequenceBacking(values) = self._backing.as_deref()?.downcast_ref()?;
		values
			.iter()
			.filter_map(|value| value.memory_info.as_ref())
			.find(|memory_info| !memory_info.is_cpu_accessible())
			.map(|memory_info| memory_info.allocation_device())
	}

	/// Recursively iterates through a sequence's elements' data ptrs.
	#[allow(clippy::only_used_in_recursion)] // dude
	pub(crate) fn for_each_data_ptr(&self, f: &mut dyn FnMut(*const c_void)) {
		if !self.has_borrowed_elements() {
			return;
		}

		let Some(backing) = self._backing.as_deref() else {
			return;
		};

		if let Some(SequenceBacking(values)) = backing.downcast_ref::<SequenceBacking>() {
			for value in values {
				value.for_each_data_ptr(f);
			}
		}
	}
}

impl AsPointer for ValueInner {
	type Sys = ort_sys::OrtValue;
	fn ptr(&self) -> *const Self::Sys {
		self.ptr.as_ptr()
	}
	private_impl!();
}

impl Drop for ValueInner {
	fn drop(&mut self) {
		if self.flags.drop() {
			ortsys![unsafe ReleaseValue(self.ptr_mut())];
			crate::logging::drop!(Value, self.ptr());
		}
	}
}

/// A [`Value`] contains data for inputs/outputs in ONNX Runtime graphs. [`Value`]s can be a [`Tensor`], [`Sequence`]
/// (aka array/vector), or [`Map`].
///
/// ## Creation
/// Values can be created via methods like [`Tensor::from_array`], or as the output from running a [`Session`].
///
/// ```
/// # use ort::{session::Session, value::Tensor};
/// # fn main() -> ort::Result<()> {
/// # 	let mut upsample = Session::builder()?.commit_from_file("tests/data/upsample.onnx")?;
/// // Create a Tensor value from a raw data vector
/// let value = Tensor::from_array(([1usize, 1, 1, 3], vec![1.0_f32, 2.0, 3.0].into_boxed_slice()))?;
///
/// // Create a Tensor value from an `ndarray::Array`
/// #[cfg(feature = "ndarray")]
/// let value = Tensor::from_array(ndarray::Array4::<f32>::zeros((1, 16, 16, 3)))?;
///
/// // Get a DynValue from a session's output
/// let value = &upsample.run(ort::inputs![value])?[0];
/// # 	Ok(())
/// # }
/// ```
///
/// See [`Tensor::from_array`] for more details on what tensor values are accepted.
///
/// ## Usage
/// You can access the data contained in a `Value` by using the relevant `extract` methods.
/// You can also use [`DynValue::downcast`] to attempt to convert from a [`DynValue`] to a more strongly typed value.
///
/// For dynamic values, where the type is not known at compile time, see the `try_extract_*` methods:
/// - [`Tensor::try_extract_tensor`], [`Tensor::try_extract_array`]
/// - [`Sequence::try_extract_sequence`]
/// - [`Map::try_extract_map`]
///
/// If the type was created from Rust (via a method like [`Tensor::from_array`] or via downcasting), you can directly
/// extract the data using the infallible extract methods:
/// - [`Tensor::extract_tensor`], [`Tensor::extract_array`]
///
/// [`Session`]: crate::session::Session
#[derive(Debug)]
#[repr(transparent)]
pub struct Value<Type: ValueTypeMarker + ?Sized = DynValueTypeMarker> {
	pub(crate) inner: Arc<ValueInner>,
	pub(crate) _markers: PhantomData<Type>
}

/// A dynamic value, which could be a [`Tensor`], [`Sequence`], or [`Map`].
///
/// To attempt to convert a dynamic value to a strongly typed value, use [`DynValue::downcast`]. You can also attempt to
/// extract data from dynamic values directly using `try_extract_*` methods; see [`Value`] for more information.
pub type DynValue = Value<DynValueTypeMarker>;

/// Marker trait used to determine what operations can and cannot be performed on a [`Value`] of a given type.
///
/// For example, [`Tensor::try_extract_tensor`] can only be used on [`Value`]s with the [`TensorValueTypeMarker`] (which
/// inherits this trait), i.e. [`Tensor`]s, [`DynTensor`]s, and [`DynValue`]s.
#[diagnostic::on_unimplemented(
	message = "`{Self}` is not a value type marker",
	label = "expected a marker, like `TensorValueType<f32>`",
	note = "`Value<T>`, `Sequence<T>`, and their views take the *marker* of a value type rather than the value type itself; for example, a sequence of `Tensor<f32>`s is `Sequence<TensorValueType<f32>>`, not `Sequence<Tensor<f32>>`",
	note = "the markers are `TensorValueType<T>`, `SequenceValueType<T>`, `MapValueType<K, V>`, `DynTensorValueType`, `DynSequenceValueType`, `DynMapValueType`, and `DynValueTypeMarker`"
)]
pub trait ValueTypeMarker {
	#[doc(hidden)]
	const IS_DYN_VALUE: bool = false;

	#[doc(hidden)]
	fn fmt(f: &mut fmt::Formatter) -> fmt::Result;

	private_trait!();
}

pub(crate) struct ValueTypeFormatter<T: ?Sized>(PhantomData<T>);

#[inline]
pub(crate) fn format_value_type<T: ValueTypeMarker + ?Sized>() -> ValueTypeFormatter<T> {
	ValueTypeFormatter(PhantomData)
}

impl<T: ValueTypeMarker + ?Sized> fmt::Display for ValueTypeFormatter<T> {
	fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
		<T as ValueTypeMarker>::fmt(f)
	}
}

#[cold]
pub(crate) fn downcast_error<Target: ValueTypeMarker + ?Sized>(dtype: &ValueType, prefix: &str) -> Error {
	Error::new_with_code(
		ErrorCode::InvalidArgument,
		format!(
			"Cannot downcast {prefix}{dtype} to {prefix}{}; the types must match exactly, as downcasting doesn't convert data",
			format_value_type::<Target>()
		)
	)
}

/// Represents a type that a [`DynValue`] can be downcast to.
#[diagnostic::on_unimplemented(
	message = "`{Self}` is not a value type marker",
	label = "expected a marker, like `TensorValueType<f32>`",
	note = "this type parameter is the *marker* of a value type rather than the value type itself; for example, use `TensorValueType<f32>` for a `Tensor<f32>`, `MapValueType<String, f32>` for a `Map<String, f32>`, or `DynTensorValueType` for a `DynTensor`",
	note = "when downcasting, you can also leave out the type parameter and annotate the result instead, like `let tensor: Tensor<f32> = value.downcast()?;`"
)]
pub trait DowncastableTarget: ValueTypeMarker {
	fn can_downcast(dtype: &ValueType) -> bool;

	private_trait!();
}

// this implementation is used in case we want to extract `DynValue`s from a [`Sequence`]; see `try_extract_sequence`
impl DowncastableTarget for DynValueTypeMarker {
	fn can_downcast(_: &ValueType) -> bool {
		true
	}

	private_impl!();
}

/// The dynamic type marker, used for values which can be of any type.
#[derive(Debug)]
pub struct DynValueTypeMarker;
impl ValueTypeMarker for DynValueTypeMarker {
	const IS_DYN_VALUE: bool = true;

	fn fmt(f: &mut fmt::Formatter) -> fmt::Result {
		f.write_str("DynValue")
	}

	private_impl!();
}
impl MapValueTypeMarker for DynValueTypeMarker {
	private_impl!();
}
impl SequenceValueTypeMarker for DynValueTypeMarker {
	private_impl!();
}
impl TensorValueTypeMarker for DynValueTypeMarker {
	private_impl!();
}

unsafe impl<Type: ValueTypeMarker + ?Sized> Send for Value<Type> {}
unsafe impl<Type: ValueTypeMarker + ?Sized> Sync for Value<Type> {}

impl<Type: ValueTypeMarker + ?Sized> Value<Type> {
	/// Returns the data type of this [`Value`].
	pub fn dtype(&self) -> &ValueType {
		&self.inner.dtype
	}

	#[must_use]
	#[inline]
	pub(crate) unsafe fn from_session_output_ptr(ptr: NonNull<ort_sys::OrtValue>, session_inner: &Arc<SharedSessionInner>) -> Value<Type> {
		let mut is_tensor = 0;
		ortsys![unsafe IsTensor(ptr.as_ptr(), &mut is_tensor).expect("infallible")];
		if is_tensor != 0 {
			let dtype = unsafe { ValueType::from_tensor_value(ptr) };
			let memory_info = unsafe { MemoryInfo::from_tensor_value(ptr) };

			// keep in mind CreateAllocator doesn't actually create an allocator, just a smart pointer to an allocator
			// the session already created when it was committed. also, this cannot fail because the value is coming
			// from a session output, so the session absolutely has an allocator that supports this `MemoryInfo`.
			let allocator_handle = {
				// not a fan of the repetition but we need it because Allocator::new only accepts Session, which
				// run_async callback doesn't have access to
				let mut ptr: *mut ort_sys::OrtAllocator = ptr::null_mut();
				ortsys![unsafe CreateAllocator(session_inner.ptr(), memory_info.ptr(), &mut ptr).expect("infallible"); nonNull(ptr)];
				crate::logging::create!(Allocator, ptr);
				Arc::new(AllocatorHandle {
					_drop_ptr: Some(ptr),
					_session: Some(Arc::clone(session_inner))
				})
			};

			Value {
				inner: ValueInner::new(ptr, dtype, Some(memory_info), Some(allocator_handle), ValueFlags::DROP | ValueFlags::UPGRADABLE, None),
				_markers: PhantomData
			}
		} else {
			let mut typeinfo_ptr = ptr::null_mut();
			ortsys![unsafe GetTypeInfo(ptr.as_ptr(), &mut typeinfo_ptr).expect("infallible"); nonNull(typeinfo_ptr)];
			let dtype = unsafe { ValueType::from_type_info(typeinfo_ptr) };
			Value {
				inner: ValueInner::new(ptr, dtype, None, None, ValueFlags::DROP | ValueFlags::UPGRADABLE, None),
				_markers: PhantomData
			}
		}
	}

	/// A variant of [`DynValue::from_ptr`] that does not release the value upon dropping. Used in operator kernel
	/// contexts.
	#[must_use]
	pub(crate) unsafe fn from_ptr_nodrop(ptr: NonNull<ort_sys::OrtValue>, allocator: Option<&Allocator>) -> Value<Type> {
		let mut is_tensor = 0;
		ortsys![unsafe IsTensor(ptr.as_ptr(), &mut is_tensor).expect("infallible")];

		let (memory_info, dtype) = if is_tensor != 0 {
			unsafe { (Some(MemoryInfo::from_tensor_value(ptr)), ValueType::from_tensor_value(ptr)) }
		} else {
			let mut typeinfo_ptr = ptr::null_mut();
			ortsys![unsafe GetTypeInfo(ptr.as_ptr(), &mut typeinfo_ptr).expect("infallible"); nonNull(typeinfo_ptr)];
			(None, unsafe { ValueType::from_type_info(typeinfo_ptr) })
		};

		// allocator check for tensors not needed because, well, we don't drop!

		Value {
			inner: ValueInner::new(ptr, dtype, memory_info, allocator.map(|a| a.handle.clone() as Arc<_>), ValueFlags::default(), None),
			_markers: PhantomData
		}
	}

	pub(crate) fn share_allocator_of(&mut self, other: &ValueInner) {
		let Some(other_handle) = other._allocator_handle.clone() else {
			return;
		};
		let inner = Arc::get_mut(&mut self.inner).expect("value should not be shared yet");
		inner._allocator_handle = Some(match inner._allocator_handle.take() {
			Some(own_handle) => Arc::new((own_handle, other_handle)),
			None => other_handle
		});
	}

	pub(crate) fn set_sequence_backing(&mut self, values: Vec<Arc<ValueInner>>) {
		if values.is_empty() {
			return;
		}
		let inner = Arc::get_mut(&mut self.inner).expect("value should not be shared yet");
		assert!(inner._backing.is_none(), "value should not have a backing yet");
		inner._backing = Some(Box::new(SequenceBacking(values)));
	}

	/// Create a view of this value's data.
	pub fn view(&self) -> ValueRef<'_, Type> {
		ValueRef::new(Value::clone_of(self))
	}

	/// Create a mutable view of this value's data.
	pub fn view_mut(&mut self) -> ValueRefMut<'_, Type> {
		ValueRefMut::new(Value::clone_of(self))
	}

	/// Converts this value into a type-erased [`DynValue`].
	pub fn into_dyn(self) -> DynValue {
		unsafe { self.transmute_type() }
	}

	/// Returns `true` if this value is a tensor, or `false` if it is another type (sequence, map).
	///
	/// ```
	/// # use ort::value::Tensor;
	/// # fn main() -> ort::Result<()> {
	/// let tensor_value = Tensor::from_array(([3usize], vec![1.0_f32, 2.0, 3.0].into_boxed_slice()))?;
	/// let dyn_value = tensor_value.into_dyn();
	/// assert!(dyn_value.is_tensor());
	/// # 	Ok(())
	/// # }
	/// ```
	pub fn is_tensor(&self) -> bool {
		let mut result = 0;
		ortsys![unsafe IsTensor(self.ptr(), &mut result).expect("infallible")];
		result == 1
	}

	#[inline(always)]
	pub(crate) unsafe fn transmute_type<OtherType: ValueTypeMarker + ?Sized>(self) -> Value<OtherType> {
		unsafe { transmute::<Value<Type>, Value<OtherType>>(self) }
	}

	#[inline(always)]
	pub(crate) unsafe fn transmute_type_ref<OtherType: ValueTypeMarker + ?Sized>(&self) -> &Value<OtherType> {
		unsafe { transmute::<&Value<Type>, &Value<OtherType>>(self) }
	}

	pub(crate) fn clone_of(value: &Self) -> Self {
		Self {
			inner: Arc::clone(&value.inner),
			_markers: PhantomData
		}
	}
}

impl Value<DynValueTypeMarker> {
	/// Construct a [`Value`] from a C++ [`ort_sys::OrtValue`] pointer. Takes ownership of `ptr`.
	///
	/// Use [`DynValue::downcast`] to convert the value to a more strongly typed variant.
	///
	/// If the value is a *tensor*, you must provide the allocator it was created with. Failure to do so will result in
	/// a panic.
	///
	/// # Safety
	///
	/// - `ptr` must be a valid pointer to an [`ort_sys::OrtValue`].
	/// - `session` must be `Some` for values returned from a session.
	#[must_use]
	pub unsafe fn from_ptr(ptr: NonNull<ort_sys::OrtValue>, allocator: Option<&Allocator>) -> DynValue {
		let mut is_tensor = 0;
		ortsys![unsafe IsTensor(ptr.as_ptr(), &mut is_tensor).expect("infallible")];
		if is_tensor != 0 && allocator.is_none() {
			panic!("`DynValue::from_ptr` requires the allocator that a tensor was created with, but `allocator` was `None`");
		}

		let (memory_info, dtype) = if is_tensor != 0 {
			unsafe { (Some(MemoryInfo::from_tensor_value(ptr)), ValueType::from_tensor_value(ptr)) }
		} else {
			let mut typeinfo_ptr = ptr::null_mut();
			ortsys![unsafe GetTypeInfo(ptr.as_ptr(), &mut typeinfo_ptr).expect("infallible"); nonNull(typeinfo_ptr)];
			(None, unsafe { ValueType::from_type_info(typeinfo_ptr) })
		};

		Value {
			inner: ValueInner::new(ptr, dtype, memory_info, allocator.map(|a| a.handle.clone() as Arc<_>), ValueFlags::DROP | ValueFlags::UPGRADABLE, None),
			_markers: PhantomData
		}
	}

	/// Attempts to downcast a dynamic value (like [`DynValue`] or [`DynTensor`]) to a more strongly typed variant,
	/// like [`Tensor<T>`].
	#[inline]
	pub fn downcast<OtherType: ValueTypeMarker + DowncastableTarget + ?Sized>(self) -> Result<Value<OtherType>> {
		let dt = self.dtype();
		if OtherType::can_downcast(dt) {
			Ok(unsafe { transmute::<Value<DynValueTypeMarker>, Value<OtherType>>(self) })
		} else {
			Err(downcast_error::<OtherType>(dt, ""))
		}
	}
}

impl<Type: ValueTypeMarker + ?Sized> AsPointer for Value<Type> {
	type Sys = ort_sys::OrtValue;
	fn ptr(&self) -> *const Self::Sys {
		self.inner.ptr()
	}
	private_impl!();
}

#[cfg(test)]
mod tests {
	use core::f32;
	use std::collections::HashMap;

	use super::{
		DynMapValueType, DynSequenceValueType, DynTensorValueType, DynValue, DynValueTypeMarker, Map, MapValueType, Sequence, SequenceValueType, Shape,
		SymbolicDimensions, Tensor, TensorElementType, TensorRef, TensorRefMut, TensorValueType, ValueType, format_value_type
	};
	use crate::{ErrorCode, Result};

	#[test]
	fn test_casting_tensor() -> Result<()> {
		let tensor: Tensor<i32> = Tensor::from_array((vec![5], vec![1, 2, 3, 4, 5]))?;

		let dyn_tensor = tensor.into_dyn();
		let mut tensor: Tensor<i32> = dyn_tensor.downcast()?;

		{
			let dyn_tensor_ref = tensor.view().into_dyn();
			let tensor_ref: TensorRef<i32> = dyn_tensor_ref.downcast()?;
			assert_eq!(tensor_ref.extract_tensor(), tensor.extract_tensor());
		}
		{
			let dyn_tensor_ref = tensor.view().into_dyn();
			let tensor_ref: TensorRef<i32> = dyn_tensor_ref.downcast()?;
			assert_eq!(tensor_ref.extract_tensor(), tensor.extract_tensor());
		}

		// Ensure mutating a TensorRefMut mutates the original tensor.
		{
			let dyn_tensor_ref = tensor.view_mut().into_dyn();
			let mut tensor_ref: TensorRefMut<i32> = dyn_tensor_ref.downcast()?;
			let (_, data) = tensor_ref.extract_tensor_mut();
			data[2] = 42;
		}
		{
			let (_, data) = tensor.extract_tensor_mut();
			assert_eq!(data[2], 42);
		}

		// chain a bunch of up/downcasts
		{
			let tensor = tensor
				.into_dyn()
				.downcast::<DynTensorValueType>()?
				.into_dyn()
				.downcast::<TensorValueType<i32>>()?
				.upcast()
				.into_dyn();
			let tensor = tensor.view();
			let tensor = tensor.downcast::<TensorValueType<i32>>()?;
			let (_, data) = tensor.extract_tensor();
			assert_eq!(data, [1, 2, 42, 4, 5]);
		}

		Ok(())
	}

	#[test]
	fn test_sequence_map() -> Result<()> {
		let map_contents = [("meaning".to_owned(), 42.0), ("pi".to_owned(), f32::consts::PI)];
		let value = Sequence::new([Map::<String, f32>::new(map_contents)?])?;

		for map in value.extract_sequence() {
			let map = map.extract_key_values().into_iter().collect::<HashMap<_, _>>();
			assert_eq!(map["meaning"], 42.0);
			assert_eq!(map["pi"], f32::consts::PI);
		}

		Ok(())
	}

	#[test]
	fn test_value_type_names() {
		assert_eq!(format_value_type::<DynValueTypeMarker>().to_string(), "DynValue");
		assert_eq!(format_value_type::<DynTensorValueType>().to_string(), "DynTensor");
		assert_eq!(format_value_type::<TensorValueType<f32>>().to_string(), "Tensor<f32>");
		assert_eq!(format_value_type::<TensorValueType<String>>().to_string(), "Tensor<String>");
		assert_eq!(format_value_type::<DynMapValueType>().to_string(), "DynMap");
		assert_eq!(format_value_type::<MapValueType<i64, f32>>().to_string(), "Map<i64, f32>");
		assert_eq!(format_value_type::<DynSequenceValueType>().to_string(), "DynSequence");
		assert_eq!(format_value_type::<SequenceValueType<TensorValueType<u8>>>().to_string(), "Sequence<Tensor<u8>>");
		assert_eq!(format_value_type::<SequenceValueType<MapValueType<String, f64>>>().to_string(), "Sequence<Map<String, f64>>");
	}

	#[test]
	fn test_downcast_mismatch() -> Result<()> {
		let typed = Tensor::from_array(([2_usize], vec![1_i32, 2]))?;

		let err = typed
			.try_clone()?
			.into_dyn()
			.downcast::<TensorValueType<f32>>()
			.expect_err("i know they look kind of similar but i32 is not f32");
		assert_eq!(err.code(), ErrorCode::InvalidArgument);
		assert!(err.message().contains("Tensor<i32>(2) to Tensor<f32>"), "{err}");

		assert!(typed.try_clone()?.into_dyn().downcast::<DynMapValueType>().is_err());
		assert!(typed.try_clone()?.into_dyn().downcast::<DynSequenceValueType>().is_err());
		let tensor: DynValue = typed.into();
		assert!(tensor.is_tensor());
		assert!(tensor.view().downcast::<MapValueType<i64, f32>>().is_err());
		assert!(tensor.view().downcast::<SequenceValueType<TensorValueType<i32>>>().is_err());

		let map = Map::<i64, f32>::new([(1, 1.0), (2, 2.0)])?.into_dyn();
		assert!(!map.is_tensor());
		assert!(map.view().downcast::<DynMapValueType>().is_ok());
		assert!(map.view().downcast::<MapValueType<i64, f32>>().is_ok());
		assert!(map.view().downcast::<MapValueType<i64, f64>>().is_err());
		assert!(map.view().downcast::<MapValueType<String, f32>>().is_err());
		assert!(map.view().downcast::<DynTensorValueType>().is_err());
		assert!(map.view().downcast::<DynSequenceValueType>().is_err());

		let sequence: DynValue = Sequence::new([Tensor::from_array(([1_usize], vec![1.0_f32]))?])?.into_dyn();
		assert!(sequence.view().downcast::<DynSequenceValueType>().is_ok());
		assert!(sequence.view().downcast::<SequenceValueType<TensorValueType<f32>>>().is_ok());
		assert!(sequence.view().downcast::<SequenceValueType<TensorValueType<i64>>>().is_err());
		assert!(sequence.view().downcast::<SequenceValueType<DynMapValueType>>().is_err());
		assert!(sequence.view().downcast::<DynMapValueType>().is_err());
		Ok(())
	}

	#[test]
	fn test_map_extract() -> Result<()> {
		let mut map = Map::<i64, f32>::new([(1, 1.5), (2, 2.5)])?;
		let mut pairs = map.extract_key_values();
		pairs.sort_by_key(|(k, _)| *k);
		assert_eq!(pairs, [(1, 1.5), (2, 2.5)]);
		assert_eq!(map.iter().len(), 2);
		assert_eq!(map.extract_map()[&2], 2.5);

		assert_eq!(map.upcast_ref().try_extract_map::<i64, f32>()?[&1], 1.5);
		assert_eq!(map.upcast_mut().try_extract_key_values::<i64, f32>()?.len(), 2);

		let dyn_map = map.upcast();
		let err = dyn_map.try_extract_key_values::<String, f32>().expect_err("keys are i64");
		assert!(err.message().contains("Map<String, f32>"), "{err}");
		assert!(dyn_map.try_extract_key_values::<i64, f64>().is_err());

		let mut collected = dyn_map.into_dyn().downcast::<MapValueType<i64, f32>>()?.into_iter().collect::<Vec<_>>();
		collected.sort_by_key(|(k, _)| *k);
		assert_eq!(collected, [(1, 1.5), (2, 2.5)]);

		let keys = Tensor::from_string_array(([2_usize], [String::from("a"), String::from("b")].as_slice()))?;
		let values = Tensor::from_array(([2_usize], vec![10_i64, 20]))?;
		let map = Map::<String, i64>::new_kv(keys, values)?;
		assert_eq!(map.extract_map()["b"], 20);
		assert!(map.upcast_ref().try_extract_key_values::<i64, i64>().is_err());

		let tensor = Tensor::from_array(([1_usize], vec![1_i64]))?.into_dyn();
		let err = tensor.try_extract_key_values::<i64, i64>().expect_err("not a map");
		assert!(err.message().contains("from Tensor<i64>"), "{err}");
		assert!(tensor.view().downcast::<DynMapValueType>().is_err());

		Ok(())
	}

	fn sequence_of_one() -> Result<Sequence<TensorValueType<f32>>> {
		Sequence::new([Tensor::from_array(([1_usize], vec![1.0_f32]))?])
	}

	#[test]
	fn test_sequence_extract() -> Result<()> {
		let mut sequence = Sequence::new([Tensor::from_array(([1_usize], vec![1.0_f32]))?, Tensor::from_array(([2_usize], vec![2.0_f32, 3.0]))?])?;
		assert_eq!(sequence.len(), 2);
		assert!(sequence.get(2)?.is_none());
		assert_eq!(sequence.get(1)?.expect("").extract_tensor().1, [2.0, 3.0]);

		assert_eq!(sequence.upcast_ref().try_extract_sequence::<TensorValueType<f32>>()?.len(), 2);
		assert_eq!(sequence.upcast_mut().try_extract_sequence::<DynValueTypeMarker>()?.len(), 2);
		let err = sequence
			.upcast_ref()
			.try_extract_sequence::<TensorValueType<i64>>()
			.expect_err("els are f32 tensors");
		assert!(err.message().contains("Sequence<Tensor<i64>> from Sequence<Tensor<f32>(1)>"), "{err}");
		assert!(sequence.upcast_ref().try_extract_sequence::<DynMapValueType>().is_err());

		let dyn_sequence = sequence.upcast();
		let sequence = dyn_sequence.into_dyn().downcast::<SequenceValueType<TensorValueType<f32>>>()?;
		assert_eq!(
			sequence
				.into_iter()
				.map(|t| Ok(t?.extract_tensor().1.len()))
				.collect::<Result<Vec<_>>>()?,
			[1, 2]
		);

		let map = Map::<i64, f32>::new([(1, 1.0)])?.into_dyn();
		let err = map.try_extract_sequence::<DynValueTypeMarker>().expect_err("not a sequence");
		assert!(err.message().contains("from Map<i64, f32>"), "{err}");

		let mixed = [Tensor::from_array(([1_usize], vec![1.0_f32]))?.into_dyn(), Tensor::from_array(([1_usize], vec![1_i64]))?.into_dyn()];
		let err = Sequence::new(mixed).expect_err("element types are different");
		assert!(err.message().contains("element 0 is Tensor<f32>(1) and element 1 is Tensor<i64>(1)"), "{err}");

		let mixed = [Map::<String, f32>::new([])?.into_dyn(), Map::<i64, f32>::new([])?.into_dyn()];
		let err = Sequence::new(mixed).expect_err("key types are different");
		assert!(err.message().contains("element 1 is Map<i64, f32>"), "{err}");

		let err = Sequence::<TensorValueType<f32>>::new([]).expect_err("can't be empty");
		assert!(err.message().contains("empty sequence"), "{err}");
		let err = Sequence::new([Map::<i64, i64>::new([(1, 1)])?]).expect_err("map values aren't f32");
		assert!(err.message().contains("Map<i64, i64>"), "{err}");
		let err = Sequence::new([sequence_of_one()?]).expect_err("can't be nested");
		assert!(err.message().contains("sequence of Sequence<Tensor<f32>(1)>"), "{err}");

		Ok(())
	}

	#[test]
	fn test_value_type_display() {
		let ty = ValueType::Tensor {
			ty: TensorElementType::Int64,
			shape: Shape::new([-1, -1, 3]),
			dimension_symbols: SymbolicDimensions::new([String::from("batch"), String::new(), String::new()])
		};
		assert_eq!(ty.to_string(), "Tensor<i64>(batch, dyn, 3)");
		assert_eq!(ty.tensor_shape().map(|s| s.len()), Some(3));
		assert_eq!(ty.tensor_element_type(), Some(TensorElementType::Int64));
		assert!(!ty.is_map() && !ty.is_sequence());

		let ty = ValueType::Optional(Box::new(ValueType::Sequence(Box::new(ValueType::Map {
			key: TensorElementType::String,
			value: TensorElementType::Float32
		}))));
		assert_eq!(ty.to_string(), "Optional<Sequence<Map<String, f32>>>");
		assert_eq!(ty.tensor_shape(), None);
		assert_eq!(ty.tensor_element_type(), None);
		assert!(!ty.is_tensor() && !ty.is_map() && !ty.is_sequence());
	}
}
