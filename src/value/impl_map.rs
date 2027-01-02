use alloc::{format, string::String, sync::Arc, vec::Vec};
use core::{
	fmt::{self, Debug},
	hash::Hash,
	marker::PhantomData,
	ptr::{self, NonNull}
};
#[cfg(feature = "std")]
use std::collections::HashMap;

use super::{
	DowncastableTarget, DynValue, Value, ValueInner, ValueRef, ValueRefMut, ValueType, ValueTypeMarker,
	impl_tensor::{DynTensor, IntoTensorElementType, Tensor, TensorElementType}
};
use crate::{
	AsPointer, ErrorCode,
	error::{Error, Result},
	memory::Allocator,
	ortsys,
	value::{Shape, ValueFlags}
};

/// A type that can be used as the value of a [`Map`]: `i64`, `f32`, `f64`, or `String`.
#[diagnostic::on_unimplemented(
	message = "`{Self}` is not a supported map value type",
	label = "expected `i64`, `f32`, `f64`, or `String`",
	note = "ONNX Runtime only supports maps with `i64`, `f32`, `f64`, or `String` values",
	note = "to create a map from other types, convert them first: use `i64` for smaller integers, or an owned `String` for `&str`"
)]
pub trait MapValue: IntoTensorElementType + Debug + Clone + 'static {
	#[doc(hidden)]
	fn into_tensor(values: Vec<Self>) -> Result<Tensor<Self>>;
	#[doc(hidden)]
	fn extract_from(tensor: &DynTensor) -> Result<Vec<Self>>;

	private_trait!();
}

/// A type that can be used as the key of a [`Map`]: `i64` or `String`.
#[diagnostic::on_unimplemented(
	message = "`{Self}` is not a supported map key type",
	label = "expected `i64` or `String`",
	note = "ONNX Runtime only supports maps with `i64` or `String` keys",
	note = "to create a map from other types, convert them first: use `i64` for other integers, or an owned `String` for `&str`"
)]
pub trait MapKey: MapValue + Hash + Eq {
	private_trait!();
}

macro_rules! impl_primitive_map_value {
	($($t:ty),+) => {
		$(impl MapValue for $t {
			fn into_tensor(values: Vec<Self>) -> Result<Tensor<Self>> {
				Tensor::from_array(([values.len()], values))
			}

			fn extract_from(tensor: &DynTensor) -> Result<Vec<Self>> {
				Ok(tensor.try_extract_tensor::<Self>()?.1.to_vec())
			}

			private_impl!();
		})+
	};
}
impl_primitive_map_value!(i64, f32, f64);

impl MapValue for String {
	fn into_tensor(values: Vec<Self>) -> Result<Tensor<Self>> {
		Tensor::from_string_array(([values.len()], values.as_slice()))
	}

	fn extract_from(tensor: &DynTensor) -> Result<Vec<Self>> {
		Ok(tensor.try_extract_strings()?.1)
	}

	private_impl!();
}

impl MapKey for i64 {
	private_impl!();
}
impl MapKey for String {
	private_impl!();
}

pub trait MapValueTypeMarker: ValueTypeMarker {
	private_trait!();
}

#[derive(Debug)]
pub struct DynMapValueType;
impl ValueTypeMarker for DynMapValueType {
	fn fmt(f: &mut fmt::Formatter) -> fmt::Result {
		f.write_str("DynMap")
	}

	private_impl!();
}
impl MapValueTypeMarker for DynMapValueType {
	private_impl!();
}

impl DowncastableTarget for DynMapValueType {
	fn can_downcast(dtype: &ValueType) -> bool {
		matches!(dtype, ValueType::Map { .. })
	}

	private_impl!();
}

#[derive(Debug)]
pub struct MapValueType<K: MapKey, V: MapValue>(PhantomData<(K, V)>);
impl<K: MapKey, V: MapValue> ValueTypeMarker for MapValueType<K, V> {
	fn fmt(f: &mut fmt::Formatter) -> fmt::Result {
		f.write_str("Map<")?;
		<TensorElementType as fmt::Display>::fmt(&K::ELEMENT_TYPE, f)?;
		f.write_str(", ")?;
		<TensorElementType as fmt::Display>::fmt(&V::ELEMENT_TYPE, f)?;
		f.write_str(">")
	}

	private_impl!();
}
impl<K: MapKey, V: MapValue> MapValueTypeMarker for MapValueType<K, V> {
	private_impl!();
}

impl<K: MapKey, V: MapValue> DowncastableTarget for MapValueType<K, V> {
	fn can_downcast(dtype: &ValueType) -> bool {
		match dtype {
			ValueType::Map { key, value } => *key == K::ELEMENT_TYPE && *value == V::ELEMENT_TYPE,
			_ => false
		}
	}

	private_impl!();
}

pub type DynMap = Value<DynMapValueType>;
pub type Map<K, V> = Value<MapValueType<K, V>>;

pub type DynMapRef<'v> = ValueRef<'v, DynMapValueType>;
pub type DynMapRefMut<'v> = ValueRefMut<'v, DynMapValueType>;
pub type MapRef<'v, K, V> = ValueRef<'v, MapValueType<K, V>>;
pub type MapRefMut<'v, K, V> = ValueRefMut<'v, MapValueType<K, V>>;

impl<Type: MapValueTypeMarker + ?Sized> Value<Type> {
	pub fn try_extract_key_values<K: MapKey, V: MapValue>(&self) -> Result<Vec<(K, V)>> {
		match self.dtype() {
			ValueType::Map { key, value } => {
				let want_key = K::ELEMENT_TYPE;
				let want_value = V::ELEMENT_TYPE;
				if want_key != *key || want_value != *value {
					return Err(Error::new_with_code(
						ErrorCode::InvalidArgument,
						format!("Cannot extract Map<{want_key}, {want_value}> from Map<{key}, {value}>")
					));
				}

				let allocator = Allocator::default();
				let extract = |index| -> Result<DynTensor> {
					let mut tensor_ptr = ptr::null_mut();
					ortsys![unsafe GetValue(self.ptr(), index, allocator.ptr().cast_mut(), &mut tensor_ptr)?; nonNull(tensor_ptr)];
					unsafe { DynValue::from_ptr(tensor_ptr, Some(&allocator)) }.downcast()
				};
				let keys = K::extract_from(&extract(0)?)?;
				let values = V::extract_from(&extract(1)?)?;
				if keys.len() != values.len() {
					return Err(Error::new(format!("map has {} keys but {} values", keys.len(), values.len())));
				}
				Ok(keys.into_iter().zip(values).collect())
			}
			t => Err(Error::new_with_code(ErrorCode::InvalidArgument, format!("Cannot extract Map<{}, {}> from {t}", K::ELEMENT_TYPE, V::ELEMENT_TYPE)))
		}
	}

	#[cfg(feature = "std")]
	#[cfg_attr(docsrs, doc(cfg(feature = "std")))]
	pub fn try_extract_map<K: MapKey, V: MapValue>(&self) -> Result<HashMap<K, V>> {
		self.try_extract_key_values().map(|c| c.into_iter().collect())
	}
}

impl<K: MapKey, V: MapValue> Value<MapValueType<K, V>> {
	/// Creates a [`Map`] from an iterable emitting `K` and `V`.
	///
	/// ```
	/// # use std::collections::HashMap;
	/// # use ort::value::Map;
	/// # fn main() -> ort::Result<()> {
	/// let mut map = HashMap::<String, f32>::new();
	/// map.insert("one".to_string(), 1.0);
	/// map.insert("two".to_string(), 2.0);
	/// map.insert("three".to_string(), 3.0);
	///
	/// let value = Map::<String, f32>::new(map)?;
	///
	/// assert_eq!(*value.extract_map().get("one").unwrap(), 1.0);
	/// # 	Ok(())
	/// # }
	/// ```
	pub fn new(data: impl IntoIterator<Item = (K, V)>) -> Result<Self> {
		let (keys, values): (Vec<K>, Vec<V>) = data.into_iter().unzip();
		Self::new_kv(K::into_tensor(keys)?, V::into_tensor(values)?)
	}
}

impl<K: MapKey, V: MapValue> Value<MapValueType<K, V>> {
	/// Creates a [`Map`] from two tensors of keys & values respectively.
	///
	/// ```
	/// # use std::collections::HashMap;
	/// # use ort::value::{Map, Tensor};
	/// # fn main() -> ort::Result<()> {
	/// let keys = Tensor::<i64>::from_array(([4], vec![0, 1, 2, 3]))?;
	/// let values = Tensor::<f32>::from_array(([4], vec![1., 2., 3., 4.]))?;
	///
	/// let value = Map::new_kv(keys, values)?;
	///
	/// assert_eq!(*value.extract_map().get(&0).unwrap(), 1.0);
	/// # 	Ok(())
	/// # }
	/// ```
	pub fn new_kv(keys: Tensor<K>, values: Tensor<V>) -> Result<Self> {
		// ONNX Runtime reads the tensors on the host without checking where they are
		for memory_info in [keys.memory_info(), values.memory_info()] {
			if !memory_info.is_cpu_accessible() {
				return Err(Error::new(format!(
					"Cannot create a map from a tensor on device `{}`, which is not CPU accessible; copy it to the CPU with `Tensor::to` first",
					memory_info.allocation_device().as_str()
				)));
			}
		}

		let value_ptrs = [keys.ptr(), values.ptr()];
		let create = || -> Result<NonNull<ort_sys::OrtValue>> {
			let mut value_ptr = ptr::null_mut();
			ortsys![
				unsafe CreateValue(value_ptrs.as_ptr(), 2, ort_sys::ONNXType::ONNX_TYPE_MAP, &mut value_ptr)?;
				nonNull(value_ptr)
			];
			Ok(value_ptr)
		};
		let value_ptr = create().map_err(|e| explain_create_error(e, keys.shape(), values.shape()))?;
		Ok(Value {
			inner: ValueInner::new(
				value_ptr,
				ValueType::Map {
					key: K::ELEMENT_TYPE,
					value: V::ELEMENT_TYPE
				},
				None,
				None,
				ValueFlags::DROP | ValueFlags::UPGRADABLE,
				None
			),
			_markers: PhantomData
		})
	}
}

impl<K: MapKey, V: MapValue> Value<MapValueType<K, V>> {
	pub fn extract_key_values(&self) -> Vec<(K, V)> {
		self.try_extract_key_values().expect("Failed to extract map")
	}

	#[cfg(feature = "std")]
	#[cfg_attr(docsrs, doc(cfg(feature = "std")))]
	pub fn extract_map(&self) -> HashMap<K, V> {
		self.try_extract_map().expect("Failed to extract map")
	}

	pub fn iter(&self) -> impl ExactSizeIterator<Item = (K, V)> {
		self.extract_key_values().into_iter()
	}
}

impl<K: MapKey, V: MapValue> Value<MapValueType<K, V>> {
	/// Converts from a strongly-typed [`Map<K, V>`] to a type-erased [`DynMap`].
	#[inline]
	pub fn upcast(self) -> DynMap {
		unsafe { self.transmute_type() }
	}

	/// Converts from a strongly-typed [`Map<K, V>`] to a reference to a type-erased [`DynMap`].
	#[inline]
	pub fn upcast_ref(&self) -> DynMapRef<'_> {
		DynMapRef::new(Value {
			inner: Arc::clone(&self.inner),
			_markers: PhantomData
		})
	}

	/// Converts from a strongly-typed [`Map<K, V>`] to a mutable reference to a type-erased [`DynMap`].
	#[inline]
	pub fn upcast_mut(&mut self) -> DynMapRefMut<'_> {
		DynMapRefMut::new(Value {
			inner: Arc::clone(&self.inner),
			_markers: PhantomData
		})
	}
}

impl<K: MapKey, V: MapValue> IntoIterator for Value<MapValueType<K, V>> {
	type Item = (K, V);
	type IntoIter = alloc::vec::IntoIter<(K, V)>;

	fn into_iter(self) -> Self::IntoIter {
		self.extract_key_values().into_iter()
	}
}

#[cold]
fn explain_create_error(error: Error, keys: &Shape, values: &Shape) -> Error {
	let message = if error.code() == ErrorCode::NotImplemented {
		return error;
	} else if keys.len() > 1 || values.len() > 1 {
		format!("Map keys and values must be tensors with 1 dimension, but the keys have shape {keys:?} and the values have shape {values:?}")
	} else if let (Some(num_keys), Some(num_values)) = (keys.num_elements(), values.num_elements())
		&& num_keys != num_values
	{
		format!("Cannot create a map from {num_keys} keys and {num_values} values; there must be exactly one value for each key")
	} else {
		return error;
	};
	Error::new_with_code(error.code(), message)
}

#[cfg(test)]
mod tests {
	use std::collections::HashMap;

	use crate::value::{Map, Tensor};

	#[test]
	fn test_map_bad_extract() -> crate::Result<()> {
		let keys = [String::from("1"), String::from("a"), String::from("3"), String::from("x"), String::from("abc")];
		let values = [1.0f32, -3.0, 102.0, 0.009, 52.38124];

		let map = Map::<String, f32>::new(keys.iter().cloned().zip(values.iter().cloned()))?;
		assert!(map.try_extract_map::<i64, f32>().is_err());
		assert!(map.try_extract_map::<String, f64>().is_err());
		assert!(map.try_extract_map::<String, f32>().is_ok());

		Ok(())
	}

	#[test]
	fn test_map_bad_kv() -> crate::Result<()> {
		let keys = |shape: &[usize]| Tensor::from_array((shape, vec![1_i64, 2]));
		let err = Map::new_kv(keys(&[2])?, Tensor::from_array(([1], vec![1.0_f32]))?).expect_err("lengths don't match");
		assert!(err.message().contains("2 keys and 1 values"), "{err}");
		let err = Map::new_kv(keys(&[1, 2])?, Tensor::from_array(([2], vec![1.0_f32, 2.0]))?).expect_err("too many dimensions");
		assert!(err.message().contains("[1, 2]"), "{err}");
		Ok(())
	}

	#[test]
	fn test_map_string_values() -> crate::Result<()> {
		let pairs = [(1, "one".to_string()), (2, String::new()), (3, "three".to_string())];

		let map = Map::<i64, String>::new(pairs.clone())?;
		let mut extracted = map.extract_key_values();
		extracted.sort();
		assert_eq!(extracted, pairs);
		assert!(map.try_extract_map::<i64, i64>().is_err());

		let map = Map::<String, String>::new(pairs.into_iter().map(|(k, v)| (k.to_string(), v)))?;
		assert_eq!(map.extract_map()["3"], "three");
		Ok(())
	}

	#[test]
	fn test_map_iter() -> crate::Result<()> {
		let keys = [String::from("1"), String::from("a"), String::from("3"), String::from("x"), String::from("abc")];
		let values = [1.0f32, -3.0, 102.0, 0.009, 52.38124];

		let hash_map: HashMap<String, f32> = HashMap::from_iter(keys.iter().cloned().zip(values.iter().cloned()));
		let map = Map::<String, f32>::new(keys.iter().cloned().zip(values.iter().cloned()))?;
		for (key, value) in map.iter() {
			assert_eq!(hash_map.get(&key), Some(&value));
		}
		for (key, value) in map {
			assert_eq!(hash_map.get(&key), Some(&value));
		}

		Ok(())
	}
}
