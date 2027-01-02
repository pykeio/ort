//! Traits and types related to [`Tensor`](crate::value::Tensor)s.

use alloc::{format, string::String, vec::Vec};
use core::{
	fmt::{self, Display},
	ops::{Deref, DerefMut}
};

use smallvec::{SmallVec, smallvec};

use crate::{Error, ErrorCode, Result};

#[derive(Default, Clone, PartialEq, Eq, Hash)]
pub struct Shape {
	inner: SmallVec<[i64; 4]>
}

impl Shape {
	#[inline]
	pub fn new(dims: impl IntoIterator<Item = i64>) -> Self {
		Self { inner: dims.into_iter().collect() }
	}

	#[inline]
	pub fn scalar() -> Self {
		Self { inner: SmallVec::new() }
	}

	#[inline]
	pub fn zeros(rank: usize) -> Self {
		Self { inner: smallvec![0; rank] }
	}

	#[doc(alias = "numel")]
	pub fn num_elements(&self) -> Option<usize> {
		let mut size = 1usize;
		for &dim in &self.inner {
			if dim < 0 {
				return None;
			}
			size = size.checked_mul(dim.try_into().ok()?)?;
		}
		Some(size)
	}

	#[cfg(feature = "ndarray")]
	#[cfg_attr(docsrs, doc(cfg(feature = "ndarray")))]
	pub fn to_ixdyn(&self) -> Option<::ndarray::IxDyn> {
		use ::ndarray::IntoDimension;
		let dims = self.inner.iter().map(|d| usize::try_from(*d).ok()).collect::<Option<Vec<usize>>>()?;
		Some(dims.into_dimension())
	}
}

impl fmt::Debug for Shape {
	fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
		f.debug_list().entries(self.inner.iter()).finish()
	}
}

impl fmt::Display for Shape {
	fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
		f.debug_list().entries(self.inner.iter()).finish()
	}
}

impl From<Vec<usize>> for Shape {
	fn from(value: Vec<usize>) -> Self {
		Shape::new(value.into_iter().map(|x| x as i64))
	}
}

impl From<Vec<i64>> for Shape {
	fn from(value: Vec<i64>) -> Self {
		Self { inner: SmallVec::from(value) }
	}
}

impl From<Vec<i32>> for Shape {
	fn from(value: Vec<i32>) -> Self {
		Shape::new(value.into_iter().map(i64::from))
	}
}

impl From<&[i32]> for Shape {
	fn from(value: &[i32]) -> Self {
		Shape::new(value.iter().copied().map(i64::from))
	}
}

impl<const N: usize> From<[i32; N]> for Shape {
	fn from(value: [i32; N]) -> Self {
		Shape::new(value.into_iter().map(i64::from))
	}
}

impl From<&[usize]> for Shape {
	fn from(value: &[usize]) -> Self {
		Shape::new(value.iter().map(|x| *x as i64))
	}
}

impl From<&[i64]> for Shape {
	fn from(value: &[i64]) -> Self {
		Self { inner: SmallVec::from(value) }
	}
}

impl<const N: usize> From<[usize; N]> for Shape {
	fn from(value: [usize; N]) -> Self {
		Shape::new(value.into_iter().map(|x| x as i64))
	}
}

impl<const N: usize> From<[i64; N]> for Shape {
	fn from(value: [i64; N]) -> Self {
		Self { inner: SmallVec::from_slice(&value) }
	}
}

impl FromIterator<usize> for Shape {
	fn from_iter<T: IntoIterator<Item = usize>>(iter: T) -> Self {
		Self {
			inner: iter.into_iter().map(|x| x as i64).collect()
		}
	}
}

impl FromIterator<i64> for Shape {
	fn from_iter<T: IntoIterator<Item = i64>>(iter: T) -> Self {
		Self { inner: iter.into_iter().collect() }
	}
}

#[diagnostic::on_unimplemented(
	message = "`{Self}` is not a valid tensor shape definition",
	label = "expected an array, slice, or `Vec` of `usize`, `i64`, or `i32`",
	note = "shapes look like `[1, 3, 224, 224]`; tuples like `(1, 3, 224, 224)` aren't supported, but `()` can be used for scalars",
	note = "convert dimensions of other integer types, like the `u32`s used by the `image` crate, with `as usize`"
)]
pub trait ToShape {
	#[doc(hidden)]
	fn to_shape(&self) -> Result<Shape>;

	private_trait!();
}

fn checked_shape<D: Copy + Display + TryInto<i64>>(dims: &[D]) -> Result<Shape> {
	dims.iter()
		.enumerate()
		.map(|(i, dim)| match (*dim).try_into() {
			Ok(dim) if dim >= 0 => Ok(dim),
			_ => Err(Error::new_with_code(ErrorCode::InvalidArgument, format!("Invalid dimension {dim} at index {i}; the dimensions of a tensor must be between 0 and `i64::MAX`. If you took this shape from a model's input or output, replace each -1 (a dynamic dimension) with the actual size of your data")))
		})
		.collect()
}

impl ToShape for () {
	fn to_shape(&self) -> Result<Shape> {
		Ok(Shape::scalar())
	}

	private_impl!();
}

impl ToShape for Shape {
	fn to_shape(&self) -> Result<Shape> {
		checked_shape(self)
	}

	private_impl!();
}

macro_rules! impl_to_shape {
	($($t:ty),+) => {
		$(
			impl ToShape for Vec<$t> {
				fn to_shape(&self) -> Result<Shape> {
					checked_shape(self)
				}

				private_impl!();
			}

			impl ToShape for [$t] {
				fn to_shape(&self) -> Result<Shape> {
					checked_shape(self)
				}

				private_impl!();
			}

			impl<const N: usize> ToShape for [$t; N] {
				fn to_shape(&self) -> Result<Shape> {
					checked_shape(self)
				}

				private_impl!();
			}
		)+
	};
}
impl_to_shape!(usize, i32, i64);

impl<T: ToShape + ?Sized> ToShape for &T {
	fn to_shape(&self) -> Result<Shape> {
		(**self).to_shape()
	}

	private_impl!();
}

impl Deref for Shape {
	type Target = [i64];
	fn deref(&self) -> &Self::Target {
		&self.inner
	}
}

impl DerefMut for Shape {
	fn deref_mut(&mut self) -> &mut Self::Target {
		&mut self.inner
	}
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct SymbolicDimensions(SmallVec<[String; 4]>);

impl SymbolicDimensions {
	pub fn new(dims: impl IntoIterator<Item = String>) -> Self {
		Self(dims.into_iter().collect())
	}

	pub fn empty(rank: usize) -> Self {
		Self(smallvec![String::default(); rank])
	}
}

impl FromIterator<String> for SymbolicDimensions {
	fn from_iter<T: IntoIterator<Item = String>>(iter: T) -> Self {
		Self(iter.into_iter().collect())
	}
}

impl Deref for SymbolicDimensions {
	type Target = [String];
	fn deref(&self) -> &Self::Target {
		&self.0
	}
}

#[cfg(test)]
mod tests {
	use super::{Shape, ToShape};
	use crate::ErrorCode;

	#[test]
	fn test_to_shape() -> crate::Result<()> {
		let expected = Shape::new([2, 3]);
		assert_eq!([2, 3].to_shape()?, expected);
		assert_eq!([2_usize, 3].to_shape()?, expected);
		assert_eq!([2_i64, 3].as_slice().to_shape()?, expected);
		assert_eq!(vec![2, 3].to_shape()?, expected);
		assert_eq!(expected.to_shape()?, expected);
		assert_eq!(().to_shape()?, Shape::scalar());

		assert_eq!([2, -1].to_shape().map_err(|e| e.code()), Err(ErrorCode::InvalidArgument));
		assert_eq!([usize::MAX].to_shape().map_err(|e| e.code()), Err(ErrorCode::InvalidArgument));
		assert_eq!(Shape::new([-1]).to_shape().map_err(|e| e.code()), Err(ErrorCode::InvalidArgument));
		Ok(())
	}

	#[test]
	fn test_shape_conversions() {
		let expected = Shape::new([2_i64, 3]);
		assert_eq!(Shape::from(vec![2_usize, 3]), expected);
		assert_eq!(Shape::from(vec![2_i64, 3]), expected);
		assert_eq!(Shape::from([2_usize, 3].as_slice()), expected);
		assert_eq!(Shape::from([2_i64, 3].as_slice()), expected);
		assert_eq!(Shape::from([2_usize, 3]), expected);
		assert_eq!(Shape::from([2_i64, 3]), expected);
		assert_eq!(Shape::from([2, 3]), expected);
		assert_eq!(Shape::from(vec![2, 3]), expected);
		assert_eq!(Shape::from([2, 3].as_slice()), expected);
		assert_eq!([2_usize, 3].into_iter().collect::<Shape>(), expected);
		assert_eq!(expected.to_string(), "[2, 3]");
		assert_eq!(format!("{expected:?}"), "[2, 3]");
		assert_eq!(expected.num_elements(), Some(6));
		assert_eq!(Shape::new([-1_i64, 3]).num_elements(), None);
	}
}
