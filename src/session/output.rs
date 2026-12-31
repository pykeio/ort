use alloc::{string::String, sync::Arc};
use core::{
	iter::FusedIterator,
	mem::ManuallyDrop,
	ops::{Index, IndexMut},
	ptr
};

use smallvec::SmallVec;

use crate::{
	session::list_names,
	util::STACK_SESSION_OUTPUTS,
	value::{DynValue, ValueRef, ValueRefMut}
};

/// The outputs returned by a [`Session`] inference call.
///
/// This type allows session outputs to be retrieved by index or by name.
///
/// ```
/// # use ort::{value::TensorRef, session::{builder::GraphOptimizationLevel, Session}};
/// # fn main() -> ort::Result<()> {
/// let session = Session::builder()?.commit_from_file("tests/data/upsample.onnx")?;
/// let input = ndarray::Array4::<f32>::zeros((1, 64, 64, 3));
/// let outputs = session.run(ort::inputs![TensorRef::from_array_view(&input)?])?;
///
/// // get the first output
/// let output = &outputs[0];
/// // get an output by name
/// let output = &outputs["Identity:0"];
/// # 	Ok(())
/// # }
/// ```
///
/// [`Session`]: crate::session::Session
#[derive(Debug)]
pub struct SessionOutputs {
	keys: SmallVec<[Option<Arc<str>>; STACK_SESSION_OUTPUTS]>,
	values: SmallVec<[Option<DynValue>; STACK_SESSION_OUTPUTS]>,
	effective_len: usize
}

unsafe impl Send for SessionOutputs {}

impl SessionOutputs {
	pub(crate) fn new(output_names: SmallVec<[Arc<str>; STACK_SESSION_OUTPUTS]>, output_values: SmallVec<[DynValue; STACK_SESSION_OUTPUTS]>) -> Self {
		debug_assert_eq!(output_names.len(), output_values.len());
		Self {
			effective_len: output_names.len(),
			keys: output_names.into_iter().map(Some).collect(),
			values: output_values.into_iter().map(Some).collect()
		}
	}

	pub(crate) fn new_empty() -> Self {
		Self {
			effective_len: 0,
			keys: SmallVec::new(),
			values: SmallVec::new()
		}
	}

	pub fn contains_key(&self, key: impl AsRef<str>) -> bool {
		let key = key.as_ref();
		if key.is_empty() {
			return false;
		}
		for k in &self.keys {
			if Some(key) == k.as_deref() {
				return true;
			}
		}
		false
	}

	pub fn get(&self, key: impl AsRef<str>) -> Option<&DynValue> {
		let key = key.as_ref();
		if key.is_empty() {
			return None;
		}
		for (i, k) in self.keys.iter().enumerate() {
			if Some(key) == k.as_deref() {
				return self.values[i].as_ref();
			}
		}
		None
	}

	pub fn get_mut(&mut self, key: impl AsRef<str>) -> Option<&mut DynValue> {
		let key = key.as_ref();
		if key.is_empty() {
			return None;
		}
		for (i, k) in self.keys.iter().enumerate() {
			if Some(key) == k.as_deref() {
				return self.values[i].as_mut();
			}
		}
		None
	}

	pub fn remove(&mut self, key: impl AsRef<str>) -> Option<DynValue> {
		let key = key.as_ref();
		if key.is_empty() {
			return None;
		}
		for (i, k) in self.keys.iter_mut().enumerate() {
			if Some(key) == k.as_deref() {
				let value = self.values[i].take()?;
				*k = None;
				self.effective_len -= 1;
				return Some(value);
			}
		}
		None
	}

	#[inline(always)]
	#[allow(clippy::len_without_is_empty)]
	pub fn len(&self) -> usize {
		self.effective_len
	}

	pub fn keys(&self) -> Keys<'_> {
		Keys {
			iter: self.keys.iter(),
			effective_len: self.effective_len
		}
	}

	pub fn values(&self) -> Values<'_> {
		Values {
			key_iter: self.keys.iter(),
			value_iter: self.values.iter(),
			effective_len: self.effective_len
		}
	}

	pub fn values_mut(&mut self) -> ValuesMut<'_> {
		ValuesMut {
			key_iter: self.keys.iter(),
			value_iter: self.values.iter_mut(),
			effective_len: self.effective_len
		}
	}

	pub fn iter(&self) -> Iter<'_> {
		Iter {
			key_iter: self.keys.iter(),
			value_iter: self.values.iter(),
			effective_len: self.effective_len
		}
	}

	pub fn iter_mut(&mut self) -> IterMut<'_> {
		IterMut {
			key_iter: self.keys.iter(),
			value_iter: self.values.iter_mut(),
			effective_len: self.effective_len
		}
	}
}

impl<'x> IntoIterator for &'x SessionOutputs {
	type IntoIter = Iter<'x>;
	type Item = (&'x str, ValueRef<'x>);

	fn into_iter(self) -> Self::IntoIter {
		self.iter()
	}
}

impl<'x> IntoIterator for &'x mut SessionOutputs {
	type IntoIter = IterMut<'x>;
	type Item = (&'x str, ValueRefMut<'x>);

	fn into_iter(self) -> Self::IntoIter {
		self.iter_mut()
	}
}

impl IntoIterator for SessionOutputs {
	type IntoIter = IntoIter;
	type Item = (Arc<str>, DynValue);

	fn into_iter(self) -> Self::IntoIter {
		let this = ManuallyDrop::new(self);
		let keys = unsafe { ptr::read(&this.keys) }.into_iter();
		let values = unsafe { ptr::read(&this.values) }.into_iter();
		IntoIter {
			keys,
			values,
			effective_len: this.effective_len
		}
	}
}

#[cold]
#[track_caller]
fn no_such_output(outputs: &SessionOutputs, key: &str) -> ! {
	panic!("no output named `{key}`; available outputs: {}", list_names(outputs.keys()))
}

#[cold]
#[track_caller]
fn no_such_output_index(outputs: &SessionOutputs, index: usize) -> ! {
	if index < outputs.values.len() {
		panic!("output #{index} was already removed; available outputs: {}", list_names(outputs.keys()));
	}
	panic!("output #{index} is out of range; the run returned {} output(s)", outputs.values.len())
}

impl Index<&str> for SessionOutputs {
	type Output = DynValue;

	#[track_caller]
	fn index(&self, key: &str) -> &Self::Output {
		match self.get(key) {
			Some(value) => value,
			None => no_such_output(self, key)
		}
	}
}

impl IndexMut<&str> for SessionOutputs {
	#[track_caller]
	fn index_mut(&mut self, key: &str) -> &mut Self::Output {
		if !self.contains_key(key) {
			no_such_output(self, key);
		}
		self.get_mut(key).expect("infallible")
	}
}

impl Index<String> for SessionOutputs {
	type Output = DynValue;

	#[track_caller]
	fn index(&self, key: String) -> &Self::Output {
		&self[key.as_str()]
	}
}

impl IndexMut<String> for SessionOutputs {
	#[track_caller]
	fn index_mut(&mut self, key: String) -> &mut Self::Output {
		&mut self[key.as_str()]
	}
}

impl Index<usize> for SessionOutputs {
	type Output = DynValue;

	#[track_caller]
	fn index(&self, index: usize) -> &Self::Output {
		match self.values.get(index) {
			Some(Some(value)) => value,
			_ => no_such_output_index(self, index)
		}
	}
}

impl IndexMut<usize> for SessionOutputs {
	#[track_caller]
	fn index_mut(&mut self, index: usize) -> &mut Self::Output {
		if !matches!(self.values.get(index), Some(Some(_))) {
			no_such_output_index(self, index);
		}
		self.values[index].as_mut().expect("infallible")
	}
}

pub struct Keys<'x> {
	iter: core::slice::Iter<'x, Option<Arc<str>>>,
	effective_len: usize
}

impl<'x> Iterator for Keys<'x> {
	type Item = &'x str;

	fn next(&mut self) -> Option<Self::Item> {
		loop {
			match self.iter.next() {
				None => return None,
				Some(None) => continue,
				Some(Some(x)) => {
					self.effective_len -= 1;
					return Some(x);
				}
			}
		}
	}

	fn size_hint(&self) -> (usize, Option<usize>) {
		(self.effective_len, Some(self.effective_len))
	}
}

impl ExactSizeIterator for Keys<'_> {}
impl FusedIterator for Keys<'_> {}

pub struct Values<'x> {
	value_iter: core::slice::Iter<'x, Option<DynValue>>,
	key_iter: core::slice::Iter<'x, Option<Arc<str>>>,
	effective_len: usize
}

impl<'x> Iterator for Values<'x> {
	type Item = ValueRef<'x>;

	fn next(&mut self) -> Option<Self::Item> {
		loop {
			self.key_iter.next()?;
			if let Some(value) = self.value_iter.next()? {
				self.effective_len -= 1;
				return Some(value.view());
			}
		}
	}

	fn size_hint(&self) -> (usize, Option<usize>) {
		(self.effective_len, Some(self.effective_len))
	}
}

impl ExactSizeIterator for Values<'_> {}
impl FusedIterator for Values<'_> {}

pub struct ValuesMut<'x> {
	value_iter: core::slice::IterMut<'x, Option<DynValue>>,
	key_iter: core::slice::Iter<'x, Option<Arc<str>>>,
	effective_len: usize
}

impl<'x> Iterator for ValuesMut<'x> {
	type Item = ValueRefMut<'x>;

	fn next(&mut self) -> Option<Self::Item> {
		loop {
			self.key_iter.next()?;
			if let Some(value) = self.value_iter.next()? {
				self.effective_len -= 1;
				return Some(value.view_mut());
			}
		}
	}

	fn size_hint(&self) -> (usize, Option<usize>) {
		(self.effective_len, Some(self.effective_len))
	}
}

impl ExactSizeIterator for ValuesMut<'_> {}
impl FusedIterator for ValuesMut<'_> {}

pub struct Iter<'x> {
	value_iter: core::slice::Iter<'x, Option<DynValue>>,
	key_iter: core::slice::Iter<'x, Option<Arc<str>>>,
	effective_len: usize
}

impl<'x> Iterator for Iter<'x> {
	type Item = (&'x str, ValueRef<'x>);

	fn next(&mut self) -> Option<Self::Item> {
		loop {
			let key = self.key_iter.next()?;
			let value = self.value_iter.next()?;
			if let (Some(key), Some(value)) = (key, value) {
				self.effective_len -= 1;
				return Some((&**key, value.view()));
			}
		}
	}

	fn size_hint(&self) -> (usize, Option<usize>) {
		(self.effective_len, Some(self.effective_len))
	}
}

impl ExactSizeIterator for Iter<'_> {}
impl FusedIterator for Iter<'_> {}

pub struct IterMut<'x> {
	value_iter: core::slice::IterMut<'x, Option<DynValue>>,
	key_iter: core::slice::Iter<'x, Option<Arc<str>>>,
	effective_len: usize
}

impl<'x> Iterator for IterMut<'x> {
	type Item = (&'x str, ValueRefMut<'x>);

	fn next(&mut self) -> Option<Self::Item> {
		loop {
			let key = self.key_iter.next()?;
			let value = self.value_iter.next()?;
			if let (Some(key), Some(value)) = (key, value) {
				self.effective_len -= 1;
				return Some((&**key, value.view_mut()));
			}
		}
	}

	fn size_hint(&self) -> (usize, Option<usize>) {
		(self.effective_len, Some(self.effective_len))
	}
}

impl ExactSizeIterator for IterMut<'_> {}
impl FusedIterator for IterMut<'_> {}

pub struct IntoIter {
	keys: smallvec::IntoIter<[Option<Arc<str>>; STACK_SESSION_OUTPUTS]>,
	values: smallvec::IntoIter<[Option<DynValue>; STACK_SESSION_OUTPUTS]>,
	effective_len: usize
}

impl Iterator for IntoIter {
	type Item = (Arc<str>, DynValue);

	fn next(&mut self) -> Option<Self::Item> {
		loop {
			let key = self.keys.next()?;
			let value = self.values.next()?;
			if let (Some(key), Some(value)) = (key, value) {
				self.effective_len -= 1;
				return Some((key, value));
			}
		}
	}

	fn size_hint(&self) -> (usize, Option<usize>) {
		(self.effective_len, Some(self.effective_len))
	}
}

impl ExactSizeIterator for IntoIter {}
impl FusedIterator for IntoIter {}

#[cfg(test)]
mod tests {
	use alloc::sync::Arc;
	use core::panic::AssertUnwindSafe;

	use smallvec::smallvec;

	use super::SessionOutputs;
	use crate::{
		AsPointer, Result,
		util::catch_unwind,
		value::{DynValue, Tensor}
	};

	#[test]
	fn test_iter_after_remove() -> Result<()> {
		let tensor = || Tensor::from_array(([1_usize], vec![0.0_f32])).map(|t| t.into_dyn());
		let mut outputs = SessionOutputs::new(smallvec![Arc::from("a"), Arc::from("b"), Arc::from("c")], smallvec![tensor()?, tensor()?, tensor()?]);
		outputs.remove("b");

		// The last item of every iterator must be output `c`, not the removed `b`.
		let c = outputs["c"].ptr();
		assert_eq!(outputs.iter().last().map(|(k, v)| (k, v.ptr())), Some(("c", c)));
		assert_eq!(outputs.values().last().map(|v| v.ptr()), Some(c));
		assert_eq!(outputs.iter_mut().last().map(|(k, v)| (k, v.ptr())), Some(("c", c)));
		assert_eq!(outputs.values_mut().last().map(|v| v.ptr()), Some(c));
		assert_eq!(outputs.into_iter().last().map(|(k, v)| (k, v.ptr())), Some(("c".into(), c)));
		Ok(())
	}

	#[test]
	fn test_remove_actually_removes() -> Result<()> {
		let tensor = || Tensor::from_array(([1_usize], vec![0.0_f32])).map(|t| t.into_dyn());
		let mut outputs = SessionOutputs::new(smallvec![Arc::from("a"), Arc::from("b")], smallvec![tensor()?, tensor()?]);
		let mut b = outputs.remove("b").expect("");
		assert_eq!(outputs.len(), 1);

		assert_eq!(Arc::strong_count(&b.inner), 1);
		b.try_extract_tensor_mut::<f32>()?.1[0] = 1.0;

		assert!(outputs.remove("b").is_none());
		assert!(outputs.get("b").is_none());
		assert!(outputs.get_mut("b").is_none());
		assert!(!outputs.contains_key("b"));
		assert!(catch_unwind(AssertUnwindSafe(|| outputs[1].ptr())).is_err());
		assert!(catch_unwind(AssertUnwindSafe(|| outputs["b"].ptr())).is_err());

		let _ = &mut outputs[0];
		assert_eq!(outputs.iter().count(), 1);
		Ok(())
	}

	#[test]
	fn test_access() -> Result<()> {
		let tensor = |x: f32| Tensor::from_array(([1_usize], vec![x])).map(|t| t.into_dyn());
		let mut outputs = SessionOutputs::new(smallvec![Arc::from("a"), Arc::from("b"), Arc::from("c")], smallvec![tensor(1.0)?, tensor(2.0)?, tensor(3.0)?]);

		assert!(outputs.contains_key("a"));
		assert!(!outputs.contains_key("d"));
		assert!(outputs.get("d").is_none());
		assert_eq!(outputs.keys().collect::<Vec<_>>(), ["a", "b", "c"]);
		assert_eq!(outputs.keys().len(), 3);

		let read = |v: &DynValue| v.try_extract_tensor::<f32>().map(|(_, d)| d[0]);
		assert_eq!(read(&outputs[String::from("b")])?, 2.0);
		assert_eq!(read(&outputs[2])?, 3.0);

		outputs["a"].try_extract_tensor_mut::<f32>()?.1[0] = 10.0;
		outputs[String::from("b")].try_extract_tensor_mut::<f32>()?.1[0] = 20.0;
		outputs[2].try_extract_tensor_mut::<f32>()?.1[0] = 30.0;
		outputs.get_mut("c").expect("c should be an output").try_extract_tensor_mut::<f32>()?.1[0] += 1.0;

		let mut seen = Vec::new();
		for (key, value) in &outputs {
			seen.push((key, value.try_extract_tensor::<f32>()?.1[0]));
		}
		assert_eq!(seen, [("a", 10.0), ("b", 20.0), ("c", 31.0)]);

		for (_, mut value) in &mut outputs {
			value.try_extract_tensor_mut::<f32>()?.1[0] *= 2.0;
		}
		let values = outputs
			.values()
			.map(|v| v.try_extract_tensor::<f32>().map(|(_, d)| d[0]))
			.collect::<Result<Vec<_>>>()?;
		assert_eq!(values, [20.0, 40.0, 62.0]);

		outputs.remove("b");
		assert_eq!(outputs.keys().len(), 2);
		assert_eq!(outputs.values().len(), 2);
		assert_eq!(outputs.values_mut().len(), 2);
		assert_eq!(outputs.iter().len(), 2);
		assert_eq!(outputs.iter_mut().len(), 2);
		assert_eq!(outputs.keys().collect::<Vec<_>>(), ["a", "c"]);

		let mut into_iter = outputs.into_iter();
		assert_eq!(into_iter.len(), 2);
		assert_eq!(into_iter.next().map(|(k, _)| k), Some("a".into()));
		assert_eq!(into_iter.len(), 1);
		assert_eq!(into_iter.next().map(|(k, _)| k), Some("c".into()));
		assert!(into_iter.next().is_none());
		Ok(())
	}

	#[test]
	#[should_panic(expected = "no output named `z`; available outputs: `a`, `c`")]
	fn test_unknown_name_panic() {
		let tensor = || Tensor::from_array(([1_usize], vec![0.0_f32])).expect("").into_dyn();
		let mut outputs = SessionOutputs::new(smallvec![Arc::from("a"), Arc::from("b"), Arc::from("c")], smallvec![tensor(), tensor(), tensor()]);
		outputs.remove("b");
		let _ = &outputs["z"];
	}

	#[test]
	fn test_empty() {
		let outputs = SessionOutputs::new_empty();
		assert_eq!(outputs.len(), 0);
		assert_eq!(outputs.iter().count(), 0);
		assert!(catch_unwind(AssertUnwindSafe(|| outputs[0].ptr())).is_err());
		assert!(catch_unwind(AssertUnwindSafe(|| outputs[String::from("a")].ptr())).is_err());
	}

	#[test]
	fn test_empty_key() {
		let outputs = SessionOutputs::new_empty();
		assert!(!outputs.contains_key(""));
		assert!(outputs.get("").is_none());
	}
}
