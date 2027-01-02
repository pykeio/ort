use alloc::{format, string::String, sync::Arc, vec::Vec};
use core::ops::Deref;

use smallvec::SmallVec;

#[cfg(all(feature = "std", not(all(target_family = "wasm", target_os = "unknown"))))]
use crate::value::ValueInner;
use crate::{
	Error, ErrorCode, Result,
	session::list_names,
	util::{STACK_SESSION_INPUTS, cold},
	value::{DynValueTypeMarker, Outlet, Value, ValueRef, ValueRefMut, ValueTypeMarker}
};

pub enum SessionInputValue<'v> {
	ViewMut(ValueRefMut<'v, DynValueTypeMarker>),
	View(ValueRef<'v, DynValueTypeMarker>),
	Owned(Value<DynValueTypeMarker>)
}

impl SessionInputValue<'_> {
	#[cfg(all(feature = "std", not(all(target_family = "wasm", target_os = "unknown"))))]
	pub(crate) fn into_inner(self) -> Arc<ValueInner> {
		match self {
			SessionInputValue::ViewMut(v) => v.inner.inner,
			SessionInputValue::View(v) => v.into_inner().inner,
			SessionInputValue::Owned(v) => v.inner
		}
	}
}

impl Deref for SessionInputValue<'_> {
	type Target = Value;

	fn deref(&self) -> &Self::Target {
		match self {
			SessionInputValue::ViewMut(v) => v,
			SessionInputValue::View(v) => v,
			SessionInputValue::Owned(v) => v
		}
	}
}

impl<'v, T: ValueTypeMarker + ?Sized> From<ValueRefMut<'v, T>> for SessionInputValue<'v> {
	fn from(value: ValueRefMut<'v, T>) -> Self {
		SessionInputValue::ViewMut(value.into_dyn())
	}
}
impl<'v, T: ValueTypeMarker + ?Sized> From<ValueRef<'v, T>> for SessionInputValue<'v> {
	fn from(value: ValueRef<'v, T>) -> Self {
		SessionInputValue::View(value.into_dyn())
	}
}
impl<T: ValueTypeMarker + ?Sized> From<Value<T>> for SessionInputValue<'_> {
	fn from(value: Value<T>) -> Self {
		SessionInputValue::Owned(value.into_dyn())
	}
}
impl<'v, T: ValueTypeMarker + ?Sized> From<&'v Value<T>> for SessionInputValue<'v> {
	fn from(value: &'v Value<T>) -> Self {
		SessionInputValue::View(value.view().into_dyn())
	}
}

#[doc(hidden)]
#[diagnostic::on_unimplemented(
	message = "`{Self}` can't be used as a session input",
	label = "expected an `ort` value, like a `Tensor` or `TensorRef`",
	note = "to use data from an `ndarray` array, or a `(shape, data)` tuple like `([1, 3], vec![1.0, 2.0, 3.0])`:\n- `Tensor::from_array(array)?` takes ownership of the array\n- `TensorRef::from_array_view(&array)?` borrows the array",
	note = "if this is a `Result`, there may be a `?` missing: `ort::inputs![Tensor::from_array(array)?]`"
)]
pub trait IntoSessionInputValue<'v> {
	fn into_session_input_value(self) -> SessionInputValue<'v>;
}

#[diagnostic::do_not_recommend] // without this the error is about the missing `From` impl instead of the above
impl<'v, T: Into<SessionInputValue<'v>>> IntoSessionInputValue<'v> for T {
	fn into_session_input_value(self) -> SessionInputValue<'v> {
		self.into()
	}
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum InputName<'i> {
	Borrowed(&'i str),
	Arc(Arc<str>)
}

impl InputName<'_> {
	pub(crate) fn into_owned(self) -> InputName<'static> {
		InputName::Arc(match self {
			Self::Arc(s) => s,
			Self::Borrowed(s) => s.into()
		})
	}
}

impl AsRef<str> for InputName<'_> {
	fn as_ref(&self) -> &str {
		match self {
			Self::Arc(s) => s,
			Self::Borrowed(s) => s
		}
	}
}

impl Deref for InputName<'_> {
	type Target = str;

	fn deref(&self) -> &Self::Target {
		self.as_ref()
	}
}

impl<'i> From<&'i str> for InputName<'i> {
	fn from(value: &'i str) -> Self {
		Self::Borrowed(value)
	}
}
impl From<String> for InputName<'_> {
	fn from(value: String) -> Self {
		Self::Arc(value.into())
	}
}
impl From<&Arc<str>> for InputName<'_> {
	fn from(value: &Arc<str>) -> Self {
		Self::Arc(Arc::clone(value))
	}
}
impl From<Arc<str>> for InputName<'_> {
	fn from(value: Arc<str>) -> Self {
		Self::Arc(value)
	}
}

pub(crate) enum SessionInputsContainer<'i, 'v, const N: usize = 0> {
	Map(Vec<(InputName<'i>, SessionInputValue<'v>)>),
	Slice(&'i [SessionInputValue<'v>]),
	Vec(Vec<SessionInputValue<'v>>),
	Array([SessionInputValue<'v>; N])
}

impl<'i, 'v, const N: usize> SessionInputsContainer<'i, 'v, N> {
	pub(crate) fn names<C: FromIterator<InputName<'i>>>(&self, inputs: &[Outlet]) -> C {
		match self {
			SessionInputsContainer::Slice(_) | SessionInputsContainer::Array(_) | SessionInputsContainer::Vec(_) => {
				inputs.iter().map(|i| i.name().into()).collect()
			}
			SessionInputsContainer::Map(v) => v.iter().map(|(k, _)| k.clone()).collect()
		}
	}

	pub(crate) fn values<'s, C: FromIterator<&'s SessionInputValue<'v>>>(&'s self) -> C {
		match self {
			SessionInputsContainer::Slice(v) => v.iter().collect(),
			SessionInputsContainer::Array(v) => v.iter().collect(),
			SessionInputsContainer::Vec(v) => v.iter().collect(),
			SessionInputsContainer::Map(v) => v.iter().map(|(_, v)| v).collect()
		}
	}
}

/// The inputs to a [`Session::run`] call.
///
/// [`Session::run`]: crate::session::Session::run
pub struct SessionInputs<'i, 'v, const N: usize = 0>(pub(crate) SessionInputsContainer<'i, 'v, N>);

#[cfg(feature = "std")]
#[cfg_attr(docsrs, doc(cfg(feature = "std")))]
impl<'i, 'v, K: Into<InputName<'i>>, V: Into<SessionInputValue<'v>>> From<std::collections::HashMap<K, V>> for SessionInputs<'i, 'v> {
	fn from(val: std::collections::HashMap<K, V>) -> Self {
		SessionInputs(SessionInputsContainer::Map(val.into_iter().map(|(k, v)| (k.into(), v.into())).collect()))
	}
}

impl<'i, 'v, K: Into<InputName<'i>>, V: Into<SessionInputValue<'v>>> From<Vec<(K, V)>> for SessionInputs<'i, 'v> {
	fn from(val: Vec<(K, V)>) -> Self {
		SessionInputs(SessionInputsContainer::Map(val.into_iter().map(|(k, v)| (k.into(), v.into())).collect()))
	}
}

impl<'i, 'v> From<&'i [SessionInputValue<'v>]> for SessionInputs<'i, 'v> {
	fn from(val: &'i [SessionInputValue<'v>]) -> Self {
		SessionInputs(SessionInputsContainer::Slice(val))
	}
}

impl<'v, const N: usize> From<[SessionInputValue<'v>; N]> for SessionInputs<'_, 'v, N> {
	fn from(val: [SessionInputValue<'v>; N]) -> Self {
		SessionInputs(SessionInputsContainer::Array(val))
	}
}

impl<'v> From<Vec<SessionInputValue<'v>>> for SessionInputs<'_, 'v> {
	fn from(val: Vec<SessionInputValue<'v>>) -> Self {
		SessionInputs(SessionInputsContainer::Vec(val))
	}
}

pub(crate) enum OwnedSessionInputsContainer<const N: usize = 0> {
	Map(Vec<(InputName<'static>, SessionInputValue<'static>)>),
	Vec(Vec<SessionInputValue<'static>>),
	Array([SessionInputValue<'static>; N])
}

pub struct OwnedSessionInputs<const N: usize = 0>(pub(crate) OwnedSessionInputsContainer<N>);

impl<const N: usize> OwnedSessionInputs<N> {
	#[allow(clippy::type_complexity)]
	pub(crate) fn into_parts(
		self,
		inputs: &[Outlet]
	) -> Result<(SmallVec<[InputName<'static>; STACK_SESSION_INPUTS]>, SmallVec<[SessionInputValue<'static>; STACK_SESSION_INPUTS]>)> {
		let values: SmallVec<[_; STACK_SESSION_INPUTS]> = match self.0 {
			OwnedSessionInputsContainer::Map(v) => return Ok(v.into_iter().unzip()),
			OwnedSessionInputsContainer::Vec(v) => v.into_iter().collect(),
			OwnedSessionInputsContainer::Array(v) => v.into_iter().collect()
		};
		check_input_count(values.len(), inputs.len(), inputs)?;
		Ok((inputs.iter().map(|i| i.name().into()).collect(), values))
	}
}

pub(crate) fn check_input_count(num_values: usize, num_names: usize, inputs: &[Outlet]) -> Result<()> {
	if num_values > num_names {
		cold();
		return Err(Error::new_with_code(
			ErrorCode::InvalidArgument,
			format!("{num_values} inputs were provided, but the model only takes {num_names}: {}", list_names(inputs.iter().map(|i| &**i.name())))
		));
	}
	Ok(())
}

#[cfg(feature = "std")]
#[cfg_attr(docsrs, doc(cfg(feature = "std")))]
impl<'i, K: Into<InputName<'i>>, V: Into<SessionInputValue<'static>>> From<std::collections::HashMap<K, V>> for OwnedSessionInputs {
	fn from(val: std::collections::HashMap<K, V>) -> Self {
		OwnedSessionInputs(OwnedSessionInputsContainer::Map(val.into_iter().map(|(k, v)| (k.into().into_owned(), v.into())).collect()))
	}
}

impl<'i, K: Into<InputName<'i>>, V: Into<SessionInputValue<'static>>> From<Vec<(K, V)>> for OwnedSessionInputs {
	fn from(val: Vec<(K, V)>) -> Self {
		OwnedSessionInputs(OwnedSessionInputsContainer::Map(val.into_iter().map(|(k, v)| (k.into().into_owned(), v.into())).collect()))
	}
}

impl From<Vec<SessionInputValue<'static>>> for OwnedSessionInputs {
	fn from(val: Vec<SessionInputValue<'static>>) -> Self {
		OwnedSessionInputs(OwnedSessionInputsContainer::Vec(val))
	}
}

impl<const N: usize> From<[SessionInputValue<'static>; N]> for OwnedSessionInputs<N> {
	fn from(val: [SessionInputValue<'static>; N]) -> Self {
		OwnedSessionInputs(OwnedSessionInputsContainer::Array(val))
	}
}

/// Construct the inputs to a session from either an array or a named map of values.
///
/// # Examples
///
/// ## Array of values
///
/// ```no_run
/// # use std::{error::Error, sync::Arc};
/// # use ndarray::Array1;
/// # use ort::{value::Tensor, session::{builder::GraphOptimizationLevel, Session}};
/// # fn main() -> Result<(), Box<dyn Error>> {
/// # 	let session = Session::builder()?.commit_from_file("model.onnx")?;
/// let _ = session.run(ort::inputs![Tensor::from_array(([5], vec![1, 2, 3, 4, 5]))?])?;
/// # 	Ok(())
/// # }
/// ```
///
/// ## Map of named tensors
///
/// ```no_run
/// # use std::{error::Error, sync::Arc};
/// # use ndarray::Array1;
/// # use ort::{value::Tensor, session::{builder::GraphOptimizationLevel, Session}};
/// # fn main() -> Result<(), Box<dyn Error>> {
/// # 	let session = Session::builder()?.commit_from_file("model.onnx")?;
/// let _ = session.run(ort::inputs! {
/// 	"tokens" => Tensor::from_array(([5], vec![1, 2, 3, 4, 5]))?
/// })?;
/// # 	Ok(())
/// # }
/// ```
///
/// ## Incremental construction
///
/// ```no_run
/// # use std::{error::Error, sync::Arc};
/// # use ndarray::Array1;
/// # use ort::{value::Tensor, session::{builder::GraphOptimizationLevel, Session}};
/// # fn main() -> Result<(), Box<dyn Error>> {
/// # 	let session = Session::builder()?.commit_from_file("model.onnx")?;
/// # 	let model_layers = 12;
/// 	let mut my_inputs = ort::inputs![
/// 		"input_ids" => Tensor::from_array((vec![1, 1i64], vec![0]))?,
/// 		"position_ids" => Tensor::from_array((vec![1, 1i64], vec![0]))?,
/// 	];
/// 	for layer in 0..model_layers {
/// 		my_inputs.push((
/// 	    	format!("past_key_values.{}.key", layer).into(),
/// 		    Tensor::from_array(((), vec![1i64]))?.into(),
/// 		));
/// 		my_inputs.push((
/// 	    	format!("past_key_values.{}.value", layer).into(),
/// 	    	Tensor::from_array(((), vec![1i64]))?.into(),
/// 		));
/// 	}
/// 	let _outputs = session.run(my_inputs)?;
/// # 	Ok(())
/// # }
/// ```
#[macro_export]
macro_rules! inputs {
	($($v:expr),+ $(,)?) => (
		[$($crate::session::IntoSessionInputValue::into_session_input_value($v)),+]
	);
	($($n:expr => $v:expr),+ $(,)?) => (
		$crate::__private::alloc::vec![$(($crate::__private::alloc::sync::Arc::<str>::from($n), $crate::session::IntoSessionInputValue::into_session_input_value($v)),)+]
	);
}

#[cfg(test)]
mod tests {
	use std::collections::HashMap;

	use super::SessionInputs;
	use crate::value::{DynTensor, Tensor};

	#[test]
	#[cfg(feature = "std")]
	fn test_hashmap_static_keys() -> crate::Result<()> {
		let v: Vec<f32> = vec![1., 2., 3., 4., 5.];
		let shape = vec![v.len() as i64];

		let mut inputs: HashMap<&str, DynTensor> = HashMap::new();
		inputs.insert("test", Tensor::from_array((shape, v))?.upcast());
		let _ = SessionInputs::from(inputs);

		Ok(())
	}

	#[test]
	#[cfg(feature = "std")]
	fn test_hashmap_string_keys() -> crate::Result<()> {
		let v: Vec<f32> = vec![1., 2., 3., 4., 5.];
		let shape = vec![v.len() as i64];

		let mut inputs: HashMap<String, DynTensor> = HashMap::new();
		inputs.insert("test".to_string(), Tensor::from_array((shape, v))?.upcast());
		let _ = SessionInputs::from(inputs);

		Ok(())
	}
}
