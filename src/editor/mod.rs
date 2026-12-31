use alloc::{ffi::CString, format, sync::Arc, vec::Vec};
use core::{
	any::Any,
	ffi::c_char,
	mem::{self, ManuallyDrop, forget},
	ptr::{self, NonNull}
};

use smallvec::SmallVec;

use crate::{
	AsPointer, Error, OnceLock, Result,
	memory::AllocatorHandle,
	operator::Attribute,
	ortsys,
	util::{run_on_drop, with_cstr, with_cstr_ptr_array},
	value::{Outlet, TensorValueTypeMarker, Value, ValueFlags}
};

#[cfg(test)]
mod tests;

/// The domain used for builtin ONNX operators under the canonical `ai.onnx` domain.
///
/// Note that, currently, this is an empty string, because that is what ONNX Runtime uses internally to denote `ai.onnx`
/// operators. This behavior may change in the future, so when [creating nodes](Node::new) or [adding
/// opsets](Opset::new), this constant should be used instead of `ai.onnx`.
pub const ONNX_DOMAIN: &str = "";
/// The domain used for builtin ONNX ML operators under the canonical `ai.onnx.ml` domain.
pub const ONNX_ML_DOMAIN: &str = "ai.onnx.ml";

/// Returns a pointer to the global [`ort_sys::OrtModelEditorApi`] object, or errors if the Model Editor API is not
/// supported by this backend.
pub fn editor_api() -> Result<&'static ort_sys::OrtModelEditorApi> {
	struct ModelEditorApiPointer(*const ort_sys::OrtModelEditorApi);
	unsafe impl Send for ModelEditorApiPointer {}
	unsafe impl Sync for ModelEditorApiPointer {}

	static EDITOR_API: OnceLock<ModelEditorApiPointer> = OnceLock::new();

	let ptr = NonNull::new(
		EDITOR_API
			.get_or_init(|| {
				let api = ortsys![unsafe GetModelEditorApi()];
				ModelEditorApiPointer(api)
			})
			.0
			.cast_mut()
	)
	.ok_or_else(|| Error::new("The Model Editor API is not available, because the backend doesn't support it or this is a minimal build of ONNX Runtime"))?;
	Ok(unsafe { ptr.as_ref() })
}

/// A single node in a [`Graph`] that performs a specific operation on its inputs.
#[derive(Debug)]
#[repr(transparent)]
pub struct Node(NonNull<ort_sys::OrtNode>);

unsafe impl Send for Node {}

impl Node {
	/// Creates a new node in a [`Graph`].
	///
	/// - `operator_name` is the name of the operator, i.e. `Add`, `Conv`, `LayerNorm`.
	/// - `domain_name` is the domain of the operator; usually [`ONNX_DOMAIN`] for builtin ONNX operators, but can also
	///   refer to a [custom operator domain](crate::operator::OperatorDomain).
	/// - `node_name` is a graph-unique name used to identify this node.
	/// - `inputs` is an array of inputs to the operator. This could be a [graph input](Outlet), an
	///   [initializer](Graph::add_initializer), or the name of another node's output.
	/// - `outputs` is an array of names to assign to the operator's outputs.
	/// - `attributes` is an array of attributes used to configure the operator, e.g. `strides` for `Conv` nodes.
	///
	/// ```
	/// # use ort::{editor::{Node, ONNX_DOMAIN}, operator::Attribute};
	/// # fn main() -> ort::Result<()> {
	/// let node = Node::new(
	/// 	"Conv",
	/// 	ONNX_DOMAIN,
	/// 	"layers.0.conv_in",
	/// 	["image", "layers.0.conv_in.weight"],
	/// 	["layers.0.conv_in.output"],
	/// 	[
	/// 		Attribute::new("strides", vec![3_i64])?,
	/// 		Attribute::new("dilations", vec![1_i64])?,
	/// 		Attribute::new("group", 1i64)?,
	/// 		Attribute::new("kernel_shape", vec![1_i64])?
	/// 	]
	/// )?;
	/// # Ok(())
	/// # }
	/// ```
	pub fn new<I: AsRef<str>, O: AsRef<str>>(
		operator_name: impl AsRef<str>,
		domain_name: impl AsRef<str>,
		node_name: impl AsRef<str>,
		inputs: impl AsRef<[I]>,
		outputs: impl AsRef<[O]>,
		attributes: impl IntoIterator<Item = Attribute>
	) -> Result<Self> {
		// CreateNode takes ownership of attributes, releases our originals, and sets them to null
		let attributes: SmallVec<[_; 3]> = attributes.into_iter().map(|c| ManuallyDrop::new(c).ptr_mut()).collect();

		// This code is garbage and we should probably just be allocating.
		with_cstr(operator_name.as_ref().as_bytes(), &|operator_name| {
			with_cstr(domain_name.as_ref().as_bytes(), &|domain_name| {
				with_cstr(node_name.as_ref().as_bytes(), &|node_name| {
					with_cstr_ptr_array(inputs.as_ref(), &mut |inputs| {
						with_cstr_ptr_array(outputs.as_ref(), &mut |outputs| {
							let mut out = ptr::null_mut();
							ortsys![@editor:
								unsafe CreateNode(
									operator_name.as_ptr(),
									domain_name.as_ptr(),
									node_name.as_ptr(),
									inputs.as_ptr(),
									inputs.len(),
									outputs.as_ptr(),
									outputs.len(),
									attributes.as_ptr().cast_mut(),
									attributes.len(),
									&mut out
								)?;
								nonNull(out)
							];
							crate::logging::create!(Node, out);
							Ok(Self(out))
						})
					})
				})
			})
		})
	}

	pub(crate) fn consume(self) -> *mut ort_sys::OrtNode {
		ManuallyDrop::new(self).0.as_ptr()
	}
}

impl AsPointer for Node {
	type Sys = ort_sys::OrtNode;
	fn ptr(&self) -> *const Self::Sys {
		self.0.as_ptr()
	}
	private_impl!();
}

impl Drop for Node {
	fn drop(&mut self) {
		ortsys![unsafe ReleaseNode(self.0.as_ptr())];
		crate::logging::drop!(Node, self.0);
	}
}

/// A single graph in a [`Model`], comprised of [`Node`]s (and optional initializers, aka weights), and describing its
/// inputs/outputs.
#[derive(Debug)]
pub struct Graph {
	ptr: NonNull<ort_sys::OrtGraph>,
	_extras: Vec<Arc<dyn Any + Send + Sync>>
}

unsafe impl Send for Graph {}

impl Graph {
	pub fn new() -> Result<Self> {
		let mut out = ptr::null_mut();
		ortsys![@editor: unsafe CreateGraph(&mut out)?; nonNull(out)];
		crate::logging::create!(Graph, out);
		Ok(Self { ptr: out, _extras: Vec::new() })
	}

	pub fn set_inputs(&mut self, inputs: impl IntoIterator<Item = Outlet>) -> Result<()> {
		// similar to CreateNode, these get set to null after SetGraphInputs since it takes ownership
		let mut inputs: SmallVec<[*mut ort_sys::OrtValueInfo; 4]> = inputs
			.into_iter()
			.map(|input| outlet_to_value_info(input, "input"))
			.collect::<Result<_>>()?;
		let (inputs_ptr, inputs_len) = (inputs.as_mut_ptr(), inputs.len());
		let _guard = run_on_drop(|| {
			for ptr in &inputs {
				if !ptr.is_null() {
					ortsys![unsafe ReleaseValueInfo(*ptr)];
				}
			}
		});
		ortsys![@editor: unsafe SetGraphInputs(self.ptr.as_ptr(), inputs_ptr as *mut _, inputs_len)?];
		forget(_guard);
		Ok(())
	}

	pub fn set_outputs(&mut self, outputs: impl IntoIterator<Item = Outlet>) -> Result<()> {
		let mut outputs: SmallVec<[*mut ort_sys::OrtValueInfo; 4]> = outputs
			.into_iter()
			.map(|output| outlet_to_value_info(output, "output"))
			.collect::<Result<_>>()?;
		let (outputs_ptr, outputs_len) = (outputs.as_mut_ptr(), outputs.len());
		let _guard = run_on_drop(|| {
			for ptr in &outputs {
				ortsys![unsafe ReleaseValueInfo(*ptr)];
			}
		});
		ortsys![@editor: unsafe SetGraphOutputs(self.ptr.as_ptr(), outputs_ptr as *mut _, outputs_len)?];
		forget(_guard);
		Ok(())
	}

	pub fn add_node(&mut self, node: Node) -> Result<()> {
		let node = node.consume();
		ortsys![@editor: unsafe AddNodeToGraph(self.ptr.as_ptr(), node)?]; // infallible
		Ok(())
	}

	pub fn add_initializer<T: TensorValueTypeMarker>(&mut self, name: impl AsRef<str>, initializer: Value<T>) -> Result<()> {
		self.add_initializer_inner(name.as_ref(), initializer.into_dyn(), false)
	}

	pub fn add_external_initializer<T: TensorValueTypeMarker>(&mut self, name: impl AsRef<str>, initializer: Value<T>) -> Result<()> {
		self.add_initializer_inner(name.as_ref(), initializer.into_dyn(), true)
	}

	fn add_initializer_inner(&mut self, name: &str, mut initializer: Value, as_external: bool) -> Result<()> {
		let Some(value_inner) = Arc::get_mut(&mut initializer.inner) else {
			return Err(Error::new(format!("The value of initializer `{name}` is still in use elsewhere; drop all other references to it first")));
		};

		with_cstr(name.as_bytes(), &|name| {
			ortsys![@editor: unsafe AddInitializerToGraph(self.ptr.as_ptr(), name.as_ptr(), value_inner.ptr.as_ptr(), as_external)?];
			Ok(())
		})
		.map_err(|e| {
			Error::new_with_code(
				e.code(),
				format!(
					"Failed to add initializer `{}`: {}{}",
					name.escape_debug(),
					e.message().trim_end_matches('.'),
					if e.message().contains("data_is_external") {
						". Use `Graph::add_initializer` for tensors smaller than 128 bytes"
					} else {
						""
					}
				)
			)
		})?;

		if let Some(allocator) = value_inner._allocator_handle.clone()
			&& let Ok(allocator) = Arc::downcast::<AllocatorHandle>(allocator)
		{
			self._extras.push(allocator as _);
		}

		// Allow the `ValueInner` to be dropped so the `Arc` strong count is decremented, but don't allow it to actually
		// *release* the underlying value, since it's now owned by ONNX Runtime.
		value_inner.flags = ValueFlags::default();

		if value_inner.is_backed() {
			self._extras.push(Arc::clone(&initializer.inner) as _);
		}

		Ok(())
	}

	pub(crate) fn consume(self) -> (*mut ort_sys::OrtGraph, Vec<Arc<dyn Any + Send + Sync>>) {
		let mut this = ManuallyDrop::new(self);
		(this.ptr.as_ptr(), mem::take(&mut this._extras))
	}
}

impl AsPointer for Graph {
	type Sys = ort_sys::OrtGraph;
	fn ptr(&self) -> *const Self::Sys {
		self.ptr.as_ptr()
	}
	private_impl!();
}

impl Drop for Graph {
	fn drop(&mut self) {
		ortsys![unsafe ReleaseGraph(self.ptr.as_ptr())];
		crate::logging::drop!(Graph, self.ptr);
	}
}

#[derive(Debug, Clone)]
pub struct Opset {
	domain_name: CString,
	version: i32
}

impl Opset {
	pub fn new(domain_name: impl AsRef<str>, version: i32) -> Result<Self> {
		let mut domain_name = domain_name.as_ref();
		if domain_name == "ai.onnx" {
			domain_name = ONNX_DOMAIN;
		}

		let domain_name = CString::new(domain_name)?;
		Ok(Self { domain_name, version })
	}
}

#[derive(Debug)]
pub struct Model {
	ptr: NonNull<ort_sys::OrtModel>,
	has_graph: bool,
	pub(crate) _extras: Vec<Arc<dyn Any + Send + Sync>>
}

unsafe impl Send for Model {}

impl Model {
	pub fn new(opsets: impl AsRef<[Opset]>) -> Result<Self> {
		let opsets = opsets.as_ref();
		let domain_names: SmallVec<[*const c_char; 4]> = opsets.iter().map(|p| p.domain_name.as_ptr()).collect();
		let opset_versions: SmallVec<[i32; 4]> = opsets.iter().map(|p| p.version).collect();

		let mut ptr = ptr::null_mut();
		ortsys![@editor: unsafe CreateModel(domain_names.as_ptr(), opset_versions.as_ptr(), opsets.len(), &mut ptr)?; nonNull(ptr)];
		crate::logging::create!(Model, ptr);
		Ok(Self {
			ptr,
			has_graph: false,
			_extras: Vec::new()
		})
	}

	pub fn set_graph(&mut self, graph: Graph) -> Result<()> {
		let (graph, extras) = graph.consume();
		ortsys![@editor: unsafe AddGraphToModel(self.ptr.as_ptr(), graph)?]; // infallible (errors on null pointer)
		self.has_graph = true;
		self._extras.extend(extras);
		Ok(())
	}

	/// ONNX Runtime just assumes that a model has a graph wherever it uses one so we have to protect it to avoid a
	/// nullptr deref
	pub(crate) fn ensure_has_graph(&self) -> Result<()> {
		if self.has_graph {
			Ok(())
		} else {
			Err(Error::new("Model has no graph; add one with `Model::set_graph` first"))
		}
	}
}

impl AsPointer for Model {
	type Sys = ort_sys::OrtModel;
	fn ptr(&self) -> *const Self::Sys {
		self.ptr.as_ptr()
	}
	private_impl!();
}

impl Drop for Model {
	fn drop(&mut self) {
		ortsys![unsafe ReleaseModel(self.ptr.as_ptr())];
		crate::logging::drop!(Model, self.ptr);
	}
}

fn outlet_to_value_info(outlet: Outlet, kind: &str) -> Result<*mut ort_sys::OrtValueInfo> {
	let name = Arc::clone(outlet.name());
	outlet
		.into_value_info_ptr()
		.map(|p| p.as_ptr())
		.map_err(|e| Error::new_with_code(e.code(), format!("Invalid graph {kind} `{}`: {e}", name.escape_debug())))
}
