use alloc::{format, string::String, vec::Vec};
use core::fmt::{self, Write};

use super::{Session, list_names};
use crate::{
	Error,
	value::{Outlet, TensorElementType, ValueType}
};

// max number of inputs to describe, since LLMs can have a ton
const MAX_LISTED: usize = 4;

macro_rules! guide {
	($anchor:literal) => {
		concat!("see https://ort.pyke.io/troubleshooting/errors#", $anchor)
	};
}

pub(crate) type NamedType<'a> = (&'a str, &'a ValueType);

#[derive(Default)]
pub(crate) struct FailedRun<'a> {
	pub(crate) inputs: Vec<NamedType<'a>>,
	pub(crate) outputs: Vec<NamedType<'a>>,
	pub(crate) has_adapters: bool
}

#[cold]
#[inline(never)]
pub(crate) fn explain_run_error(session: &Session, err: Error, run: &FailedRun<'_>) -> Error {
	let message = err.message().trim_end();
	let mut out = String::new();
	let _ = explain(&mut out, session, message, run); // String::fmt is infallible
	let out = out.trim_ascii();
	if out.is_empty() {
		return err;
	}
	Error::new_with_code(err.code(), format!("{out}\noriginal error: {message}"))
}

#[cfg(any(feature = "std", all(target_family = "wasm", target_os = "unknown")))]
#[cold]
#[inline(never)]
pub(crate) fn explain_async_run_error(inner: &alloc::sync::Arc<super::SharedSessionInner>, err: Error, run: &FailedRun<'_>) -> Error {
	// this is terrible.
	let Ok((inputs, overridable_initializers, outputs)) = super::builder::SessionBuilder::session_outlets(inner.session_ptr) else {
		return err;
	};
	let session = Session {
		inner: alloc::sync::Arc::clone(inner),
		inputs,
		overridable_initializers,
		outputs
	};
	explain_run_error(&session, err, run)
}

fn explain(out: &mut String, session: &Session, message: &str, run: &FailedRun<'_>) -> fmt::Result {
	if message.contains("terminate flag being set") {
		return out.write_str(
			"the run was stopped, because `RunOptions::terminate` was called\nhelp: to use the same `RunOptions` for another run, call `RunOptions::unterminate` first"
		);
	}
	if message.contains("intra op thread pool must have") {
		return out.write_str(concat!(
			"`run_async` needs an intra-op thread pool with a size of at least 2, but this session's is smaller\nhelp: set it with `SessionBuilder::with_intra_threads(2)` or higher when you create the session, or for the global thread pool if you use one. The default is the number of physical CPU cores, which is often 1 in virtual machines\n",
			guide!("run-async-threads")
		));
	}

	// inputs are checked before the first node runs, so if a node failed, the inputs match what the model declares
	let Some(node) = FailedNode::parse(message) else {
		explain_mismatches(out, session, run)?;
		return if out.is_empty() {
			explain_missing_inputs(out, session, message, run).map(|_| ())
		} else {
			Ok(())
		};
	};
	if explain_missing_inputs(out, session, message, run)? || explain_preallocated_shape(out, message, run)? {
		return Ok(());
	}

	if message.contains("out of data bounds") {
		return write!(
			out,
			concat!(
				"the model failed in {}, because it was given an index that's out of range\nhelp: in text models, this usually means that a token ID isn't in the model's vocabulary, often because the text was tokenized with the tokenizer of another model, or that the text is longer than what the model supports\n",
				guide!("index-out-of-bounds")
			),
			node
		);
	}

	const SHAPE_ERRORS: [&str; 6] = [
		"broadcast",
		"cannot be reshaped",
		"imension mismatch",
		"axis dimensions must match",
		"kernel channels",
		"ncompatible dimensions"
	];
	if SHAPE_ERRORS.iter().any(|e| node.message.contains(e)) {
		explain_dynamic_axes(out, session, &node, run)?;
	}

	Ok(())
}

struct FailedNode<'m> {
	op: &'m str,
	name: &'m str,
	message: &'m str
}

impl<'m> FailedNode<'m> {
	fn parse(message: &'m str) -> Option<Self> {
		// if the node is in a subgraph, the outermost one is listed first
		let (_, message) = message.rsplit_once("Non-zero status code returned while running ")?;
		let (op, message) = message.split_once(" node. Name:'")?;
		let (name, message) = message.split_once("' Status Message: ")?;
		Some(Self { op, name, message })
	}
}

impl fmt::Display for FailedNode<'_> {
	fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
		if self.name.is_empty() {
			write!(f, "an unnamed `{}` node", self.op)
		} else {
			write!(f, "the node `{}` (`{}`)", self.name, self.op)
		}
	}
}

struct DeclaredShape<'t>(&'t [i64], &'t [String]);

impl fmt::Display for DeclaredShape<'_> {
	fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
		f.write_str("[")?;
		for (i, dim) in self.0.iter().enumerate() {
			if i > 0 {
				f.write_str(", ")?;
			}
			match self.1.get(i) {
				_ if *dim >= 0 => write!(f, "{dim}")?,
				Some(symbol) if !symbol.is_empty() => f.write_str(symbol)?,
				_ => f.write_str("dyn")?
			}
		}
		f.write_str("]")
	}
}

fn find_outlet<'o>(outlets: &'o [Outlet], name: &str) -> Option<&'o ValueType> {
	outlets.iter().find(|o| &**o.name() == name).map(|o| unwrap_optional(o.dtype()))
}

fn unwrap_optional(ty: &ValueType) -> &ValueType {
	match ty {
		ValueType::Optional(ty) => ty,
		ty => ty
	}
}

fn explain_mismatches(out: &mut String, session: &Session, run: &FailedRun<'_>) -> fmt::Result {
	let mut count = 0;
	let overridable = if run.inputs.iter().any(|(name, _)| find_outlet(&session.inputs, name).is_none()) {
		session.overridable_initializers()
	} else {
		&[]
	};
	for (name, given) in &run.inputs {
		let Some(declared) = find_outlet(&session.inputs, name).or_else(|| find_outlet(overridable, name)) else {
			continue;
		};
		let mut section = String::new();
		explain_mismatch(&mut section, &format!("input `{name}`"), given, declared, true)?;
		if !section.is_empty() {
			count += 1;
			if count <= MAX_LISTED {
				out.push_str(&section);
			}
		}
	}
	for (name, given) in &run.outputs {
		if let Some(declared) = find_outlet(&session.outputs, name) {
			explain_mismatch(out, &format!("the tensor preallocated for output `{name}`"), given, declared, false)?;
		}
	}
	if count > MAX_LISTED {
		writeln!(out, "{} more inputs don't match what the model expects", count - MAX_LISTED)?;
	}
	if !out.is_empty() {
		out.push_str(guide!("input-mismatch"));
	}
	Ok(())
}

fn explain_mismatch(out: &mut String, subject: &str, given: &ValueType, declared: &ValueType, is_input: bool) -> fmt::Result {
	let verb = if is_input { "expects" } else { "returns" };
	let (
		ValueType::Tensor { ty: given_ty, shape: given_shape, .. },
		ValueType::Tensor {
			ty: declared_ty,
			shape: declared_shape,
			dimension_symbols
		}
	) = (given, declared)
	else {
		let matches = match (given, declared) {
			(ValueType::Unknown, _) | (_, ValueType::Unknown) => true,
			// tensors in a sequence can have any shape
			(ValueType::Sequence(given), ValueType::Sequence(declared)) => match (&**given, &**declared) {
				(ValueType::Unknown, _) | (_, ValueType::Unknown) => true,
				(ValueType::Tensor { ty: given, .. }, ValueType::Tensor { ty: declared, .. }) => given == declared,
				(given, declared) => given == declared
			},
			_ => given == declared
		};
		return if matches {
			Ok(())
		} else {
			writeln!(out, "{subject} is a `{given}`, but the model {verb} a `{declared}`")
		};
	};

	if given_ty != declared_ty && *given_ty != TensorElementType::Undefined && *declared_ty != TensorElementType::Undefined {
		writeln!(out, "{subject} has elements of type `{given_ty}`, but the model {verb} `{declared_ty}`")?;
		if is_input {
			explain_conversion(out, *given_ty, *declared_ty)?;
		}
	}

	// undeclared shapes are indistinguishable from scalars; ONNX Runtime doesn't check either
	if declared_shape.is_empty() {
		return Ok(());
	}

	let expected = DeclaredShape(declared_shape, dimension_symbols);
	if given_shape.len() != declared_shape.len() {
		writeln!(
			out,
			"{subject} has {} dimension{}, but the model {verb} {}: its shape is {given_shape}, but should be {expected}",
			given_shape.len(),
			if given_shape.len() == 1 { "" } else { "s" },
			declared_shape.len()
		)?;
	} else {
		let mut mismatched = given_shape
			.iter()
			.zip(declared_shape.iter())
			.enumerate()
			.filter(|(_, (g, d))| **d >= 0 && g != d)
			.peekable();
		if mismatched.peek().is_none() {
			return Ok(());
		}
		writeln!(out, "{subject} has shape {given_shape}, but the model {verb} {expected}:")?;
		for (i, (given, declared)) in mismatched {
			writeln!(out, "  - axis {i} is {given}, but must be {declared}")?;
		}
	}

	if is_input {
		explain_shape(out, given_shape, declared_shape, *given_ty)?;
	}

	Ok(())
}

fn explain_conversion(out: &mut String, given: TensorElementType, declared: TensorElementType) -> fmt::Result {
	use TensorElementType::*;

	match (given, declared) {
		(Float64, Float32) => out.write_str(
			"help: decimal numbers like `1.0` are `f64` in Rust by default. Write `1.0_f32`, or convert existing numbers with `x as f32`, before you create the tensor\n"
		),
		(Int32, Int64) => out.write_str(
			"help: whole numbers like `1` are `i32` in Rust by default. Write `1_i64`, or convert existing numbers with `i64::from(x)`, before you create the tensor\n"
		),
		(Uint32, Int64) => out.write_str(
			"help: convert each element with `i64::from(x)` before you create the tensor; for example, the `tokenizers` crate returns token IDs as `u32`, but most models take `i64`\n"
		),
		(Uint8, Float32) => out.write_str(
			"help: convert each element with `f32::from(x)` before you create the tensor. If these are the pixels of an image, most models also need them to be scaled, for example from 0..=255 to 0.0..=1.0. The model's `preprocessor_config.json` or documentation should say how\n"
		),
		(Float32, Float16) => out.write_str(
			"help: convert each element with `half::f16::from_f32(x)` before you create the tensor (requires the `half` feature of `ort`)\n"
		),
		(
			Float32 | Float64 | Int8 | Int16 | Int32 | Int64 | Uint8 | Uint16 | Uint32 | Uint64,
			Float32 | Float64 | Int8 | Int16 | Int32 | Int64 | Uint8 | Uint16 | Uint32 | Uint64
		) => {
			writeln!(out, "help: convert each element with `x as {declared}` before you create the tensor")
		}
		_ => Ok(())
	}
}

fn explain_shape(out: &mut String, given: &[i64], declared: &[i64], ty: TensorElementType) -> fmt::Result {
	if given.len() == declared.len() + 1 && given[0] == 1 && shape_matches(&given[1..], declared) {
		return writeln!(out, "help: this model doesn't take a batch of inputs; remove the first axis");
	}

	let missing_batch = given.len() + 1 == declared.len() && (declared[0] < 0 || declared[0] == 1);
	if given.len() != declared.len() && !missing_batch {
		return Ok(());
	}

	let mut shape = given.to_vec();
	let item = declared.len() - given.len();
	if let Some(image) = ImageLayout::of(declared).filter(|image| image.first >= item) {
		let (channels_first, channels_last) = (image.first - item, declared.len() - 1 - item);
		let channels_ish = |axis: usize| matches!(given[axis], 1 | 3 | 4);
		let (wrong, right, order) = if image.channels_last {
			(channels_first, channels_last, [1, 2, 0])
		} else {
			(channels_last, channels_first, [2, 0, 1])
		};

		let swapped = !channels_ish(right) && channels_ish(wrong);
		if swapped {
			for (i, from) in order.into_iter().enumerate() {
				shape[channels_first + i] = given[channels_first + from];
			}
		}

		let rows = if image.channels_last { channels_first } else { channels_first + 1 };
		let (height, width) = image.size;
		if channels_ish(if swapped { wrong } else { right }) && height > 0 && width > 0 && (shape[rows], shape[rows + 1]) != (height, width) {
			(shape[rows], shape[rows + 1]) = (height, width);
			if height == width {
				writeln!(out, "help: resize or crop the image to {width}x{height} before creating the tensor")?;
			} else {
				// ambiguity!
				writeln!(out, "help: resize or crop the image to a width of {width} and a height of {height} before creating the tensor")?;
			}
		}

		if matches!(shape[right], 1 | 4) {
			writeln!(
				out,
				"help: the image has {} channel{}, but the model needs 3; if you use the `image` crate, convert it with `to_rgb8()`",
				shape[right],
				if shape[right] == 1 { "" } else { "s" }
			)?;
			shape[right] = 3;
		}

		if swapped {
			let order: Vec<usize> = (0..channels_first).chain(order.into_iter().map(|axis| channels_first + axis)).collect();
			let (from, to) = if image.channels_last {
				("channels, height, width", "height, width, channels")
			} else {
				("height, width, channels", "channels, height, width")
			};
			writeln!(
				out,
				"help: the axes are in the wrong order. The image is in the order ({from}), but the model needs ({to}). With `ndarray`, use `array.permuted_axes({order:?})`. Note that only changing the shape would scramble the image"
			)?;
		}
	} else if !missing_batch && shape_matches(&given[1..], &declared[1..]) && declared[0] == 1 && given[0] > 1 {
		return writeln!(out, "help: this model only takes one item at a time, so run it once for each of the {} items in the batch", given[0]);
	} else if let ([_, given], [_, length], TensorElementType::Int64) = (given, declared, ty)
		&& *length > 0
		&& given != length
	{
		return writeln!(out, "help: if these are token IDs, {} them to a length of {length}", if given < length { "pad" } else { "truncate" });
	}

	if missing_batch {
		shape.insert(0, 1);
		let certain = shape_matches(&shape, declared);
		writeln!(
			out,
			"help: the batch axis is {}missing. A single item is a batch of 1, so the shape should be {shape:?}. With `ndarray`, use `array.insert_axis(ndarray::Axis(0))`",
			if certain { "" } else { "probably " }
		)?;
	}

	Ok(())
}

fn shape_matches(given: &[i64], declared: &[i64]) -> bool {
	given.len() == declared.len() && given.iter().zip(declared).all(|(given, declared)| *declared < 0 || given == declared)
}

struct ImageLayout {
	first: usize,
	channels_last: bool,
	size: (i64, i64)
}

impl ImageLayout {
	fn of(declared: &[i64]) -> Option<Self> {
		let first = match declared.len() {
			3 => 0,
			4 => 1,
			_ => return None
		};
		// without a batch axis, [_, _, 3] could also be a batch of 3D points
		let is_image = |height: i64, width: i64| {
			if first == 0 {
				height == width && height >= 16
			} else {
				[height, width].iter().all(|size| !(0..16).contains(size))
			}
		};
		match declared[first..] {
			[3, height, width] if is_image(height, width) => Some(Self {
				first,
				channels_last: false,
				size: (height, width)
			}),
			[height, width, 3] if is_image(height, width) => Some(Self {
				first,
				channels_last: true,
				size: (height, width)
			}),
			_ => None
		}
	}
}

fn explain_missing_inputs(out: &mut String, session: &Session, message: &str, run: &FailedRun<'_>) -> Result<bool, fmt::Error> {
	let Some(name) = message
		.split_once("Missing Input: ")
		.and_then(|(_, rest)| rest.lines().next())
		.map(str::trim)
		.filter(|name| session.inputs.iter().any(|i| &**i.name() == *name) && !run.inputs.iter().any(|(given, _)| given == name))
	else {
		return Ok(false);
	};

	let missing: Vec<&Outlet> = session
		.inputs
		.iter()
		.filter(|i| {
			&**i.name() == name
				|| (!run.has_adapters && !matches!(i.dtype(), ValueType::Optional(_)) && !run.inputs.iter().any(|(given, _)| *given == &**i.name()))
		})
		.collect();
	writeln!(out, "the model needs the input `{name}`, which wasn't provided")?;
	if missing.len() > 1 {
		writeln!(out, "  - not provided: {}", list_names(missing.iter().map(|i| &**i.name())))?;
	}
	writeln!(out, "  - provided: {}", list_names(run.inputs.iter().map(|(name, _)| *name)))?;
	for input in missing.iter().take(MAX_LISTED) {
		let hint = match &**input.name() {
			"attention_mask" => " - it signals which tokens are not padding: 1 for a real token, and 0 for padding; without padding, it's all 1",
			"token_type_ids" => " - it signals which of two texts each token belongs to; for a single text, it's all 0",
			_ => ""
		};
		writeln!(out, "help: `{}` is a `{}`{hint}", input.name(), input.dtype())?;
	}
	out.push_str(guide!("missing-input"));
	Ok(true)
}

fn explain_preallocated_shape(out: &mut String, message: &str, run: &FailedRun<'_>) -> Result<bool, fmt::Error> {
	let Some((name, rest)) = message
		.split_once("OrtValue provided for output '")
		.and_then(|(_, rest)| rest.split_once('\''))
	else {
		return Ok(false);
	};
	let Some(actual) = rest
		.split_once("computed output shape for this run is {")
		.and_then(|(_, rest)| rest.split_once('}'))
		.map(|(shape, _)| shape.replace(',', ", "))
	else {
		return Ok(false);
	};
	let Some(given) = run.outputs.iter().find(|(given, _)| *given == name).and_then(|(_, ty)| ty.tensor_shape()) else {
		return Ok(false);
	};

	write!(
		out,
		concat!(
			"the tensor preallocated for output `{}` has shape {}, but this run returns a tensor of shape [{}]\nhelp: preallocate a tensor with the shape that the model returns for these inputs, or don't preallocate this output\n",
			guide!("preallocated-outputs")
		),
		name, given, actual
	)?;
	Ok(true)
}

fn explain_dynamic_axes(out: &mut String, session: &Session, node: &FailedNode<'_>, run: &FailedRun<'_>) -> fmt::Result {
	struct DynamicInput<'a> {
		name: &'a str,
		given: &'a [i64],
		declared: &'a [i64],
		symbols: &'a [String]
	}

	let inputs: Vec<DynamicInput<'_>> = run
		.inputs
		.iter()
		.filter_map(|(name, given)| match (given, find_outlet(&session.inputs, name)?) {
			(
				ValueType::Tensor { shape: given, .. },
				ValueType::Tensor {
					shape: declared, dimension_symbols, ..
				}
			) if !given.is_empty() && (declared.is_empty() || declared.iter().any(|dim| *dim < 0)) => Some(DynamicInput {
				name,
				given,
				declared,
				symbols: dimension_symbols
			}),
			_ => None
		})
		.collect();
	if inputs.is_empty() {
		// every size has been checked, so the inputs' shapes probably aren't the cause
		return Ok(());
	}

	write!(out, "the model failed in {node}, because the shapes of two values inside of the model aren't compatible")?;
	let sizes = node.message.split_once("a dimension other than 1. ").and_then(|(_, rest)| {
		let (a, b) = rest.lines().next()?.trim().split_once(" by ")?;
		Some((i64::from(a.parse::<u32>().ok()?), i64::from(b.parse::<u32>().ok()?)))
	});
	if let Some((a, b)) = sizes {
		write!(out, " ({a} and {b})")?;
	}
	out.push('\n');

	let symbols: Vec<(&String, &i64)> = inputs
		.iter()
		.flat_map(|i| i.symbols.iter().zip(i.given))
		.filter(|(symbol, _)| !symbol.is_empty())
		.collect();
	let conflict = symbols
		.iter()
		.find(|(symbol, size)| symbols.iter().any(|(other, other_size)| symbol == other && size != other_size))
		.map(|(symbol, _)| *symbol);
	let listed: Vec<&DynamicInput<'_>> = inputs
		.iter()
		.filter(|i| conflict.is_none_or(|symbol| i.symbols.contains(symbol)))
		.collect();
	if let Some(symbol) = conflict {
		writeln!(out, "these inputs should all have the same size for `{symbol}`, but they don't:")?;
	} else {
		writeln!(out, "the inputs were accepted, because the model file says that some of their axes are dynamic (can be any size):")?;
	}

	for input in listed.iter().take(MAX_LISTED) {
		write!(out, "  - `{}` has shape {:?}", input.name, input.given)?;
		if input.declared.is_empty() {
			writeln!(out, ", but the model file doesn't declare one")?;
		} else {
			writeln!(out, ", declared as {}", DeclaredShape(input.declared, input.symbols))?;
		}
	}
	if listed.len() > MAX_LISTED {
		writeln!(out, "  - and {} more", listed.len() - MAX_LISTED)?;
	}

	if conflict.is_none() {
		let is_channels_last = |i: &DynamicInput<'_>| matches!((i.given, i.declared), ([_, channels, _, 3], [_, ..=-1, ..]) if *channels != 3);
		let only_batch_is_dynamic = inputs
			.iter()
			.all(|i| i.declared.iter().skip(1).all(|dim| *dim >= 0) && !i.declared.is_empty());
		out.push_str(if node.message.contains("kernel channels") && inputs.iter().any(is_channels_last) {
			"help: the image seems to be in the order (height, width, channels), but the model needs (channels, height, width). With `ndarray`, use `array.permuted_axes([0, 3, 1, 2])`. Note that only changing the shape would scramble the image\n"
		} else if only_batch_is_dynamic && inputs.iter().any(|i| i.given[0] != 1) {
			"help: the model most likely doesn't work with this batch size, even though it claims to; try a batch size of 1\n"
		} else {
			"help: the model most likely doesn't work with these sizes, even though it claims to; find out which size it was made for, and use that (should be in the model's documentation, `preprocessor_config.json`, or `config.json`)\n"
		});
		if let Some((a, b)) = sizes
			&& let Some(vit) = inputs.iter().find_map(|i| match i.given {
				[_, _, height, width] if height == width => ViT::from_sizes(*width, a, b),
				_ => None
			}) {
			writeln!(out, "note: {vit}")?;
		}
	}
	out.push_str(guide!("dynamic-axes"));
	Ok(())
}

#[derive(Debug, PartialEq, Eq)]
struct ViT {
	image_size: i64,
	given_image_size: i64,
	grid: i64,
	given_grid: i64,
	extra: i64
}

impl ViT {
	fn from_sizes(given_image_size: i64, a: i64, b: i64) -> Option<Self> {
		let grid = |patches: i64| patches.checked_isqrt().filter(|grid| *grid > 1 && grid * grid == patches);
		let mut candidates = [(a, b, 0), (b, a, 0), (a, b, 1), (b, a, 1)]
			.into_iter()
			.filter_map(|(expected, given, extra)| {
				let (grid, given_grid) = (grid(expected - extra)?, grid(given - extra)?);
				(given_image_size > 0 && given_image_size % given_grid == 0).then(|| Self {
					image_size: (given_image_size / given_grid).saturating_mul(grid),
					given_image_size,
					grid,
					given_grid,
					extra
				})
			});
		candidates.next().filter(|_| candidates.next().is_none())
	}
}

impl fmt::Display for ViT {
	fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
		let extra = if self.extra == 0 { "" } else { " + 1" };
		let patches = |grid: i64| grid * grid + self.extra;
		write!(
			f,
			"these numbers fit a vision transformer for {0}x{0} images, which it cuts into {1} x {1}{extra} = {2} patches; your {3}x{3} image was cut into {4} x {4}{extra} = {5}",
			self.image_size,
			self.grid,
			patches(self.grid),
			self.given_image_size,
			self.given_grid,
			patches(self.given_grid)
		)
	}
}

#[cfg(test)]
mod tests {
	use alloc::string::{String, ToString};

	use super::{FailedNode, ViT, explain_shape};
	use crate::{
		ErrorCode, Result, inputs,
		memory::{Allocator, MemoryInfo},
		session::{OutputSelector, RunOptions, Session, SessionOutputs},
		value::{Sequence, Tensor, TensorElementType}
	};

	fn hints(given: &[i64], declared: &[i64]) -> String {
		let mut out = String::new();
		explain_shape(&mut out, given, declared, TensorElementType::Float32).expect("infallible");
		out
	}

	#[test]
	fn test_shape_hints() {
		const CHW: &[i64] = &[-1, 3, 512, 512];
		const HWC: &[i64] = &[-1, 480, 640, 3];

		let resize = hints(&[1, 3, 192, 192], CHW);
		assert_eq!(resize, "help: resize or crop the image to 512x512 before creating the tensor\n");
		assert!(hints(&[1, 224, 224, 3], HWC).contains("a width of 640 and a height of 480"));

		let out = hints(&[1, 3, 480, 640], HWC);
		assert!(out.contains("array.permuted_axes([0, 2, 3, 1])") && !out.contains("resize"), "{out}");
		let out = hints(&[3, 480, 640], HWC);
		assert!(out.contains("array.permuted_axes([1, 2, 0])") && out.contains("[1, 480, 640, 3]"), "{out}");
		let out = hints(&[512, 512, 4], CHW);
		assert!(out.contains("to_rgb8") && out.contains("permuted_axes([2, 0, 1])") && out.contains("[1, 3, 512, 512]"), "{out}");
		assert_eq!(hints(&[1, 512, 512, 512], CHW), "");

		// if height and width can be anything, there's nothing to resize to
		let out = hints(&[1, 64, 64, 3], &[-1, 3, -1, -1]);
		assert!(out.contains("permuted_axes") && !out.contains("resize"), "{out}");
		// point clouds aren't images
		assert_eq!(hints(&[1, 3, 100], &[-1, -1, 3]), "");
		assert_eq!(
			hints(&[5, 7], &[-1, -1, 3]),
			"help: the batch axis is probably missing. A single item is a batch of 1, so the shape should be [1, 5, 7]. With `ndarray`, use `array.insert_axis(ndarray::Axis(0))`\n"
		);

		assert!(hints(&[1, 3, 512, 512], &CHW[1..]).contains("remove the first axis"));
		assert!(hints(&[8, 10], &[1, 10]).contains("each of the 8 items"));

		// degenerate shapes shouldn't panic
		for given in [&[][..], &[0], &[3], &[0, 0], &[3, 3, 3], &[0, 0, 0, 0], &[0, 3, 0, 0], &[1; 5], &[i64::MAX; 4]] {
			for declared in [&[1][..], &[-1], &[3], &[-1, -1], &[3, 16, 16], &[16, 16, 3], &[-1, -1, 3], CHW, HWC, &[-1; 4], &[0; 4], &[1; 5]] {
				hints(given, declared);
			}
		}
	}

	#[test]
	fn test_vit() {
		for (a, b) in [(577, 1025), (1025, 577)] {
			let vit = ViT::from_sizes(512, a, b).expect("should be recognized");
			assert_eq!(
				vit.to_string(),
				"these numbers fit a vision transformer for 384x384 images, which it cuts into 24 x 24 + 1 = 577 patches; your 512x512 image was cut into 32 x 32 + 1 = 1025"
			);
		}
		// this could be 32x32 images with 8x8 patches, or 128x128 images with 16x16 patches
		assert_eq!(ViT::from_sizes(64, 16, 64), None);
		for (a, b) in [(3, 5), (0, 0), (1, 1), (577, 577), (4294967295, 4294967295)] {
			assert_eq!(ViT::from_sizes(0, a, b), None);
			assert_eq!(ViT::from_sizes(511, a, b), None);
		}
	}

	#[test]
	fn test_parse_failed_node() {
		let node = FailedNode::parse("Non-zero status code returned while running If node. Name:'outer' Status Message: Non-zero status code returned while running Add node. Name:'' Status Message: oh no").expect("");
		assert_eq!((node.op, node.name, node.message), ("Add", "", "oh no"));
		assert_eq!(node.to_string(), "an unnamed `Add` node");
		assert!(FailedNode::parse("Non-zero status code returned while running Add").is_none());
		assert!(FailedNode::parse("").is_none());
	}

	fn load(model: &str) -> Result<Session> {
		Session::builder()?
			.with_intra_threads(2)?
			.commit_from_file(format!("tests/data/{model}.onnx"))
	}

	fn floats(shape: &[usize]) -> Result<Tensor<f32>> {
		Tensor::from_array((shape, vec![0.5_f32; shape.iter().product()]))
	}

	fn ints(shape: &[usize], value: i64) -> Result<Tensor<i64>> {
		Tensor::from_array((shape, vec![value; shape.iter().product()]))
	}

	fn block_on<T>(future: impl Future<Output = T>) -> T {
		tokio::runtime::Builder::new_current_thread()
			.build()
			.expect("failed to build runtime")
			.block_on(future)
	}

	#[track_caller]
	fn check(result: Result<SessionOutputs>, code: ErrorCode, explanation: &str, original: &str) {
		let err = result.map(|_| ()).expect_err("run should fail");
		assert_eq!(err.code(), code);
		let (actual, actual_original) = err.message().split_once("\noriginal error: ").expect("should have an explanation");
		let actual = actual
			.split_once("\nsee https://ort.pyke.io/troubleshooting/errors#")
			.map_or(actual, |(actual, _)| actual);
		assert_eq!(actual, explanation);
		assert!(actual_original.contains(original), "{err}");
	}

	const WRONG_SIZE: &str = "input `pixel_values` has shape [1, 3, 48, 48], but the model expects [batch, 3, 32, 32]:
  - axis 2 is 48, but must be 32
  - axis 3 is 48, but must be 32
help: resize or crop the image to 32x32 before creating the tensor";
	const INVALID_DIMENSIONS: &str = "Got invalid dimensions for input: pixel_values for the following indices";

	const MISSING_INPUT: &str = "the model needs the input `attention_mask`, which wasn't provided
  - provided: `input_ids`
help: `attention_mask` is a `Tensor<i64>(batch, sequence)` - it signals which tokens are not padding: 1 for a real token, and 0 for padding; without padding, it's all 1";

	const INSERT_BATCH_AXIS: &str = "help: the batch axis is missing. A single item is a batch of 1, so the shape should be [1, 3, 32, 32]. With `ndarray`, use `array.insert_axis(ndarray::Axis(0))`";

	#[test]
	fn test_invalid_dimensions() -> ort::Result<()> {
		let session = load("image_classifier")?;
		check(session.run(inputs![floats(&[1, 3, 48, 48])?]), ErrorCode::InvalidArgument, WRONG_SIZE, INVALID_DIMENSIONS);

		let err = session.run(inputs![floats(&[1, 32, 32, 3])?]).expect_err("run should fail");
		assert!(
			err.message()
				.contains("help: the axes are in the wrong order. The image is in the order (height, width, channels)"),
			"{err}"
		);
		assert!(err.message().contains("`array.permuted_axes([0, 3, 1, 2])`"), "{err}");
		assert!(!err.message().contains("resize"), "{err}");

		// sanity
		session.run(inputs![floats(&[1, 3, 32, 32])?])?;
		Ok(())
	}

	#[test]
	fn test_invalid_rank() -> ort::Result<()> {
		let session = load("image_classifier")?;
		check(
			session.run(inputs![floats(&[3, 32, 32])?]),
			ErrorCode::InvalidArgument,
			&format!(
				"input `pixel_values` has 3 dimensions, but the model expects 4: its shape is [3, 32, 32], but should be [batch, 3, 32, 32]\n{INSERT_BATCH_AXIS}"
			),
			"Invalid rank for input: pixel_values Got: 3 Expected: 4"
		);
		check(
			session.run(inputs![floats(&[3])?]),
			ErrorCode::InvalidArgument,
			"input `pixel_values` has 1 dimension, but the model expects 4: its shape is [3], but should be [batch, 3, 32, 32]",
			"Invalid rank for input"
		);
		Ok(())
	}

	#[test]
	fn test_wrong_type() -> ort::Result<()> {
		const ORIGINAL: &str = "Unexpected input data type. Actual: (tensor(";

		let session = load("mul_add")?;
		check(
			session.run(inputs![Tensor::from_array(([1, 3], vec![1.0, 2.0, 3.0]))?]),
			ErrorCode::InvalidArgument,
			"input `x` has elements of type `f64`, but the model expects `f32`
help: decimal numbers like `1.0` are `f64` in Rust by default. Write `1.0_f32`, or convert existing numbers with `x as f32`, before you create the tensor",
			ORIGINAL
		);
		let err = session
			.run(inputs![Tensor::from_array(([1, 3], vec![0_u8; 3]))?])
			.expect_err("run should fail");
		assert!(err.message().contains("elements of type `u8`") && err.message().contains("scaled"), "{err}");

		let session = load("text_encoder")?;
		let mask = ints(&[1, 3], 1)?;
		// only the second input is wrong
		check(
			session.run(inputs![&mask, Tensor::from_array(([1, 3], vec![1, 1, 1]))?]),
			ErrorCode::InvalidArgument,
			"input `attention_mask` has elements of type `i32`, but the model expects `i64`
help: whole numbers like `1` are `i32` in Rust by default. Write `1_i64`, or convert existing numbers with `i64::from(x)`, before you create the tensor",
			ORIGINAL
		);
		check(
			session.run(inputs![Sequence::new([ints(&[1, 3], 1)?])?, &mask]),
			ErrorCode::InvalidArgument,
			"input `input_ids` is a `Sequence<Tensor<i64>(1, 3)>`, but the model expects a `Tensor<i64>(batch, sequence)`",
			"input_ids"
		);
		Ok(())
	}

	#[test]
	fn test_missing_input() -> ort::Result<()> {
		const ORIGINAL: &str = "Missing Input: attention_mask";
		let session = load("text_encoder")?;
		check(session.run(inputs![ints(&[1, 3], 1)?]), ErrorCode::GenericFailure, MISSING_INPUT, ORIGINAL);
		check(session.run(inputs!["input_ids" => ints(&[1, 3], 1)?]), ErrorCode::GenericFailure, MISSING_INPUT, ORIGINAL);
		Ok(())
	}

	#[test]
	fn test_unsupported_dynamic_size() -> ort::Result<()> {
		let session = load("vit_all_axes_dynamic")?;
		check(
		session.run(inputs![floats(&[1, 3, 64, 64])?]),
		ErrorCode::GenericFailure,
		"the model failed in the node `/vit/embeddings/Add` (`Add`), because the shapes of two values inside of the model aren't compatible (16 and 64)
the inputs were accepted, because the model file says that some of their axes are dynamic (can be any size):
  - `pixel_values` has shape [1, 3, 64, 64], declared as [batch, channels, height, width]
help: the model most likely doesn't work with these sizes, even though it claims to; find out which size it was made for, and use that (should be in the model's documentation, `preprocessor_config.json`, or `config.json`)",
			"Attempting to broadcast an axis by a dimension other than 1. 16 by 64"
		);
		let err = session.run(inputs![floats(&[1, 32, 32, 3])?]).expect_err("run should fail");
		assert!(err.message().contains("`array.permuted_axes([0, 3, 1, 2])`"), "{err}");
		assert!(err.message().contains("Input channels C is not equal to kernel channels * group"), "{err}");
		Ok(())
	}

	#[test]
	fn test_inputs_disagree() -> ort::Result<()> {
		let session = load("text_encoder")?;
		check(
			session.run(inputs![ints(&[1, 3], 1)?, ints(&[1, 5], 1)?]),
			ErrorCode::GenericFailure,
			"the model failed in the node `/Mul` (`Mul`), because the shapes of two values inside of the model aren't compatible (3 and 5)
these inputs should all have the same size for `sequence`, but they don't:
  - `input_ids` has shape [1, 3], declared as [batch, sequence]
  - `attention_mask` has shape [1, 5], declared as [batch, sequence]",
			"3 by 5"
		);
		Ok(())
	}

	#[test]
	fn test_index_out_of_range() -> ort::Result<()> {
		let session = load("text_encoder")?;
		let err = session.run(inputs![ints(&[1, 3], 99)?, ints(&[1, 3], 1)?]).expect_err("run should fail");
		assert_eq!(err.code(), ErrorCode::InvalidArgument);
		assert!(err.message().contains("a token ID isn't in the model's vocabulary"), "{err}");
		assert!(err.message().contains("idx=99 must be within the inclusive range [-16,15]"), "{err}");
		Ok(())
	}

	#[test]
	fn test_overridden_initializer() -> ort::Result<()> {
		let session = load("overridable_initializer")?;
		let label = Tensor::from_array(([1, 1], vec![true]))?;
		let f2 = Tensor::from_string_array(([1, 1], ["hi"].as_slice()))?;
		check(
			session.run(inputs!["Label" => label, "F2" => f2, "F1" => floats(&[1, 2])?]),
			ErrorCode::InvalidArgument,
			"input `F1` has shape [1, 2], but the model expects [1, 1]:\n  - axis 1 is 2, but must be 1",
			"Got invalid dimensions for input: F1"
		);
		Ok(())
	}

	#[test]
	fn test_unknown_input() -> ort::Result<()> {
		let session = load("image_classifier")?;
		for (name, escaped) in [("image", "image"), ("pixel_values\0", "pixel_values\\0")] {
			println!("{escaped}");
			let err = session.run(inputs![name => floats(&[1, 3, 32, 32])?]).expect_err("run should fail");
			assert_eq!(err.code(), ErrorCode::InvalidArgument);
			assert_eq!(err.message(), format!("the model has no input named `{escaped}`; its inputs are: `pixel_values`"));
		}
		Ok(())
	}

	#[test]
	fn test_preallocated_output() -> ort::Result<()> {
		let session = load("image_classifier")?;
		let options = RunOptions::new()?;
		let allocator = Allocator::default();

		let mut outputs = OutputSelector::default().preallocate("logits", Tensor::<f32>::new(&allocator, [1_usize, 3])?);
		check(
			session.run_with(inputs![floats(&[2, 3, 32, 32])?], &options, &mut outputs),
			ErrorCode::InvalidArgument,
			"the tensor preallocated for output `logits` has shape [1, 3], but this run returns a tensor of shape [2, 3]
help: preallocate a tensor with the shape that the model returns for these inputs, or don't preallocate this output",
			"The output OrtValue provided for output 'logits'"
		);

		let mut outputs = OutputSelector::default().preallocate("logits", Tensor::<f64>::new(&allocator, [2_usize, 4])?);
		check(
			session.run_with(inputs![floats(&[2, 3, 32, 32])?], &options, &mut outputs),
			ErrorCode::InvalidArgument,
			"the tensor preallocated for output `logits` has elements of type `f64`, but the model returns `f32`
the tensor preallocated for output `logits` has shape [2, 4], but the model returns [batch, 3]:
  - axis 1 is 4, but must be 3",
			"Unexpected output data type"
		);
		Ok(())
	}

	#[test]
	fn test_terminated() -> ort::Result<()> {
		let session = load("image_classifier")?;
		let options = RunOptions::new()?;
		options.terminate()?;
		check(
			session.run_with(inputs![floats(&[1, 3, 32, 32])?], &options, &mut OutputSelector::default()),
			ErrorCode::GenericFailure,
			"the run was stopped, because `RunOptions::terminate` was called
help: to use the same `RunOptions` for another run, call `RunOptions::unterminate` first",
			"Exiting due to terminate flag being set to true."
		);
		Ok(())
	}

	#[test]
	fn test_async_runs() -> ort::Result<()> {
		let session = load("image_classifier")?;
		let input = || floats(&[1, 3, 48, 48]);
		check(block_on(session.run_async(inputs![input()?])), ErrorCode::InvalidArgument, WRONG_SIZE, INVALID_DIMENSIONS);
		let options = RunOptions::new()?;
		let run = session.run_async_with(inputs![input()?], &options, &mut OutputSelector::default());
		check(block_on(run), ErrorCode::InvalidArgument, WRONG_SIZE, INVALID_DIMENSIONS);

		let session = load("text_encoder")?;
		check(block_on(session.run_async(inputs![ints(&[1, 3], 1)?])), ErrorCode::GenericFailure, MISSING_INPUT, "Missing Input: attention_mask");

		let session = Session::builder()?
			.with_intra_threads(1)?
			.commit_from_file("tests/data/image_classifier.onnx")?;
		let err = block_on(session.run_async(inputs![floats(&[1, 3, 32, 32])?])).expect_err("thread pool is too small");
		assert_eq!(err.code(), ErrorCode::InvalidArgument);
		assert!(err.message().contains("with_intra_threads(2)"), "{err}");
		assert!(err.message().contains("intra op thread pool must have at least one thread for RunAsync"), "{err}");
		Ok(())
	}

	#[test]
	fn test_bound_runs() -> ort::Result<()> {
		let session = load("image_classifier")?;
		let mut binding = session.create_binding()?;
		binding.bind_output_to_device("logits", &MemoryInfo::default())?;
		binding.bind_input("pixel_values", floats(&[1, 3, 48, 48])?)?;
		check(session.run_binding(&binding), ErrorCode::InvalidArgument, WRONG_SIZE, INVALID_DIMENSIONS);

		binding.bind_input("pixel_values", floats(&[2, 3, 32, 32])?)?;
		binding.bind_output("logits", Tensor::<f32>::new(&Allocator::default(), [1_usize, 3])?)?;
		let err = session.run_binding(&binding).expect_err("run should fail");
		assert!(err.message().contains("has shape [1, 3], but this run returns a tensor of shape [2, 3]"), "{err}");
		Ok(())
	}

	// most people see errors because they returned them from `main`
	#[test]
	fn test_debug_is_readable() -> ort::Result<()> {
		let err = load("image_classifier")?
			.run(inputs![floats(&[1, 3, 48, 48])?])
			.expect_err("run should fail");
		let debug = format!("{err:?}");
		assert!(debug.starts_with(WRONG_SIZE), "{debug}");
		assert!(debug.ends_with("\n(error code: InvalidArgument)"), "{debug}");
		assert_eq!(format!("{:?}", ort::Error::new("oh no")), "oh no (error code: GenericFailure)");
		assert!(format!("{err:#?}").starts_with("Error {\n    code: InvalidArgument,\n"));
		Ok(())
	}
}
