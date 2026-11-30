use std::fs;

use super::{Graph, Model, Node, Opset, Outlet};
use crate::{
	Result,
	editor::ONNX_DOMAIN,
	inputs,
	memory::{AllocationDevice, Allocator, AllocatorType, MemoryInfo, MemoryType},
	session::builder::{PrepackedWeights, SessionBuilder},
	test_util::test_env,
	value::{Shape, SymbolicDimensions, Tensor, TensorElementType, ValueType}
};

#[test]
fn test_identity_graph() -> Result<()> {
	let mut graph = Graph::new()?;
	graph.set_inputs([Outlet::new(
		"input",
		ValueType::Tensor {
			ty: TensorElementType::Float32,
			shape: Shape::new([]),
			dimension_symbols: SymbolicDimensions::empty(0)
		}
	)])?;
	graph.set_outputs([Outlet::new(
		"output",
		ValueType::Tensor {
			ty: TensorElementType::Float32,
			shape: Shape::new([]),
			dimension_symbols: SymbolicDimensions::empty(0)
		}
	)])?;
	graph.add_node(Node::new("Identity", ONNX_DOMAIN, "identity", ["input"], ["output"], [])?)?;

	let mut model = Model::new([Opset::new(ONNX_DOMAIN, 22)?])?;
	model.set_graph(graph)?;

	let mut session = model.into_session(&SessionBuilder::new(test_env())?)?;
	let output = session
		.run(inputs![Tensor::<f32>::from_array((Shape::new([5]), vec![1.0f32; 5]))?])?
		.remove("output")
		.expect("");
	assert_eq!(output.try_extract_tensor::<f32>()?.1, [1., 1., 1., 1., 1.]);

	Ok(())
}

#[test]
fn test_mul_graph() -> Result<()> {
	let mut graph = Graph::new()?;
	graph.set_inputs([Outlet::new(
		"input",
		ValueType::Tensor {
			ty: TensorElementType::Float32,
			shape: Shape::new([5]),
			dimension_symbols: SymbolicDimensions::empty(1)
		}
	)])?;
	graph.set_outputs([Outlet::new(
		"output",
		ValueType::Tensor {
			ty: TensorElementType::Float32,
			shape: Shape::new([5]),
			dimension_symbols: SymbolicDimensions::empty(1)
		}
	)])?;
	graph.add_node(Node::new("Mul", ONNX_DOMAIN, "mul", ["input", "weight"], ["output"], [])?)?;
	let mut weight = Tensor::<f32>::new(&Allocator::default(), [5i64])?;
	{
		let (_, weight) = weight.extract_tensor_mut();
		weight[0] = 1.;
		weight[1] = 2.;
		weight[2] = 3.;
		weight[3] = 4.;
		weight[4] = 5.;
	}
	graph.add_initializer("weight", weight, false)?;

	let mut model = Model::new([Opset::new(ONNX_DOMAIN, 22)?])?;
	model.set_graph(graph)?;

	let mut session = model.into_session(&SessionBuilder::new(test_env())?)?;
	let output = session
		.run(inputs![Tensor::<f32>::from_array((Shape::new([5]), vec![2.0f32; 5]))?])?
		.remove("output")
		.expect("");
	assert_eq!(output.try_extract_tensor::<f32>()?.1, [2., 4., 6., 8., 10.]);

	Ok(())
}

#[test]
fn test_model_without_graph() -> Result<()> {
	let model = Model::new([Opset::new(ONNX_DOMAIN, 22)?])?;
	let mut builder = SessionBuilder::new(test_env())?;
	assert!(builder.edit_from_file("tests/data/upsample.onnx")?.apply_model(&model).is_err());
	assert!(model.into_session(&builder).is_err());
	Ok(())
}

#[test]
fn test_editable_session_allocator() -> Result<()> {
	let memory_info = || MemoryInfo::new(AllocationDevice::CPU, 0, AllocatorType::Arena, MemoryType::Default);

	let mut builder = SessionBuilder::new(test_env())?.with_allocator(memory_info()?)?;
	let editable = builder.edit_from_file("tests/data/upsample.onnx")?;
	assert!(Allocator::new(&editable, memory_info()?).is_err());

	let mut session = editable.into_session()?;
	assert_eq!(session.allocator().memory_info().allocator_type(), AllocatorType::Arena);
	let allocator = Allocator::new(&session, memory_info()?)?;
	let outputs = session.run(inputs![Tensor::<f32>::new(&allocator, [1_usize, 8, 8, 3])?])?;
	assert_eq!(**outputs[0].shape(), [1, 16, 16, 3]);

	Ok(())
}

fn float_outlet(name: &str) -> Outlet {
	Outlet::new(
		name,
		ValueType::Tensor {
			ty: TensorElementType::Float32,
			shape: Shape::new([-1, 3]),
			dimension_symbols: SymbolicDimensions::new([String::from("batch"), String::new()])
		}
	)
}

fn negate_z_graph() -> Result<Graph> {
	let mut graph = Graph::new()?;
	graph.set_inputs([float_outlet("x")])?;
	graph.set_outputs([float_outlet("y"), float_outlet("w")])?;
	graph.add_node(Node::new("Neg", ONNX_DOMAIN, "negate_z", ["z"], ["w"], [])?)?;
	Ok(graph)
}

#[test]
fn test_edit_existing_model() -> Result<()> {
	let model_bytes = fs::read("tests/data/mul_add.onnx").expect("failed to read model");
	let weights = PrepackedWeights::new();
	let mut builder = SessionBuilder::new(test_env())?.with_prepacked_weights(&weights)?;
	drop(weights);

	let mut editable = builder.edit_from_memory(&model_bytes)?;
	assert_eq!(editable.outputs().iter().map(|o| o.name()).collect::<Vec<_>>(), ["y", "z"]);

	let mut model = Model::new([Opset::new("ai.onnx", 13)?])?;
	model.set_graph(negate_z_graph()?)?;
	editable.apply_model(&model)?;

	let mut session = editable.into_session()?;
	assert_eq!(session.outputs().iter().map(|o| o.name()).collect::<Vec<_>>(), ["y", "w"]);
	let outputs = session.run(inputs![Tensor::<f32>::from_array(([1_usize, 3], vec![1.0, 2.0, 3.0]))?])?;
	assert_eq!(outputs["y"].try_extract_tensor::<f32>()?.1, [2.0, 4.0, 6.0]);
	assert_eq!(outputs["w"].try_extract_tensor::<f32>()?.1, [-2.0, -4.0, -6.0]);
	Ok(())
}

#[test]
fn test_edit_with_mismatched_opset() -> Result<()> {
	let mut builder = SessionBuilder::new(test_env())?;
	let mut editable = builder.edit_from_file("tests/data/mul_add.onnx")?;

	// mul_add.onnx uses ai.onnx 13, edits arent allowed to change opset versions
	let mut model = Model::new([Opset::new(ONNX_DOMAIN, 22)?])?;
	model.set_graph(negate_z_graph()?)?;
	assert!(editable.apply_model(&model).is_err());
	Ok(())
}

#[test]
fn test_external_initializer() -> Result<()> {
	let outlet = |name: &str| {
		Outlet::new(
			name,
			ValueType::Tensor {
				ty: TensorElementType::Float32,
				shape: Shape::new([64]),
				dimension_symbols: SymbolicDimensions::empty(1)
			}
		)
	};

	let mut graph = Graph::new()?;
	graph.set_inputs([outlet("x")])?;
	graph.set_outputs([outlet("y")])?;
	graph.add_node(Node::new("Add", ONNX_DOMAIN, "add", ["x", "bias"], ["y"], [])?)?;

	// external initializers must be at least 128 bytes
	let mut bias = Tensor::<f32>::new(&Allocator::default(), [64_usize])?;
	for (i, x) in bias.extract_tensor_mut().1.iter_mut().enumerate() {
		*x = i as f32;
	}
	graph.add_initializer("bias", bias, true)?;

	let mut model = Model::new([Opset::new(ONNX_DOMAIN, 22)?])?;
	model.set_graph(graph)?;
	let mut session = model.into_session(&SessionBuilder::new(test_env())?)?;
	let outputs = session.run(inputs![Tensor::<f32>::from_array(([64_usize], vec![1.0; 64]))?])?;
	let expected = (1..=64).map(|x| x as f32).collect::<Vec<_>>();
	assert_eq!(outputs["y"].try_extract_tensor::<f32>()?.1, expected);
	Ok(())
}

#[test]
fn test_bad_initializers() -> Result<()> {
	let _env = test_env();
	let mut graph = Graph::new()?;
	let backed = Tensor::<f32>::from_array(([1_usize], vec![1.0]))?;
	assert!(graph.add_initializer("backed", backed.clone(), false).is_ok());
	assert!(graph.add_initializer("backed2", backed, false).is_err());
	assert!(
		graph
			.add_initializer("bad\0name", Tensor::<f32>::new(&Allocator::default(), [1_usize])?, false)
			.is_err()
	);
	Ok(())
}

#[test]
fn test_bad_names() -> Result<()> {
	assert!(Opset::new("bad\0domain", 1).is_err());
	assert!(Node::new("Identity", ONNX_DOMAIN, "bad\0name", ["x"], ["y"], []).is_err());
	Ok(())
}
