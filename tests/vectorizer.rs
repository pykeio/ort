use std::path::Path;

use ndarray::Array2;
use ort::{
	inputs,
	session::{Session, builder::GraphOptimizationLevel},
	value::Tensor
};

#[test]
fn vectorizer() -> ort::Result<()> {
	let session = Session::builder()?
		.with_optimization_level(GraphOptimizationLevel::Level1)?
		.with_intra_threads(1)?
		.commit_from_file(Path::new(env!("CARGO_MANIFEST_DIR")).join("tests").join("data").join("vectorizer.onnx"))
		.expect("Could not load model");

	{
		let metadata = session.metadata()?;
		assert_eq!(metadata.producer(), Some("skl2onnx"));
		assert_eq!(metadata.description(), Some("test description"));
		assert_eq!(metadata.custom_entries().collect::<Vec<_>>(), [("custom_key", "custom_value")]);
		assert_eq!(metadata.custom("custom_key"), Some("custom_value"));
	}

	let array = ndarray::CowArray::from(ndarray::Array::from_shape_vec((1,), vec!["document".to_owned()]).unwrap());

	let outputs = session.run(inputs![Tensor::from_string_array(&array)?])?;
	assert_eq!(outputs[0].try_extract_array::<f32, _>()?, Array2::from_shape_vec([1, 9], vec![0.0_f32, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]).unwrap());

	Ok(())
}
