use ort::{
	error::ErrorCode,
	memory::Allocator,
	session::{OutputSelector, RunOptions, Session},
	value::Tensor
};

#[test]
fn run_async_rejects_extra_inputs() -> ort::Result<()> {
	let session = Session::builder()?.commit_from_file("tests/data/upsample.onnx")?;
	let input = Tensor::<f32>::new(&Allocator::default(), [1i64, 64, 64, 3])?;
	let rt = tokio::runtime::Builder::new_current_thread().enable_all().build().unwrap();
	let err = rt
		.block_on(session.run_async(ort::inputs![input.try_clone()?, input.try_clone()?, input.try_clone()?]))
		.expect_err("run_async should reject more inputs than the model accepts");
	assert_eq!(err.code(), ErrorCode::InvalidArgument);
	Ok(())
}

#[test]
fn run_async_error_and_success() -> ort::Result<()> {
	let input = Tensor::<f32>::new(&Allocator::default(), [1i64, 64, 64, 3])?;

	// ONNX Runtime refuses to run async with a single intra-op thread, which fails before the callback is set up.
	let session = Session::builder()?.with_intra_threads(1)?.commit_from_file("tests/data/upsample.onnx")?;
	let rt = tokio::runtime::Builder::new_current_thread().enable_all().build().unwrap();
	assert!(rt.block_on(session.run_async(ort::inputs![input.try_clone()?])).is_err());

	let session = Session::builder()?.with_intra_threads(2)?.commit_from_file("tests/data/upsample.onnx")?;
	let rt = tokio::runtime::Builder::new_current_thread().enable_all().build().unwrap();
	for _ in 0..3 {
		let outputs = rt.block_on(session.run_async(ort::inputs![input.try_clone()?]))?;
		assert_eq!(outputs[0].dtype().tensor_shape().map(|s| &**s), Some(&[1, 128, 128, 3][..]))
	}
	Ok(())
}

#[test]
fn run_async_preallocated_output() -> ort::Result<()> {
	let session = Session::builder()?.with_intra_threads(2)?.commit_from_file("tests/data/upsample.onnx")?;
	let input = Tensor::<f32>::new(&Allocator::default(), [1i64, 64, 64, 3])?;
	let output0 = session.outputs()[0].name();

	let options = RunOptions::new()?;
	let mut output_selector = OutputSelector::no_default()
		.with(output0.clone())
		.preallocate(output0.clone(), Tensor::<f32>::new(&Allocator::default(), [1_usize, 128, 128, 3])?);

	let rt = tokio::runtime::Builder::new_current_thread().enable_all().build().unwrap();
	for _ in 0..3 {
		let outputs = rt.block_on(session.run_async_with(ort::inputs![input.try_clone()?], &options, &mut output_selector))?;
		assert_eq!(outputs[0].dtype().tensor_shape().map(|s| &**s), Some(&[1, 128, 128, 3][..]))
	}
	drop(options);
	Ok(())
}
