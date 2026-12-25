use ort::{
	environment::GlobalThreadPoolOptions,
	ep,
	logging::LogLevel,
	memory::Allocator,
	session::Session,
	value::{Tensor, TensorRef}
};

#[test]
fn environment_options() -> ort::Result<()> {
	let env = ort::init()
		.with_name("env-test")
		.with_telemetry(false)
		.with_execution_providers([ep::CPU::default().with_arena_allocator(false).build()])
		.with_global_thread_pool({
			let mut options = GlobalThreadPoolOptions::default();
			options
				.with_intra_threads(2)?
				.with_inter_threads(1)?
				.with_spin_control(false)?
				.with_flush_to_zero()?;
			options
		})
		.commit()?;

	assert_eq!(env.execution_providers().len(), 1);
	env.set_log_level(LogLevel::Warning);

	assert!(ort::init().commit().is_err(), "cannot commit after initializing an environment");

	for builder in [
		Session::builder()?,
		{
			let mut builder = Session::builder()?;
			builder.with_independent_thread_pool(true)?.with_intra_threads(1)?;
			builder
		},
		{
			let mut builder = Session::builder()?;
			builder.with_environment_execution_providers(false)?;
			builder
		}
	] {
		let session = builder.clone().commit_from_file("tests/data/mul_add.onnx")?;
		let x = [1.0_f32, 2.0, 3.0];
		let outputs = session.run(ort::inputs![TensorRef::from_array_view(([1_usize, 3], &x[..]))?])?;
		assert_eq!(outputs["y"].try_extract_tensor::<f32>()?.1, [2.0, 4.0, 6.0]);
		assert_eq!(outputs["z"].try_extract_tensor::<f32>()?.1, [2.0, 4.0, 6.0]);
	}

	assert!(env.devices().any(|d| d.ep().is_ok_and(|ep| ep == "CPUExecutionProvider")));

	let err = env
		.register_ep_library("does-not-exist", "does/not/exist.so")
		.expect_err("registering a missing library should fail");
	assert!(!err.message().is_empty());

	let session = Session::builder()?.commit_from_file("tests/data/upsample.onnx")?;
	session.run(ort::inputs![Tensor::<f32>::new(&Allocator::default(), [1_usize, 8, 8, 3])?])?;

	Ok(())
}
