use ort::{
	environment::GlobalThreadPoolOptions,
	ep,
	logging::LogLevel,
	session::Session,
	value::{Tensor, TensorRef}
};

#[test]
fn environment_options() -> ort::Result<()> {
	let env = ort::init()
		.with_name("env-test")
		.with_telemetry(false)
		.with_execution_providers([ep::CPU::default().with_arena_allocator(false).build()])
		.with_global_thread_pool(
			GlobalThreadPoolOptions::default()
				.with_intra_threads(2)?
				.with_inter_threads(1)?
				.with_spin_control(false)?
				.with_flush_to_zero()?
		)
		.build()?;

	assert_eq!(env.execution_providers().len(), 1);
	env.set_log_level(LogLevel::Warning);

	let err = ort::init().build().expect_err("a second environment should not be allowed");
	assert!(err.message().contains("only one environment"), "{err}");

	for builder in [
		Session::builder(&env)?,
		Session::builder(&env)?.with_independent_thread_pool()?.with_intra_threads(1)?,
		Session::builder(&env)?.with_no_environment_execution_providers()?
	] {
		let mut session = builder.clone().commit_from_file("tests/data/mul_add.onnx")?;
		let x = [1.0_f32, 2.0, 3.0];
		let outputs = session.run(ort::inputs![TensorRef::from_array_view(([1_usize, 3], &x[..]))?])?;
		assert_eq!(outputs["y"].try_extract_tensor::<f32>()?.1, [2.0, 4.0, 6.0]);
		assert_eq!(outputs["z"].try_extract_tensor::<f32>()?.1, [2.0, 4.0, 6.0]);
	}

	#[cfg(feature = "api-22")]
	{
		assert!(env.devices().any(|d| d.ep().is_ok_and(|ep| ep == "CPUExecutionProvider")));

		let err = env
			.register_ep_library("does-not-exist", "does/not/exist.so")
			.expect_err("registering a missing library should fail");
		assert!(!err.message().is_empty());
	}

	let mut session = Session::builder(&env)?.commit_from_file("tests/data/upsample.onnx")?;
	session.run(ort::inputs![Tensor::<f32>::new(session.allocator(), [1_usize, 8, 8, 3])?])?;

	Ok(())
}
