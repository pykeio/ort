use alloc::{boxed::Box, format, sync::Arc, vec, vec::Vec};
use core::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use crate::{
	Error, Result,
	logging::LogLevel,
	memory::MemoryInfo,
	operator::{BoxedKernel, ComputeContext, Kernel, KernelContext, Operator, OperatorDomain, OperatorInput, OperatorOutput, ShapeInferenceContext},
	session::Session,
	test_util::test_env,
	util::Mutex,
	value::{Outlet, Tensor, TensorElementType, TensorRef, TensorValueType}
};

struct CustomOpOne;

impl Operator for CustomOpOne {
	type Kernel<'attr> = BoxedKernel<'attr>;

	const INPLACES: &[(u32, u32)] = &[(0, 0), (1, 0)];

	fn name(&self) -> &str {
		"CustomOpOne"
	}

	fn inputs(&self) -> impl IntoIterator<Item = OperatorInput> {
		[OperatorInput::required(TensorElementType::Float32), OperatorInput::required(TensorElementType::Float32)]
	}

	fn outputs(&self) -> impl IntoIterator<Item = OperatorOutput> {
		[OperatorOutput::required(TensorElementType::Float32)]
	}

	fn create_kernel<'attr>(&self, _: &KernelContext<'attr>) -> Result<Self::Kernel<'attr>> {
		Ok(Box::new(|ctx: &ComputeContext| {
			let logger = ctx.logger()?;
			crate::log!(logger, Warning @ "$sentinel1$");

			let x = ctx.input(0)?.ok_or_else(|| Error::new("missing input"))?;
			let y = ctx.input(1)?.ok_or_else(|| Error::new("missing input"))?;
			let (x_shape, x) = x.try_extract_tensor::<f32>()?;
			let (y_shape, y) = y.try_extract_tensor::<f32>()?;

			let mut z = ctx.output(0, x_shape.to_vec())?.ok_or_else(|| Error::new("missing input"))?;
			let (_, z_ref) = z.try_extract_tensor_mut::<f32>()?;
			for i in 0..y_shape.iter().copied().reduce(|acc, e| acc * e).unwrap_or(0) as usize {
				if i % 2 == 0 {
					z_ref[i] = x[i];
				} else {
					z_ref[i] = y[i];
				}
			}
			Ok(())
		}))
	}
}

struct CustomOpTwo;

impl Operator for CustomOpTwo {
	type Kernel<'attr> = BoxedKernel<'attr>;

	const INPLACES: &[(u32, u32)] = &[(0, 0)];

	fn name(&self) -> &str {
		"CustomOpTwo"
	}

	fn inputs(&self) -> impl IntoIterator<Item = OperatorInput> {
		[OperatorInput::required(TensorElementType::Float32)]
	}

	fn outputs(&self) -> impl IntoIterator<Item = OperatorOutput> {
		[OperatorOutput::required(TensorElementType::Int32)]
	}

	fn create_kernel<'attr>(&self, _: &KernelContext<'attr>) -> Result<Self::Kernel<'attr>> {
		Ok(Box::new(|ctx: &ComputeContext| {
			let logger = ctx.logger()?;
			crate::log!(logger, Verbose @ "$sentinel2$");

			let x = ctx.input(0)?.ok_or_else(|| Error::new("missing input"))?;
			let (x_shape, x) = x.try_extract_tensor::<f32>()?;
			let mut z = ctx.output(0, x_shape.to_vec())?.ok_or_else(|| Error::new("missing input"))?;
			let (_, z_ref) = z.try_extract_tensor_mut::<i32>()?;
			for i in 0..x_shape.iter().copied().reduce(|acc, e| acc * e).unwrap_or(0) as usize {
				z_ref[i] = (x[i] * i as f32) as i32;
			}
			Ok(())
		}))
	}
}

#[test]
fn test_custom_ops() -> Result<()> {
	let logged_values = Arc::new((AtomicBool::new(false), AtomicBool::new(false)));
	let model = std::fs::read("tests/data/custom_op_test.onnx").expect("");
	let mut session = Session::builder(test_env())?
		.with_operators(OperatorDomain::new("test.customop")?.add(CustomOpOne)?.add(CustomOpTwo)?)?
		.with_logger(Arc::new({
			let logged_values = logged_values.clone();
			move |_level: LogLevel, _category: &str, _id: &str, _code_location: &str, message: &str| match message {
				"$sentinel1$" => logged_values.0.store(true, Ordering::Release),
				"$sentinel2$" => logged_values.1.store(true, Ordering::Release),
				_ => {}
			}
		}))?
		.commit_from_memory(&model)?;

	let allocator = session.allocator();
	let mut value1 = Tensor::<f32>::new(allocator, [3_usize, 5])?;
	{
		let (_, data) = value1.extract_tensor_mut();
		for datum in data {
			*datum = 0.;
		}
	}
	let mut value2 = Tensor::<f32>::new(allocator, [3_usize, 5])?;
	{
		let (_, data) = value2.extract_tensor_mut();
		for datum in data {
			*datum = 1.;
		}
	}
	let values = session.run(crate::inputs![&value1, &value2])?;
	assert_eq!(values[0].try_extract_tensor::<i32>()?.1, [0, 1, 0, 3, 0, 5, 0, 7, 0, 9, 0, 11, 0, 13, 0]);

	assert!(logged_values.0.load(Ordering::Acquire));
	assert!(logged_values.1.load(Ordering::Acquire));

	Ok(())
}

struct AttrTesterIntFloat;

impl Operator for AttrTesterIntFloat {
	type Kernel<'attr> = BoxedKernel<'attr>;

	const INPLACES: &[(u32, u32)] = &[(0, 0)];

	fn name(&self) -> &str {
		"AttrTesterIntFloat"
	}

	fn inputs(&self) -> impl IntoIterator<Item = OperatorInput> {
		[OperatorInput::required(TensorElementType::Float32)]
	}

	fn outputs(&self) -> impl IntoIterator<Item = OperatorOutput> {
		[OperatorOutput::required(TensorElementType::Float32)]
	}

	fn infer_shape(&self, ctx: &mut ShapeInferenceContext) -> Result<()> {
		assert!(matches!(ctx.attr("a_int"), Ok(1_i64)));
		assert!(matches!(ctx.attr("a_float"), Ok(2.0_f32)));
		assert!(matches!(ctx.attr::<Vec<i64>>("ints").as_deref(), Ok(&[3, 4, 5])));
		assert!(matches!(ctx.attr::<Vec<f32>>("floats").as_deref(), Ok(&[6., 7., 8.])));

		ctx.set_output(0, &ctx.inputs()[0])?;

		Ok(())
	}

	fn create_kernel<'attr>(&self, _: &KernelContext<'attr>) -> Result<Self::Kernel<'attr>> {
		Ok(Box::new(|ctx: &ComputeContext| {
			let x = ctx.input(0)?.ok_or_else(|| Error::new("missing input"))?;
			let (x_shape, x) = x.try_extract_tensor::<f32>()?;
			let mut z = ctx.output(0, x_shape.to_vec())?.ok_or_else(|| Error::new("missing input"))?;
			let (_, z_ref) = z.try_extract_tensor_mut::<f32>()?;
			for i in 0..x_shape.iter().copied().reduce(|acc, e| acc * e).unwrap_or(0) as usize {
				z_ref[i] = x[i] * 2.;
			}
			Ok(())
		}))
	}
}

struct AttrTesterString;

impl Operator for AttrTesterString {
	type Kernel<'attr> = BoxedKernel<'attr>;

	const INPLACES: &[(u32, u32)] = &[(0, 0)];

	fn name(&self) -> &str {
		"AttrTesterString"
	}

	fn inputs(&self) -> impl IntoIterator<Item = OperatorInput> {
		[OperatorInput::required(TensorElementType::Float32)]
	}

	fn outputs(&self) -> impl IntoIterator<Item = OperatorOutput> {
		[OperatorOutput::required(TensorElementType::Float32)]
	}

	fn infer_shape(&self, ctx: &mut ShapeInferenceContext) -> Result<()> {
		assert!(matches!(ctx.attr::<String>("a_string").as_deref(), Ok("iamastring")));

		ctx.set_output(0, &ctx.inputs()[0])?;

		Ok(())
	}

	fn create_kernel<'attr>(&self, ctx: &KernelContext<'attr>) -> Result<Self::Kernel<'attr>> {
		#[cfg(feature = "api-25")]
		assert_eq!(ctx.get::<Vec<String>>("strings"), Some(vec![String::from("more"), String::from("strings")]));

		Ok(Box::new(|ctx: &ComputeContext| {
			let x = ctx.input(0)?.ok_or_else(|| Error::new("missing input"))?;
			let (x_shape, x) = x.try_extract_tensor::<f32>()?;
			let mut z = ctx.output(0, x_shape.to_vec())?.ok_or_else(|| Error::new("missing input"))?;
			let (_, z_ref) = z.try_extract_tensor_mut::<f32>()?;
			for i in 0..x_shape.iter().copied().reduce(|acc, e| acc * e).unwrap_or(0) as usize {
				z_ref[i] = x[i] * 3.;
			}
			Ok(())
		}))
	}
}

#[test]
fn test_op_attrs() -> Result<()> {
	let mut session = Session::builder(test_env())?
		.with_operators(OperatorDomain::new("test.customop")?.add(AttrTesterIntFloat)?.add(AttrTesterString)?)?
		.commit_from_file("tests/data/attr_tester.onnx")?;

	let value1 = Tensor::from_array(([5], vec![1.0_f32, 2.0, 3.0, 4.0, 5.0]))?;

	let values = session.run(crate::inputs!["input_0" => &value1])?;
	assert_eq!(values[0].try_extract_tensor::<f32>()?.1, [6.0, 12.0, 18.0, 24.0, 30.0]);

	Ok(())
}

struct CopyTensorArrayAllVariadic;

impl Operator for CopyTensorArrayAllVariadic {
	type Kernel<'attr> = CopyVariadic;

	fn name(&self) -> &str {
		"CopyTensorArrayAllVariadic"
	}

	fn inputs(&self) -> impl IntoIterator<Item = OperatorInput> {
		[OperatorInput::variadic(1).homogenous(TensorElementType::Float32)]
	}

	fn outputs(&self) -> impl IntoIterator<Item = OperatorOutput> {
		[OperatorOutput::variadic(1).homogenous(TensorElementType::Float32)]
	}

	fn infer_shape(&self, ctx: &mut ShapeInferenceContext) -> Result<()> {
		for (i, input) in ctx.inputs().into_iter().enumerate() {
			ctx.set_output(i, &input)?;
		}

		Ok(())
	}

	fn create_kernel<'attr>(&self, _: &KernelContext<'attr>) -> Result<Self::Kernel<'attr>> {
		Ok(CopyVariadic { start: 0 })
	}
}

struct CopyVariadic {
	start: usize
}

impl Kernel for CopyVariadic {
	fn compute(&mut self, ctx: &ComputeContext) -> Result<()> {
		for i in self.start..ctx.num_inputs()? {
			let input = ctx.input(i)?.ok_or_else(|| Error::new("missing input"))?;
			let mut output = ctx
				.output(i, input.shape().clone())?
				.ok_or_else(|| Error::new(format!("failed to allocate output {i}")))?;

			output.try_extract_tensor_mut::<f32>()?.1.copy_from_slice(input.try_extract_tensor()?.1);
		}
		Ok(())
	}
}

struct CopyTensorArrayCombined;

impl Operator for CopyTensorArrayCombined {
	type Kernel<'attr> = BoxedKernel<'attr>;

	fn name(&self) -> &str {
		"CopyTensorArrayCombined"
	}

	fn inputs(&self) -> impl IntoIterator<Item = OperatorInput> {
		vec![OperatorInput::optional(TensorElementType::Float32), OperatorInput::variadic(0).homogenous(TensorElementType::Float32)]
	}

	fn outputs(&self) -> impl IntoIterator<Item = OperatorOutput> {
		vec![OperatorOutput::optional(TensorElementType::Float32), OperatorOutput::variadic(0).homogenous(TensorElementType::Float32)]
	}

	fn infer_shape(&self, ctx: &mut ShapeInferenceContext) -> Result<()> {
		for (i, input) in ctx.inputs().into_iter().enumerate() {
			ctx.set_output(i, &input)?;
		}

		Ok(())
	}

	fn create_kernel<'attr>(&self, _info: &KernelContext<'attr>) -> Result<Self::Kernel<'attr>> {
		Ok(Box::new(move |ctx: &ComputeContext| {
			if let Ok(Some(input)) = ctx.input(0) {
				let mut output = ctx
					.output(0, input.shape().clone())?
					.ok_or_else(|| crate::Error::new("failed to allocate output 0"))?;

				output.try_extract_tensor_mut::<f32>()?.1.copy_from_slice(input.try_extract_tensor()?.1);
			}

			CopyVariadic { start: 1 }.compute(ctx)
		}))
	}
}

#[test]
fn test_variadic_io() -> Result<()> {
	let ops = Arc::new(
		OperatorDomain::new("test.customop")?
			.add(CopyTensorArrayAllVariadic)?
			.add(CopyTensorArrayCombined)?
	);
	let env = test_env().clone();

	let mut session = Session::builder(&env)?
		.with_operators(Arc::clone(&ops))?
		.commit_from_file("tests/data/copy_2_inputs_2_outputs.onnx")?;

	let input0 = Tensor::from_array(([15], vec![1.1_f32, 2.2, 3.3, 4.4, 5.5, 6.6, 7.7, 8.8, 9.9, 10.0, 11.1, 12.2, 13.3, 14.4, 15.5]))?;
	let input1 = Tensor::from_array(([15], vec![15.5_f32, 14.4, 13.3, 12.2, 11.1, 10.0, 9.9, 8.8, 7.7, 6.6, 5.5, 4.4, 3.3, 2.2, 1.1]))?;

	let values = session.run(crate::inputs!["input_0" => &input0, "input_1" => &input1])?;
	assert_eq!(values[0].try_extract_tensor::<f32>()?.1, input0.extract_tensor().1);
	assert_eq!(values[1].try_extract_tensor::<f32>()?.1, input1.extract_tensor().1);

	let mut session = Session::builder(&env)?
		.with_operators(Arc::clone(&ops))?
		.commit_from_file("tests/data/copy_3_inputs_3_outputs.onnx")?;

	let input2 = Tensor::from_array(([15], vec![6.6_f32, 7.7, 8.8, 9.9, 10.0, 1.1, 2.2, 3.3, 4.4, 5.5, 11.1, 12.2, 13.3, 14.4, 15.5]))?;
	let values = session.run(crate::inputs![
		"input_0" => &input0,
		"input_1" => &input1,
		"input_2" => &input2
	])?;
	assert_eq!(values[0].try_extract_tensor::<f32>()?.1, input0.extract_tensor().1);
	assert_eq!(values[1].try_extract_tensor::<f32>()?.1, input1.extract_tensor().1);
	assert_eq!(values[2].try_extract_tensor::<f32>()?.1, input2.extract_tensor().1);

	Ok(())
}

/// Stands in for `CustomOpTwo`, recording the shape of the preallocated output it sees on each run.
#[cfg(feature = "api-30")]
struct PreallocatedOutputOp(Arc<Mutex<Vec<Option<Vec<i64>>>>>);

#[cfg(feature = "api-30")]
impl Operator for PreallocatedOutputOp {
	type Kernel<'attr> = BoxedKernel<'attr>;

	fn name(&self) -> &str {
		"CustomOpTwo"
	}

	fn inputs(&self) -> impl IntoIterator<Item = OperatorInput> {
		[OperatorInput::required(TensorElementType::Float32)]
	}

	fn outputs(&self) -> impl IntoIterator<Item = OperatorOutput> {
		[OperatorOutput::required(TensorElementType::Int32)]
	}

	fn create_kernel<'attr>(&self, _: &KernelContext<'attr>) -> Result<Self::Kernel<'attr>> {
		let seen = Arc::clone(&self.0);
		Ok(Box::new(move |ctx: &ComputeContext| {
			let x = ctx.input(0)?.ok_or_else(|| Error::new("missing input"))?;
			let (x_shape, _) = x.try_extract_tensor::<f32>()?;

			let preallocated = ctx.preallocated_output(0)?;
			seen.lock().push(preallocated.as_ref().map(|v| v.shape().to_vec()));

			let mut z = match preallocated {
				Some(z) => {
					assert_eq!(z.shape(), x_shape);
					z
				}
				None => ctx.output(0, x_shape.to_vec())?.ok_or_else(|| Error::new("missing output"))?
			};
			let (_, z_ref) = z.try_extract_tensor_mut::<i32>()?;
			for (i, z) in z_ref.iter_mut().enumerate() {
				*z = i as i32 * 10;
			}
			Ok(())
		}))
	}
}

#[test]
#[cfg(feature = "api-30")]
fn test_preallocated_output() -> Result<()> {
	use crate::{
		memory::Allocator,
		session::{OutputSelector, RunOptions}
	};

	let seen = Arc::new(Mutex::new(Vec::new()));
	let mut session = Session::builder(test_env())?
		.with_operators(
			OperatorDomain::new("test.customop")?
				.add(CustomOpOne)?
				.add(PreallocatedOutputOp(Arc::clone(&seen)))?
		)?
		.commit_from_file("tests/data/custom_op_test.onnx")?;

	let x = Tensor::from_array(([3_usize, 5], alloc::vec![0.0_f32; 15]))?;
	let y = Tensor::from_array(([3_usize, 5], alloc::vec![1.0_f32; 15]))?;
	let expected: alloc::vec::Vec<i32> = (0..15).map(|i| i * 10).collect();

	// without a preallocated output, the kernel has to allocate one
	let outputs = session.run(crate::inputs![&x, &y])?;
	assert_eq!(outputs[0].try_extract_tensor::<i32>()?.1, expected);
	drop(outputs);

	// with a preallocated output, the kernel writes straight into it
	let output_name = session.outputs()[0].name().to_string();
	let preallocated = Tensor::<i32>::new(&Allocator::default(), [3_usize, 5])?;
	let preallocated_ptr = preallocated.data_ptr();
	let options = RunOptions::new()?.with_outputs(OutputSelector::default().preallocate(output_name, preallocated));
	let outputs = session.run_with_options(crate::inputs![&x, &y], &options)?;
	assert_eq!(outputs[0].try_extract_tensor::<i32>()?.1, expected);
	assert_eq!(outputs[0].view().downcast::<crate::value::DynTensorValueType>()?.data_ptr(), preallocated_ptr);

	assert_eq!(*seen.lock(), [None, Some(alloc::vec![3, 5])]);
	Ok(())
}

struct AddOne {
	in_place: Arc<AtomicBool>,
	checks_passed: Arc<AtomicBool>
}

impl Operator for AddOne {
	type Kernel<'attr> = BoxedKernel<'attr>;

	const INPLACES: &[(u32, u32)] = &[(0, 0)];

	fn name(&self) -> &str {
		"AddOne"
	}

	fn inputs(&self) -> impl IntoIterator<Item = OperatorInput> {
		[OperatorInput::required(TensorElementType::Float32)]
	}

	fn outputs(&self) -> impl IntoIterator<Item = OperatorOutput> {
		[OperatorOutput::required(TensorElementType::Float32)]
	}

	fn infer_shape(&self, ctx: &mut ShapeInferenceContext) -> Result<()> {
		let input = ctx.inputs().remove(0);
		ctx.set_output(0, &input)
	}

	fn create_kernel<'attr>(&self, _: &KernelContext<'attr>) -> Result<Self::Kernel<'attr>> {
		let (in_place, checks_passed) = (Arc::clone(&self.in_place), Arc::clone(&self.checks_passed));
		Ok(Box::new(move |ctx: &ComputeContext| {
			let missing = || Error::new("missing input/output");

			let shape = ctx.input(0)?.ok_or_else(missing)?.shape().to_vec();
			let mut output = ctx.output(0, shape.clone())?.ok_or_else(missing)?;
			let mut ok = ctx.output(0, shape.clone()).is_err();

			match ctx.input(0) {
				Ok(input) => {
					let input = input.ok_or_else(missing)?;
					let (_, x) = input.try_extract_tensor::<f32>()?;
					let (_, y) = output.try_extract_tensor_mut::<f32>()?;
					ok &= x.as_ptr() != y.as_ptr();
					for (y, x) in y.iter_mut().zip(x) {
						*y = *x + 1.0;
					}
				}
				Err(_) => {
					in_place.store(true, Ordering::Release);
					for y in output.try_extract_tensor_mut::<f32>()?.1 {
						*y += 1.0;
					}
				}
			}

			drop(output);
			let input = ctx.input(0)?.ok_or_else(missing)?;
			ok &= ctx.output(0, shape.clone()).is_err() == in_place.load(Ordering::Acquire);
			drop(input);
			ok &= ctx.output(0, shape).is_ok();

			checks_passed.store(ok, Ordering::Release);
			Ok(())
		}))
	}
}

#[test]
fn test_inplace_operator_does_not_alias() -> Result<()> {
	let (in_place, checks_passed) = (Arc::new(AtomicBool::new(false)), Arc::new(AtomicBool::new(false)));
	let mut session = Session::builder(test_env())?
		.with_operators(OperatorDomain::new("test.customop")?.add(AddOne {
			in_place: Arc::clone(&in_place),
			checks_passed: Arc::clone(&checks_passed)
		})?)?
		.commit_from_file("tests/data/custom_op_inplace.onnx")?;

	let outputs = session.run(crate::inputs![Tensor::<f32>::from_array(([4_usize], vec![1.0, 2.0, 3.0, 4.0]))?])?;
	assert_eq!(outputs[0].try_extract_tensor::<f32>()?.1, [0.0, 1.0, 2.0, 3.0]);

	assert!(checks_passed.load(Ordering::Acquire));
	assert!(in_place.load(Ordering::Acquire));

	Ok(())
}

struct IdentityAddOne {
	check_passed: Arc<AtomicBool>
}

impl Operator for IdentityAddOne {
	type Kernel<'attr> = BoxedKernel<'attr>;

	const ALIASES: &[(u32, u32)] = &[(0, 0)];

	fn name(&self) -> &str {
		"AddOne"
	}

	fn inputs(&self) -> impl IntoIterator<Item = OperatorInput> {
		[OperatorInput::required(TensorElementType::Float32)]
	}

	fn outputs(&self) -> impl IntoIterator<Item = OperatorOutput> {
		[OperatorOutput::required(TensorElementType::Float32)]
	}

	fn infer_shape(&self, ctx: &mut ShapeInferenceContext) -> Result<()> {
		let input = ctx.inputs().remove(0);
		ctx.set_output(0, &input)
	}

	fn create_kernel<'attr>(&self, _: &KernelContext<'attr>) -> Result<Self::Kernel<'attr>> {
		let check_passed = Arc::clone(&self.check_passed);
		Ok(Box::new(move |ctx: &ComputeContext| {
			let missing = || Error::new("missing input/output");
			let shape = ctx.input(0)?.ok_or_else(missing)?.shape().to_vec();
			let output = ctx.output(0, shape.clone())?;
			check_passed.store(output.is_none(), Ordering::Release);
			Ok(())
		}))
	}
}

#[test]
fn test_output_none_for_aliased_input() -> Result<()> {
	let check_passed = Arc::new(AtomicBool::new(false));
	let mut session = Session::builder(test_env())?
		.with_operators(OperatorDomain::new("test.customop")?.add(IdentityAddOne {
			check_passed: Arc::clone(&check_passed)
		})?)?
		.commit_from_file("tests/data/custom_op_inplace.onnx")?;

	let outputs = session.run(crate::inputs![Tensor::<f32>::from_array(([4_usize], vec![1.0, 2.0, 3.0, 4.0]))?])?;
	assert_eq!(outputs[0].try_extract_tensor::<f32>()?.1, [1.0, 2.0, 3.0, 4.0]);

	assert!(check_passed.load(Ordering::Acquire));

	Ok(())
}

type Outlets = Vec<(String, Option<TensorElementType>)>;

#[derive(Debug, Default)]
struct KernelInfoRecord {
	float: Option<f32>,
	floats: Option<Vec<f32>>,
	int: Option<i64>,
	ints: Option<Vec<i64>>,
	string: Option<String>,
	strings: Option<Vec<String>>,
	tensor: Option<(Vec<i64>, Vec<f32>)>,
	missing: Option<i64>,
	wrong_type: Option<String>,
	inputs: Outlets,
	outputs: Outlets,
	node_name: String,
	cloned_node_name: String,
	constant_w: Vec<f32>,
	non_constant_x: bool,
	out_of_bounds: bool,
	allocator_cpu_accessible: bool,
	logger_level: Option<LogLevel>,
	num_inputs: usize,
	num_outputs: usize,
	par_for_sum: usize,
	compute_allocator_cpu_accessible: bool,
	stream_is_none: bool
}

struct KernelInfoTester(Arc<Mutex<KernelInfoRecord>>);

impl Operator for KernelInfoTester {
	type Kernel<'attr> = BoxedKernel<'attr>;

	fn name(&self) -> &str {
		"KernelInfoTester"
	}

	fn inputs(&self) -> impl IntoIterator<Item = OperatorInput> {
		[OperatorInput::required(TensorElementType::Float32), OperatorInput::required(TensorElementType::Float32)]
	}

	fn outputs(&self) -> impl IntoIterator<Item = OperatorOutput> {
		[OperatorOutput::required(TensorElementType::Float32)]
	}

	fn create_kernel<'attr>(&self, ctx: &KernelContext<'attr>) -> Result<Self::Kernel<'attr>> {
		let mut record = self.0.lock();
		record.float = ctx.get::<f32>("float");
		record.floats = ctx.get::<Vec<f32>>("floats");
		record.int = ctx.get::<i64>("int");
		record.ints = ctx.get::<Vec<i64>>("ints");
		record.string = ctx.get::<String>("string");
		record.strings = ctx.get::<Vec<String>>("strings");
		record.tensor = ctx.get::<TensorRef<'attr, f32>>("tensor").map(|t| {
			let (shape, data) = t.extract_tensor();
			(shape.to_vec(), data.to_vec())
		});
		record.missing = ctx.get::<i64>("does_not_exist");
		record.wrong_type = ctx.get::<String>("int");

		let describe = |outlets: Vec<Outlet>| -> Outlets { outlets.into_iter().map(|o| (o.name().to_string(), o.dtype().tensor_type())).collect() };
		record.inputs = describe(ctx.inputs()?);
		record.outputs = describe(ctx.outputs()?);
		record.node_name = ctx.node_name()?;
		record.cloned_node_name = ctx.clone().node_name()?;

		let w = ctx.constant_input::<TensorValueType<f32>>(1)?.extract_tensor().1.to_vec();
		record.constant_w = w.clone();
		record.non_constant_x = ctx.constant_input::<TensorValueType<f32>>(0).is_err();
		record.out_of_bounds = ctx.constant_input::<TensorValueType<f32>>(5).is_err();

		#[cfg(feature = "api-18")]
		{
			record.allocator_cpu_accessible = ctx.allocator(crate::memory::MemoryType::Default)?.memory_info().is_cpu_accessible();
		}
		record.logger_level = Some(ctx.logger()?.level());
		drop(record);

		let record = Arc::clone(&self.0);
		Ok(Box::new(move |ctx: &ComputeContext| {
			let mut record = record.lock();
			record.num_inputs = ctx.num_inputs()?;
			record.num_outputs = ctx.num_outputs()?;
			record.compute_allocator_cpu_accessible = ctx.allocator(&MemoryInfo::default())?.memory_info().is_cpu_accessible();
			record.stream_is_none = ctx.stream()?.is_none();

			let sum = AtomicUsize::new(0);
			ctx.par_for(10, 4, |i| {
				sum.fetch_add(i, Ordering::Relaxed);
			})?;
			record.par_for_sum = sum.load(Ordering::Relaxed);

			let x = ctx.input(0)?.ok_or_else(|| Error::new("missing input"))?;
			let (x_shape, x) = x.try_extract_tensor::<f32>()?;
			let mut y = ctx.output(0, x_shape.to_vec())?.ok_or_else(|| Error::new("missing output"))?;
			let (_, y) = y.try_extract_tensor_mut::<f32>()?;
			for ((y, x), w) in y.iter_mut().zip(x).zip(&w) {
				*y = x * w;
			}
			Ok(())
		}))
	}
}

#[test]
fn test_kernel_context() -> Result<()> {
	let record = Arc::new(Mutex::new(KernelInfoRecord::default()));
	let mut session = Session::builder(test_env())?
		.with_operators(OperatorDomain::new("test.customop")?.add(KernelInfoTester(Arc::clone(&record)))?)?
		.commit_from_file("tests/data/kernel_info_tester.onnx")?;

	let x = Tensor::from_array(([4_usize], vec![1.0_f32, 1.0, 2.0, -1.0]))?;
	let outputs = session.run(crate::inputs![&x])?;
	assert_eq!(outputs["y"].try_extract_tensor::<f32>()?.1, [1.0, 2.0, 6.0, -4.0]);

	let record = record.lock();
	assert_eq!(record.float, Some(2.5));
	assert_eq!(record.floats.as_deref(), Some([1.5, 2.5].as_slice()));
	assert_eq!(record.int, Some(7));
	assert_eq!(record.ints.as_deref(), Some([4, 5, 6].as_slice()));
	assert_eq!(record.string.as_deref(), Some("hello"));
	assert_eq!(record.strings.as_deref(), Some([String::from("a"), String::from("b"), String::from("c"), String::from("42")].as_slice()));
	assert_eq!(record.tensor, Some((vec![2, 2], vec![10.0, 20.0, 30.0, 40.0])));
	assert_eq!(record.missing, None);
	assert_eq!(record.wrong_type, None);
	assert_eq!(record.inputs, [(String::from("x"), Some(TensorElementType::Float32)), (String::from("w"), Some(TensorElementType::Float32))]);
	assert_eq!(record.outputs, [(String::from("y"), Some(TensorElementType::Float32))]);
	assert_eq!(record.node_name, "tester_node");
	assert_eq!(record.cloned_node_name, "tester_node");
	assert_eq!(record.constant_w, [1.0, 2.0, 3.0, 4.0]);
	assert!(record.non_constant_x);
	assert!(record.out_of_bounds);
	#[cfg(feature = "api-18")]
	assert!(record.allocator_cpu_accessible);
	assert!(record.logger_level.is_some());
	assert_eq!(record.num_inputs, 2);
	assert_eq!(record.num_outputs, 1);
	assert_eq!(record.par_for_sum, (0..10).sum());
	assert!(record.compute_allocator_cpu_accessible);
	assert!(record.stream_is_none);

	Ok(())
}

struct FailingOp {
	fail_creation: bool
}

impl Operator for FailingOp {
	type Kernel<'attr> = BoxedKernel<'attr>;

	fn name(&self) -> &str {
		"KernelInfoTester"
	}

	fn inputs(&self) -> impl IntoIterator<Item = OperatorInput> {
		[OperatorInput::required(TensorElementType::Float32), OperatorInput::required(TensorElementType::Float32)]
	}

	fn outputs(&self) -> impl IntoIterator<Item = OperatorOutput> {
		[OperatorOutput::required(TensorElementType::Float32)]
	}

	fn create_kernel<'attr>(&self, _: &KernelContext<'attr>) -> Result<Self::Kernel<'attr>> {
		if self.fail_creation {
			return Err(Error::new("$no kernel for you$"));
		}
		Ok(Box::new(|_: &ComputeContext| Err(Error::new("$kernel failed$"))))
	}
}

#[test]
fn test_kernel_errors() -> Result<()> {
	let mut session = Session::builder(test_env())?
		.with_operators(OperatorDomain::new("test.customop")?.add(FailingOp { fail_creation: false })?)?
		.commit_from_file("tests/data/kernel_info_tester.onnx")?;
	let x = Tensor::from_array(([4_usize], vec![1.0_f32; 4]))?;
	let err = session.run(crate::inputs![&x]).expect_err("kernel should have failed");
	assert!(err.message().contains("$kernel failed$"), "unexpected error: {err}");

	let err = Session::builder(test_env())?
		.with_operators(OperatorDomain::new("test.customop")?.add(FailingOp { fail_creation: true })?)?
		.commit_from_file("tests/data/kernel_info_tester.onnx")
		.expect_err("kernel creation should have failed");
	assert!(err.message().contains("$no kernel for you$"), "unexpected error: {err}");

	Ok(())
}
