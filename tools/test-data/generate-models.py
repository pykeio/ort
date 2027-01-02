import inspect
import pathlib

import numpy as np
import onnx
import onnx.helper as G
import onnxruntime as ort

def make_tensor_from_np(name: str, arr: np.ndarray) -> onnx.TensorProto:
	match arr.dtype:
		case np.float32:
			dtype = onnx.TensorProto.FLOAT
	shape = list(arr.shape)
	return G.make_tensor(name, dtype, shape, arr)

factories = []
def model_factory(func):
	model_name = f'{func.__name__}.onnx'
	def wrapper():
		try:
			model = func()
		except Exception as e:
			print(f'Failed to create `{model_name}`: {e}')
			return
		if isinstance(model, onnx.GraphProto):
			model = G.make_model(model, ir_version=13, opset_imports=[onnx.OperatorSetIdProto(domain=None, version=21)])
		try:
			onnx.checker.check_model(model)
		except Exception as e:
			print(f'`{model_name}` is invalid: {e}')
		onnx.save_model(model, f'tests/data/{model_name}')
	factories.append(wrapper)
	return wrapper
def misc_factory(func):
	def wrapper():
		try:
			func()
		except Exception as e:
			pass
	factories.append(wrapper)
	return wrapper

class Models:
	@model_factory
	def lora_model():
		input_x = G.make_tensor_value_info('input', onnx.TensorProto.FLOAT, [4, 4])

		lora_param_a_input = G.make_tensor_value_info('lora_param_a', onnx.TensorProto.FLOAT, [4, 'dim'])
		lora_param_b_input = G.make_tensor_value_info('lora_param_b', onnx.TensorProto.FLOAT, ['dim', 4])

		output = onnx.helper.make_tensor_value_info('output', onnx.TensorProto.FLOAT, [4, 4])

		weight_x = make_tensor_from_np('weight_x', np.array(range(1, 17)).reshape(4, 4).astype(np.float32))

		lora_param_a = make_tensor_from_np('lora_param_a', np.zeros([4, 0], dtype=np.float32))
		lora_param_b = make_tensor_from_np('lora_param_b', np.zeros([0, 4], dtype=np.float32))

		matmul_x = G.make_node('MatMul', ['input', 'weight_x'], ['mm_output_x'])
		matmul_a = G.make_node('MatMul', ['input', 'lora_param_a'], ['mm_output_a'])
		matmul_b = G.make_node('MatMul', ['mm_output_a', 'lora_param_b'], ['mm_output_b'])
		add_node = G.make_node('Add', ['mm_output_x', 'mm_output_b'], ['output'])

		return G.make_graph(
			nodes=[matmul_x, matmul_a, matmul_b, add_node],
			inputs=[input_x, lora_param_a_input, lora_param_b_input],
			outputs=[output],
			initializer=[weight_x, lora_param_a, lora_param_b],
			name='lora_test'
		)

	@misc_factory
	def lora_adapter():
		param_a = ort.OrtValue.ortvalue_from_numpy(np.array([[3], [4], [5], [6]], dtype=np.float32))
		param_b = ort.OrtValue.ortvalue_from_numpy(np.array([[7, 8, 9, 10]], dtype=np.float32))

		adapter = ort.AdapterFormat()
		adapter.set_parameters({
			'lora_param_a': param_a,
			'lora_param_b': param_b
		})
		adapter.export_adapter('tests/data/adapter.orl')

	@model_factory
	def mul_add():
		input_x = G.make_tensor_value_info('x', onnx.TensorProto.FLOAT, ['batch', 3])
		output_y = onnx.helper.make_tensor_value_info('y', onnx.TensorProto.FLOAT, ['batch', 3])
		output_z = onnx.helper.make_tensor_value_info('z', onnx.TensorProto.FLOAT, ['batch', 3])

		add_bias = make_tensor_from_np('bias', np.array([1, 2, 3], dtype=np.float32))
		mul_weight = make_tensor_from_np('weight', np.array([2], dtype=np.float32))

		mul = G.make_node('Mul', ['x', 'weight'], ['y'])
		add = G.make_node('Add', ['x', 'bias'], ['z'])

		model = G.ModelProto(
			ir_version=13,
			graph=G.make_graph(
				nodes=[mul, add],
				inputs=[input_x],
				outputs=[output_y, output_z],
				initializer=[add_bias, mul_weight],
				name='mul_add',
				doc_string='multiplies & adds'
			),
			opset_import=[onnx.OperatorSetIdProto(domain=None, version=13)],
			domain='io.pyke.ort',
			model_version=42,
			producer_name='generate-models.py',
			doc_string='for testing'
		)
		G.set_model_props(model, {'author': 'pyke', 'license': 'WTFPL'})
		return model

	@model_factory
	def passthrough():
		input_x = G.make_tensor_value_info('x', onnx.TensorProto.FLOAT, ['n'])
		output_y = G.make_tensor_value_info('y', onnx.TensorProto.FLOAT, ['n'])

		return G.ModelProto(
			ir_version=13,
			graph=G.make_graph(
				nodes=[G.make_node('Neg', ['x'], ['y'])],
				inputs=[input_x],
				outputs=[input_x, output_y],
				name='passthrough'
			),
			opset_import=[onnx.OperatorSetIdProto(domain=None, version=13)],
			producer_name='generate-models.py'
		)

	@model_factory
	def sequence_passthrough():
		seq_type = G.make_sequence_type_proto(G.make_tensor_type_proto(onnx.TensorProto.FLOAT, ['n']))
		input_x = G.make_value_info('x', seq_type)
		output_y = G.make_value_info('y', seq_type)

		return G.ModelProto(
			ir_version=13,
			graph=G.make_graph(
				nodes=[G.make_node('SequenceErase', ['x'], ['y'])],
				inputs=[input_x],
				outputs=[input_x, output_y],
				name='sequence_passthrough'
			),
			opset_import=[onnx.OperatorSetIdProto(domain=None, version=13)],
			producer_name='generate-models.py'
		)

	@misc_factory
	def add_constant_ort():
		import os, tempfile

		input_x = G.make_tensor_value_info('x', onnx.TensorProto.FLOAT, [64])
		output_y = G.make_tensor_value_info('y', onnx.TensorProto.FLOAT, [64])
		bias = make_tensor_from_np('bias', np.arange(64, dtype=np.float32))
		model = G.ModelProto(
			ir_version=13,
			graph=G.make_graph(
				nodes=[G.make_node('Add', ['x', 'bias'], ['y'])],
				inputs=[input_x],
				outputs=[output_y],
				initializer=[bias],
				name='add_constant'
			),
			opset_import=[onnx.OperatorSetIdProto(domain=None, version=13)],
			producer_name='generate-models.py'
		)
		onnx.checker.check_model(model)

		with tempfile.TemporaryDirectory() as temp_dir:
			onnx_path = os.path.join(temp_dir, 'add_constant.onnx')
			onnx.save_model(model, onnx_path)

			options = ort.SessionOptions()
			options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
			options.optimized_model_filepath = 'tests/data/add_constant.ort'
			options.add_session_config_entry('session.save_model_format', 'ORT')
			_ = ort.InferenceSession(onnx_path, options, providers=['CPUExecutionProvider'])

	@model_factory
	def custom_op_inplace():
		input_x = G.make_tensor_value_info('x', onnx.TensorProto.FLOAT, [4])
		output_y = G.make_tensor_value_info('y', onnx.TensorProto.FLOAT, [4])

		return G.ModelProto(
			ir_version=10,
			graph=G.make_graph(
				nodes=[
					G.make_node('Neg', ['x'], ['neg_x']),
					G.make_node('AddOne', ['neg_x'], ['added'], name='add_one', domain='test.customop'),
					G.make_node('Neg', ['added'], ['y'])
				],
				inputs=[input_x],
				outputs=[output_y],
				name='custom_op_inplace'
			),
			opset_import=[
				onnx.OperatorSetIdProto(domain='', version=19),
				onnx.OperatorSetIdProto(domain='test.customop', version=1)
			],
			producer_name='generate-models.py'
		)

	@model_factory
	def kernel_info_tester():
		input_x = G.make_tensor_value_info('x', onnx.TensorProto.FLOAT, [4])
		output_y = G.make_tensor_value_info('y', onnx.TensorProto.FLOAT, [4])

		w = make_tensor_from_np('w', np.array([1, 2, 3, 4], dtype=np.float32))

		node = G.make_node(
			'KernelInfoTester',
			['x', 'w'],
			['y'],
			name='tester_node',
			domain='test.customop',
			float=2.5,
			floats=[1.5, 2.5],
			int=7,
			ints=[4, 5, 6],
			string='hello',
			strings=['a', 'b', 'c', '42'],
			tensor=make_tensor_from_np('a_tensor', np.array([[10, 20], [30, 40]], dtype=np.float32))
		)

		return G.ModelProto(
			ir_version=10,
			graph=G.make_graph(
				nodes=[node],
				inputs=[input_x],
				outputs=[output_y],
				initializer=[w],
				name='kernel_info_tester'
			),
			opset_import=[
				onnx.OperatorSetIdProto(domain='', version=19),
				onnx.OperatorSetIdProto(domain='test.customop', version=1)
			],
			producer_name='generate-models.py'
		)

	@model_factory
	def image_classifier():
		pixel_values = G.make_tensor_value_info('pixel_values', onnx.TensorProto.FLOAT, ['batch', 3, 32, 32])
		logits = G.make_tensor_value_info('logits', onnx.TensorProto.FLOAT, ['batch', 3])

		scale = make_tensor_from_np('scale', np.array([4], dtype=np.float32))

		model = G.ModelProto(
			ir_version=10,
			graph=G.make_graph(
				nodes=[
					G.make_node('GlobalAveragePool', ['pixel_values'], ['pooled'], name='/pool/GlobalAveragePool'),
					G.make_node('Flatten', ['pooled'], ['features'], name='/pool/Flatten', axis=1),
					G.make_node('Mul', ['features', 'scale'], ['logits'], name='/head/Mul')
				],
				inputs=[pixel_values],
				outputs=[logits],
				initializer=[scale],
				name='image_classifier'
			),
			opset_import=[onnx.OperatorSetIdProto(domain=None, version=17)],
			producer_name='generate-models.py'
		)
		G.set_model_props(model, {'labels': 'red,green,blue'})
		return model

	@model_factory
	def vit_all_axes_dynamic():
		pixel_values = G.make_tensor_value_info('pixel_values', onnx.TensorProto.FLOAT, ['batch', 'channels', 'height', 'width'])
		output = G.make_tensor_value_info('last_hidden_state', onnx.TensorProto.FLOAT, ['batch', 'sequence', 4])

		patch_weight = make_tensor_from_np('patch_weight', np.full((4, 3, 8, 8), 1 / 192, dtype=np.float32))
		patches_shape = G.make_tensor('patches_shape', onnx.TensorProto.INT64, [3], [0, 4, -1])
		position_embeddings = make_tensor_from_np('position_embeddings', np.arange(64, dtype=np.float32).reshape(1, 16, 4) / 64)

		return G.ModelProto(
			ir_version=10,
			graph=G.make_graph(
				nodes=[
					G.make_node('Conv', ['pixel_values', 'patch_weight'], ['patches'], name='/vit/embeddings/Conv', strides=[8, 8]),
					G.make_node('Reshape', ['patches', 'patches_shape'], ['patches_flat'], name='/vit/embeddings/Reshape'),
					G.make_node('Transpose', ['patches_flat'], ['patch_embeddings'], name='/vit/embeddings/Transpose', perm=[0, 2, 1]),
					G.make_node('Add', ['patch_embeddings', 'position_embeddings'], ['last_hidden_state'], name='/vit/embeddings/Add')
				],
				inputs=[pixel_values],
				outputs=[output],
				initializer=[patch_weight, patches_shape, position_embeddings],
				name='vit_all_axes_dynamic'
			),
			opset_import=[onnx.OperatorSetIdProto(domain=None, version=17)],
			producer_name='generate-models.py'
		)

	@model_factory
	def text_encoder():
		input_ids = G.make_tensor_value_info('input_ids', onnx.TensorProto.INT64, ['batch', 'sequence'])
		attention_mask = G.make_tensor_value_info('attention_mask', onnx.TensorProto.INT64, ['batch', 'sequence'])
		output = G.make_tensor_value_info('last_hidden_state', onnx.TensorProto.FLOAT, ['batch', 'sequence', 2])

		embeddings = make_tensor_from_np('embeddings', np.arange(32, dtype=np.float32).reshape(16, 2))
		axes = G.make_tensor('axes', onnx.TensorProto.INT64, [1], [2])

		return G.ModelProto(
			ir_version=10,
			graph=G.make_graph(
				nodes=[
					G.make_node('Gather', ['embeddings', 'input_ids'], ['embedded'], name='/embeddings/Gather'),
					G.make_node('Cast', ['attention_mask'], ['mask'], name='/Cast', to=onnx.TensorProto.FLOAT),
					G.make_node('Unsqueeze', ['mask', 'axes'], ['mask_expanded'], name='/Unsqueeze'),
					G.make_node('Mul', ['embedded', 'mask_expanded'], ['last_hidden_state'], name='/Mul')
				],
				inputs=[input_ids, attention_mask],
				outputs=[output],
				initializer=[embeddings, axes],
				name='text_encoder'
			),
			opset_import=[onnx.OperatorSetIdProto(domain=None, version=17)],
			producer_name='generate-models.py'
		)

	# mimics an sklearn-onnx classifier
	@model_factory
	def zipmap_classifier():
		features = G.make_tensor_value_info('features', onnx.TensorProto.FLOAT, ['batch', 3])
		label = G.make_tensor_value_info('output_label', onnx.TensorProto.INT64, ['batch'])
		probabilities = G.make_value_info(
			'output_probability',
			G.make_sequence_type_proto(G.make_map_type_proto(onnx.TensorProto.STRING, G.make_tensor_type_proto(onnx.TensorProto.FLOAT, [])))
		)

		return G.ModelProto(
			ir_version=10,
			graph=G.make_graph(
				nodes=[
					G.make_node('ArgMax', ['features'], ['output_label'], axis=1, keepdims=0),
					G.make_node('Softmax', ['features'], ['probability_tensor'], axis=1),
					G.make_node('ZipMap', ['probability_tensor'], ['output_probability'], domain='ai.onnx.ml', classlabels_strings=['cat', 'dog', 'bird'])
				],
				inputs=[features],
				outputs=[label, probabilities],
				name='zipmap_classifier'
			),
			opset_import=[onnx.OperatorSetIdProto(domain=None, version=17), onnx.OperatorSetIdProto(domain='ai.onnx.ml', version=1)],
			producer_name='generate-models.py'
		)

	@misc_factory
	def external_data():
		x = G.make_tensor_value_info('x', onnx.TensorProto.FLOAT, ['batch', 3])
		y = G.make_tensor_value_info('y', onnx.TensorProto.FLOAT, ['batch', 3])

		weight = onnx.numpy_helper.from_array(np.array([1., 10., 100.], dtype=np.float32), 'weight')

		model = G.ModelProto(
			ir_version=10,
			graph=G.make_graph(
				nodes=[G.make_node('Mul', ['x', 'weight'], ['y'], name='/Mul')],
				inputs=[x],
				outputs=[y],
				initializer=[weight],
				name='external_data'
			),
			opset_import=[onnx.OperatorSetIdProto(domain=None, version=17)],
			producer_name='generate-models.py'
		)
		# it opens in append mode if it already exists... for some reason
		pathlib.Path('tests/data/external_data.onnx.data').unlink(missing_ok=True)
		onnx.save_model(
			model, 'tests/data/external_data.onnx',
			save_as_external_data=True,
			location='external_data.onnx.data',
			size_threshold=0
		)

if __name__ == '__main__':
	for model_factory in factories:
		model_factory()
