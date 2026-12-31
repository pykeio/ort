use alloc::{format, sync::Arc};
use core::ptr::{self, NonNull};
#[cfg(feature = "std")]
use std::path::Path;

use crate::{
	AsPointer, Error, Result,
	memory::{Allocator, AllocatorHandle},
	ortsys
};

#[derive(Debug)]
pub(crate) struct AdapterInner {
	ptr: NonNull<ort_sys::OrtLoraAdapter>,
	_allocator: Option<Arc<AllocatorHandle>>
}

impl AsPointer for AdapterInner {
	type Sys = ort_sys::OrtLoraAdapter;
	fn ptr(&self) -> *const Self::Sys {
		self.ptr.as_ptr()
	}
	private_impl!();
}

impl Drop for AdapterInner {
	fn drop(&mut self) {
		ortsys![unsafe ReleaseLoraAdapter(self.ptr.as_ptr())];
		crate::logging::drop!(Adapter, self.ptr);
	}
}

/// An input adapter, allowing for loading many static inputs from disk at once.
///
/// [`Adapter`] essentially acts as a collection of predefined inputs allocated on a specific device that can easily be
/// swapped out between session runs via [`RunOptions::add_adapter`]. With slight modifications to the session
/// graph, [`Adapter`]s can be used as low-rank adapters (LoRAs) or as containers of style embeddings.
///
/// # Example
/// An adapter can be created in Python with the `AdapterFormat` class:
/// ```python
/// import numpy as np
/// import onnxruntime as ort
///
/// param_a = ort.OrtValue.ortvalue_from_numpy(np.array([[3], [4], [5], [6]], dtype=np.float32))
/// param_b = ort.OrtValue.ortvalue_from_numpy(np.array([[7, 8, 9, 10]], dtype=np.float32))
///
/// adapter = ort.AdapterFormat()
/// adapter.set_parameters({
/// 	'lora_param_a': param_a,
/// 	'lora_param_b': param_b
/// })
/// adapter.export_adapter('tests/data/adapter.orl')
/// ```
///
/// Then, in Rust:
/// ```
/// # use ort::{session::{Adapter, RunOptions, OutputSelector, Session}, value::Tensor};
/// # fn main() -> ort::Result<()> {
/// let mut model = Session::builder()?.commit_from_file("tests/data/lora_model.onnx")?;
/// let lora = Adapter::from_file("tests/data/adapter.orl", None)?;
///
/// let mut options = RunOptions::new()?;
/// options.add_adapter(&lora)?;
///
/// let outputs = model.run_with(
/// 	ort::inputs![Tensor::<f32>::from_array(([4, 4], vec![1.0; 16]))?],
/// 	&options,
/// 	&mut OutputSelector::default()
/// )?;
/// # Ok(())
/// # }
/// ```
///
/// Using [`Adapter`] is identical to, but more convenient than:
/// ```
/// # use ort::{session::{Adapter, RunOptions, Session}, value::Tensor};
/// # fn main() -> ort::Result<()> {
/// let mut model = Session::builder()?.commit_from_file("tests/data/lora_model.onnx")?;
///
/// // Load our parameters from disk somehow
/// let param_a = Tensor::<f32>::from_array(([4, 1], vec![3., 4., 5., 6.]))?;
/// let param_b = Tensor::<f32>::from_array(([1, 4], vec![7., 8., 6., 10.]))?;
///
/// let outputs = model.run(ort::inputs![
/// 	"input" => Tensor::<f32>::from_array(([4, 4], vec![1.0; 16]))?,
/// 	// Adapter parameters are just inputs.
/// 	"lora_param_a" => param_a.view(),
/// 	"lora_param_b" => param_b.view()
/// ])?;
/// # Ok(())
/// # }
/// ```
///
/// [`Adapter`] also lets us copy the parameters to a GPU at load time, so that they don't need to be copied on each
/// session run.
///
/// [`RunOptions::add_adapter`]: crate::session::RunOptions::add_adapter
#[derive(Debug, Clone)]
pub struct Adapter {
	pub(crate) inner: Arc<AdapterInner>
}

impl Adapter {
	/// Loads an [`Adapter`] from a file.
	///
	/// An optional [`Allocator`] can be provided to specify the device on which the inputs should be allocated.
	/// Note that providing a CPU allocator will return an error; only device allocators are expected.
	///
	/// ```
	/// # use ort::{
	/// # 	ep,
	/// # 	memory::DeviceType,
	/// # 	session::{Adapter, RunOptions, OutputSelector, Session},
	/// # 	value::Tensor
	/// # };
	/// # fn main() -> ort::Result<()> {
	/// let mut model = Session::builder()?.commit_from_file("tests/data/lora_model.onnx")?;
	///
	/// let lora = Adapter::from_file("tests/data/adapter.orl", None)?;
	///
	/// let mut options = RunOptions::new()?;
	/// options.add_adapter(&lora)?;
	///
	/// let outputs = model.run_with(
	/// 	ort::inputs![Tensor::<f32>::from_array(([4, 4], vec![1.0; 16]))?],
	/// 	&options,
	/// 	&mut OutputSelector::default()
	/// )?;
	/// # Ok(())
	/// # }
	/// ```
	#[cfg(feature = "std")]
	#[cfg_attr(docsrs, doc(cfg(feature = "std")))]
	pub fn from_file(path: impl AsRef<Path>, allocator: Option<&Allocator>) -> Result<Self> {
		let path = path.as_ref();
		if !path.exists() {
			return Err(Error::new_with_code(crate::ErrorCode::NoSuchFile, format!("adapter file `{}` does not exist", path.display())));
		}

		let os_path = crate::util::path_to_os_char(path);
		let allocator_ptr = allocator.map(|c| c.ptr().cast_mut()).unwrap_or_else(ptr::null_mut);
		let mut ptr = ptr::null_mut();
		ortsys![@ort: unsafe CreateLoraAdapter(os_path.as_ptr(), allocator_ptr, &mut ptr) as Result]
			.map_err(|e| Error::new_with_code(e.code(), format!("failed to load adapter from `{}`: {e}", path.display())))?;
		ortsys![@nonNull? CreateLoraAdapter; ptr];
		crate::logging::create!(Adapter, ptr);

		Ok(Adapter {
			inner: Arc::new(AdapterInner {
				ptr,
				_allocator: allocator.map(|a| a.handle.clone())
			})
		})
	}

	/// Loads an [`Adapter`] from memory. The adapter's values will be **copied**, either to the CPU or the given
	/// allocator if one is provided.
	///
	/// An [`Allocator`] can be provided to specify the device on which the inputs should be allocated.
	/// Note that providing a CPU allocator will return an error; only device allocators are expected.
	///
	/// ```
	/// # use ort::{
	/// # 	ep,
	/// # 	memory::DeviceType,
	/// # 	session::{Adapter, RunOptions, OutputSelector, Session},
	/// # 	value::Tensor
	/// # };
	/// # fn main() -> ort::Result<()> {
	/// let mut model = Session::builder()?.commit_from_file("tests/data/lora_model.onnx")?;
	///
	/// let bytes = std::fs::read("tests/data/adapter.orl").unwrap();
	/// let lora = Adapter::from_memory(&bytes, None)?;
	///
	/// let mut options = RunOptions::new()?;
	/// options.add_adapter(&lora)?;
	///
	/// let outputs = model.run_with(
	/// 	ort::inputs![Tensor::<f32>::from_array(([4, 4], vec![1.0; 16]))?],
	/// 	&options,
	/// 	&mut OutputSelector::default()
	/// )?;
	/// # Ok(())
	/// # }
	/// ```
	pub fn from_memory(bytes: &[u8], allocator: Option<&Allocator>) -> Result<Self> {
		let allocator_ptr = allocator.map(|c| c.ptr().cast_mut()).unwrap_or_else(ptr::null_mut);
		let mut ptr = ptr::null_mut();
		ortsys![@ort: unsafe CreateLoraAdapterFromArray(bytes.as_ptr().cast(), bytes.len(), allocator_ptr, &mut ptr) as Result]
			.map_err(|e| Error::new_with_code(e.code(), format!("failed to load adapter from memory: {e}")))?;
		ortsys![@nonNull? CreateLoraAdapterFromArray; ptr];
		crate::logging::create!(Adapter, ptr);
		Ok(Adapter {
			inner: Arc::new(AdapterInner {
				ptr,
				_allocator: allocator.map(|a| a.handle.clone())
			})
		})
	}
}

impl AsPointer for Adapter {
	type Sys = ort_sys::OrtLoraAdapter;
	fn ptr(&self) -> *const Self::Sys {
		self.inner.ptr()
	}
	private_impl!();
}

#[cfg(test)]
mod tests {
	use super::Adapter;
	#[cfg(feature = "std")]
	use crate::{ErrorCode, memory::Allocator};
	use crate::{
		session::{OutputSelector, RunOptions, Session},
		value::Tensor
	};

	#[test]
	#[cfg(feature = "std")]
	fn test_lora() -> crate::Result<()> {
		let model = std::fs::read("tests/data/lora_model.onnx").expect("");
		let session = Session::builder()?.commit_from_memory(&model)?;
		let lora = Adapter::from_file("tests/data/adapter.orl", None)?;

		let mut options = RunOptions::new()?;
		options.add_adapter(&lora)?;

		let output: Tensor<f32> = session
			.run_with(crate::inputs![Tensor::<f32>::from_array(([4, 4], vec![1.0; 16]))?], &options, &mut OutputSelector::default())?
			.remove("output")
			.expect("")
			.downcast()?;
		let (_, output) = output.extract_tensor();
		assert_eq!(output[0], 154.0);
		assert_eq!(output[1], 176.0);
		assert_eq!(output[2], 198.0);
		assert_eq!(output[3], 220.0);

		Ok(())
	}

	#[test]
	fn test_lora_from_memory() -> crate::Result<()> {
		let model = std::fs::read("tests/data/lora_model.onnx").expect("");
		let session = Session::builder()?.commit_from_memory(&model)?;

		let lora_bytes = std::fs::read("tests/data/adapter.orl").expect("");
		let lora = Adapter::from_memory(&lora_bytes, None)?;
		drop(lora_bytes);

		let mut options = RunOptions::new()?;
		options.add_adapter(&lora)?;

		let output: Tensor<f32> = session
			.run_with(crate::inputs![Tensor::<f32>::from_array(([4, 4], vec![1.0; 16]))?], &options, &mut OutputSelector::default())?
			.remove("output")
			.expect("")
			.downcast()?;
		let (_, output) = output.extract_tensor();
		assert_eq!(output[0], 154.0);
		assert_eq!(output[1], 176.0);
		assert_eq!(output[2], 198.0);
		assert_eq!(output[3], 220.0);

		Ok(())
	}

	#[test]
	#[cfg(feature = "std")]
	fn test_lora_bad_inputs() -> crate::Result<()> {
		let _ = ort::init().commit();

		assert!(Adapter::from_file("tests/data/adapter.orl", Some(&Allocator::default())).is_err());
		let lora_bytes = std::fs::read("tests/data/adapter.orl").expect("");
		assert!(Adapter::from_memory(&lora_bytes, Some(&Allocator::default())).is_err());

		let err = Adapter::from_file("tests/data/does_not_exist.orl", None).expect_err("file does not exist");
		assert_eq!(err.code(), ErrorCode::NoSuchFile);
		assert!(Adapter::from_memory(b"qwertyuiop", None).is_err());
		Ok(())
	}
}
