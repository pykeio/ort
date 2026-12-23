use alloc::{
	boxed::Box,
	ffi::CString,
	format,
	string::String,
	sync::{Arc, Weak},
	vec,
	vec::Vec
};
use core::{
	cell::{RefCell, RefMut},
	ffi::{c_char, c_void},
	marker::PhantomData,
	ops::{Deref, DerefMut},
	panic::AssertUnwindSafe,
	ptr::{self, NonNull},
	slice
};

use smallvec::SmallVec;

use super::attribute::FromKernelContext;
use crate::{
	AsPointer,
	ep::ExecutionProviderResource,
	error::{Error, Result},
	logging::OperatorLogger,
	memory::{Allocator, MemoryInfo, MemoryType},
	ortsys,
	util::{catch_unwind, with_cstr},
	value::{DowncastableTarget, DynValue, IntoShape, Outlet, Value, ValueInner, ValueRef, ValueRefMut, ValueType}
};

pub trait Kernel: Send + Sync + 'static {
	fn compute(&self, ctx: &ComputeContext) -> crate::Result<()>;
}

impl<F> Kernel for F
where
	F: Fn(&ComputeContext) -> crate::Result<()> + Send + Sync + 'static
{
	fn compute(&self, ctx: &ComputeContext) -> crate::Result<()> {
		self(ctx)
	}
}

pub type BoxedKernel = Box<dyn Kernel>;

impl Kernel for BoxedKernel {
	fn compute(&self, ctx: &ComputeContext) -> crate::Result<()> {
		Kernel::compute(&**self, ctx)
	}
}

pub struct KernelContext {
	ptr: NonNull<ort_sys::OrtKernelInfo>,
	should_release: bool
}

impl KernelContext {
	pub(crate) fn from_ptr(ptr: NonNull<ort_sys::OrtKernelInfo>, should_release: bool) -> Self {
		Self { ptr, should_release }
	}

	pub fn get<T: FromKernelContext>(&self, name: impl AsRef<str>) -> Option<T> {
		with_cstr(name.as_ref().as_bytes(), &|name| unsafe { T::from_info(self.ptr.as_ptr(), name.as_ptr()) }).ok()
	}

	pub fn inputs(&self) -> Result<Vec<Outlet>> {
		let mut num_inputs = 0;
		ortsys![unsafe KernelInfo_GetInputCount(self.ptr.as_ptr(), &mut num_inputs)?];

		let mut inputs = Vec::with_capacity(num_inputs);
		for idx in 0..num_inputs {
			let mut name_len = 0;
			ortsys![unsafe KernelInfo_GetInputName(self.ptr.as_ptr(), idx, ptr::null_mut(), &mut name_len)?];
			let mut name = vec![0u8; name_len];
			ortsys![unsafe KernelInfo_GetInputName(self.ptr.as_ptr(), idx, name.as_mut_ptr().cast::<c_char>(), &mut name_len)?];
			let name = CString::from_vec_with_nul(name)?.into_string()?;
			let mut type_info = ptr::null_mut();
			ortsys![unsafe KernelInfo_GetInputTypeInfo(self.ptr.as_ptr(), idx, &mut type_info)?; nonNull(type_info)];
			let dtype = unsafe { ValueType::from_type_info(type_info) };
			inputs.push(Outlet::new(name, dtype))
		}
		Ok(inputs)
	}

	pub fn outputs(&self) -> Result<Vec<Outlet>> {
		let mut num_outputs = 0;
		ortsys![unsafe KernelInfo_GetOutputCount(self.ptr.as_ptr(), &mut num_outputs)?];

		let mut outputs = Vec::with_capacity(num_outputs);
		for idx in 0..num_outputs {
			let mut name_len = 0;
			ortsys![unsafe KernelInfo_GetOutputName(self.ptr.as_ptr(), idx, ptr::null_mut(), &mut name_len)?];
			let mut name = vec![0u8; name_len];
			ortsys![unsafe KernelInfo_GetOutputName(self.ptr.as_ptr(), idx, name.as_mut_ptr().cast::<c_char>(), &mut name_len)?];
			let name = CString::from_vec_with_nul(name)?.into_string()?;
			let mut type_info = ptr::null_mut();
			ortsys![unsafe KernelInfo_GetOutputTypeInfo(self.ptr.as_ptr(), idx, &mut type_info)?; nonNull(type_info)];
			let dtype = unsafe { ValueType::from_type_info(type_info) };
			outputs.push(Outlet::new(name, dtype))
		}
		Ok(outputs)
	}

	pub fn constant_input<T: DowncastableTarget>(&self, idx: usize) -> Result<ValueRef<'_, T>> {
		let mut value_ptr: *const ort_sys::OrtValue = ptr::null();
		let mut is_constant = 0;
		ortsys![unsafe KernelInfoGetConstantInput_tensor(self.ptr.as_ptr(), idx, &mut is_constant, &mut value_ptr)?];
		if is_constant == 0 {
			return Err(Error::new("input is not constant"));
		}

		let Some(value_ptr) = NonNull::new(value_ptr.cast_mut()) else {
			return Err(Error::new("input index out of bounds"));
		};

		unsafe { ValueRef::new(DynValue::from_ptr_nodrop(value_ptr, None)) }.downcast()
	}

	pub fn node_name(&self) -> Result<String> {
		let mut name_len = 0;
		ortsys![unsafe KernelInfo_GetNodeName(self.ptr.as_ptr(), ptr::null_mut(), &mut name_len)?];
		let mut name = vec![0u8; name_len];
		ortsys![unsafe KernelInfo_GetNodeName(self.ptr.as_ptr(), name.as_mut_ptr().cast::<c_char>(), &mut name_len)?];
		Ok(CString::from_vec_with_nul(name)?.into_string()?)
	}

	pub fn allocator(&self, mem_type: MemoryType) -> Result<impl DerefMut<Target = Allocator>> {
		let mut ptr: *mut ort_sys::OrtAllocator = ptr::null_mut();
		ortsys![unsafe KernelInfoGetAllocator(self.ptr.as_ptr(), mem_type.into(), &mut ptr)?; nonNull(ptr)];
		Ok(TempAllocator {
			allocator: unsafe { Allocator::from_raw(ptr, None, false) },
			_p: PhantomData
		})
	}

	pub fn logger(&self) -> Result<OperatorLogger<'_>> {
		let mut logger: *const ort_sys::OrtLogger = ptr::null_mut();
		ortsys![unsafe KernelInfo_GetLogger(self.ptr.as_ptr(), &mut logger)?; nonNull(logger)];
		Ok(unsafe { OperatorLogger::from_raw(logger) })
	}
}

impl Clone for KernelContext {
	fn clone(&self) -> Self {
		let mut ptr = ptr::null_mut();
		ortsys![unsafe CopyKernelInfo(self.ptr.as_ptr(), &mut ptr).expect("failed to clone KernelAttributes"); nonNull(ptr)];
		crate::logging::create!(KernelAttributes, ptr);
		Self { ptr, should_release: true }
	}
}

impl AsPointer for KernelContext {
	type Sys = ort_sys::OrtKernelInfo;
	fn ptr(&self) -> *const Self::Sys {
		self.ptr.as_ptr()
	}
	private_impl!();
}

impl Drop for KernelContext {
	fn drop(&mut self) {
		if self.should_release {
			ortsys![unsafe ReleaseKernelInfo(self.ptr.as_ptr())];
			crate::logging::drop!(KernelAttributes, self.ptr);
		}
	}
}

pub struct ScratchBuffer<T> {
	allocator: Allocator,
	buffer: *mut T,
	size: usize
}

impl<T> ScratchBuffer<T> {
	pub fn as_slice(&self) -> Option<&[T]> {
		if self.allocator.memory_info().is_cpu_accessible() {
			Some(unsafe { slice::from_raw_parts(self.buffer.cast_const(), self.size) })
		} else {
			None
		}
	}

	pub fn as_mut_slice(&mut self) -> Option<&mut [T]> {
		if self.allocator.memory_info().is_cpu_accessible() {
			Some(unsafe { slice::from_raw_parts_mut(self.buffer, self.size) })
		} else {
			None
		}
	}
}

impl<T> Drop for ScratchBuffer<T> {
	fn drop(&mut self) {
		unsafe {
			self.allocator.free(self.buffer);
		}
		crate::logging::drop!(ScratchBuffer, self.buffer);
	}
}

pub struct ComputeContext {
	ptr: NonNull<ort_sys::OrtKernelContext>,
	in_use: RefCell<SmallVec<[InUseValue; 4]>>,
	aliased_outputs: SmallVec<[usize; 1]>
}

struct InUseValue {
	value: Weak<ValueInner>,
	data_ptr: Option<*const c_void>,
	output: Option<usize>
}

impl ComputeContext {
	pub(crate) fn new(ctx: *mut ort_sys::OrtKernelContext, aliased_outputs: SmallVec<[usize; 1]>) -> Self {
		Self {
			ptr: NonNull::from(unsafe { &mut *ctx }),
			in_use: RefCell::new(SmallVec::new()),
			aliased_outputs
		}
	}

	fn values_in_use(&self) -> RefMut<'_, SmallVec<[InUseValue; 4]>> {
		let mut in_use = self.in_use.borrow_mut();
		in_use.retain(|c| c.value.strong_count() > 0);
		in_use
	}

	fn ensure_output_unused(&self, idx: usize) -> Result<()> {
		if self.values_in_use().iter().any(|c| c.output == Some(idx)) {
			return Err(Error::new(format!("Output #{idx} is already in use; the previous handle to it must be dropped before retrieving it again")));
		}
		Ok(())
	}

	fn track_input(&self, idx: usize, value: DynValue) -> Result<ValueRef<'_>> {
		let data_ptr = value.inner.data_ptr();
		let mut in_use = self.values_in_use();
		if data_ptr.is_some() && in_use.iter().any(|c| c.output.is_some() && c.data_ptr == data_ptr) {
			return Err(Error::new(format!(
				"Input #{idx} shares its data with an output that is still in use (operator is inplace); the output must be dropped before retrieving the input"
			)));
		}
		in_use.push(InUseValue {
			value: Arc::downgrade(&value.inner),
			data_ptr,
			output: None
		});
		Ok(ValueRef::new(value))
	}

	fn track_output(&self, idx: usize, value: DynValue) -> Result<ValueRefMut<'_>> {
		let data_ptr = value.inner.data_ptr();
		let mut in_use = self.values_in_use();
		if data_ptr.is_some() && in_use.iter().any(|c| c.data_ptr == data_ptr) {
			return Err(Error::new(format!(
				"Output #{idx} shares its data with an input or output that is still in use (operator may run inplace); other handles must be dropped before retrieving the output"
			)));
		}
		in_use.push(InUseValue {
			value: Arc::downgrade(&value.inner),
			data_ptr,
			output: Some(idx)
		});
		Ok(ValueRefMut::new(value))
	}

	pub fn input(&self, idx: usize) -> Result<Option<ValueRef<'_>>> {
		let mut value_ptr: *const ort_sys::OrtValue = ptr::null();
		ortsys![unsafe KernelContext_GetInput(self.ptr.as_ptr(), idx, &mut value_ptr)?];
		NonNull::new(value_ptr.cast_mut())
			.map(|c| self.track_input(idx, unsafe { Value::from_ptr_nodrop(c, None) }))
			.transpose()
	}

	pub fn output(&self, idx: usize, shape: impl IntoShape) -> Result<Option<ValueRefMut<'_>>> {
		self.ensure_output_unused(idx)?;

		let mut value_ptr: *mut ort_sys::OrtValue = ptr::null_mut();
		let shape = shape.into();
		ortsys![unsafe KernelContext_GetOutput(self.ptr.as_ptr(), idx, shape.as_ptr(), shape.len(), &mut value_ptr)?];

		if !self.aliased_outputs.contains(&idx) {
			NonNull::new(value_ptr)
				.map(|c| self.track_output(idx, unsafe { Value::from_ptr_nodrop(c, None) }))
				.transpose()
		} else {
			Ok(None)
		}
	}

	/// Returns the value already allocated for output `idx`, or `None` if the output has not been allocated.
	///
	/// The value may have been preallocated by the caller of the session (i.e. with
	/// [`OutputSelector::preallocate`](crate::session::OutputSelector::preallocate) or an
	/// [`IoBinding`](crate::session::IoBinding)), or by ONNX Runtime for a subgraph. This never allocates a new value;
	/// use [`ComputeContext::output`] for that.
	///
	/// For outputs with dynamic dimensions, ONNX Runtime does not check that the preallocated value matches the shape
	/// the kernel will produce, so check its shape before writing to it. Calling [`ComputeContext::output`] afterwards
	/// with a different shape returns an error instead of replacing the value.
	///
	/// Requires ONNX Runtime v1.30 or later.
	#[cfg(feature = "api-30")]
	#[cfg_attr(docsrs, doc(cfg(feature = "api-30")))]
	pub fn preallocated_output(&self, idx: usize) -> Result<Option<ValueRefMut<'_>>> {
		self.ensure_output_unused(idx)?;

		let mut value_ptr: *mut ort_sys::OrtValue = ptr::null_mut();
		ortsys![unsafe KernelContext_GetPreallocatedOutput(self.ptr.as_ptr(), idx, &mut value_ptr)?];
		NonNull::new(value_ptr)
			.map(|c| self.track_output(idx, unsafe { Value::from_ptr_nodrop(c, None) }))
			.transpose()
	}

	pub fn num_inputs(&self) -> Result<usize> {
		let mut num = 0;
		ortsys![unsafe KernelContext_GetInputCount(self.ptr.as_ptr(), &mut num)?];
		Ok(num)
	}

	pub fn num_outputs(&self) -> Result<usize> {
		let mut num = 0;
		ortsys![unsafe KernelContext_GetOutputCount(self.ptr.as_ptr(), &mut num)?];
		Ok(num)
	}

	pub fn allocator(&self, memory_info: &MemoryInfo) -> Result<impl DerefMut<Target = Allocator>> {
		let mut allocator_ptr = ptr::null_mut();
		ortsys![unsafe KernelContext_GetAllocator(self.ptr.as_ptr(), memory_info.ptr(), &mut allocator_ptr)?; nonNull(allocator_ptr)];
		Ok(TempAllocator {
			allocator: unsafe { Allocator::from_raw(allocator_ptr, None, false) },
			_p: PhantomData
		})
	}

	pub fn resource<T: ExecutionProviderResource>(&self, resource: T) -> Result<T::Type> {
		let mut resource_ptr: *mut ort_sys::c_void = ptr::null_mut();
		ortsys![unsafe KernelContext_GetResource(self.ptr.as_ptr(), T::VERSION as _, resource.id() as _, &mut resource_ptr)?];
		Ok(unsafe { T::convert(resource_ptr) })
	}

	pub fn par_for<F>(&self, total: usize, max_num_batches: usize, f: F) -> Result<()>
	where
		F: Fn(usize) + Sync + Send
	{
		let executor = Box::new(f) as Box<dyn Fn(usize) + Sync + Send>;
		ortsys![unsafe KernelContext_ParallelFor(self.ptr.as_ptr(), parallel_for_cb, total, max_num_batches, &executor as *const _ as *mut c_void)?];
		Ok(())
	}

	pub fn logger(&self) -> Result<OperatorLogger<'_>> {
		let mut logger: *const ort_sys::OrtLogger = ptr::null_mut();
		ortsys![unsafe KernelContext_GetLogger(self.ptr.as_ptr(), &mut logger)?; nonNull(logger)];
		Ok(unsafe { OperatorLogger::from_raw(logger) })
	}

	// TODO: STATUS_ACCESS_VIOLATION inside `KernelContext_GetScratchBuffer`. gonna assume this one is just an internal
	// ONNX Runtime bug.
	//
	// pub fn allocate<T>(&self, memory_info: &MemoryInfo, len: usize) -> Result<ScratchBuffer<T>> {
	// 	let mut buffer = ptr::null_mut();
	// 	let allocator = self.allocator(memory_info)?;
	// 	ortsys![
	// 		unsafe KernelContext_GetScratchBuffer(
	// 			self.ptr.as_ptr(),
	// 			memory_info.ptr.as_ptr(),
	// 			len * core::mem::size_of::<T>(),
	// 			&mut buffer
	// 		)?;
	// 		nonNull(buffer)
	// 	];
	// 	Ok(ScratchBuffer {
	// 		allocator,
	// 		buffer: buffer.cast::<T>(),
	// 		size: len
	// 	})
	// }

	/// Returns a pointer to the GPU compute stream (i.e. `cudaStream_t`) used by the execution provider, if this
	/// kernel's operator was configured to use said execution provider (see
	/// [`super::Operator::execution_provider_type`]).
	pub fn stream(&self) -> Result<Option<NonNull<ort_sys::c_void>>> {
		let mut stream_ptr: *mut ort_sys::c_void = ptr::null_mut();
		ortsys![unsafe KernelContext_GetGPUComputeStream(self.ptr.as_ptr(), &mut stream_ptr)?];
		Ok(NonNull::new(stream_ptr))
	}
}

impl AsPointer for ComputeContext {
	type Sys = ort_sys::OrtKernelContext;
	fn ptr(&self) -> *const Self::Sys {
		self.ptr.as_ptr()
	}
	private_impl!();
}

struct TempAllocator<'i> {
	allocator: Allocator,
	_p: PhantomData<&'i ()>
}
impl Deref for TempAllocator<'_> {
	type Target = Allocator;
	fn deref(&self) -> &Self::Target {
		&self.allocator
	}
}
impl DerefMut for TempAllocator<'_> {
	fn deref_mut(&mut self) -> &mut Self::Target {
		&mut self.allocator
	}
}

extern "C" fn parallel_for_cb(user_data: *mut c_void, iterator: usize) {
	let executor = unsafe { &*user_data.cast::<Box<dyn Fn(usize) + Sync + Send>>() };
	if catch_unwind(AssertUnwindSafe(|| executor(iterator))).is_err() {
		crate::error!("Panicked while running `par_for`");
	}
}
