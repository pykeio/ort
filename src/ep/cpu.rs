use super::ExecutionProvider;
use crate::{AsPointer, error::Result, ortsys, session::builder::SessionBuilder};

/// The default CPU execution provider, powered by MLAS.
#[derive(Debug, Default, Clone)]
pub struct CPU {
	use_arena: Option<bool>
}

super::impl_ep!(CPU);

impl CPU {
	/// Enable/disable the usage of the arena allocator.
	///
	/// ```
	/// # use ort::{ep, session::Session};
	/// # fn main() -> ort::Result<()> {
	/// let ep = ep::CPU::default().with_arena_allocator(true).build();
	/// # Ok(())
	/// # }
	/// ```
	#[must_use]
	pub fn with_arena_allocator(mut self, enable: bool) -> Self {
		self.use_arena = Some(enable);
		self
	}
}

impl ExecutionProvider for CPU {
	const NAME: &'static str = "CPUExecutionProvider";

	// The CPU execution provider is always available.
	fn is_available() -> Result<bool> {
		Ok(true)
	}

	fn register(&self, session_builder: &mut SessionBuilder) -> Result<()> {
		match self.use_arena {
			Some(true) => ortsys![unsafe EnableCpuMemArena(session_builder.ptr_mut())?],
			Some(false) => ortsys![unsafe DisableCpuMemArena(session_builder.ptr_mut())?],
			None => {}
		}
		Ok(())
	}

	private_impl!();
}
