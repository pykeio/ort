use core::num::NonZeroUsize;

use crate::error::{Error, ErrorCode, Result};

#[derive(Debug, Clone, Copy)]
pub(crate) struct Epochs {
	len: Option<NonZeroUsize>
}

impl Epochs {
	pub fn new(loader_len: Option<usize>) -> Result<Self> {
		let len = match loader_len {
			Some(len) => Some(NonZeroUsize::new(len).ok_or_else(|| {
				Error::new_with_code(ErrorCode::InvalidArgument, "can't train because the training data loader is empty: its length is 0 batches")
			})?),
			None => None
		};
		Ok(Self { len })
	}

	pub fn batch_index(&self, step: usize) -> usize {
		self.len.map_or(step, |len| step % len)
	}

	pub fn is_start(&self, step: usize) -> bool {
		self.len.is_some_and(|len| step % len == 0)
	}

	pub fn after(&self, batches: usize) -> Option<f32> {
		self.len.map(|len| (batches as f64 / len.get() as f64) as f32)
	}
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
	use super::Epochs;

	#[test]
	fn test_epochs_wrap() {
		let epochs = Epochs::new(Some(3)).unwrap();
		let indices: Vec<usize> = (0..8).map(|step| epochs.batch_index(step)).collect();
		assert_eq!(indices, [0, 1, 2, 0, 1, 2, 0, 1]);
		let starts: Vec<usize> = (0..8).filter(|step| epochs.is_start(*step)).collect();
		assert_eq!(starts, [0, 3, 6]);
		assert_eq!(epochs.after(0), Some(0.0));
		assert_eq!(epochs.after(3), Some(1.0));
		assert_eq!(epochs.after(6), Some(2.0));

		let one = Epochs::new(Some(1)).unwrap();
		assert!((0..5).all(|step| one.batch_index(step) == 0 && one.is_start(step)));
	}

	#[test]
	fn test_infinite_loader() {
		let epochs = Epochs::new(None).unwrap();
		assert!((0..5).all(|step| epochs.batch_index(step) == step && !epochs.is_start(step)));
		assert_eq!(epochs.batch_index(usize::MAX), usize::MAX);
		assert_eq!(epochs.after(5), None);
	}

	#[test]
	fn test_epochs_empty() {
		assert!(Epochs::new(Some(0)).unwrap_err().message().contains("empty"));
	}
}
