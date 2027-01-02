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

	pub fn completed(&self, batches: usize) -> usize {
		self.len.map_or(0, |len| batches / len)
	}

	pub fn is_due(&self, batches: usize, every: usize) -> bool {
		self.len.is_some_and(|len| batches % len == 0 && is_due(batches / len, every))
	}
}

pub(crate) fn is_due(count: usize, every: usize) -> bool {
	count > 0 && every > 0 && count.is_multiple_of(every)
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
	use crate::training::simple::epochs::is_due;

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

	#[test]
	fn test_epochs_completed() {
		let epochs = Epochs::new(Some(3)).unwrap();
		let completed: Vec<usize> = (0..8).map(|batches| epochs.completed(batches)).collect();
		assert_eq!(completed, [0, 0, 0, 1, 1, 1, 2, 2]);
		assert_eq!(Epochs::new(None).unwrap().completed(100), 0);
	}

	#[test]
	fn test_due_after_batches() {
		let due = |every| (0..=9).filter(|batches| is_due(*batches, every)).collect::<Vec<usize>>();
		assert_eq!(due(1), [1, 2, 3, 4, 5, 6, 7, 8, 9]);
		assert_eq!(due(4), [4, 8]);
		assert_eq!(due(10), []);
		assert_eq!(due(0), []);
		assert_eq!(due(usize::MAX), []);
	}

	#[test]
	fn test_due_after_epochs() {
		let due = |len, every| {
			let epochs = Epochs::new(len).unwrap();
			(0..=9).filter(|batches| epochs.is_due(*batches, every)).collect::<Vec<usize>>()
		};
		assert_eq!(due(Some(3), 1), [3, 6, 9]);
		assert_eq!(due(Some(3), 2), [6]);
		assert_eq!(due(Some(1), 4), [4, 8]);
		assert_eq!(due(Some(3), 0), []);
		// must not overflow
		assert_eq!(due(Some(3), usize::MAX), []);
		assert_eq!(due(Some(usize::MAX), 2), []);
		assert_eq!(due(None, 1), []);
	}

}
