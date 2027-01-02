use crate::error::Result;

#[allow(clippy::len_without_is_empty)]
#[diagnostic::on_unimplemented(
	message = "`{Self}` can't be used to load batches of `{I}`",
	label = "not a data loader",
	note = "data loaders can be closures like `|batch_idx: usize| Ok(ort::inputs![...])`, created with `ort::training::iterable_data_loader`, or types that implement `DataLoader`"
)]
pub trait DataLoader<I> {
	/// Synchronously loads the batch at index `idx`.
	fn load(&mut self, idx: usize) -> Result<I>;

	/// The total number of batches in this data loader. The default implementation returns `None`, which indicates the
	/// data loader is 'infinite'.
	///
	/// If `len` does not return `Some` (i.e., it is 'infinite'), you will not be able to use configuration options
	/// based on epochs.
	fn len(&self) -> Option<usize> {
		None
	}
}

/// A definitively-sized [`DataLoader`] created from any type that implements [`Iterator`].
///
/// To create an iterable data loader, use [`iterable_data_loader`].
pub struct IterableDataLoader<T, I, C: Fn(&T) -> Result<I>> {
	items: Box<[T]>,
	collator: C
}

impl<T, I, C: Fn(&T) -> Result<I>> DataLoader<I> for IterableDataLoader<T, I, C> {
	fn load(&mut self, idx: usize) -> Result<I> {
		let Some(item) = self.items.get(idx) else {
			panic!("tried to load batch {idx} from an `IterableDataLoader` with only {} batches", self.items.len());
		};
		(self.collator)(item)
	}

	fn len(&self) -> Option<usize> {
		Some(self.items.len())
	}
}

/// Creates a definitively-sized [`DataLoader`] from an [`Iterator`] and a corresponding collator function.
pub fn iterable_data_loader<T, I, C: Fn(&T) -> Result<I>>(iterable: impl Iterator<Item = T>, collator: C) -> IterableDataLoader<T, I, C> {
	IterableDataLoader {
		items: iterable.collect::<Vec<T>>().into_boxed_slice(),
		collator
	}
}

impl<I, F: FnMut(usize) -> Result<I>> DataLoader<I> for F {
	fn load(&mut self, idx: usize) -> Result<I> {
		(self)(idx)
	}

	fn len(&self) -> Option<usize> {
		None
	}
}
