use alloc::{boxed::Box, collections::VecDeque, sync::Arc};
use core::{
	fmt,
	sync::atomic::{AtomicBool, Ordering}
};
use std::thread::{self, Thread};

use crate::util::Mutex;

/// returns `true` if the run was started, `false` if not (e.g. future drop/terminated via RunOptions)
pub(crate) type DeferredStart = Box<dyn FnOnce() -> bool + Send>;

enum Ticket {
	Blocking(Arc<BlockingWaiter>),
	Deferred(DeferredStart)
}

struct BlockingWaiter {
	granted: AtomicBool,
	thread: Thread
}

impl BlockingWaiter {
	fn grant(&self) {
		self.granted.store(true, Ordering::Release);
		self.thread.unpark();
	}
}

#[derive(Default)]
struct QueueState {
	busy: bool,
	waiting: VecDeque<Ticket>
}

pub(crate) struct RunQueue {
	state: Mutex<QueueState>
}

impl Default for RunQueue {
	fn default() -> Self {
		Self {
			state: Mutex::new(QueueState::default())
		}
	}
}

impl fmt::Debug for RunQueue {
	fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
		let state = self.state.lock();
		f.debug_struct("RunQueue")
			.field("busy", &state.busy)
			.field("waiting", &state.waiting.len())
			.finish()
	}
}

impl RunQueue {
	pub(crate) fn acquire(&self) -> RunGuard<'_> {
		let waiter = {
			let mut state = self.state.lock();
			if !state.busy {
				state.busy = true;
				return RunGuard(self);
			}

			let waiter = Arc::new(BlockingWaiter {
				granted: AtomicBool::new(false),
				thread: thread::current()
			});
			state.waiting.push_back(Ticket::Blocking(Arc::clone(&waiter)));
			waiter
		};

		// `park` can apparently return spuriously (or because so,eone else unparked this thread)
		while !waiter.granted.load(Ordering::Acquire) {
			thread::park();
		}

		RunGuard(self)
	}

	pub(crate) fn admit_or_defer(&self, deferred: impl FnOnce() -> DeferredStart) -> bool {
		let mut state = self.state.lock();
		if !state.busy {
			state.busy = true;
			return true;
		}
		state.waiting.push_back(Ticket::Deferred(deferred()));
		false
	}

	pub(crate) fn release(&self) {
		loop {
			let ticket = {
				let mut state = self.state.lock();
				debug_assert!(state.busy);
				match state.waiting.pop_front() {
					Some(ticket) => ticket,
					None => {
						state.busy = false;
						return;
					}
				}
			};

			match ticket {
				Ticket::Blocking(waiter) => {
					waiter.grant();
					return;
				}
				Ticket::Deferred(start) => {
					if start() {
						return;
					}
				}
			}
		}
	}
}

#[must_use]
pub(crate) struct RunGuard<'q>(&'q RunQueue);

impl Drop for RunGuard<'_> {
	fn drop(&mut self) {
		self.0.release();
	}
}

#[cfg(test)]
mod tests {
	use alloc::{boxed::Box, sync::Arc, vec::Vec};
	use core::{
		sync::atomic::{AtomicUsize, Ordering},
		time::Duration
	};
	use std::{sync::mpsc, thread};

	use super::RunQueue;
	use crate::util::Mutex;

	#[test]
	fn test_blocking_exclusive() {
		let queue = Arc::new(RunQueue::default());
		let active = Arc::new(AtomicUsize::new(0));
		let max_active = Arc::new(AtomicUsize::new(0));
		let threads: Vec<_> = (0..8)
			.map(|_| {
				let (queue, active, max_active) = (Arc::clone(&queue), Arc::clone(&active), Arc::clone(&max_active));
				thread::spawn(move || {
					for _ in 0..50 {
						let _guard = queue.acquire();
						let now = active.fetch_add(1, Ordering::SeqCst) + 1;
						max_active.fetch_max(now, Ordering::SeqCst);
						thread::yield_now();
						active.fetch_sub(1, Ordering::SeqCst);
					}
				})
			})
			.collect();
		for t in threads {
			t.join().expect("");
		}
		assert_eq!(max_active.load(Ordering::SeqCst), 1);
		assert!(!queue.state.lock().busy);
	}

	#[test]
	fn test_ticket_ordering() {
		let queue = Arc::new(RunQueue::default());
		let order = Arc::new(Mutex::new(Vec::new()));

		assert!(queue.admit_or_defer(|| unreachable!()));

		let (started_tx, started_rx) = mpsc::channel();
		{
			let order = Arc::clone(&order);
			assert!(!queue.admit_or_defer(move || {
				Box::new(move || {
					order.lock().push("defer 1");
					started_tx.send(()).expect("");
					true
				})
			}));
		}

		let blocking = {
			let (queue, order) = (Arc::clone(&queue), Arc::clone(&order));
			thread::spawn(move || {
				let _guard = queue.acquire();
				order.lock().push("blocking");
			})
		};
		while queue.state.lock().waiting.len() < 2 {
			thread::yield_now();
		}

		assert!(!queue.admit_or_defer(|| Box::new(|| false)));
		{
			let order = Arc::clone(&order);
			assert!(!queue.admit_or_defer(move || {
				Box::new(move || {
					order.lock().push("defer 2");
					true
				})
			}));
		}

		queue.release();
		started_rx.recv_timeout(Duration::from_secs(5)).expect("");
		thread::sleep(Duration::from_millis(20));
		assert_eq!(*order.lock(), ["defer 1"]);
		queue.release();

		blocking.join().expect("");
		while order.lock().len() < 3 {
			thread::yield_now();
		}
		assert_eq!(*order.lock(), ["defer 1", "blocking", "defer 2"]);
		queue.release();
		assert!(!queue.state.lock().busy);
	}
}
