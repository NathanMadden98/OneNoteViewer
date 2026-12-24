//! Small fixed-size thread pools for background image decoding and math
//! rendering.
//!
//! The renderer previously started one OS thread per image or equation. Only
//! on-screen content is requested, but a page of thumbnails at low zoom could
//! still start dozens of decoders at once, each allowed its full per-image
//! memory ceiling, so total memory had no overall bound. A pool caps both the
//! number of threads and the number of decodes in flight.
//!
//! A first-in, first-out queue has one risk the old design did not: after a
//! page change, the new page's work would wait behind every request still
//! queued for the old page. Jobs therefore carry a [`Generation`] token and are
//! skipped without doing any work once the canvas has moved on.

use std::panic::{self, AssertUnwindSafe};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc;
use std::sync::{Arc, Mutex, OnceLock};
use std::thread;

type Job = Box<dyn FnOnce() + Send>;

/// A canvas-owned counter plus the value it had when a job was queued.
///
/// The canvas increments the counter whenever cached results become invalid
/// (new scene, zoom, theme, or backend). A job whose snapshot no longer
/// matches is stale and is dropped before it starts.
#[derive(Clone)]
pub(crate) struct Generation {
    counter: Arc<AtomicU64>,
    expected: u64,
}

impl Generation {
    pub(crate) fn new(counter: &Arc<AtomicU64>) -> Self {
        Self {
            counter: Arc::clone(counter),
            expected: counter.load(Ordering::Relaxed),
        }
    }

    pub(crate) fn is_current(&self) -> bool {
        self.counter.load(Ordering::Relaxed) == self.expected
    }

    pub(crate) fn value(&self) -> u64 {
        self.expected
    }
}

pub(crate) struct WorkerPool {
    sender: Option<mpsc::Sender<Job>>,
}

impl WorkerPool {
    /// Start `threads` named workers sharing one job queue.
    ///
    /// If no worker thread can be created, jobs fall back to a dedicated
    /// thread each, which is the old behavior, so rendering still works.
    fn new(name: &str, threads: usize) -> Self {
        let (sender, receiver) = mpsc::channel::<Job>();
        let receiver = Arc::new(Mutex::new(receiver));
        let started = (0..threads.max(1))
            .filter(|index| {
                let receiver = Arc::clone(&receiver);
                thread::Builder::new()
                    .name(format!("{name}-{index}"))
                    .spawn(move || run_worker(&receiver))
                    .is_ok()
            })
            .count();
        Self {
            sender: (started > 0).then_some(sender),
        }
    }

    /// Queue `job`, skipping it if `generation` is stale when a worker picks
    /// it up.
    pub(crate) fn execute(&self, generation: Generation, job: impl FnOnce() + Send + 'static) {
        let job: Job = Box::new(move || {
            if generation.is_current() {
                job();
            }
        });
        let job = match &self.sender {
            Some(sender) => match sender.send(job) {
                Ok(()) => return,
                Err(mpsc::SendError(job)) => job,
            },
            None => job,
        };
        let _ignored = thread::Builder::new().spawn(job);
    }
}

fn run_worker(receiver: &Mutex<mpsc::Receiver<Job>>) {
    loop {
        // Hold the lock only while taking a job, not while running it.
        let job = match receiver.lock() {
            Ok(receiver) => receiver.recv(),
            Err(_) => return,
        };
        let Ok(job) = job else {
            return;
        };
        // A panicking decoder must not shrink the pool; the old one-thread-
        // per-job design lost only that job, and this keeps that property.
        let _ignored = panic::catch_unwind(AssertUnwindSafe(job));
    }
}

/// Workers for a pool: one per core, capped so background decoding never
/// starves the GTK thread or other applications.
fn pool_size(cap: usize) -> usize {
    thread::available_parallelism()
        .map_or(2, std::num::NonZeroUsize::get)
        .clamp(1, cap)
}

/// Image decoding pool (up to four workers).
pub(crate) fn images() -> &'static WorkerPool {
    static POOL: OnceLock<WorkerPool> = OnceLock::new();
    POOL.get_or_init(|| WorkerPool::new("onenote-image", pool_size(4)))
}

/// Math rendering pool (up to two workers). Kept separate so slow equation
/// layout cannot hold up image decoding.
pub(crate) fn math() -> &'static WorkerPool {
    static POOL: OnceLock<WorkerPool> = OnceLock::new();
    POOL.get_or_init(|| WorkerPool::new("onenote-math", pool_size(2)))
}

#[cfg(test)]
mod tests {
    use super::{Generation, WorkerPool};
    use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
    use std::sync::{mpsc, Arc, Barrier};
    use std::time::Duration;

    #[test]
    fn pool_bounds_concurrency() {
        let pool = WorkerPool::new("test-bound", 2);
        let counter = Arc::new(AtomicU64::new(0));
        let running = Arc::new(AtomicUsize::new(0));
        let peak = Arc::new(AtomicUsize::new(0));
        let (done, finished) = mpsc::channel();
        for _ in 0..12 {
            let (running, peak, done) = (Arc::clone(&running), Arc::clone(&peak), done.clone());
            pool.execute(Generation::new(&counter), move || {
                let now = running.fetch_add(1, Ordering::SeqCst) + 1;
                peak.fetch_max(now, Ordering::SeqCst);
                std::thread::sleep(Duration::from_millis(5));
                running.fetch_sub(1, Ordering::SeqCst);
                done.send(()).unwrap();
            });
        }
        for _ in 0..12 {
            finished.recv_timeout(Duration::from_secs(5)).unwrap();
        }
        assert!(peak.load(Ordering::SeqCst) <= 2);
    }

    #[test]
    fn stale_jobs_are_skipped_before_running() {
        let pool = WorkerPool::new("test-stale", 1);
        let counter = Arc::new(AtomicU64::new(0));
        // Block the only worker so the next job waits in the queue.
        let gate = Arc::new(Barrier::new(2));
        let worker_gate = Arc::clone(&gate);
        // The blocker uses its own counter: if it shared `counter`, the bump
        // below could make it stale before a worker picks it up, and it would
        // never reach the barrier.
        let blocker = Arc::new(AtomicU64::new(0));
        pool.execute(Generation::new(&blocker), move || {
            worker_gate.wait();
        });
        let ran = Arc::new(AtomicUsize::new(0));
        let stale_ran = Arc::clone(&ran);
        pool.execute(Generation::new(&counter), move || {
            stale_ran.fetch_add(1, Ordering::SeqCst);
        });
        // The page changes while the second job is still queued.
        counter.fetch_add(1, Ordering::SeqCst);
        let (done, finished) = mpsc::channel();
        pool.execute(Generation::new(&counter), move || done.send(()).unwrap());
        gate.wait();
        finished.recv_timeout(Duration::from_secs(5)).unwrap();
        assert_eq!(ran.load(Ordering::SeqCst), 0);
    }

    #[test]
    fn a_panicking_job_does_not_shrink_the_pool() {
        let pool = WorkerPool::new("test-panic", 1);
        let counter = Arc::new(AtomicU64::new(0));
        pool.execute(Generation::new(&counter), || panic!("decoder failure"));
        let (done, finished) = mpsc::channel();
        pool.execute(Generation::new(&counter), move || done.send(()).unwrap());
        finished.recv_timeout(Duration::from_secs(5)).unwrap();
    }
}
