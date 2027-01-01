//! Thread-local probes at the event record and query boundaries.
use super::*;
use crate::{Config, Runtime};
use std::cell::Cell;

thread_local! {
    static SOURCE: Cell<sys::CUstream> = const { Cell::new(std::ptr::null_mut()) };
    static LAST: Cell<sys::CUevent> = const { Cell::new(std::ptr::null_mut()) };
    static HOLD: Cell<bool> = const { Cell::new(false) };
    static QUERIES: Cell<usize> = const { Cell::new(0) };
}

pub(in crate::retirement) fn recorded(stream: sys::CUstream, event: sys::CUevent) {
    if stream == SOURCE.get() {
        LAST.set(event);
    }
}

pub(in crate::retirement) fn hold_query(witness: &Witness) -> bool {
    if SOURCE.get().is_null() {
        return false;
    }
    assert_eq!(drv::ctx::get_current().unwrap(), Some(witness.ctx.raw()));
    if HOLD.get() && witness.event == Event::Cuda(LAST.get()) {
        return true;
    }
    QUERIES.set(QUERIES.get() + 1);
    false
}

struct ResetProbes;

impl Drop for ResetProbes {
    fn drop(&mut self) {
        HOLD.set(false);
        SOURCE.set(ptr::null_mut());
        LAST.set(ptr::null_mut());
        QUERIES.set(0);
    }
}

#[test]
fn foreign_witness_under_pressure() {
    let config = Config {
        max_chunk_bytes: 4096,
        pending_host_budget: 8192,
        ..Config::default()
    };
    let mut src = Runtime::open(0, config.clone()).unwrap();
    let mut dst = Runtime::open(1, config).unwrap();
    let payload: Vec<_> = (0..32781).map(|i| (i % 241) as u8).collect();
    let input = src.upload(&payload).unwrap();
    let marker = dst.alloc_zeroed(1, 256).unwrap();
    let domain = marker.alloc().domain();
    let _active = domain.scope().unwrap();
    let destination = Some(domain.holder().raw());
    assert_eq!(drv::ctx::get_current().unwrap(), destination);
    let _reset = ResetProbes;
    SOURCE.set(input.alloc().domain().stream());
    let (out, mut completion, _) = dst.copy_between(&mut src, &input).unwrap();
    assert!(QUERIES.get() > 0, "pressure must query source events");
    assert_eq!(drv::ctx::get_current().unwrap(), destination);
    let frontier = domain.retirement().frontier_snapshot();
    let last = frontier.last().unwrap();
    assert_eq!(last.event, Event::Cuda(LAST.get()));
    assert_eq!(last.ctx.raw(), input.alloc().domain().holder().raw());
    drop(input);

    // Keep the last witness pending even on hardware where DMA already finished.
    // Poll must return without retiring its chunk or reporting local success.
    HOLD.set(true);
    assert_eq!(completion.poll().unwrap(), None);
    assert!(domain.retirement().stats().pending_bytes > 0);
    assert_eq!(drv::ctx::get_current().unwrap(), destination);
    let held = dst.free_idle_staging().unwrap();
    assert!(held.freed_bytes > 0 && held.freed_chunks > 0);
    assert!(held.remaining_bytes > 0 && held.remaining_chunks > 0);
    assert_eq!(drv::ctx::get_current().unwrap(), destination);
    HOLD.set(false);
    let before = QUERIES.get();
    completion.wait().unwrap();
    assert!(QUERIES.get() > before);
    assert!(matches!(last.query().unwrap(), WitnessStatus::Done));
    assert_eq!(drv::ctx::get_current().unwrap(), destination);
    let released = dst.free_idle_staging().unwrap();
    assert!(released.freed_bytes >= held.remaining_bytes);
    assert!(released.freed_chunks >= held.remaining_chunks);
    assert_eq!(
        (released.remaining_bytes, released.remaining_chunks),
        (0, 0)
    );
    let stats = dst.stats();
    assert_eq!(
        (stats.idle_pinned_bytes, stats.retirement.idle_chunks),
        (0, 0)
    );
    assert_eq!(dst.download(&out).unwrap().wait().unwrap(), payload);
}

mod faults;

thread_local! {
    static FAIL_LAST: Cell<bool> = const { Cell::new(false) };
}

pub(in crate::retirement) fn inject_query_failure(
    witness: &Witness,
    result: std::result::Result<bool, String>,
) -> std::result::Result<bool, String> {
    if FAIL_LAST.get() && witness.event == Event::Cuda(LAST.get()) {
        FAIL_LAST.set(false);
        return Err(drv::DriverError(sys::CUresult::CUDA_ERROR_LAUNCH_FAILED).to_string());
    }
    result
}
