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
    if HOLD.get() && witness.event == LAST.get() {
        return true;
    }
    QUERIES.set(QUERIES.get() + 1);
    false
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
    let input = src.upload(&[7; 32781]).unwrap();
    let marker = dst.alloc_zeroed(1, 256).unwrap();
    let domain = marker.alloc().domain();
    let _active = domain.scope().unwrap();
    let destination = Some(domain.holder().raw());
    assert_eq!(drv::ctx::get_current().unwrap(), destination);
    SOURCE.set(input.alloc().domain().stream());
    let (_out, mut completion, _) = dst.copy_between(&mut src, &input).unwrap();
    assert!(QUERIES.get() > 0, "pressure must query source events");
    assert_eq!(drv::ctx::get_current().unwrap(), destination);
    let frontier = domain.retirement().frontier_snapshot();
    let last = frontier.last().unwrap();
    assert_eq!(last.event, LAST.get());
    assert_eq!(last.ctx.raw(), input.alloc().domain().holder().raw());
    drop(input);

    // Keep the last witness pending even on hardware where DMA already finished.
    // Poll must return without retiring its chunk or reporting local success.
    HOLD.set(true);
    assert_eq!(completion.poll().unwrap(), None);
    assert!(domain.retirement().stats().pending_bytes > 0);
    assert_eq!(drv::ctx::get_current().unwrap(), destination);
    HOLD.set(false);
    let before = QUERIES.get();
    completion.wait().unwrap();
    assert!(QUERIES.get() > before);
    assert!(matches!(last.query().unwrap(), WitnessStatus::Done));
    assert_eq!(drv::ctx::get_current().unwrap(), destination);
    SOURCE.set(std::ptr::null_mut());
}

mod faults;

thread_local! {
    static FAIL_LAST: Cell<bool> = const { Cell::new(false) };
}

pub(in crate::retirement) fn inject_query_failure(
    witness: &Witness,
    result: std::result::Result<(), drv::DriverError>,
) -> std::result::Result<(), drv::DriverError> {
    if FAIL_LAST.get() && witness.event == LAST.get() {
        FAIL_LAST.set(false);
        return Err(drv::DriverError(sys::CUresult::CUDA_ERROR_LAUNCH_FAILED));
    }
    result
}
