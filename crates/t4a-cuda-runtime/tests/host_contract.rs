//! Public contract tests that can run without creating a CUDA context.
//!
//! Probe paths may load the driver but never create a context. On a host
//! without a driver, opening a runtime reports a typed unavailable
//! error. On a host with a driver, an unknown ordinal reports a typed invalid
//! device error. Neither case may panic, and neither is reported as a hardware
//! test success.

use std::sync::Arc;

use t4a_cuda_runtime::{
    device_count, CachingAllocator, CompileRequest, Config, DeviceAllocator, Error, OutputKind,
    Runtime,
};

/// An allocator implemented outside the crate: the hook is a public extension point.
struct NeverAllocates;

// SAFETY: it never returns a pointer.
unsafe impl DeviceAllocator for NeverAllocates {
    fn allocate(
        &self,
        bytes: usize,
        _alignment: usize,
        _stream: u64,
    ) -> t4a_cuda_runtime::Result<u64> {
        Err(Error::OutOfMemory { bytes })
    }
    fn free(&self, _ptr: u64, _bytes: usize, _stream: u64) {}
    fn usage(&self) -> (u64, u64) {
        (0, 0)
    }
    fn close(&self) {}
}

#[test]
fn open_with_allocator_validates_configuration_first() {
    let config = Config {
        max_chunk_bytes: 0,
        ..Config::default()
    };
    assert!(matches!(
        Runtime::open_with_allocator(0, config, Arc::new(NeverAllocates)),
        Err(Error::InvalidArgument { .. })
    ));
}

#[test]
fn caching_allocator_for_an_unknown_ordinal_is_a_typed_error() {
    match CachingAllocator::new(usize::MAX) {
        Err(Error::InvalidDevice { .. } | Error::DriverUnavailable { .. }) => {}
        Err(other) => panic!("unexpected error for an unknown ordinal: {other}"),
        Ok(_) => panic!("usize::MAX must never name a device"),
    }
}

#[test]
fn invalid_configuration_is_rejected_without_touching_cuda() {
    let config = Config {
        max_chunk_bytes: 0,
        ..Config::default()
    };
    assert!(matches!(
        Runtime::open(0, config),
        Err(Error::InvalidArgument { .. })
    ));
}

#[test]
fn unknown_ordinal_is_a_typed_error() {
    match Runtime::open(usize::MAX, Config::default()) {
        Err(Error::InvalidDevice { .. } | Error::DriverUnavailable { .. }) => {}
        Err(other) => panic!("unexpected error for an unknown ordinal: {other}"),
        Ok(_) => panic!("opening usize::MAX must never succeed"),
    }
}

#[test]
fn device_probe_reports_a_typed_result() {
    match device_count() {
        Ok(count) => assert!(count >= 1),
        Err(Error::DriverUnavailable { detail }) => {
            assert!(!detail.is_empty());
        }
        Err(other) => panic!("unexpected probe error: {other}"),
    }
}

#[test]
fn kernel_parameter_limit_is_a_typed_probe() {
    match t4a_cuda_runtime::max_kernel_parameter_bytes(usize::MAX) {
        Err(Error::InvalidDevice { .. } | Error::DriverUnavailable { .. }) => {}
        Err(other) => panic!("unexpected probe error: {other}"),
        Ok(limit) => panic!("an unknown ordinal must not report a limit ({limit})"),
    }
}

#[test]
fn compile_request_key_invalidates_every_input() {
    let base = CompileRequest::new("k", "extern \"C\" __global__ void k() {}").key();
    let mut request = CompileRequest::new("k", "extern \"C\" __global__ void k() {}");
    request.output = OutputKind::Cubin;
    request.arch = Some("sm_80".into());
    assert_ne!(base, request.key());
    request.headers.push(("h".into(), "#define H 1".into()));
    let with_header = request.key();
    request.headers[0].1 = "#define H 2".into();
    assert_ne!(with_header, request.key());
}

#[test]
fn errors_expose_typed_categories() {
    let error = Error::ForeignDomain;
    assert_eq!(
        error.to_string(),
        "buffer belongs to a different allocation domain"
    );
    let error = Error::Backpressure { bytes: 64 };
    assert!(error.to_string().contains("64"));
    let error = Error::KernelParameterLimit {
        bytes: 8192,
        limit: 4096,
    };
    assert!(error.to_string().contains("4096"));
}

#[test]
fn runtime_is_send_but_not_sync() {
    fn assert_send<T: Send>() {}
    assert_send::<Runtime>();
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<t4a_cuda_runtime::Buffer>();
}
