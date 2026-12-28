//! Real asynchronous failures, isolated in a child process.
//!
//! A sticky CUDA context error poisons the whole process, so the test re-invokes
//! its own binary and performs the faulting work there. The child has an external
//! deadline from the supervising test runner.

#![cfg(feature = "gpu-tests")]

use t4a_cuda_runtime::{CompileRequest, Config, LaunchConfig, Runtime};

#[test]
fn device_trap_is_reported_and_contained() {
    if std::env::var("T4A_FAULT_CHILD").is_ok() {
        child_fault();
        return;
    }
    let executable = std::env::current_exe().expect("test binary path");
    let mut child = std::process::Command::new(executable)
        .args([
            "--exact",
            "device_trap_is_reported_and_contained",
            "--nocapture",
        ])
        .env("T4A_FAULT_CHILD", "1")
        .spawn()
        .expect("spawn child");
    // A poisoned context can wedge the child; keep an explicit deadline so the
    // parent reports a failure instead of waiting forever.
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(120);
    loop {
        if let Some(status) = child.try_wait().expect("wait for child") {
            assert!(status.success(), "the isolated fault run failed: {status}");
            return;
        }
        if std::time::Instant::now() > deadline {
            let _ = child.kill();
            let _ = child.wait();
            panic!("the isolated fault run exceeded its 120 s deadline");
        }
        std::thread::sleep(std::time::Duration::from_millis(200));
    }
}

fn child_fault() {
    let mut runtime = Runtime::open(0, Config::default()).expect("device 0");
    // Drivers can reject a bogus memset pointer synchronously, before the
    // stream sees any work. A device trap faults during kernel execution.
    let request = CompileRequest::new(
        "fault",
        r#"extern "C" __global__ void fault() { __trap(); }"#,
    );
    let artifact = runtime.compile(&request).unwrap();
    let function = runtime.bind(&artifact, "fault").unwrap();
    // SAFETY: this parameterless kernel accesses no memory. Its intentional
    // device exception is confined to the isolated child process.
    unsafe {
        runtime
            .launch(&function, LaunchConfig::new(1, 1), &[])
            .expect("enqueue fault kernel");
    }
    let observed = runtime.synchronize();
    assert!(
        observed.is_err(),
        "synchronize must report the asynchronous fault"
    );
    // A poisoned runtime refuses further admissions.
    assert!(runtime.upload(&[1u8, 2, 3]).is_err());
}
