//! Keep sticky errors and deliberately unretired staging in separate processes.
use super::*;
use crate::{CompileRequest, CopyRoute, LaunchConfig};
use std::time::{Duration, Instant};

#[test]
fn staged_copy_faults() {
    const CASE: &str = "T4A_STAGED_FAULT_CHILD";
    // A zero exit (e.g. a filter matching no tests) is not evidence.
    const PASSED: i32 = 42;
    if let Ok(case) = std::env::var(CASE) {
        match case.as_str() {
            "partial" => partial(),
            "chain" => chain(),
            "confirmed" => confirmed(),
            _ => panic!("unknown fault case"),
        }
        std::process::exit(PASSED);
    }
    for case in ["partial", "chain", "confirmed"] {
        let mut child = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                std::thread::current().name().unwrap(),
                "--nocapture",
            ])
            .env(CASE, case)
            .spawn()
            .unwrap();
        let deadline = Instant::now() + Duration::from_secs(60);
        loop {
            if let Some(status) = child.try_wait().unwrap() {
                assert_eq!(status.code(), Some(PASSED), "{case}: {status}");
                break;
            }
            if Instant::now() >= deadline {
                let _ = child.kill();
                let _ = child.wait();
                panic!("{case} exceeded 60 s");
            }
            std::thread::sleep(Duration::from_millis(50));
        }
    }
}

fn assert_source_failure(error: Error) {
    assert!(
        matches!(&error, Error::Async { detail } if detail.contains("staged source chunk") && detail.contains("LAUNCH_FAILED")),
        "{error:?}"
    );
    assert!(!FAIL_LAST.get());
}

fn partial() {
    let mut a = Runtime::open(0, Config::default()).unwrap();
    let mut b = Runtime::open(
        1,
        Config {
            max_chunk_bytes: 4096,
            pending_host_budget: 8192,
            ..Config::default()
        },
    )
    .unwrap();
    let input = a.upload(&[7; 12288]).unwrap();
    SOURCE.set(input.alloc().domain().stream());
    // The third admission forces observation of the first two chunks.
    // Fail the second source witness once, then exercise its cached error.
    FAIL_LAST.set(true);
    let result = b.copy_between(&mut a, &input);
    assert_source_failure(result.err().expect("no partial buffer"));
    let stats = b.stats().retirement;
    assert_eq!(stats.epochs as u64 + stats.reclaimed_epochs, 2);
    assert_source_failure(b.observe().unwrap_err());
    let retained = b.stats().retirement;
    assert!(retained.pending_bytes >= 4096);
    assert!(retained.reclaimed_epochs <= 1);
    assert_eq!(retained.idle_chunks as u64, retained.reclaimed_epochs);
    assert!(b.upload(&[1]).is_err());
}

fn chain() {
    let mut a = Runtime::open(0, Config::default()).unwrap();
    let mut b = Runtime::open(1, Config::default()).unwrap();
    let mut c = Runtime::open(0, Config::default()).unwrap();
    let input = a.upload(&[7; 4096]).unwrap();
    SOURCE.set(input.alloc().domain().stream());
    let (second, ab, first_route) = b.copy_between(&mut a, &input).unwrap();
    let (third, mut bc, second_route) = c.copy_between(&mut b, &second).unwrap();
    assert_eq!(
        (first_route, second_route),
        (CopyRoute::Staged, CopyRoute::Staged)
    );
    drop((input, second, ab));
    // A and C share a primary context. Target only A's event so a local
    // exception in C cannot masquerade as transitive propagation.
    FAIL_LAST.set(true);
    assert_source_failure(bc.wait().unwrap_err());
    assert!(c.download(&third).is_err());
}

fn confirmed() {
    let mut a = Runtime::open(0, Config::default()).unwrap();
    let mut b = Runtime::open(1, Config::default()).unwrap();
    let input = a.upload(&[7; 4096]).unwrap();
    let (out, mut done, route) = b.copy_between(&mut a, &input).unwrap();
    assert_eq!(route, CopyRoute::Staged);
    let frontier = out.alloc().domain().retirement().frontier_snapshot();
    let witness = frontier.last().unwrap();
    done.wait().unwrap();
    // A sticky trap may also prevent new CUDA submissions on B. Validate
    // bytes now and re-observe the original completion after the trap.
    assert_eq!(b.download(&out).unwrap().wait().unwrap(), [7; 4096]);
    let artifact = a
        .compile(&CompileRequest::new(
            "trap",
            r#"extern "C" __global__ void fault() { __trap(); }"#,
        ))
        .unwrap();
    let function = a.bind(&artifact, "fault").unwrap();
    // SAFETY: no arguments or memory accesses. The child owns the poisoned context.
    unsafe {
        a.launch(&function, LaunchConfig::new(1, 1), &[]).unwrap();
    }
    assert!(a.synchronize().is_err());
    assert!(matches!(witness.query().unwrap(), WitnessStatus::Done));
    assert_eq!(done.poll().unwrap(), Some(()));
}
