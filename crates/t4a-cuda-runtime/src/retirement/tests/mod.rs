use super::*;

fn limits() -> Limits {
    Limits {
        pending_bytes: 64,
        pending_records: 4,
        idle_pinned_bytes: 0,
        max_chunk_bytes: 32,
    }
}

#[test]
fn oversized_indivisible_request_is_refused_before_admission() {
    let retirement = Retirement::new(limits());
    match capacity(&retirement, 65, 1) {
        Err(Error::Backpressure { bytes: 65 }) => {}
        other => panic!("expected Backpressure, got {other:?}"),
    }
}

#[test]
fn record_budget_is_enforced() {
    let retirement = Retirement::new(limits());
    assert!(capacity(&retirement, 0, 5).is_err());
    assert!(capacity(&retirement, 0, 4).is_ok());
}

#[test]
fn an_admission_that_may_not_seal_reports_backpressure() {
    let retirement = Retirement::new(limits());
    retirement
        .during_admission(|admission| {
            // Fill the open batch; it holds leases that are not an epoch yet.
            admission.add_keepalive(std::ptr::null_mut(), Box::new(1u8), 64, false)?;
            // A raw scope may not seal its batch to make room, so the second
            // resource must be refused instead of released early.
            match admission.add_keepalive(std::ptr::null_mut(), Box::new(2u8), 1, false) {
                Err(Error::Backpressure { bytes: 1 }) => Ok(()),
                other => panic!("expected Backpressure, got {:?}", other.err()),
            }
        })
        .unwrap();
}

#[test]
fn empty_retirement_reports_zero() {
    let retirement = Retirement::new(limits());
    let stats = retirement.stats();
    assert_eq!(stats.pending_bytes, 0);
    assert_eq!(stats.pending_records, 0);
    assert_eq!(stats.idle_chunks, 0);
    assert_eq!(stats.abandoned_chunks, 0);
    assert!(retirement.broken().is_none());
}

#[test]
fn broken_state_blocks_admission() {
    let retirement = Retirement::new(limits());
    retirement.mark_broken("driver fault");
    match capacity(&retirement, 1, 1) {
        Err(Error::Broken { detail }) => assert_eq!(detail, "driver fault"),
        other => panic!("expected Broken, got {other:?}"),
    }
}

/// Reserve capacity through the admission view, as the runtime does.
fn capacity(retirement: &Retirement, bytes: usize, records: usize) -> Result<()> {
    retirement.during_admission(|admission| {
        admission.ensure_capacity(std::ptr::null_mut(), bytes, records)
    })
}

#[cfg(feature = "multi-gpu-tests")]
pub(super) mod multi;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Status {
    Ready,
    NotReady,
    Error,
}

impl Status {
    pub(super) fn query(self) -> std::result::Result<bool, String> {
        match self {
            Self::Ready => Ok(true),
            Self::NotReady => Ok(false),
            Self::Error => Err("injected query failure".into()),
        }
    }
}

type Allocation = (usize, usize);

#[derive(Default)]
struct RecordingAllocator {
    allocations: Vec<Allocation>,
    frees: Arc<Mutex<Vec<Allocation>>>,
}

pub(super) struct RecordingAllocation {
    data: Vec<u8>,
    frees: Arc<Mutex<Vec<Allocation>>>,
}

impl Drop for RecordingAllocation {
    fn drop(&mut self) {
        self.frees
            .lock()
            .unwrap()
            .push((self.data.as_ptr() as usize, self.data.len()));
    }
}

impl RecordingAllocator {
    fn alloc(&mut self, bytes: &[u8]) -> PinnedChunk {
        let mut data = bytes.to_vec();
        let ptr = data.as_mut_ptr();
        let len = data.len();
        self.allocations.push((ptr as usize, len));
        PinnedChunk {
            ptr,
            len,
            holder: ContextHolder::stub_for_test(),
            recording: Some(RecordingAllocation {
                data,
                frees: self.frees.clone(),
            }),
        }
    }

    fn assert_freed(&self, indices: &[usize]) {
        let mut expected: Vec<_> = indices.iter().map(|&i| self.allocations[i]).collect();
        let mut actual = self.frees.lock().unwrap().clone();
        expected.sort_unstable();
        actual.sort_unstable();
        assert_eq!(actual, expected);
    }
}

fn staging() -> Retirement {
    Retirement::new(Limits {
        pending_records: 5,
        idle_pinned_bytes: 32,
        ..limits()
    })
}

fn enqueue(
    retirement: &Retirement,
    status: Status,
    chunk: PinnedChunk,
    download: Option<DownloadTarget>,
) {
    let mut state = retirement.lock();
    let bytes = chunk.len();
    state.pending_bytes += bytes;
    state.epochs.push_back(Epoch {
        event: Event::Stub(status),
        leases: vec![Lease::Chunk { chunk, download }],
        witnesses: vec![],
        bytes,
    });
}

fn witness(status: Status) -> Arc<Witness> {
    let mut witness = Witness::new(
        &ContextHolder::stub_for_test(),
        ptr::null_mut(),
        "stub",
        vec![],
    );
    Arc::get_mut(&mut witness).unwrap().event = Event::Stub(status);
    witness
}

#[test]
fn free_idle_staging_releases_idle_chunks_once() {
    let retirement = staging();
    let mut allocator = RecordingAllocator::default();
    for bytes in [&[0; 3][..], &[0; 5], &[0; 11]] {
        retirement.recycle_chunk(allocator.alloc(bytes));
    }
    assert_eq!(
        retirement.free_idle_staging().unwrap(),
        StagingRelease {
            freed_bytes: 19,
            freed_chunks: 3,
            ..StagingRelease::default()
        }
    );
    allocator.assert_freed(&[0, 1, 2]);
    assert_eq!(retirement.stats().idle_pinned_bytes, 0);
    assert_eq!(retirement.stats().idle_chunks, 0);
    assert_eq!(
        retirement.free_idle_staging().unwrap(),
        StagingRelease::default()
    );
    allocator.assert_freed(&[0, 1, 2]);
}

#[test]
fn free_idle_staging_settles_past_pending_work_and_copies_downloads() {
    let retirement = staging();
    let mut allocator = RecordingAllocator::default();
    retirement.recycle_chunk(allocator.alloc(&[0; 32]));
    enqueue(
        &retirement,
        Status::NotReady,
        allocator.alloc(&[1; 7]),
        None,
    );
    {
        let mut state = retirement.lock();
        state.pending_bytes += 9;
        state.epochs.push_back(Epoch {
            event: Event::Stub(Status::NotReady),
            leases: vec![Lease::Keepalive(Box::new([0u8; 9]))],
            witnesses: vec![],
            bytes: 9,
        });
    }
    let slot = DownloadSlot::new(4);
    enqueue(
        &retirement,
        Status::Ready,
        allocator.alloc(&[9, 8, 7, 6, 5]),
        Some(download_target(&slot, 0, 4)),
    );
    enqueue(&retirement, Status::Ready, allocator.alloc(&[2; 6]), None);
    retirement.lock().frontiers.push(witness(Status::Ready));

    assert_eq!(
        retirement.free_idle_staging().unwrap(),
        StagingRelease {
            freed_bytes: 43,
            freed_chunks: 3,
            remaining_bytes: 7,
            remaining_chunks: 1,
        }
    );
    allocator.assert_freed(&[0, 2, 3]);
    let stats = retirement.stats();
    assert_eq!(
        (stats.pending_bytes, stats.epochs, stats.frontiers),
        (16, 2, 0)
    );
    assert_eq!((stats.idle_pinned_bytes, stats.idle_chunks), (0, 0));
    {
        let state = slot.state.lock().unwrap();
        assert_eq!(state.done, state.data.len());
        // SAFETY: the completed download filled the entire slot.
        let data: Vec<_> = state
            .data
            .iter()
            .map(|byte| unsafe { byte.assume_init() })
            .collect();
        assert_eq!(data, [9, 8, 7, 6]);
    }

    for epoch in &mut retirement.lock().epochs {
        epoch.event = Event::Stub(Status::Ready);
    }
    assert_eq!(
        retirement.free_idle_staging().unwrap(),
        StagingRelease {
            freed_bytes: 7,
            freed_chunks: 1,
            ..StagingRelease::default()
        }
    );
    allocator.assert_freed(&[0, 1, 2, 3]);
    assert!(retirement.is_drained());
}

#[test]
fn free_idle_staging_keeps_a_chunk_with_a_pending_witness() {
    let retirement = staging();
    let mut allocator = RecordingAllocator::default();
    enqueue(&retirement, Status::Ready, allocator.alloc(&[1; 8]), None);
    let upstream = witness(Status::NotReady);
    retirement.lock().epochs[0].witnesses.push(upstream.clone());
    retirement.lock().frontiers.push(upstream);
    assert_eq!(
        retirement.free_idle_staging().unwrap(),
        StagingRelease {
            remaining_bytes: 8,
            remaining_chunks: 1,
            ..StagingRelease::default()
        }
    );
    allocator.assert_freed(&[]);
    assert_eq!(retirement.stats().frontiers, 1);
}

#[test]
fn free_idle_staging_preserves_idle_on_broken_domain() {
    let retirement = staging();
    let mut allocator = RecordingAllocator::default();
    retirement.recycle_chunk(allocator.alloc(&[0; 12]));
    retirement.mark_broken("prior fault");
    assert!(
        matches!(retirement.free_idle_staging(), Err(Error::Broken { detail }) if detail == "prior fault")
    );
    allocator.assert_freed(&[]);
    let stats = retirement.stats();
    assert_eq!((stats.idle_pinned_bytes, stats.idle_chunks), (12, 1));
}

#[test]
fn free_idle_staging_retains_every_chunk_on_query_failure() {
    let retirement = staging();
    let mut allocator = RecordingAllocator::default();
    retirement.recycle_chunk(allocator.alloc(&[0; 32]));
    enqueue(
        &retirement,
        Status::NotReady,
        allocator.alloc(&[0; 4]),
        None,
    );
    enqueue(&retirement, Status::Ready, allocator.alloc(&[1; 8]), None);
    enqueue(&retirement, Status::Error, allocator.alloc(&[2; 16]), None);
    assert!(matches!(
        retirement.free_idle_staging(),
        Err(Error::Async { .. })
    ));
    assert!(retirement
        .broken()
        .unwrap()
        .contains("injected query failure"));
    let stats = retirement.stats();
    assert_eq!((stats.idle_pinned_bytes, stats.idle_chunks), (40, 2));
    assert_eq!((stats.pending_bytes, stats.epochs), (20, 2));
    assert_eq!(
        retirement.lock().epochs[0].event,
        Event::Stub(Status::NotReady)
    );
    assert!(matches!(
        retirement.free_idle_staging(),
        Err(Error::Broken { .. })
    ));
    allocator.assert_freed(&[]);
}

#[test]
fn free_idle_staging_retains_settled_chunks_on_frontier_failure() {
    let retirement = staging();
    let mut allocator = RecordingAllocator::default();
    enqueue(&retirement, Status::Ready, allocator.alloc(&[0; 12]), None);
    retirement.lock().frontiers.push(witness(Status::Error));
    assert!(matches!(
        retirement.free_idle_staging(),
        Err(Error::Async { .. })
    ));
    assert!(retirement.broken().is_some());
    allocator.assert_freed(&[]);
    let stats = retirement.stats();
    assert_eq!((stats.idle_pinned_bytes, stats.idle_chunks), (12, 1));
    assert_eq!(stats.frontiers, 1);
}
