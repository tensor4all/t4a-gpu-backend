# Changelog

All notable changes to `t4a-cuda-runtime` are documented in this file.

## Unreleased

### Added

- Read-only imported device buffers through `Runtime::import_foreign`, with `ForeignOwner`, opaque `ReadyOn` (`synchronized`, `unsafe from_raw_stream`, `unsafe from_raw_event`), `ForeignImportError`, `ForeignImportRejected<O>`, `ForeignAllocation` and the allocation-wide `ForeignBorrowRecord`.
- `Runtime::import_foreign` requires the **entire** span `ptr..ptr + bytes` to be initialized by producer writes ordered before the selected readiness point (not a prefix or partially written span), because every runtime read path (launch arguments, download, raw scope) may read the whole declared span; writes into the imported span through raw pointers or kernel arguments are forbidden for the lifetime of the import.
- Pooled-pointer validation for stream-ordered allocations with a null pointer context (`MEMPOOL_HANDLE` + `cuMemPoolGetAccess == PROT_READWRITE`), plus span, alignment, device, memory-type and primary-context checks.
- `Stats::foreign_live` / `Stats::foreign_live_bytes`, `Buffer::is_foreign` / `is_read_only` / `is_unique` / `foreign_allocation`, and checked `RawScope::register_write` / `RawScope::device_ptr_write` refusing imported storage with `Error::ReadOnlyStorage`.
- Foreign owners retire through a runtime-stream event and host-side drain outside locks, with fail-closed quarantine and no pool/`DeviceAllocator` free path.
- Raw scopes retain declared and dynamically registered allocation handles through closure exit (including unwind), so dropping an imported buffer handle inside the closure cannot release its owner before later work on the scope stream. The unwind path is proven by `raw::tests::dynamically_registered_foreign_buffer_is_retained_through_closure_unwind`.
- Foreign retirement batch cleanup is unwind-safe: a panicking `ForeignOwner::release` is re-raised after the remaining completed entries have run their callbacks and returned their pending slots and borrow records (`foreign::tests::panicking_owner_callback_does_not_strand_the_rest_of_the_batch`). `Domain::drop` proves completion before any foreign drain, quarantines unproven records, and catches panicking release callbacks so none escapes `Drop` (`foreign::tests::domain_drop_contains_panicking_release_and_returns_remaining_accounting`).
- Post-panic contract for `ForeignAllocation`: if `owner.release` panics, `released()` stays `false` permanently while `outstanding()` (borrow accounting) is already returned and a later finish is a no-op; `ForeignImportError::Backpressure` is documented as a soft admission bound because capacity checking and reservation are separate lock acquisitions and live imports count against the limit.
- Readiness submission is the foreign-import commit point: validation/capacity/domain-health admission resolves before the wait, and a later state change cannot return the owner after the wait is enqueued.

## 0.1.2

### Added

- `RawScope::alloc_uninit(bytes, alignment) -> Result<UninitBuffer>` to allocate uninitialised device memory inside an open raw scope without enqueueing a zero fill (`Stats::retirement.zero_fills` is not incremented).
- `RawScope::register_uninit(&UninitBuffer) -> Result<u64>` to register an uninitialised buffer with an open raw scope using the same domain check as `RawScope::register`.
