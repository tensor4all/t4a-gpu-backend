# Changelog

All notable changes to `t4a-cuda-runtime` are documented in this file.

## Unreleased

### Added

- Read-only imported device buffers through `Runtime::import_foreign`, with `ForeignOwner`, opaque `ReadyOn` (`synchronized`, `unsafe from_raw_stream`, `unsafe from_raw_event`), `ForeignImportError`, `ForeignImportRejected<O>`, `ForeignAllocation` and the allocation-wide `ForeignBorrowRecord`.
- Pooled-pointer validation for stream-ordered allocations with a null pointer context (`MEMPOOL_HANDLE` + `cuMemPoolGetAccess == PROT_READWRITE`), plus span, alignment, device, memory-type and primary-context checks.
- `Stats::foreign_live` / `Stats::foreign_live_bytes`, `Buffer::is_foreign` / `is_read_only` / `is_unique` / `foreign_allocation`, and checked `RawScope::register_write` / `RawScope::device_ptr_write` refusing imported storage with `Error::ReadOnlyStorage`.
- Foreign owners retire through a runtime-stream event and host-side drain outside locks, with fail-closed quarantine and no pool/`DeviceAllocator` free path.
- Raw scopes retain declared and dynamically registered allocation handles through closure exit (including unwind), so dropping an imported buffer handle inside the closure cannot release its owner before later work on the scope stream.
- Foreign retirement batch cleanup is unwind-safe: a panicking `ForeignOwner::release` is re-raised after the remaining completed entries have run their callbacks and returned their pending slots and borrow records.
- Readiness submission is the foreign-import commit point: validation/capacity/domain-health admission resolves before the wait, and a later state change cannot return the owner after the wait is enqueued.

## 0.1.2

### Added

- `RawScope::alloc_uninit(bytes, alignment) -> Result<UninitBuffer>` to allocate uninitialised device memory inside an open raw scope without enqueueing a zero fill (`Stats::retirement.zero_fills` is not incremented).
- `RawScope::register_uninit(&UninitBuffer) -> Result<u64>` to register an uninitialised buffer with an open raw scope using the same domain check as `RawScope::register`.
