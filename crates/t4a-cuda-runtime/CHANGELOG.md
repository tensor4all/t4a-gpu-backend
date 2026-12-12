# Changelog

All notable changes to `t4a-cuda-runtime` are documented in this file.

## 0.1.2

### Added

- `RawScope::alloc_uninit(bytes, alignment) -> Result<UninitBuffer>` to allocate uninitialised device memory inside an open raw scope without enqueueing a zero fill (`Stats::retirement.zero_fills` is not incremented).
- `RawScope::register_uninit(&UninitBuffer) -> Result<u64>` to register an uninitialised buffer with an open raw scope using the same domain check as `RawScope::register`.
