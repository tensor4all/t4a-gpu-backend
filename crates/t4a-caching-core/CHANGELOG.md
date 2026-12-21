# Changelog

All notable changes to `t4a-caching-core` are documented in this file.

## 0.1.1

### Added

- `T4A_CACHING_TRACE_BLOCKS` (any value other than empty or `0`) emits one `[t4a-caching-trace-blocks]` line per `malloc` request, with the path taken and the free blocks of the request's pool (#31).
- `TRACE_BLOCKS_ENV`, and the `Backend` methods `segment_base` and `emit_trace_line`, both with default implementations (#31).

## 0.1.0

- First release: the backend-neutral block policy shared by the CUDA and HIP caching allocators (#30).
