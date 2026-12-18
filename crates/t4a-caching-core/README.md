# t4a-caching-core

The backend-neutral part of the tensor4all GPU caching allocators
(`t4a-cuda-runtime::CachingAllocator` and `t4a-hip-runtime::CachingAllocator`): block
bookkeeping, best-fit search, split and coalesce, stream-ordered retirement with events, and
the release-cache-then-retry-once `malloc` loop.

It is a port of the block policy of PyTorch's `c10/cuda/CUDACachingAllocator.cpp` at
pytorch@0f642aa7b59127879b8ec612467f99f7a4bb91aa. The driver operations (virtual memory
reservation, physical mapping, synchronous allocation, frees) and the segment models stay in
each backend crate, which implements `Backend` for them.

This crate has no GPU dependency and is not meant to be used on its own.
