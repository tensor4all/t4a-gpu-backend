//! The unsafe raw-CUDA consumer seam.
//!
//! A raw scope lets a consumer use its own vendor handle (cuBLAS, cuFFT, ...) on
//! this runtime's exact stream, or launch a kernel directly. The runtime
//! pre-validates registered resources and reserves their retained sizes before
//! the stream is exposed, and keeps cleanup outside the caller's control.

use std::any::Any;
use std::marker::PhantomData;
use std::sync::Arc;

use cudarc::driver::result as drv;
use cudarc::driver::sys;

use crate::error::{Error, Result};
use crate::kernel::{self, Arg, BoundFunction, LaunchConfig};
use crate::memory::{check_span, Alloc, Buffer, Domain, UninitBuffer};
use crate::retirement::Admission;

/// A resource registered for the duration of a raw scope.
pub enum RawResource<'a> {
    /// A device buffer owned by the same runtime.
    Buffer(&'a Buffer),
    /// A caller-owned value kept alive until the scope's completion.
    Keepalive {
        /// The value to retain.
        value: Box<dyn Any + Send>,
        /// Bytes this value is estimated to retain; counted against the budget.
        bytes: usize,
    },
}

/// Registered device pointers plus owning handles that keep each allocation
/// alive until the raw scope has sealed its stream work.
#[derive(Default)]
struct Registered {
    pointers: Vec<usize>,
    retained: Vec<Alloc>,
}

impl Registered {
    fn register(&mut self, domain: &Arc<Domain>, alloc: &Alloc) -> Result<u64> {
        if !Arc::ptr_eq(alloc.domain(), domain) {
            return Err(Error::ForeignDomain);
        }
        let pointer = alloc.ptr() as usize;
        if !self.pointers.contains(&pointer) {
            self.pointers.push(pointer);
            self.retained.push(alloc.retained_handle());
        }
        Ok(pointer as u64)
    }

    fn contains(&self, pointer: usize) -> bool {
        self.pointers.contains(&pointer)
    }
}

/// A raw view of the runtime that is only valid on the calling thread.
///
/// This type is deliberately `!Send + !Sync`: the CUDA stream and context are
/// bound to the thread that opened the scope.
pub struct RawScope<'a> {
    domain: &'a Arc<Domain>,
    stream: sys::CUstream,
    registered: &'a std::cell::RefCell<Registered>,
    admission: &'a Admission<'a>,
    _not_send: PhantomData<*const ()>,
}

impl RawScope<'_> {
    /// The runtime's real stream, as a raw `CUstream` value.
    pub fn stream(&self) -> u64 {
        self.stream as usize as u64
    }

    /// Allocation-domain identity of this runtime.
    pub fn domain_id(&self) -> u64 {
        self.domain.id()
    }

    /// Device pointer of a buffer registered with this scope.
    ///
    /// # Errors
    ///
    /// [`Error::ForeignDomain`] for a buffer of another runtime and
    /// [`Error::InvalidArgument`] for a same-runtime buffer that was not listed
    /// in `resources`.
    pub fn device_ptr(&self, buffer: &Buffer) -> Result<u64> {
        if !Arc::ptr_eq(buffer.alloc().domain(), self.domain) {
            return Err(Error::ForeignDomain);
        }
        let pointer = buffer.device_ptr() as usize;
        if !self.registered.borrow().contains(pointer) {
            return Err(Error::invalid(
                "buffer was not registered with this raw scope",
            ));
        }
        Ok(pointer as u64)
    }

    /// Allocate `bytes` uninitialised bytes in this scope's domain.
    ///
    /// The allocation belongs to the domain, not to the scope: it lives until its last handle
    /// drops, so a caller that keeps the returned buffer across the closure keeps it across the
    /// closure's completion too. No zero fill is enqueued; convert it with
    /// [`UninitBuffer::assume_init`] only after every byte has been written on this scope's
    /// stream, or retain it as scratch without initialising it.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidArgument`] for a zero or non-power-of-two `alignment`,
    /// [`Error::Unsupported`] for an alignment above 64 KiB or that the allocator cannot satisfy,
    /// [`Error::OutOfMemory`], and [`Error::Broken`] after an earlier unrecoverable failure.
    #[track_caller]
    pub fn alloc_uninit(&self, bytes: usize, alignment: usize) -> Result<UninitBuffer> {
        crate::runtime::validate_alignment(alignment)?;
        let pointer = self.domain.allocate(bytes, alignment)?;
        let alloc = Alloc::new(pointer, bytes, self.domain.clone());
        Ok(UninitBuffer::from_parts(alloc, bytes, alignment))
    }

    /// Allocate `bytes` zero-filled bytes in this scope's domain.
    ///
    /// The allocation belongs to the domain, not to the scope: it lives until its last handle
    /// drops, so a caller that keeps the returned buffer across the closure keeps it across the
    /// closure's completion too.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidArgument`] for a zero or non-power-of-two `alignment`, [`Error::OutOfMemory`],
    /// and [`Error::Driver`] when the zero fill cannot be queued.
    #[track_caller]
    pub fn alloc_zeroed(&self, bytes: usize, alignment: usize) -> Result<Buffer> {
        crate::runtime::validate_alignment(alignment)?;
        let pointer = self.domain.allocate(bytes, alignment)?;
        let alloc = Alloc::new(pointer, bytes, self.domain.clone());
        let buffer = Buffer::from_parts(alloc, bytes, alignment);
        if bytes > 0 {
            let _scope = self.domain.scope()?;
            // SAFETY: `pointer` addresses `bytes` writable bytes in this domain.
            unsafe { drv::memset_d8_async(buffer.device_ptr(), 0, bytes, self.stream) }
                .map_err(Error::driver("cuMemsetD8Async"))?;
            self.domain.retirement().note_zero_fill();
        }
        Ok(buffer)
    }

    fn register_alloc(&self, alloc: &Alloc) -> Result<u64> {
        self.registered.borrow_mut().register(self.domain, alloc)
    }

    /// Register `buffer` with this scope and return its device pointer.
    ///
    /// A caller that only learns which allocation it will address *inside* the scope — a vendor
    /// plan that names its own workspace, an extension that picks its operand at execution time —
    /// registers it here instead of listing it up front. The registration is idempotent and is
    /// checked exactly like a declared one: the buffer must belong to this scope's domain.
    ///
    /// # Errors
    ///
    /// [`Error::ForeignDomain`] for a buffer of another runtime.
    pub fn register(&self, buffer: &Buffer) -> Result<u64> {
        self.register_alloc(buffer.alloc())
    }

    /// Register an uninitialised `buffer` with this scope and return its device pointer.
    ///
    /// Mirrors [`RawScope::register`] for an [`UninitBuffer`] allocated inside or outside the
    /// scope. The registration is idempotent and performs the same domain check. After `buffer`
    /// is converted with [`UninitBuffer::assume_init`], the resulting [`Buffer`] shares the same
    /// registered device pointer.
    ///
    /// # Errors
    ///
    /// [`Error::ForeignDomain`] for a buffer of another runtime.
    pub fn register_uninit(&self, buffer: &UninitBuffer) -> Result<u64> {
        self.register_alloc(buffer.alloc())
    }

    /// Register `buffer` as a write destination with this scope and return its
    /// device pointer. Imported read-only buffers are refused before any device
    /// work is submitted.
    ///
    /// # Errors
    ///
    /// [`Error::ForeignDomain`] for a buffer of another runtime and
    /// [`Error::ReadOnlyStorage`] for an imported read-only buffer.
    pub fn register_write(&self, buffer: &Buffer) -> Result<u64> {
        if buffer.is_read_only() {
            return Err(Error::ReadOnlyStorage {
                op: "RawScope::register_write",
            });
        }
        self.register_alloc(buffer.alloc())
    }

    /// Device pointer of a buffer registered with this scope as a write
    /// destination. Imported read-only buffers are refused before submission.
    ///
    /// # Errors
    ///
    /// [`Error::ForeignDomain`] for a buffer of another runtime,
    /// [`Error::ReadOnlyStorage`] for an imported read-only buffer, and
    /// [`Error::InvalidArgument`] for a same-runtime buffer that was not listed
    /// in `resources`.
    pub fn device_ptr_write(&self, buffer: &Buffer) -> Result<u64> {
        if !Arc::ptr_eq(buffer.alloc().domain(), self.domain) {
            return Err(Error::ForeignDomain);
        }
        if buffer.is_read_only() {
            return Err(Error::ReadOnlyStorage {
                op: "RawScope::device_ptr_write",
            });
        }
        let pointer = buffer.device_ptr() as usize;
        if !self.registered.borrow().contains(pointer) {
            return Err(Error::invalid(
                "buffer was not registered with this raw scope",
            ));
        }
        Ok(pointer as u64)
    }

    /// Device pointer of a checked `offset..offset + len` span of a registered
    /// buffer.
    pub fn device_ptr_range(&self, buffer: &Buffer, offset: usize, len: usize) -> Result<u64> {
        self.device_ptr(buffer)?;
        check_span(buffer.len(), offset, len)?;
        Ok(buffer.device_ptr() + offset as u64)
    }

    /// Enqueue a checked launch through this runtime's own module cache.
    ///
    /// The launch is validated, retained and counted exactly like
    /// [`crate::Runtime::launch`]; use it when the consumer already holds the stream for
    /// other work in this scope.
    ///
    /// # Safety
    ///
    /// As [`crate::Runtime::launch`]: the bound function's kernel ABI must match `args`,
    /// every device pointer must address the bytes the kernel uses, and any output
    /// the caller later treats as initialised must be fully overwritten. Writing
    /// to an imported read-only buffer ([`Buffer::is_read_only`]) through kernel
    /// arguments is forbidden; the checked write helpers do not cover kernel
    /// argument or raw-pointer paths.
    ///
    /// # Errors
    ///
    /// [`Error::ForeignDomain`] for a function or buffer from another runtime,
    /// [`Error::KernelParameterLimit`] when the arguments exceed the device's
    /// parameter limit, and [`Error::Driver`] for a failed launch.
    pub unsafe fn launch(
        &self,
        function: &BoundFunction,
        config: LaunchConfig,
        args: &[Arg<'_>],
    ) -> Result<()> {
        let mut parameters = kernel::prepare(self.domain, function, config, args)?;
        // The scope seals once, after the closure, so its declared resources stay
        // pinned while the caller is still enqueueing external work.
        kernel::enqueue(
            self.domain,
            function,
            &mut parameters,
            self.admission,
            false,
        )
    }

    /// Keep `value` alive until this scope's work completes.
    ///
    /// A vendor call or a foreign function handle never passes through [`Arg`],
    /// so the runtime cannot see what such an enqueue uses. Register every one of
    /// those resources here before enqueueing and declare the bytes it retains;
    /// `bytes` is charged against the pending budget. Arbitrary device pointers,
    /// foreign streams and the ordering of external work stay the caller's
    /// responsibility.
    ///
    /// # Errors
    ///
    /// [`Error::Backpressure`] when the pending budget cannot cover `bytes`. A
    /// raw scope never seals its batch early to make room, because that event
    /// would cover only the work already queued and the resource could be
    /// released while a later external enqueue still uses it.
    pub fn retain(&self, value: Box<dyn Any + Send>, bytes: usize) -> Result<()> {
        self.admission
            .add_keepalive(self.stream, value, bytes, false)
    }
}

struct PanicGuard<'a, 'b> {
    domain: &'a Arc<Domain>,
    admission: &'a Admission<'b>,
    armed: bool,
}

impl Drop for PanicGuard<'_, '_> {
    fn drop(&mut self) {
        if self.armed {
            // A panicking closure may have left queued or partially queued work
            // whose resources we cannot account for. Poison new admissions and
            // seal whatever was registered so it can still be retired.
            self.domain
                .mark_broken("raw CUDA closure panicked during submission");
            let _ = self.admission.seal(self.domain.stream());
        }
    }
}

pub(crate) unsafe fn with_raw<R>(
    domain: &Arc<Domain>,
    resources: Vec<RawResource<'_>>,
    closure: impl FnOnce(RawScope<'_>) -> R,
) -> Result<R> {
    if let Some(detail) = domain.broken() {
        return Err(Error::Broken { detail });
    }
    let mut keepalives: Vec<(Box<dyn Any + Send>, usize)> = Vec::new();
    let mut registered = Registered::default();
    for resource in resources {
        match resource {
            RawResource::Buffer(buffer) => {
                registered.register(domain, buffer.alloc())?;
            }
            RawResource::Keepalive { value, bytes } => keepalives.push((value, bytes)),
        }
    }
    let _scope = domain.scope()?;
    let stream = domain.stream();
    domain.retirement().during_admission(|admission| {
        // Reserve the whole scope before the first enqueue; the operation lock is
        // held for the entire closure, so observation cannot seal or reclaim any
        // of these resources before their work is admitted.
        let bytes: usize = keepalives.iter().map(|(_, bytes)| *bytes).sum();
        admission.ensure_capacity(stream, bytes, keepalives.len())?;
        for (value, bytes) in keepalives {
            // Never seal this batch before the closure: these keepalives protect
            // work that has not been enqueued yet.
            admission.add_keepalive(stream, value, bytes, false)?;
        }
        let registered = std::cell::RefCell::new(registered);
        // Declared after `registered` so unwinding poisons/seals the scope
        // before the retained allocation handles are released.
        let mut guard = PanicGuard {
            domain,
            admission,
            armed: true,
        };
        let raw = RawScope {
            domain,
            stream,
            registered: &registered,
            admission,
            _not_send: PhantomData,
        };
        // SAFETY: the caller upholds the kernel ABI, pointer bounds and foreign
        // stream contract documented on `with_raw`.
        let value = closure(raw);
        guard.armed = false;
        drop(guard);
        admission.seal(stream)?;
        Ok(value)
    })
}

#[cfg(test)]
mod tests;
