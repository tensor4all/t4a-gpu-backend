//! Raw, runtime-loaded NVIDIA cuFFT bindings. No CUDA toolkit is required to build.
//!
//! Callers own the CUDA context, plan handles, streams, work areas and buffers.
//! Calls must satisfy the cuFFT API's device, plan-state, layout and alignment
//! requirements. In particular, buffers and work areas must remain valid until
//! asynchronous execution completes, and callers must coordinate plan access.
//!
//! Adapted from tensor4all/tenferro-sci-rs (`205b3cc8`,
//! `crates/tenferro-fft/src/cuda/{ffi,descriptor}.rs`) and its derivative in
//! tensor4all/tenferro-rs (`redesign/one-route`, `9edd65f41`,
//! `crates/tenferro-one-route-fft/src/cuda/ffi.rs`), MIT OR Apache-2.0.

use std::ffi::{c_void, OsStr, OsString};
use std::sync::{Mutex, OnceLock};

use libloading::Library;

mod error;
pub use error::{check, LoadError, StatusError};

/// Opaque cuFFT plan handle (`cufftHandle`).
pub type CufftHandle = i32;
/// Raw `cufftResult`, including values unknown to this crate.
pub type CufftStatus = i32;

/// Forward complex transform direction.
pub const CUFFT_FORWARD: i32 = -1;
/// Inverse complex transform direction.
pub const CUFFT_INVERSE: i32 = 1;
/// Single-precision complex-to-complex transform.
pub const CUFFT_C2C: i32 = 0x29;
/// Single-precision real-to-complex transform.
pub const CUFFT_R2C: i32 = 0x2a;
/// Single-precision complex-to-real transform.
pub const CUFFT_C2R: i32 = 0x2c;
/// Double-precision complex-to-complex transform.
pub const CUFFT_Z2Z: i32 = 0x69;
/// Double-precision real-to-complex transform.
pub const CUFFT_D2Z: i32 = 0x6a;
/// Double-precision complex-to-real transform.
pub const CUFFT_Z2D: i32 = 0x6c;

/// Plain rank-one `*PlanMany64`/`GetSizeMany64` arguments, not a vendor C struct.
/// Pass rank `1` and pointers to the three inline arrays to cuFFT.
/// Strides and distances count elements, not bytes.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub struct CufftPlanDescriptor {
    /// Logical transform length.
    pub n: [i64; 1],
    /// Physical input embedding.
    pub inembed: [i64; 1],
    /// Physical output embedding.
    pub onembed: [i64; 1],
    /// Distance between consecutive elements of an input transform.
    pub istride: i64,
    /// Distance between the first elements of consecutive input transforms.
    pub idist: i64,
    /// Distance between consecutive elements of an output transform.
    pub ostride: i64,
    /// Distance between the first elements of consecutive output transforms.
    pub odist: i64,
    /// Transform type (`CUFFT_C2C`, etc.).
    pub kind: i32,
    /// Number of transforms.
    pub batch: i64,
}

/// ABI of `cufftMakePlanMany64` and `cufftGetSizeMany64`.
pub type CufftPlanMany64Fn = unsafe extern "C" fn(
    plan: CufftHandle,
    rank: i32,
    n: *mut i64,
    inembed: *mut i64,
    istride: i64,
    idist: i64,
    onembed: *mut i64,
    ostride: i64,
    odist: i64,
    kind: i32,
    batch: i64,
    work_size: *mut usize,
) -> CufftStatus;

/// ABI of a complex-to-complex execution function. The void pointers stand
/// for device pointers to `cufftComplex` or `cufftDoubleComplex` as appropriate.
pub type CufftExecComplexFn =
    unsafe extern "C" fn(CufftHandle, *mut c_void, *mut c_void, i32) -> CufftStatus;
/// ABI of a real-to-complex or complex-to-real execution function. The device
/// pointers must have the element types and alignment required by the symbol.
pub type CufftExecRealFn =
    unsafe extern "C" fn(CufftHandle, *mut c_void, *mut c_void) -> CufftStatus;

macro_rules! cufft_api {
    ($($field:ident: $ty:ty = $symbol:ident),+ $(,)?) => {
        /// cuFFT function table. See the vendor API for each raw call's preconditions.
        pub struct Cufft {
            $(#[doc = concat!("Raw `", stringify!($symbol), "` binding.")]
              pub $field: $ty,)+
            _library: Library,
        }

        impl Cufft {
            fn resolve(library: Library, path: &OsStr) -> Result<Self, LoadError> {
                Ok(Self {
                    // SAFETY: the loader requires a trusted ABI-compatible cuFFT
                    // library, and each name is paired with its vendor ABI type.
                    $($field: *unsafe { library.get::<$ty>(stringify!($symbol).as_bytes()) }
                        .map_err(|source| LoadError::Symbol {
                            path: path.to_os_string(), symbol: stringify!($symbol), source,
                        })?,)+
                    _library: library,
                })
            }
        }
    };
}

cufft_api! {
    get_version: unsafe extern "C" fn(*mut i32) -> CufftStatus = cufftGetVersion,
    create: unsafe extern "C" fn(*mut CufftHandle) -> CufftStatus = cufftCreate,
    set_auto_allocation: unsafe extern "C" fn(CufftHandle, i32) -> CufftStatus = cufftSetAutoAllocation,
    get_size_many_64: CufftPlanMany64Fn = cufftGetSizeMany64,
    make_plan_many_64: CufftPlanMany64Fn = cufftMakePlanMany64,
    set_work_area: unsafe extern "C" fn(CufftHandle, *mut c_void) -> CufftStatus = cufftSetWorkArea,
    set_stream: unsafe extern "C" fn(CufftHandle, *mut c_void) -> CufftStatus = cufftSetStream,
    exec_c2c: CufftExecComplexFn = cufftExecC2C,
    exec_z2z: CufftExecComplexFn = cufftExecZ2Z,
    exec_r2c: CufftExecRealFn = cufftExecR2C,
    exec_c2r: CufftExecRealFn = cufftExecC2R,
    exec_d2z: CufftExecRealFn = cufftExecD2Z,
    exec_z2d: CufftExecRealFn = cufftExecZ2D,
    destroy: unsafe extern "C" fn(CufftHandle) -> CufftStatus = cufftDestroy,
}

impl Cufft {
    /// Load cuFFT once per process. Failures are not cached. The first complete
    /// table stays loaded for the process lifetime.
    ///
    /// `TENFERRO_CUFFT_PATH` is an optional path list tried before the platform
    /// Linux sonames. If a library opens but lacks a required symbol, loading
    /// returns that error rather than silently switching to another library.
    ///
    /// # Safety
    /// The paths and dynamic loader search configuration must be trusted. Loading
    /// can execute native initializers, and the library must implement the cuFFT ABI.
    pub unsafe fn load() -> Result<&'static Self, LoadError> {
        static LOADED: OnceLock<Cufft> = OnceLock::new();
        static INIT: Mutex<()> = Mutex::new(());
        if let Some(api) = LOADED.get() {
            return Ok(api);
        }
        let _guard = INIT.lock().unwrap_or_else(|err| err.into_inner());
        if let Some(api) = LOADED.get() {
            return Ok(api);
        }
        let candidates = std::env::var_os("TENFERRO_CUFFT_PATH");
        let paths = candidates
            .iter()
            .flat_map(std::env::split_paths)
            .filter(|path| !path.as_os_str().is_empty())
            .map(|path| path.into_os_string())
            .chain(
                [
                    "libcufft.so.12",
                    "libcufft.so.11",
                    "libcufft.so.10",
                    "libcufft.so",
                ]
                .map(OsString::from),
            );
        // SAFETY: the caller guarantees trust and ABI compatibility.
        let api = unsafe { Self::open(paths) }?;
        Ok(LOADED.get_or_init(|| api))
    }

    // SAFETY: paths are subject to the same requirements as `load`.
    unsafe fn open(paths: impl IntoIterator<Item = OsString>) -> Result<Self, LoadError> {
        let mut attempts = Vec::new();
        for path in paths {
            // SAFETY: forwarded from the caller.
            let result = unsafe { Library::new(&path) };
            match result {
                Ok(library) => return Self::resolve(library, &path),
                Err(source) => attempts.push((path, source)),
            }
        }
        Err(LoadError::Library { attempts })
    }
}

#[cfg(test)]
mod tests;
