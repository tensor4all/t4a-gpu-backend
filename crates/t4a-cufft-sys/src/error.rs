use std::{ffi::OsString, fmt};

use crate::CufftStatus;

/// Failure to open a library or resolve its required cuFFT symbols.
#[derive(Debug)]
pub enum LoadError {
    /// No candidate could be opened. Lists each attempted path and its error.
    Library {
        /// Attempts in loader search order.
        attempts: Vec<(OsString, libloading::Error)>,
    },
    /// A candidate opened but lacked a required cuFFT entry point.
    Symbol {
        /// The library candidate that was opened.
        path: OsString,
        /// The missing symbol.
        symbol: &'static str,
        /// The dynamic loader error.
        source: libloading::Error,
    },
}

impl fmt::Display for LoadError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Library { attempts } => {
                write!(f, "could not load cuFFT")?;
                for (path, source) in attempts {
                    write!(f, "; {path:?}: {source}")?;
                }
                Ok(())
            }
            Self::Symbol {
                path,
                symbol,
                source,
            } => {
                write!(
                    f,
                    "cuFFT library {path:?} could not resolve {symbol}: {source}"
                )
            }
        }
    }
}

impl std::error::Error for LoadError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Library { attempts } => attempts.last().map(|(_, e)| e as _),
            Self::Symbol { source, .. } => Some(source),
        }
    }
}

/// A cuFFT call returned a nonzero status.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct StatusError {
    /// The vendor function that failed.
    pub function: &'static str,
    /// The unmodified vendor status, including unknown codes.
    pub status: CufftStatus,
}

impl fmt::Display for StatusError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let name = match self.status {
            1 => "CUFFT_INVALID_PLAN",
            2 => "CUFFT_ALLOC_FAILED",
            3 => "CUFFT_INVALID_TYPE",
            4 => "CUFFT_INVALID_VALUE",
            5 => "CUFFT_INTERNAL_ERROR",
            6 => "CUFFT_EXEC_FAILED",
            7 => "CUFFT_SETUP_FAILED",
            8 => "CUFFT_INVALID_SIZE",
            9 => "CUFFT_UNALIGNED_DATA",
            10 => "CUFFT_INCOMPLETE_PARAMETER_LIST",
            11 => "CUFFT_INVALID_DEVICE",
            12 => "CUFFT_PARSE_ERROR",
            13 => "CUFFT_NO_WORKSPACE",
            14 => "CUFFT_NOT_IMPLEMENTED",
            15 => "CUFFT_LICENSE_ERROR",
            16 => "CUFFT_NOT_SUPPORTED",
            17 => "CUFFT_MISSING_DEPENDENCY",
            18 => "CUFFT_NVRTC_FAILURE",
            19 => "CUFFT_NVJITLINK_FAILURE",
            20 => "CUFFT_NVSHMEM_FAILURE",
            _ => "unknown cuFFT status",
        };
        write!(
            f,
            "{} failed with status {} ({name})",
            self.function, self.status
        )
    }
}

impl std::error::Error for StatusError {}

/// Convert a raw cuFFT return code to a result, preserving failures verbatim.
pub fn check(function: &'static str, status: CufftStatus) -> Result<(), StatusError> {
    if status == 0 {
        Ok(())
    } else {
        Err(StatusError { function, status })
    }
}
