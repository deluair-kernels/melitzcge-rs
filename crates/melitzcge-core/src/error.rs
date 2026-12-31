//! Typed error definitions for `melitzcge-core`.

use std::fmt;

/// Result alias using [`CgeError`].
pub type Result<T> = std::result::Result<T, CgeError>;

/// Domain-specific error type covering numerical, calibration, MCP, and I/O failures.
#[derive(Debug, Clone, PartialEq)]
pub enum CgeError {
    /// Dimension mismatch between vectors, matrices, or model indices.
    DimensionMismatch {
        context: &'static str,
        expected: usize,
        actual: usize,
    },
    /// Invalid economic or mathematical parameter (e.g., negative endowment, Pareto k <= sigma - 1).
    InvalidParameter { name: &'static str, reason: String },
    /// Non-finite IEEE-754 value (NaN or +/-Infinity) encountered during evaluation.
    NonFiniteValue { context: &'static str, value: f64 },
    /// Singular or near-singular linear system encountered in Newton or LU solve.
    SingularMatrix {
        context: &'static str,
        pivot_row: usize,
        pivot_abs: f64,
    },
    /// Nonlinear MCP or equilibrium solver failed to converge within tolerance.
    ConvergenceFailure {
        solver: &'static str,
        iterations: usize,
        residual: f64,
        tolerance: f64,
    },
    /// Calibration or Social Accounting Matrix (SAM) balance violation.
    CalibrationError { message: String },
    /// Binary or text I/O format error (GTAP HAR, SL4, SAM JSON/CSV).
    FormatError {
        format: &'static str,
        message: String,
    },
    /// Filesystem I/O failure wrapped as owned message for Clone + PartialEq compatibility.
    IoError { path: String, message: String },
}

impl fmt::Display for CgeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::DimensionMismatch {
                context,
                expected,
                actual,
            } => write!(
                f,
                "dimension mismatch in {context}: expected {expected}, got {actual}"
            ),
            Self::InvalidParameter { name, reason } => {
                write!(f, "invalid parameter `{name}`: {reason}")
            }
            Self::NonFiniteValue { context, value } => {
                write!(f, "non-finite value ({value}) encountered in {context}")
            }
            Self::SingularMatrix {
                context,
                pivot_row,
                pivot_abs,
            } => write!(
                f,
                "singular matrix in {context} at pivot row {pivot_row} (|pivot| = {pivot_abs:.3e})"
            ),
            Self::ConvergenceFailure {
                solver,
                iterations,
                residual,
                tolerance,
            } => write!(
                f,
                "{solver} failed to converge after {iterations} iterations (residual={residual:.3e}, tol={tolerance:.3e})"
            ),
            Self::CalibrationError { message } => write!(f, "calibration error: {message}"),
            Self::FormatError { format, message } => {
                write!(f, "{format} format error: {message}")
            }
            Self::IoError { path, message } => write!(f, "I/O error on `{path}`: {message}"),
        }
    }
}

impl std::error::Error for CgeError {}
