//! Semismooth Fischer-Burmeister Newton-Krylov solver for Mixed Complementarity Problems (MCP).
//!
//! Solves `MCP(F, l, u)`: find `x in [l, u]` such that for each component `i`:
//! - `x_i = l_i  =>  F_i(x) >= 0`
//! - `l_i < x_i < u_i  =>  F_i(x) = 0`
//! - `x_i = u_i  =>  F_i(x) <= 0`
//!
//! This serves as an open-source pure-Rust replacement for GAMS/PATH, supporting
//! binding import quotas, minimum wage floors, Melitz free-entry complementarity,
//! and general nonlinear equilibrium systems.

use crate::error::{CgeError, Result};
use crate::math::{
    CsrMatrix, check_finite, neumaier_dot, norm_inf, norm2, solve_dense_lu, solve_sparse_gmres,
};

/// Fischer-Burmeister NCP function: `phi(a, b) = sqrt(a^2 + b^2) - a - b`.
///
/// Satisfies `phi(a, b) == 0  <=>  a >= 0, b >= 0, a * b == 0`.
#[inline]
pub fn fischer_burmeister(a: f64, b: f64) -> f64 {
    // Subtract the larger positive term analytically to retain a small active slack.
    let (hi, lo) = if a >= b { (a, b) } else { (b, a) };
    if hi > 0. && hi >= lo.abs() {
        let ratio = lo / hi;
        lo * (ratio / (1_f64.hypot(ratio) + 1.) - 1.)
    } else {
        a.hypot(b) - a - b
    }
}

/// Clarke generalized partial derivatives `(dphi/da, dphi/db)` of the Fischer-Burmeister function.
/// At the degenerate kink `(a, b) = (0, 0)`, returns a valid element of the B-subdifferential.
#[inline]
pub fn fischer_burmeister_grad(a: f64, b: f64) -> (f64, f64) {
    let r = a.hypot(b);
    if r > 0. {
        (a / r - 1.0, b / r - 1.0)
    } else {
        // Symmetric element in unit disk shifted by (-1, -1): (1/sqrt(2) - 1, 1/sqrt(2) - 1)
        const S: f64 = std::f64::consts::FRAC_1_SQRT_2 - 1.0;
        (S, S)
    }
}

/// Linear solver backend selection inside Newton iterations.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LinearBackend {
    /// Automatically choose dense LU for `n <= sparse_threshold` and sparse GMRES above it.
    Auto { sparse_threshold: usize },
    /// Force dense LU with scaled partial pivoting and iterative refinement.
    DenseLu,
    /// Force sparse CSR + right-preconditioned restarted GMRES(m).
    SparseGmres,
}

/// Configuration for the semismooth MCP solver.
#[derive(Debug, Clone)]
pub struct McpConfig {
    /// Maximum outer Newton iterations.
    pub max_iterations: usize,
    /// Convergence tolerance on `||Phi(x)||_inf` (Fischer-Burmeister residual).
    pub tolerance: f64,
    /// Finite-difference perturbation scale when analytical Jacobian is not provided.
    pub fd_eps: f64,
    /// Use central finite differences (slower, O(h^2)) instead of forward differences (O(h)).
    pub central_diff: bool,
    /// Non-monotone line-search window size (`1` = monotone Armijo, `5` = watchdog).
    pub nonmonotone_window: usize,
    /// Armijo sufficient decrease factor `sigma` in `(0, 0.5)`.
    pub armijo_sigma: f64,
    /// Backtracking step shrink factor in `(0, 1)`.
    pub backtrack_beta: f64,
    /// Maximum backtracking steps per Newton iteration.
    pub max_backtracks: usize,
    /// Linear solver backend.
    pub linear_backend: LinearBackend,
    /// GMRES restart dimension when sparse backend is used.
    pub gmres_restart: usize,
    /// Optional domain floor applied during line search to keep strictly positive CGE variables valid.
    pub project_to_bounds: bool,
}

impl Default for McpConfig {
    fn default() -> Self {
        Self {
            max_iterations: 200,
            tolerance: 1e-10,
            fd_eps: 1e-7,
            central_diff: false,
            nonmonotone_window: 5,
            armijo_sigma: 1e-4,
            backtrack_beta: 0.5,
            max_backtracks: 30,
            linear_backend: LinearBackend::Auto {
                sparse_threshold: 256,
            },
            gmres_restart: 60,
            project_to_bounds: false,
        }
    }
}

/// Diagnostic solution record returned by [`solve_mcp`] and [`solve_mcp_with_jacobian`].
#[derive(Debug, Clone)]
pub struct McpSolution {
    /// Solution vector `x`.
    pub x: Vec<f64>,
    /// Function value `F(x)` at solution.
    pub f_val: Vec<f64>,
    /// Fischer-Burmeister residual vector `Phi(x)` at solution.
    pub phi: Vec<f64>,
    /// Infinity norm `||Phi(x)||_inf`.
    pub residual_inf: f64,
    /// Merit value `0.5 * ||Phi(x)||_2^2`.
    pub merit: f64,
    /// Number of outer Newton iterations performed.
    pub iterations: usize,
    /// Number of evaluations of `F`.
    pub func_evals: usize,
    /// Whether convergence tolerance was achieved.
    pub converged: bool,
}

/// Evaluate the box-constrained Fischer-Burmeister residual vector `Phi(x)`.
///
/// Sign convention is unified so that for interior/free coordinates `Phi_i = -F_i(x)`
/// and `dPhi_i/dx = -dF_i/dx`.
pub fn eval_mcp_phi(x: &[f64], f: &[f64], lower: &[f64], upper: &[f64]) -> Result<Vec<f64>> {
    let n = x.len();
    if f.len() != n || lower.len() != n || upper.len() != n {
        return Err(CgeError::DimensionMismatch {
            context: "eval_mcp_phi",
            expected: n,
            actual: f.len(),
        });
    }
    let mut phi = vec![0.0_f64; n];
    for i in 0..n {
        let has_l = lower[i].is_finite();
        let has_u = upper[i].is_finite();
        if lower[i] == upper[i] {
            phi[i] = lower[i] - x[i];
            continue;
        }
        phi[i] = match (has_l, has_u) {
            (false, false) => -f[i],
            (true, false) => fischer_burmeister(x[i] - lower[i], f[i]),
            (false, true) => -fischer_burmeister(upper[i] - x[i], -f[i]),
            (true, true) => {
                let inner = fischer_burmeister(upper[i] - x[i], -f[i]);
                fischer_burmeister(x[i] - lower[i], inner)
            }
        };
    }
    Ok(phi)
}

/// Assemble the Clarke generalized Jacobian `H in partial_B Phi(x)` given the dense
/// row-major Jacobian `J = dF/dx` (`n x n`).
pub fn assemble_clarke_jacobian(
    x: &[f64],
    f: &[f64],
    jac_f: &[f64],
    lower: &[f64],
    upper: &[f64],
) -> Result<Vec<f64>> {
    let n = x.len();
    if jac_f.len() != n * n || f.len() != n || lower.len() != n || upper.len() != n {
        return Err(CgeError::DimensionMismatch {
            context: "assemble_clarke_jacobian",
            expected: n * n,
            actual: jac_f.len(),
        });
    }
    let mut h = vec![0.0_f64; n * n];
    for i in 0..n {
        let has_l = lower[i].is_finite();
        let has_u = upper[i].is_finite();
        if lower[i] == upper[i] {
            h[i * n + i] = -1.;
            continue;
        }
        let (da, db) = match (has_l, has_u) {
            (false, false) => (0.0, -1.0),
            (true, false) => fischer_burmeister_grad(x[i] - lower[i], f[i]),
            (false, true) => {
                let (ga, gb) = fischer_burmeister_grad(upper[i] - x[i], -f[i]);
                (ga, gb)
            }
            (true, true) => {
                let a2 = upper[i] - x[i];
                let b2 = -f[i];
                let inner = fischer_burmeister(a2, b2);
                let (g1a, g1b) = fischer_burmeister_grad(x[i] - lower[i], inner);
                let (g2a, g2b) = fischer_burmeister_grad(a2, b2);
                (g1a - g1b * g2a, -g1b * g2b)
            }
        };

        let row_off = i * n;
        for j in 0..n {
            h[row_off + j] = db * jac_f[row_off + j];
        }
        h[row_off + i] += da;
    }
    Ok(h)
}

/// Finite-difference Jacobian approximation `J = dF/dx` (`n x n` row-major).
#[allow(clippy::too_many_arguments)]
pub fn finite_diff_jacobian<Eval>(
    x: &[f64],
    f0: &[f64],
    lower: &[f64],
    upper: &[f64],
    eps: f64,
    central: bool,
    eval: &mut Eval,
    func_evals: &mut usize,
) -> Result<Vec<f64>>
where
    Eval: FnMut(&[f64]) -> Result<Vec<f64>>,
{
    let n = x.len();
    let mut jac = vec![0.0_f64; n * n];
    let mut x_pert = x.to_vec();

    for j in 0..n {
        let base = x[j];
        if lower[j] == upper[j] {
            continue;
        }
        let step = eps * base.abs().max(1.);
        let up = upper[j] - base;
        let down = base - lower[j];
        let h = if up >= step || up >= down {
            step.min(up)
        } else {
            -step.min(down)
        };
        if base + h == base {
            return Err(CgeError::InvalidParameter {
                name: "fd_eps",
                reason: "unrepresentable finite difference".into(),
            });
        }
        if central
            && (!lower[j].is_finite() || base - h.abs() >= lower[j])
            && (!upper[j].is_finite() || base + h.abs() <= upper[j])
        {
            let h_pos = h.abs();
            x_pert[j] = base + h_pos;
            let fp = eval(&x_pert)?;
            validate_eval(n, &fp)?;
            *func_evals += 1;
            x_pert[j] = base - h_pos;
            let fm = eval(&x_pert)?;
            validate_eval(n, &fm)?;
            *func_evals += 1;
            x_pert[j] = base;

            let inv_2h = 0.5 / h_pos;
            for i in 0..n {
                jac[i * n + j] = (fp[i] - fm[i]) * inv_2h;
            }
        } else {
            x_pert[j] = base + h;
            let fp = eval(&x_pert)?;
            validate_eval(n, &fp)?;
            *func_evals += 1;
            x_pert[j] = base;

            let inv_h = 1.0 / h;
            for i in 0..n {
                jac[i * n + j] = (fp[i] - f0[i]) * inv_h;
            }
        }
    }
    Ok(jac)
}

/// Solve `MCP(F, lower, upper)` using finite-difference Jacobians.
pub fn solve_mcp<Eval>(
    x0: &[f64],
    lower: &[f64],
    upper: &[f64],
    config: &McpConfig,
    mut eval: Eval,
) -> Result<McpSolution>
where
    Eval: FnMut(&[f64]) -> Result<Vec<f64>>,
{
    let n = x0.len();
    if lower.len() != n || upper.len() != n {
        return Err(CgeError::DimensionMismatch {
            context: "solve_mcp",
            expected: n,
            actual: lower.len(),
        });
    }
    for i in 0..n {
        if lower[i].is_nan()
            || upper[i].is_nan()
            || lower[i] == f64::INFINITY
            || upper[i] == f64::NEG_INFINITY
            || lower[i] > upper[i]
        {
            return Err(CgeError::InvalidParameter {
                name: "bounds",
                reason: format!("invalid bounds [{}, {}] at {i}", lower[i], upper[i]),
            });
        }
    }

    let eps = config.fd_eps;
    let central = config.central_diff;

    let mut eval_jac =
        |x: &[f64], f_cur: &[f64], eval_fn: &mut Eval| -> Result<(Vec<f64>, usize)> {
            let mut count = 0usize;
            let j =
                finite_diff_jacobian(x, f_cur, lower, upper, eps, central, eval_fn, &mut count)?;

            Ok((j, count))
        };

    solve_mcp_internal(x0, lower, upper, config, &mut eval, &mut eval_jac)
}

/// Solve `MCP(F, lower, upper)` with a user-supplied analytical Jacobian `jac(x) -> Vec<f64>` (`n x n` row-major).
pub fn solve_mcp_with_jacobian<Eval, Jac>(
    x0: &[f64],
    lower: &[f64],
    upper: &[f64],
    config: &McpConfig,
    mut eval: Eval,
    mut jac: Jac,
) -> Result<McpSolution>
where
    Eval: FnMut(&[f64]) -> Result<Vec<f64>>,
    Jac: FnMut(&[f64]) -> Result<Vec<f64>>,
{
    let n = x0.len();
    if lower.len() != n || upper.len() != n {
        return Err(CgeError::DimensionMismatch {
            context: "solve_mcp_with_jacobian",
            expected: n,
            actual: lower.len(),
        });
    }
    for i in 0..n {
        if lower[i].is_nan()
            || upper[i].is_nan()
            || lower[i] == f64::INFINITY
            || upper[i] == f64::NEG_INFINITY
            || lower[i] > upper[i]
        {
            return Err(CgeError::InvalidParameter {
                name: "bounds",
                reason: format!("invalid bounds [{}, {}] at {i}", lower[i], upper[i]),
            });
        }
    }

    let mut eval_jac =
        |x: &[f64], _f_cur: &[f64], _eval_fn: &mut Eval| -> Result<(Vec<f64>, usize)> {
            let j = jac(x)?;
            Ok((j, 0))
        };

    solve_mcp_internal(x0, lower, upper, config, &mut eval, &mut eval_jac)
}

fn solve_linear_newton_step(
    n: usize,
    h_mat: &[f64],
    neg_phi: &[f64],
    config: &McpConfig,
) -> Result<Vec<f64>> {
    let use_sparse = match config.linear_backend {
        LinearBackend::DenseLu => false,
        LinearBackend::SparseGmres => true,
        LinearBackend::Auto { sparse_threshold } => n > sparse_threshold,
    };

    if use_sparse {
        let csr = CsrMatrix::from_dense(n, n, h_mat, 1e-15)?;
        if let Ok(sol) = solve_sparse_gmres(&csr, neg_phi, 1e-11, config.gmres_restart, n.max(200))
        {
            return Ok(sol);
        }
    }

    if let Ok(sol) = solve_dense_lu(n, h_mat, neg_phi) {
        return Ok(sol);
    }

    crate::math::solve_pivoted_qr(n, h_mat, neg_phi).map(|(x, _)| x)
}

fn validate_eval(n: usize, f: &[f64]) -> Result<()> {
    if f.len() != n {
        return Err(CgeError::DimensionMismatch {
            context: "finite difference",
            expected: n,
            actual: f.len(),
        });
    }
    check_finite(f, "finite difference")
}

fn solve_mcp_internal<Eval, EvalJac>(
    x0: &[f64],
    lower: &[f64],
    upper: &[f64],
    config: &McpConfig,
    eval: &mut Eval,
    eval_jac: &mut EvalJac,
) -> Result<McpSolution>
where
    Eval: FnMut(&[f64]) -> Result<Vec<f64>>,
    EvalJac: FnMut(&[f64], &[f64], &mut Eval) -> Result<(Vec<f64>, usize)>,
{
    let n = x0.len();
    if n == 0
        || !config.tolerance.is_finite()
        || config.tolerance <= 0.
        || !config.fd_eps.is_finite()
        || config.fd_eps <= 0.
        || !(config.backtrack_beta > 0. && config.backtrack_beta < 1.)
        || !(config.armijo_sigma > 0. && config.armijo_sigma < 1.)
    {
        return Err(CgeError::InvalidParameter {
            name: "MCP configuration",
            reason: "invalid dimension, tolerance, step or line search".into(),
        });
    }
    let mut x = x0.to_vec();
    for i in 0..n {
        if lower[i] == upper[i] {
            x[i] = lower[i];
        }
    }
    if config.project_to_bounds {
        for i in 0..n {
            if lower[i].is_finite() && x[i] < lower[i] {
                x[i] = lower[i];
            }
            if upper[i].is_finite() && x[i] > upper[i] {
                x[i] = upper[i];
            }
        }
    }
    check_finite(&x, "solve_mcp(x0)")?;

    let mut func_evals = 0usize;
    let mut f_val = eval(&x)?;
    func_evals += 1;
    check_finite(&f_val, "solve_mcp(F(x0))")?;

    let mut phi = eval_mcp_phi(&x, &f_val, lower, upper)?;
    let mut res_inf = norm_inf(&phi);
    let mut merit = 0.5 * norm2(&phi).powi(2);

    if res_inf <= config.tolerance {
        return Ok(McpSolution {
            x,
            f_val,
            phi,
            residual_inf: res_inf,
            merit,
            iterations: 0,
            func_evals,
            converged: true,
        });
    }

    let mut merit_history = Vec::with_capacity(config.nonmonotone_window.max(1));
    merit_history.push(merit);

    for iter in 1..=config.max_iterations {
        let (jac_f, j_evals) = eval_jac(&x, &f_val, eval)?;
        func_evals += j_evals;

        check_finite(&jac_f, "Jacobian")?;
        let h_mat = assemble_clarke_jacobian(&x, &f_val, &jac_f, lower, upper)?;

        // Merit gradient: grad_psi = H^T Phi
        let mut grad_psi = vec![0.0_f64; n];
        for (i, &pi) in phi.iter().enumerate() {
            if pi == 0.0 {
                continue;
            }
            let row_off = i * n;
            for j in 0..n {
                grad_psi[j] += h_mat[row_off + j] * pi;
            }
        }

        let neg_phi: Vec<f64> = phi.iter().map(|&v| -v).collect();
        let mut d = solve_linear_newton_step(n, &h_mat, &neg_phi, config)?;

        // Ensure descent direction on merit function Psi(x) = 0.5 * ||Phi(x)||_2^2
        let mut slope = neumaier_dot(&grad_psi, &d)?;
        let d_norm = norm2(&d);
        let grad_norm = norm2(&grad_psi);
        if !slope.is_finite() || slope > -1e-12 * d_norm * grad_norm {
            // Switch to scaled negative gradient
            let scale = if grad_norm > 1.0 {
                1.0 / grad_norm
            } else {
                1.0
            };
            d = grad_psi.iter().map(|&g| -g * scale).collect();
            slope = neumaier_dot(&grad_psi, &d)?;
        }

        let ref_merit = merit_history
            .iter()
            .copied()
            .fold(f64::NEG_INFINITY, f64::max);

        let mut alpha = 1.0_f64;
        let mut accepted = false;
        let mut x_trial = vec![0.0_f64; n];
        let mut best_merit = merit;
        type TrialState = (Vec<f64>, Vec<f64>, Vec<f64>, f64);
        let mut best_state: Option<TrialState> = None;

        for _ in 0..config.max_backtracks {
            for i in 0..n {
                let mut xi = x[i] + alpha * d[i];
                if config.project_to_bounds {
                    if lower[i].is_finite() && xi < lower[i] {
                        xi = lower[i];
                    }
                    if upper[i].is_finite() && xi > upper[i] {
                        xi = upper[i];
                    }
                }
                x_trial[i] = xi;
            }

            func_evals += 1;
            if let Ok(f_try) = eval(&x_trial)
                && check_finite(&f_try, "mcp_line_search").is_ok()
            {
                let phi_try = eval_mcp_phi(&x_trial, &f_try, lower, upper)?;
                let m_try = 0.5 * norm2(&phi_try).powi(2);

                if m_try < best_merit {
                    best_merit = m_try;
                    best_state = Some((x_trial.clone(), f_try.clone(), phi_try.clone(), m_try));
                }

                if m_try <= ref_merit + config.armijo_sigma * alpha * slope
                    || norm_inf(&phi_try) <= config.tolerance
                {
                    x = x_trial;
                    f_val = f_try;
                    phi = phi_try;
                    merit = m_try;
                    accepted = true;
                    break;
                }
            }
            alpha *= config.backtrack_beta;
        }

        if !accepted {
            if let Some((bx, bf, bphi, bm)) = best_state {
                x = bx;
                f_val = bf;
                phi = bphi;
                merit = bm;
            } else {
                return Err(CgeError::ConvergenceFailure {
                    solver: "Semismooth-FB-MCP",
                    iterations: iter,
                    residual: res_inf,
                    tolerance: config.tolerance,
                });
            }
        }

        res_inf = norm_inf(&phi);
        merit_history.push(merit);
        if merit_history.len() > config.nonmonotone_window.max(1) {
            merit_history.remove(0);
        }

        if res_inf <= config.tolerance {
            return Ok(McpSolution {
                x,
                f_val,
                phi,
                residual_inf: res_inf,
                merit,
                iterations: iter,
                func_evals,
                converged: true,
            });
        }
    }

    Err(CgeError::ConvergenceFailure {
        solver: "Semismooth-FB-MCP",
        iterations: config.max_iterations,
        residual: res_inf,
        tolerance: config.tolerance,
    })
}
