//! Armington nested-CES and Constant Elasticity of Transformation (CET) trade & production blocks.
//!
//! Uses Rutherford's MPSGE calibrated share form so that benchmark prices (`p_i = 1`) replicate
//! base SAM flows to IEEE-754 machine precision (`< 1e-14`), while smoothly handling the
//! Cobb-Douglas limit (`sigma -> 1`).

use crate::error::{CgeError, Result};
use crate::math::neumaier_sum;

#[derive(Default)]
struct Compensated {
    sum: f64,
    correction: f64,
}
impl Compensated {
    fn push(&mut self, x: f64) {
        let t = self.sum + x;
        self.correction += if self.sum.abs() >= x.abs() {
            (self.sum - t) + x
        } else {
            (x - t) + self.sum
        };
        self.sum = t;
    }
    fn total(self) -> f64 {
        self.sum + self.correction
    }
}

const CD_EPS: f64 = 1e-7;

/// Validate that CES/CET shares are non-negative and sum to 1 (within tolerance).
pub fn validate_shares(shares: &[f64], context: &'static str) -> Result<()> {
    if shares.is_empty() {
        return Err(CgeError::InvalidParameter {
            name: context,
            reason: "share slice must not be empty".to_string(),
        });
    }
    for &s in shares {
        if !s.is_finite() || s < 0.0 {
            return Err(CgeError::InvalidParameter {
                name: context,
                reason: format!("invalid share {s}"),
            });
        }
    }
    let total = neumaier_sum(shares);
    if (total - 1.0).abs() > 1e-6 {
        return Err(CgeError::InvalidParameter {
            name: context,
            reason: format!("shares sum to {total:.12}, expected 1.0"),
        });
    }
    Ok(())
}

/// Calibrated-share CES unit cost (dual price index):
///
/// `P(p) = (sum_i theta_i * (p_i / p0_i)^(1 - sigma))^(1 / (1 - sigma))`
///
/// For `|sigma - 1| < 1e-7`, evaluates the exact Cobb-Douglas limit
/// `exp(sum_i theta_i * ln(p_i / p0_i))`.
pub fn ces_unit_cost(
    shares: &[f64],
    prices: &[f64],
    base_prices: &[f64],
    sigma: f64,
) -> Result<f64> {
    let n = shares.len();
    if prices.len() != n || base_prices.len() != n {
        return Err(CgeError::DimensionMismatch {
            context: "ces_unit_cost",
            expected: n,
            actual: prices.len(),
        });
    }
    if !sigma.is_finite() || sigma < 0.0 {
        return Err(CgeError::InvalidParameter {
            name: "sigma",
            reason: format!("CES elasticity must be >= 0, got {sigma}"),
        });
    }

    if (sigma - 1.0).abs() < CD_EPS {
        let mut terms = Compensated::default();
        for i in 0..n {
            if shares[i] <= 0.0 {
                continue;
            }
            if prices[i] <= 0.0 || base_prices[i] <= 0.0 {
                return Err(CgeError::InvalidParameter {
                    name: "prices",
                    reason: format!("non-positive price {} at index {i}", prices[i]),
                });
            }
            terms.push(shares[i] * (prices[i] / base_prices[i]).ln());
        }
        return Ok(terms.total().exp());
    }

    let exp_p = 1.0 - sigma;
    let mut terms = Compensated::default();
    for i in 0..n {
        if shares[i] <= 0.0 {
            continue;
        }
        if prices[i] <= 0.0 || base_prices[i] <= 0.0 {
            return Err(CgeError::InvalidParameter {
                name: "prices",
                reason: format!("non-positive price {} at index {i}", prices[i]),
            });
        }
        terms.push(shares[i] * (prices[i] / base_prices[i]).powf(exp_p));
    }
    let acc = terms.total();
    if acc <= 0.0 || !acc.is_finite() {
        return Err(CgeError::NonFiniteValue {
            context: "ces_unit_cost",
            value: acc,
        });
    }
    Ok(acc.powf(1.0 / exp_p))
}

/// Shephard's lemma conditional CES input demands given composite quantity `q` and unit cost `p_comp`:
///
/// `x_i = q * (theta_i / p0_i) * (p_comp / (p_i / p0_i))^sigma`
///
/// Exact Euler identity: `sum_i p_i * x_i == p_comp * q` holds to machine precision.
pub fn ces_demands(
    shares: &[f64],
    prices: &[f64],
    base_prices: &[f64],
    sigma: f64,
    q: f64,
    p_comp: f64,
) -> Result<Vec<f64>> {
    let n = shares.len();
    if prices.len() != n || base_prices.len() != n {
        return Err(CgeError::DimensionMismatch {
            context: "ces_demands",
            expected: n,
            actual: prices.len(),
        });
    }
    let mut out = vec![0.0_f64; n];
    for i in 0..n {
        if shares[i] <= 0.0 {
            continue;
        }
        let rel_p = prices[i] / base_prices[i];
        out[i] = q * (shares[i] / base_prices[i]) * (p_comp / rel_p).powf(sigma);
    }
    Ok(out)
}

/// Armington two-nest trade composite:
/// - Lower nest: bilateral imports from partner regions `r != d` with elasticity `sigma_m`
/// - Upper nest: domestic variety `d` vs import composite with elasticity `sigma_d`
///
/// Returns `(p_composite, p_import_bundle, bilateral_quantities)` where `bilateral_quantities[r]`
/// is the quantity demanded from origin `r` (with `r == dest` being domestic demand).
#[allow(clippy::too_many_arguments)]
pub fn armington_nested_block(
    dest: usize,
    base_dom_share: f64,
    base_imp_shares: &[f64],
    buyer_prices: &[f64],
    base_buyer_prices: &[f64],
    sigma_d: f64,
    sigma_m: f64,
    composite_qty: f64,
) -> Result<(f64, f64, Vec<f64>)> {
    let n_reg = buyer_prices.len();
    if dest >= n_reg || base_imp_shares.len() != n_reg || base_buyer_prices.len() != n_reg {
        return Err(CgeError::DimensionMismatch {
            context: "armington_nested_block",
            expected: n_reg,
            actual: base_imp_shares.len(),
        });
    }

    let imp_share_top = (1.0 - base_dom_share).max(0.0);
    let mut p_imp = 1.0_f64;
    if imp_share_top > 1e-14 {
        p_imp = ces_unit_cost(base_imp_shares, buyer_prices, base_buyer_prices, sigma_m)?;
    }

    let top_shares = [base_dom_share, imp_share_top];
    let top_prices = [buyer_prices[dest], p_imp];
    let top_base = [base_buyer_prices[dest], 1.0];
    let p_comp = ces_unit_cost(&top_shares, &top_prices, &top_base, sigma_d)?;

    let mut q_bilateral = vec![0.; n_reg];
    q_bilateral[dest] = composite_qty
        * (base_dom_share / top_base[0])
        * (p_comp / (top_prices[0] / top_base[0])).powf(sigma_d);
    if imp_share_top > 1e-14 {
        let imports = composite_qty * imp_share_top * (p_comp / p_imp).powf(sigma_d);
        for r in 0..n_reg {
            if r != dest && base_imp_shares[r] > 0. {
                let base = base_buyer_prices[r];
                q_bilateral[r] = imports
                    * (base_imp_shares[r] / base)
                    * (p_imp / (buyer_prices[r] / base)).powf(sigma_m);
            }
        }
    }

    Ok((p_comp, p_imp, q_bilateral))
}

/// Constant Elasticity of Transformation (CET) unit revenue index (`omega > 0`):
///
/// `P_rev(p) = (sum_j alpha_j * (p_j / p0_j)^(1 + omega))^(1 / (1 + omega))`
///
/// Higher `omega` implies greater ease of shifting output across domestic vs export markets.
pub fn cet_unit_revenue(
    shares: &[f64],
    prices: &[f64],
    base_prices: &[f64],
    omega: f64,
) -> Result<f64> {
    let n = shares.len();
    if prices.len() != n || base_prices.len() != n {
        return Err(CgeError::DimensionMismatch {
            context: "cet_unit_revenue",
            expected: n,
            actual: prices.len(),
        });
    }
    if !omega.is_finite() || omega <= 0.0 {
        return Err(CgeError::InvalidParameter {
            name: "omega",
            reason: format!("CET transformation elasticity must be > 0, got {omega}"),
        });
    }
    let exp_p = 1.0 + omega;
    let mut terms = Compensated::default();
    for i in 0..n {
        if shares[i] <= 0.0 {
            continue;
        }
        if prices[i] <= 0.0 || base_prices[i] <= 0.0 {
            return Err(CgeError::InvalidParameter {
                name: "prices",
                reason: format!("non-positive CET price {} at index {i}", prices[i]),
            });
        }
        terms.push(shares[i] * (prices[i] / base_prices[i]).powf(exp_p));
    }
    let acc = terms.total();
    if acc <= 0.0 || !acc.is_finite() {
        return Err(CgeError::NonFiniteValue {
            context: "cet_unit_revenue",
            value: acc,
        });
    }
    Ok(acc.powf(1.0 / exp_p))
}

/// Hotelling's lemma CET supply allocation across destinations:
///
/// `y_j = Y * (alpha_j / p0_j) * ((p_j / p0_j) / P_rev)^omega`
///
/// Exact revenue identity: `sum_j p_j * y_j == P_rev * Y`.
pub fn cet_supplies(
    shares: &[f64],
    prices: &[f64],
    base_prices: &[f64],
    omega: f64,
    total_output: f64,
    p_rev: f64,
) -> Result<Vec<f64>> {
    let n = shares.len();
    if prices.len() != n || base_prices.len() != n {
        return Err(CgeError::DimensionMismatch {
            context: "cet_supplies",
            expected: n,
            actual: prices.len(),
        });
    }
    let mut out = vec![0.0_f64; n];
    for i in 0..n {
        if shares[i] <= 0.0 {
            continue;
        }
        let rel_p = prices[i] / base_prices[i];
        out[i] = total_output * (shares[i] / base_prices[i]) * (rel_p / p_rev).powf(omega);
    }
    Ok(out)
}
