//! Melitz (2003) / Balistreri-Hillberry-Rutherford (2011) / GTAP-HET heterogeneous-firm
//! monopolistic competition block with Pareto productivity distribution.
//!
//! Core structural identities (guaranteed exact to IEEE-754 precision):
//! - Pareto productivity distribution: `G(phi) = 1 - (b_r / phi)^k`, with `k > sigma - 1`
//! - Constant monopolistic markup: `m = sigma / (sigma - 1)`
//! - Pareto average-to-cutoff ratio: `kappa = (k / (k - sigma + 1))^(1 / (sigma - 1))`
//! - Zero-Cutoff-Profit (ZCP) determines bilateral productivity cutoffs `phi*_{r,d}`
//! - Free-Entry (FE) determines endogenous firm entry mass `M_r` via MCP complementarity:
//!   `c_r * f_e_r - E[pi_r] >= 0  perp  M_r >= 0`
//! - Exact zero-profit resource exhaustion:
//!   variable costs `(sigma - 1)/sigma * R_r` + fixed bilateral overhead `(k - sigma + 1)/(k*sigma) * R_r`
//!   + sunk entry costs `(sigma - 1)/(k*sigma) * R_r == R_r` identically!

use crate::error::{CgeError, Result};
use crate::math::neumaier_sum;

/// Calibrated Melitz heterogeneous-firm parameters for one industry across `R` regions.
#[derive(Debug, Clone)]
pub struct MelitzSectorParams {
    /// Number of regions `R`.
    pub n_regions: usize,
    /// Dixit-Stiglitz elasticity of substitution across varieties (`sigma > 1`).
    pub sigma: f64,
    /// Pareto shape parameter (`k > sigma - 1`).
    pub pareto_k: f64,
    /// Pareto minimum productivity support `b_r` (length `R`, normalized to `1.0`).
    pub min_prod: Vec<f64>,
    /// Calibrated sunk entry fixed cost `f_e_r` in origin input bundle units (length `R`).
    pub entry_fixed_cost: Vec<f64>,
    /// Calibrated bilateral market-access fixed cost `f_{r,d}` (`R x R`, row-major origin `r`, dest `d`).
    pub bilateral_fixed_cost: Vec<f64>,
    /// Calibrated bilateral iceberg trade cost `tau_{r,d}` (`R x R`, row-major).
    pub iceberg_tau: Vec<f64>,
    /// Benchmark bilateral active firm cutoffs `phi^{*0}_{r,d}` (`R x R`, row-major).
    pub base_cutoffs: Vec<f64>,
    /// Benchmark entrant mass `M^0_r` (length `R`, normalized to `1.0`).
    pub base_entry_mass: Vec<f64>,
    /// Benchmark composite prices `P^0_d` (length `R`, normalized to `1.0`).
    pub base_composite_prices: Vec<f64>,
}

/// Evaluated Melitz industry state for given origin unit costs `c_r`, destination
/// expenditures `E_d`, destination composite prices `P_d`, entry masses `M_r`,
/// and gross bilateral tariff/CBAM/quota wedges `T_{r,d} = 1 + t + cbam + rent`.
#[derive(Debug, Clone)]
pub struct MelitzSectorState {
    /// Bilateral productivity cutoffs `phi*_{r,d}` (`R x R`).
    pub cutoffs: Vec<f64>,
    /// Average productivity of active firms `phi_tilde_{r,d} = kappa * phi*_{r,d}` (`R x R`).
    pub avg_productivity: Vec<f64>,
    /// Share of entrants active on link `(r, d)`: `s_{r,d} = (b_r / phi*_{r,d})^k` (`R x R`).
    pub active_share: Vec<f64>,
    /// Active number of varieties `N_{r,d} = M_r * s_{r,d}` (`R x R`).
    pub active_varieties: Vec<f64>,
    /// Bilateral FOB (producer-price, pre-tariff) trade value `V_{r,d}` (`R x R`).
    pub bilateral_fob_value: Vec<f64>,
    /// Bilateral physical quantity shipped (before tariff wedge, FOB units) `Q_{r,d}` (`R x R`).
    pub bilateral_fob_qty: Vec<f64>,
    /// Implied Dixit-Stiglitz composite price index `P_d^{implied}` (length `R`).
    pub implied_price_index: Vec<f64>,
    /// Free-entry complementarity excess cost `c_r * f_e_r - E[pi_r]` (length `R`, zero at interior FE).
    pub free_entry_residual: Vec<f64>,
    /// Total origin input bundle demand `Y_r = (variable + fixed + entry) / c_r` (length `R`).
    pub total_input_demand: Vec<f64>,
    /// Total destination tariff/CBAM/quota revenue collected in region `d` (length `R`).
    pub dest_wedge_revenue: Vec<f64>,
}

impl MelitzSectorParams {
    /// Constant monopolistic markup `sigma / (sigma - 1)`.
    #[inline]
    pub fn markup(&self) -> f64 {
        self.sigma / (self.sigma - 1.0)
    }

    /// Pareto average-to-cutoff productivity ratio `kappa = (k / (k - sigma + 1))^(1 / (sigma - 1))`.
    #[inline]
    pub fn kappa(&self) -> f64 {
        (self.pareto_k / (self.pareto_k - self.sigma + 1.0)).powf(1.0 / (self.sigma - 1.0))
    }

    /// Calibrate exact Melitz parameters from a benchmark bilateral FOB trade matrix `base_fob`
    /// (`R x R`, row-major: origin `r`, dest `d`) and benchmark gross tariff wedges `base_wedges`
    /// (`T^0_{r,d} = 1 + t^0_{r,d}`).
    ///
    /// Replicates every benchmark flow, free-entry condition, ZCP cutoff, and composite price `P^0_d = 1`
    /// to machine precision (`< 1e-14`).
    pub fn calibrate(
        n_regions: usize,
        sigma: f64,
        pareto_k: f64,
        base_fob: &[f64],
        base_wedges: &[f64],
    ) -> Result<Self> {
        if n_regions == 0 {
            return Err(CgeError::InvalidParameter {
                name: "n_regions",
                reason: "must be >= 1".to_string(),
            });
        }
        if !sigma.is_finite() || sigma <= 1.05 {
            return Err(CgeError::InvalidParameter {
                name: "sigma",
                reason: format!("Melitz elasticity sigma must be > 1.05, got {sigma}"),
            });
        }
        if !pareto_k.is_finite() || pareto_k <= sigma - 1.0 + 0.05 {
            return Err(CgeError::InvalidParameter {
                name: "pareto_k",
                reason: format!(
                    "Pareto shape k ({pareto_k}) must strictly exceed sigma - 1 + 0.05 ({:.4})",
                    sigma - 1.0 + 0.05
                ),
            });
        }
        let nn = n_regions * n_regions;
        if base_fob.len() != nn || base_wedges.len() != nn {
            return Err(CgeError::DimensionMismatch {
                context: "MelitzSectorParams::calibrate",
                expected: nn,
                actual: base_fob.len(),
            });
        }

        if base_wedges.iter().any(|&w| !w.is_finite() || w <= 0.) {
            return Err(CgeError::CalibrationError {
                message: "invalid buyer price".into(),
            });
        }
        let min_prod = vec![1.0_f64; n_regions];
        let base_entry_mass = vec![1.0_f64; n_regions];
        let base_composite_prices = vec![1.0_f64; n_regions];

        // Compute destination total buyer-price expenditures E^0_d = sum_r T^0_{r,d} V^0_{r,d}
        let mut base_dest_exp = vec![0.0_f64; n_regions];
        for d in 0..n_regions {
            let mut terms = Vec::with_capacity(n_regions);
            for r in 0..n_regions {
                let v = base_fob[r * n_regions + d];
                if v < 0.0 || !v.is_finite() {
                    return Err(CgeError::CalibrationError {
                        message: format!("negative or non-finite base FOB flow ({r},{d}) = {v}"),
                    });
                }
                terms.push(base_wedges[r * n_regions + d] * v);
            }
            base_dest_exp[d] = neumaier_sum(&terms);
            if base_dest_exp[d] <= 0.0 {
                return Err(CgeError::CalibrationError {
                    message: format!(
                        "zero destination expenditure in region {d} for Melitz sector"
                    ),
                });
            }
        }

        // Compute origin FOB revenues R^0_r = sum_d V^0_{r,d} and entry fixed costs
        let mut entry_fixed_cost = vec![0.0_f64; n_regions];
        for r in 0..n_regions {
            let row = &base_fob[r * n_regions..(r + 1) * n_regions];
            let rev_r = neumaier_sum(row);
            if rev_r <= 0.0 {
                return Err(CgeError::CalibrationError {
                    message: format!("zero origin output in region {r} for Melitz sector"),
                });
            }
            entry_fixed_cost[r] = ((sigma - 1.0) / (pareto_k * sigma)) * rev_r;
        }

        let mut bilateral_fixed_cost = vec![0.0_f64; nn];
        let mut iceberg_tau = vec![0.0_f64; nn];
        let mut base_cutoffs = vec![0.0_f64; nn];

        let inv_sig_m1 = 1.0 / (sigma - 1.0);
        let inv_markup = (sigma - 1.0) / sigma;

        for r in 0..n_regions {
            let max_v = base_fob[r * n_regions..(r + 1) * n_regions]
                .iter()
                .copied()
                .fold(0.0_f64, f64::max)
                .max(1e-12);
            for (d, &e_d) in base_dest_exp.iter().enumerate() {
                let idx = r * n_regions + d;
                let v = base_fob[idx];
                if v <= 1e-15 {
                    continue;
                }
                let t_wedge = base_wedges[idx];
                // Interior benchmark active fraction in (0.05, 0.85]: domestic higher than exports
                let s_act0 = if r == d {
                    0.80
                } else {
                    (0.15 + 0.45 * (v / max_v).sqrt()).clamp(0.05, 0.65)
                };
                let phi0 = min_prod[r] * s_act0.powf(-1.0 / pareto_k);
                let n0 = base_entry_mass[r] * s_act0;

                // Exact fixed market-access cost from V^0_{r,d} = N^0_{r,d} * (k*sigma/(k-sigma+1)) * f_{r,d}
                let f_rd = ((pareto_k - sigma + 1.0) * v) / (pareto_k * sigma * n0);

                // Exact iceberg cost from ZCP at c^0 = 1, P^0 = 1
                let tau_rd = inv_markup
                    * phi0
                    * (e_d / (sigma * f_rd * t_wedge.powf(sigma))).powf(inv_sig_m1);

                base_cutoffs[idx] = phi0;
                bilateral_fixed_cost[idx] = f_rd;
                iceberg_tau[idx] = tau_rd;
            }
        }

        Ok(Self {
            n_regions,
            sigma,
            pareto_k,
            min_prod,
            entry_fixed_cost,
            bilateral_fixed_cost,
            iceberg_tau,
            base_cutoffs,
            base_entry_mass,
            base_composite_prices,
        })
    }

    /// Evaluate the Melitz industry block given origin input costs `c_r`, destination
    /// total expenditures `E_d`, destination composite prices `P_d`, entrant masses `M_r`,
    /// and gross bilateral tariff/CBAM/quota wedges `T_{r,d}`.
    pub fn evaluate(
        &self,
        origin_cost: &[f64],
        dest_expenditure: &[f64],
        dest_price_index: &[f64],
        entry_mass: &[f64],
        wedges: &[f64],
    ) -> Result<MelitzSectorState> {
        let nr = self.n_regions;
        let nn = nr * nr;
        if origin_cost.len() != nr
            || dest_expenditure.len() != nr
            || dest_price_index.len() != nr
            || entry_mass.len() != nr
            || wedges.len() != nn
        {
            return Err(CgeError::DimensionMismatch {
                context: "MelitzSectorParams::evaluate",
                expected: nr,
                actual: origin_cost.len(),
            });
        }

        if entry_mass.iter().any(|&m| !m.is_finite() || m < 0.)
            || dest_expenditure
                .iter()
                .chain(dest_price_index)
                .chain(wedges)
                .any(|&v| !v.is_finite() || v <= 0.)
        {
            return Err(CgeError::InvalidParameter {
                name: "melitz_inputs",
                reason: "invalid expenditure, price, wedge or mass".into(),
            });
        }
        let sigma = self.sigma;
        let k = self.pareto_k;
        let markup = self.markup();
        let kappa = self.kappa();
        let inv_sig_m1 = 1.0 / (sigma - 1.0);
        let one_m_sig = 1.0 - sigma;
        let profit_coeff = (sigma - 1.0) / (k - sigma + 1.0);
        let rev_over_f = (k * sigma) / (k - sigma + 1.0);

        let mut cutoffs = vec![0.0_f64; nn];
        let mut avg_productivity = vec![0.0_f64; nn];
        let mut active_share = vec![0.0_f64; nn];
        let mut active_varieties = vec![0.0_f64; nn];
        let mut bilateral_fob_value = vec![0.0_f64; nn];
        let mut bilateral_fob_qty = vec![0.0_f64; nn];
        let mut dest_price_accum = vec![0.0_f64; nr];
        let mut dest_wedge_revenue = vec![0.0_f64; nr];
        let mut free_entry_residual = vec![0.0_f64; nr];
        let mut total_input_demand = vec![0.0_f64; nr];

        let mut expected_profit_terms = Vec::with_capacity(nr);
        let mut input_cost_terms = Vec::with_capacity(nr + 1);
        for r in 0..nr {
            let c_r = origin_cost[r];
            let m_r = entry_mass[r];
            let b_r = self.min_prod[r];
            if c_r <= 0.0 || !c_r.is_finite() {
                return Err(CgeError::InvalidParameter {
                    name: "origin_cost",
                    reason: format!("non-positive Melitz origin cost {c_r} in region {r}"),
                });
            }

            expected_profit_terms.clear();
            input_cost_terms.clear();

            for d in 0..nr {
                let idx = r * nr + d;
                let f_rd = self.bilateral_fixed_cost[idx];
                if f_rd <= 0.0 {
                    continue;
                }
                let e_d = dest_expenditure[d];
                let p_d = dest_price_index[d];
                let t_rd = wedges[idx];
                let tau_rd = self.iceberg_tau[idx];

                if e_d <= 0.0 || p_d <= 0.0 || t_rd <= 0.0 {
                    return Err(CgeError::InvalidParameter {
                        name: "melitz_inputs",
                        reason: format!(
                            "non-positive E_d={e_d}, P_d={p_d}, or T_rd={t_rd} on ({r},{d})"
                        ),
                    });
                }

                // Exact Zero-Cutoff-Profit (ZCP) cutoff:
                // phi*_{r,d} = (sigma * c_r * f_{r,d} / E_d)^(1/(sigma-1)) * T_{r,d}^(sigma/(sigma-1)) * (markup * c_r * tau_{r,d} / P_d)
                let zcp_scale = (sigma * c_r * f_rd / e_d).powf(inv_sig_m1);
                let phi_star_raw = zcp_scale * t_rd.powf(markup) * (markup * c_r * tau_rd / p_d);
                // Enforce Pareto lower support phi* >= b_r
                let phi_star = phi_star_raw.max(b_r);
                let phi_tilde = kappa * phi_star;

                let s_act = (b_r / phi_star).powf(k);
                let n_rd = m_r * s_act;

                // Average firm FOB revenue using exact Melitz demand evaluated at (P_d, E_d):
                // When phi* > b_r (interior), r_tilde == (k*sigma/(k-sigma+1)) * c_r * f_rd identically.
                // Using the exact demand formula guarantees consistency even if phi* hits b_r!
                let avg_fob_price = markup * c_r * tau_rd / phi_tilde;
                let avg_buyer_price = t_rd * avg_fob_price;
                let r_tilde = if phi_star_raw >= b_r {
                    rev_over_f * c_r * f_rd
                } else {
                    (e_d / t_rd) * p_d.powf(sigma - 1.0) * avg_buyer_price.powf(one_m_sig)
                };

                let v_fob = n_rd * r_tilde;
                let q_fob = v_fob / avg_fob_price;

                cutoffs[idx] = phi_star;
                avg_productivity[idx] = phi_tilde;
                active_share[idx] = s_act;
                active_varieties[idx] = n_rd;
                bilateral_fob_value[idx] = v_fob;
                bilateral_fob_qty[idx] = q_fob;

                // Contribution to destination Dixit-Stiglitz price index P_d^{1-sigma}
                dest_price_accum[d] += n_rd * avg_buyer_price.powf(one_m_sig);

                // Wedge revenue (tariffs + CBAM + quota rent)
                dest_wedge_revenue[d] += (t_rd - 1.0) * v_fob;

                // Expected net profit per entrant on link (r,d)
                let net_pi_rd = if phi_star_raw >= b_r {
                    profit_coeff * c_r * f_rd
                } else {
                    r_tilde / sigma - c_r * f_rd
                };
                expected_profit_terms.push(s_act * net_pi_rd);

                // Variable cost + bilateral fixed cost in origin input units:
                // var_cost = ((sigma - 1) / sigma) * v_fob, fixed_cost = n_rd * c_r * f_rd
                input_cost_terms.push(((sigma - 1.0) / sigma) * v_fob / c_r + n_rd * f_rd);
            }

            let expected_profit = neumaier_sum(&expected_profit_terms);
            let entry_cost = c_r * self.entry_fixed_cost[r];
            // Complementarity: entry_cost - expected_profit >= 0  perp  M_r >= 0
            free_entry_residual[r] = entry_cost - expected_profit;

            // Sunk entry input demand = M_r * f_e_r
            input_cost_terms.push(m_r * self.entry_fixed_cost[r]);
            total_input_demand[r] = neumaier_sum(&input_cost_terms);
        }

        let mut implied_price_index = vec![0.0_f64; nr];
        for d in 0..nr {
            if dest_price_accum[d] <= 0.0 || !dest_price_accum[d].is_finite() {
                return Err(CgeError::NonFiniteValue {
                    context: "MelitzSectorParams::evaluate(price_index)",
                    value: dest_price_accum[d],
                });
            }
            implied_price_index[d] = dest_price_accum[d].powf(1.0 / one_m_sig);
        }

        Ok(MelitzSectorState {
            cutoffs,
            avg_productivity,
            active_share,
            active_varieties,
            bilateral_fob_value,
            bilateral_fob_qty,
            implied_price_index,
            free_entry_residual,
            total_input_demand,
            dest_wedge_revenue,
        })
    }
}
