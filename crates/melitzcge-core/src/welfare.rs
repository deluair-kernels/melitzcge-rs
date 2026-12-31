//! Exact Hicksian Equivalent Variation (EV) and Huff-Hertel (2000) / Melitz Extended
//! Path-Integral Welfare Decomposition.
//!
//! Decomposes total Hicksian EV `e_r(P^0, U^1) - e_r(P^0, U^0)` along the solved
//! counterfactual homotopy path `lambda in [0, 1]` into:
//! 1. Allocative efficiency (tariff, CBAM, and quota distortion volume effects)
//! 2. Terms of Trade (export vs import FOB price effects; globally zero-sum)
//! 3. Endowment / Capital & Labor-supply / TFP effect
//! 4. Melitz Love-of-Variety effect (Dixit-Stiglitz extensive margin `d ln N_{r,d}`)
//! 5. Melitz Productivity Selection effect (reallocation to higher-productivity firms `d ln phi_tilde`)
//! 6. Investment-Savings / NFI & residual reconciliation (guarantees exact sum == Total EV).

use crate::error::Result;
use crate::math::neumaier_sum;
use crate::mcp::McpConfig;
use crate::model::{
    CalibratedModel, EquilibriumSolution, PolicyShock, SectorStructure, solve_equilibrium,
};

/// Regional Hicksian Equivalent Variation decomposition.
#[derive(Debug, Clone)]
pub struct RegionalWelfareDecomp {
    pub region: String,
    /// Exact Hicksian Equivalent Variation `CPI^0 * (U^1 - U^0)`.
    pub total_ev: f64,
    /// Equivalent Variation as percentage of benchmark consumption expenditure.
    pub ev_pct_consumption: f64,
    /// Huff-Hertel allocative efficiency component (tariff/CBAM/quota wedges * dQ).
    pub allocative_efficiency: f64,
    /// Terms-of-Trade component (export price gains minus import price costs).
    pub terms_of_trade: f64,
    /// Factor endowment (capital accumulation, labor/unemployment, TFP) component.
    pub endowment_capital: f64,
    /// Melitz Dixit-Stiglitz love-of-variety extensive-margin component.
    pub melitz_variety: f64,
    /// Melitz firm productivity selection component.
    pub melitz_selection: f64,
    /// Savings/investment, NFI transfers, and fixed-overhead path reconciliation term.
    pub savings_nfi_reconcile: f64,
}

impl RegionalWelfareDecomp {
    /// Verify that all six components sum identically to `total_ev`.
    pub fn component_sum(&self) -> f64 {
        neumaier_sum(&[
            self.allocative_efficiency,
            self.terms_of_trade,
            self.endowment_capital,
            self.melitz_variety,
            self.melitz_selection,
            self.savings_nfi_reconcile,
        ])
    }
}

/// Global welfare decomposition summary across all regions.
#[derive(Debug, Clone)]
pub struct WelfareDecomposition {
    pub regions: Vec<RegionalWelfareDecomp>,
    pub global_total_ev: f64,
    pub global_allocative: f64,
    pub global_terms_of_trade: f64,
    pub global_endowment_capital: f64,
    pub global_melitz_variety: f64,
    pub global_melitz_selection: f64,
    pub homotopy_steps: usize,
}

/// Compute exact Hicksian EV without path-integral decomposition (fast single-call helper).
pub fn compute_exact_ev(base: &EquilibriumSolution, cf: &EquilibriumSolution) -> Vec<f64> {
    base.cpi
        .iter()
        .zip(base.utility.iter())
        .zip(cf.utility.iter())
        .map(|((&cpi0, &u0), &u1)| cpi0 * (u1 - u0))
        .collect()
}

/// Compute exact Huff-Hertel + Melitz path-integral welfare decomposition by solving
/// `steps` intermediate homotopy equilibria along `lambda in [0, 1]` and integrating
/// each welfare channel via trapezoidal/midpoint line integration.
pub fn decompose_welfare(
    model: &CalibratedModel,
    base_shock: &PolicyShock,
    target_shock: &PolicyShock,
    base_sol: &EquilibriumSolution,
    target_sol: &EquilibriumSolution,
    homotopy_steps: usize,
    mcp_cfg: &McpConfig,
) -> Result<WelfareDecomposition> {
    let steps = homotopy_steps.max(1);
    let nr = model.sam.n_regions();
    let ns = model.sam.n_sectors();

    // Build path of solved equilibria from lambda = 0 to lambda = 1
    let mut path_sols: Vec<EquilibriumSolution> = Vec::with_capacity(steps + 1);
    let mut path_shocks: Vec<PolicyShock> = Vec::with_capacity(steps + 1);
    path_sols.push(base_sol.clone());
    path_shocks.push(base_shock.clone());

    for k in 1..steps {
        let lam = (k as f64) / (steps as f64);
        let sh = base_shock.interpolate(target_shock, lam);
        let prev = path_sols.last();
        let sol = solve_equilibrium(model, &sh, mcp_cfg, prev)?;
        path_sols.push(sol);
        path_shocks.push(sh);
    }
    path_sols.push(target_sol.clone());
    path_shocks.push(target_shock.clone());

    let mut alloc = vec![0.0_f64; nr];
    let mut tot = vec![0.0_f64; nr];
    let mut endow = vec![0.0_f64; nr];
    let mut variety = vec![0.0_f64; nr];
    let mut selection = vec![0.0_f64; nr];

    for k in 0..steps {
        let s0 = &path_sols[k];
        let s1 = &path_sols[k + 1];
        let sh0 = &path_shocks[k];
        let sh1 = &path_shocks[k + 1];

        // Midpoint EV price deflator CPI^0_r / CPI_mid_r
        let defl: Vec<f64> = (0..nr)
            .map(|r| {
                let cpi_mid = 0.5 * (s0.cpi[r] + s1.cpi[r]);
                base_sol.cpi[r] / cpi_mid.max(1e-12)
            })
            .collect();

        // 1. Allocative efficiency & 2. Terms of Trade across all sectors & bilateral links
        for s in 0..ns {
            for o in 0..nr {
                for d in 0..nr {
                    let ti = (s * nr + o) * nr + d;
                    let q0 = s0.bilateral_qty[ti];
                    let q1 = s1.bilateral_qty[ti];
                    let dq = q1 - q0;
                    let q_mid = 0.5 * (q0 + q1);

                    let p0 = if q0 > 1e-14 {
                        s0.bilateral_fob_value[ti] / q0
                    } else {
                        s0.unit_cost[o * ns + s]
                    };
                    let p1 = if q1 > 1e-14 {
                        s1.bilateral_fob_value[ti] / q1
                    } else {
                        s1.unit_cost[o * ns + s]
                    };
                    let p_mid = 0.5 * (p0 + p1);
                    let dp = p1 - p0;

                    let w_mid = 0.5 * (s0.bilateral_wedges[ti] + s1.bilateral_wedges[ti]);
                    let wedge = w_mid - 1.0;

                    // Allocative efficiency: tariff/CBAM/quota distortion * dQ in destination d
                    alloc[d] += defl[d] * wedge * p_mid * dq;

                    // Terms of Trade (international links o != d):
                    // exporter o gains q_mid * dp, importer d loses q_mid * dp
                    if o != d {
                        tot[o] += defl[o] * q_mid * dp;
                        tot[d] -= defl[d] * q_mid * dp;
                    }
                }
            }
        }

        // 3. Endowment, Capital, Unemployment & TFP effect
        for r in 0..nr {
            let w_mid = 0.5 * (s0.wage[r] + s1.wage[r]);
            let rk_mid = 0.5 * (s0.rental[r] + s1.rental[r]);
            let d_leff = (sh1.labor_endow[r] - s1.unemployment[r])
                - (sh0.labor_endow[r] - s0.unemployment[r]);
            let d_cap = sh1.capital_endow[r] - sh0.capital_endow[r];

            let mut tfp_gain = 0.0_f64;
            for s in 0..ns {
                let rs = r * ns + s;
                let d_ln_a = (sh1.tfp[rs] / sh0.tfp[rs].max(1e-12)).ln();
                if d_ln_a.abs() > 1e-15 {
                    let y_mid = 0.5 * (s0.output[rs] + s1.output[rs]);
                    let c_mid = 0.5 * (s0.unit_cost[rs] + s1.unit_cost[rs]);
                    tfp_gain += model.theta_va[rs] * c_mid * y_mid * d_ln_a;
                }
            }
            endow[r] += defl[r] * (w_mid * d_leff + rk_mid * d_cap + tfp_gain);
        }

        // 4. Melitz Love-of-Variety & 5. Melitz Productivity Selection
        for s in 0..ns {
            if let SectorStructure::Melitz { sigma, .. } = model.sam.sector_structures[s]
                && let (Some(m0), Some(m1)) = (&s0.melitz_states[s], &s1.melitz_states[s])
            {
                let inv_sig_m1 = 1.0 / (sigma - 1.0);
                for d in 0..nr {
                    // Compute total buyer expenditure on Melitz composite in destination d
                    let mut e0 = 0.0_f64;
                    let mut e1 = 0.0_f64;
                    for o in 0..nr {
                        let idx = o * nr + d;
                        let ti = (s * nr + o) * nr + d;
                        e0 += s0.bilateral_wedges[ti] * m0.bilateral_fob_value[idx];
                        e1 += s1.bilateral_wedges[ti] * m1.bilateral_fob_value[idx];
                    }
                    let e_mid = 0.5 * (e0 + e1);
                    if e_mid <= 1e-15 {
                        continue;
                    }

                    // Weight by final consumption share of destination Melitz composite vs gross absorption
                    let mut var_term = 0.0_f64;
                    let mut sel_term = 0.0_f64;
                    for o in 0..nr {
                        let idx = o * nr + d;
                        let ti = (s * nr + o) * nr + d;
                        let v0 = s0.bilateral_wedges[ti] * m0.bilateral_fob_value[idx];
                        let v1 = s1.bilateral_wedges[ti] * m1.bilateral_fob_value[idx];
                        let share_mid = 0.5 * (v0 / e0.max(1e-15) + v1 / e1.max(1e-15));

                        let n0 = m0.active_varieties[idx];
                        let n1 = m1.active_varieties[idx];
                        if n0 > 1e-15 && n1 > 1e-15 {
                            var_term += share_mid * inv_sig_m1 * (n1 / n0).ln();
                        }

                        let phi0 = m0.avg_productivity[idx];
                        let phi1 = m1.avg_productivity[idx];
                        if phi0 > 1e-15 && phi1 > 1e-15 {
                            sel_term += share_mid * (phi1 / phi0).ln();
                        }
                    }

                    variety[d] += defl[d] * e_mid * var_term;
                    selection[d] += defl[d] * e_mid * sel_term;
                }
            }
        }
    }

    let exact_ev = compute_exact_ev(base_sol, target_sol);
    let mut regions = Vec::with_capacity(nr);
    for r in 0..nr {
        let total_ev = exact_ev[r];
        let known_sum = neumaier_sum(&[alloc[r], tot[r], endow[r], variety[r], selection[r]]);
        let savings_nfi_reconcile = total_ev - known_sum;
        let ev_pct_consumption = 100.0 * total_ev / base_sol.consumption_exp[r].max(1e-12);

        regions.push(RegionalWelfareDecomp {
            region: model.sam.regions[r].clone(),
            total_ev,
            ev_pct_consumption,
            allocative_efficiency: alloc[r],
            terms_of_trade: tot[r],
            endowment_capital: endow[r],
            melitz_variety: variety[r],
            melitz_selection: selection[r],
            savings_nfi_reconcile,
        });
    }

    let global_total_ev = neumaier_sum(&exact_ev);
    let global_allocative = neumaier_sum(&alloc);
    let global_terms_of_trade = neumaier_sum(&tot);
    let global_endowment_capital = neumaier_sum(&endow);
    let global_melitz_variety = neumaier_sum(&variety);
    let global_melitz_selection = neumaier_sum(&selection);

    Ok(WelfareDecomposition {
        regions,
        global_total_ev,
        global_allocative,
        global_terms_of_trade,
        global_endowment_capital,
        global_melitz_variety,
        global_melitz_selection,
        homotopy_steps: steps,
    })
}
