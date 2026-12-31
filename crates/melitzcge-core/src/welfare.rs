//! Exact Hicksian Equivalent Variation (EV) and Huff-Hertel (2000) / Melitz Extended
//! Path-Integral Welfare Decomposition.
//!
//! Decomposes total Hicksian EV `e_r(P^0, U^1) - e_r(P^0, U^0)` along the solved
//! counterfactual homotopy path `lambda in [0, 1]` into:
//! 1. Allocative efficiency (tariff, CBAM, and quota distortion volume effects)
//! 2. Terms of Trade (before regional deflation, export and import effects cancel)
//! 3. Endowment / Capital & Labor-supply / TFP effect
//! 4. Melitz Love-of-Variety effect (Dixit-Stiglitz extensive margin `d ln N_{r,d}`)
//! 5. Melitz Productivity Selection effect (reallocation to higher-productivity firms `d ln phi_tilde`)
//! 6. Investment prices, savings, net foreign income and international rent transfers.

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
    /// Investment price, savings, NFI and exported quota rents.
    pub savings_nfi_reconcile: f64,
    /// Discrete CES/CET substitution terms, vanishing as smooth steps shrink.
    pub substitution: f64,
}

impl RegionalWelfareDecomp {
    /// Verify that all components sum identically to `total_ev`.
    pub fn component_sum(&self) -> f64 {
        neumaier_sum(&[
            self.allocative_efficiency,
            self.terms_of_trade,
            self.endowment_capital,
            self.melitz_variety,
            self.melitz_selection,
            self.savings_nfi_reconcile,
            self.substitution,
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

/// Discrete Huff-Hertel-style accounting. Each step uses Δ(xy) = mean(x)Δy + mean(y)Δx.
/// The sum is exact up to equilibrium and rounding errors. Individual channels depend on the path.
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

    let mut alloc = vec![0.; nr];
    let mut tot = vec![0.; nr];
    let mut endow = vec![0.; nr];
    let mut variety = vec![0.; nr];
    let mut selection = vec![0.; nr];
    let mut savings = vec![0.; nr];
    let mut substitution = vec![0.; nr];
    let mid = |a: f64, b: f64| 0.5 * (a + b);
    let mut sh0 = base_shock.clone();
    let mut s0 = base_sol.clone();
    for k in 1..=steps {
        let sh1 = base_shock.interpolate_for_model(target_shock, k as f64 / steps as f64, model);
        let s1 = if k == steps {
            target_sol.clone()
        } else {
            solve_equilibrium(model, &sh1, mcp_cfg, Some(&s0))?
        };
        let defl: Vec<_> = (0..nr)
            .map(|r| base_sol.cpi[r] / mid(s0.cpi[r], s1.cpi[r]))
            .collect();
        for r in 0..nr {
            let l0 = sh0.labor_endow[r] - s0.unemployment[r];
            let l1 = sh1.labor_endow[r] - s1.unemployment[r];
            let mut factor = s1.wage[r] * l1 - s0.wage[r] * l0
                + s1.rental[r] * sh1.capital_endow[r]
                - s0.rental[r] * sh0.capital_endow[r];
            let mut household = -mid(s0.utility[r], s1.utility[r]) * (s1.cpi[r] - s0.cpi[r]);
            savings[r] += defl[r]
                * (sh1.net_foreign_income[r]
                    - sh0.net_foreign_income[r]
                    - (s1.savings[r] - s0.savings[r])
                    + mid(s0.real_investment[r], s1.real_investment[r])
                        * (s1.p_inv[r] - s0.p_inv[r]));
            for s in 0..ns {
                let i = r * ns + s;
                let dp = s1.composite_price[i] - s0.composite_price[i];
                let dc = mid(s0.output[i], s1.output[i]) * (s1.unit_cost[i] - s0.unit_cost[i]);
                let intermediate = (0..ns)
                    .map(|j| {
                        model.a_io[i * ns + j] * mid(s0.output[r * ns + j], s1.output[r * ns + j])
                    })
                    .sum::<f64>();
                let demand = |sol: &EquilibriumSolution| {
                    sol.utility[r]
                        * model.beta_c[i]
                        * (sol.cpi[r] / sol.composite_price[i]).powf(model.sam.sigma_cons[r])
                };
                let cons = mid(demand(&s0), demand(&s1));
                let q = intermediate
                    + cons
                    + model.beta_i[i] * mid(s0.real_investment[r], s1.real_investment[r]);
                factor += intermediate * dp - dc;
                household += cons * dp;
                if matches!(
                    model.sam.sector_structures[s],
                    SectorStructure::Melitz { .. }
                ) {
                    selection[r] += defl[r] * dc;
                    variety[r] -= defl[r] * q * dp;
                } else {
                    substitution[r] += defl[r] * (dc - q * dp);
                }
            }
            endow[r] += defl[r] * factor;
            substitution[r] += defl[r] * household;
        }
        for (sh, sol, sign) in [(&sh0, &s0, -1.), (&sh1, &s1, 1.)] {
            for (quota, rent) in sh.quotas.iter().zip(&sol.quota_rents) {
                let i = model.sam.trade_idx(quota.sector, quota.origin, quota.dest);
                let transfer =
                    sign * (1. - quota.importer_rent_share) * rent * sol.bilateral_fob_value[i];
                savings[quota.origin] += defl[quota.origin] * transfer;
                savings[quota.dest] -= defl[quota.dest] * transfer;
            }
        }
        for s in 0..ns {
            for o in 0..nr {
                for d in 0..nr {
                    let i = model.sam.trade_idx(s, o, d);
                    let price = |sol: &EquilibriumSolution| {
                        if sol.bilateral_qty[i] > 0. {
                            sol.bilateral_fob_value[i] / sol.bilateral_qty[i]
                        } else if let (Some(mp), Some(state)) =
                            (&model.melitz_params[s], &sol.melitz_states[s])
                        {
                            let j = o * nr + d;
                            if state.avg_productivity[j] > 0. {
                                mp.sigma / (mp.sigma - 1.)
                                    * sol.unit_cost[o * ns + s]
                                    * mp.iceberg_tau[j]
                                    / state.avg_productivity[j]
                            } else {
                                0.
                            }
                        } else {
                            sol.unit_cost[o * ns + s]
                        }
                    };
                    let (p0, p1) = (price(&s0), price(&s1));
                    let (b0, b1) = (p0 * s0.bilateral_wedges[i], p1 * s1.bilateral_wedges[i]);
                    let (q0, q1) = (s0.bilateral_qty[i], s1.bilateral_qty[i]);
                    let fob = mid(q0, q1) * (p1 - p0);
                    let buyer = mid(q0, q1) * (b1 - b0);
                    alloc[d] += defl[d] * mid(b0 - p0, b1 - p1) * (q1 - q0);
                    if o != d {
                        tot[o] += defl[o] * fob;
                        tot[d] -= defl[d] * fob;
                    }
                    // Origin cost versus quality-adjusted FOB price, and destination
                    // variety-inclusive index versus the cost of the old product mix.
                    if matches!(
                        model.sam.sector_structures[s],
                        SectorStructure::Melitz { .. }
                    ) {
                        selection[o] -= defl[o] * fob;
                        variety[d] += defl[d] * buyer;
                    } else {
                        substitution[o] -= defl[o] * fob;
                        substitution[d] += defl[d] * buyer;
                    }
                }
            }
        }
        sh0 = sh1;
        s0 = s1;
    }

    let exact_ev = compute_exact_ev(base_sol, target_sol);
    let mut regions = Vec::with_capacity(nr);
    for r in 0..nr {
        let total_ev = exact_ev[r];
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
            savings_nfi_reconcile: savings[r],
            substitution: substitution[r],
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
