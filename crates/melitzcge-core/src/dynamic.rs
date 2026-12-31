//! GDyn-style recursive dynamic CGE engine (Ianchovichina & McDougall 2000/2012).
//!
//! Features:
//! - Recursive physical capital accumulation: `K_{r,t+1} = (1 - delta_r) K_{r,t} + I_{r,t}`
//! - Adaptive expected Rate of Return (RoR) with `RORFLEX` capital-growth dampening
//!   and error-correction adjustment
//! - Global Trust international investment allocation across regions
//! - International equity & foreign capital ownership accounting with exact global
//!   zero-sum Net Foreign Income (`sum_r NFI_{r,t} == 0` every period)
//! - Baseline (BAU) vs Counterfactual trajectory comparison with cumulative discounted EV.

use crate::error::{CgeError, Result};
use crate::math::neumaier_sum;
use crate::mcp::McpConfig;
use crate::model::{CalibratedModel, EquilibriumSolution, PolicyShock, solve_equilibrium};

/// Configuration for a multi-period GDyn recursive dynamic simulation.
#[derive(Debug, Clone)]
pub struct DynamicConfig {
    /// Number of simulation periods (`T >= 1`).
    pub periods: usize,
    /// Annual exogenous labor force growth rate per region (`R`).
    pub labor_growth: Vec<f64>,
    /// Annual exogenous Hicks-neutral TFP growth rate per `(r, s)` (`R x S`).
    pub tfp_growth: Vec<f64>,
    /// GDyn `RORFLEX` elasticity of expected RoR to capital-stock growth deviation (`> 0`).
    pub rorflex: f64,
    /// Adaptive expectations error-correction speed `lambda_err in [0, 1]`.
    pub ror_error_correction: f64,
    /// Sensitivity of global investment allocation shares to expected RoR differentials.
    pub inv_allocation_gamma: f64,
    /// Initial share of each region's physical capital owned by the Global Trust (`R`, in `[0, 1]`).
    pub initial_foreign_cap_share: Vec<f64>,
    /// Annual social discount rate for cumulative present-value EV.
    pub discount_rate: f64,
    /// Period index (`0..periods`) when counterfactual policy shock begins phasing in.
    pub shock_start_period: usize,
    /// Number of periods over which the policy shock linearly phases in (`>= 1`).
    pub shock_phase_in_periods: usize,
}

impl DynamicConfig {
    /// Illustrative GDyn configuration for a given model and horizon `periods`.
    pub fn default_for(model: &CalibratedModel, periods: usize) -> Self {
        let nr = model.sam.n_regions();
        let ns = model.sam.n_sectors();
        Self {
            periods,
            labor_growth: vec![0.01; nr],
            tfp_growth: vec![0.015; nr * ns],
            rorflex: 0.25,
            ror_error_correction: 0.40,
            inv_allocation_gamma: 4.0,
            initial_foreign_cap_share: vec![0.10; nr],
            discount_rate: 0.03,
            shock_start_period: 1,
            shock_phase_in_periods: 1,
        }
    }
}

/// Snapshot of state variables and macroeconomic outcomes in one dynamic period `t`.
#[derive(Debug, Clone)]
pub struct DynamicPeriodState {
    pub period: usize,
    pub capital_stock: Vec<f64>,
    pub labor_supply: Vec<f64>,
    pub actual_ror: Vec<f64>,
    pub expected_ror: Vec<f64>,
    pub investment_shares: Vec<f64>,
    pub domestic_capital_owned: Vec<f64>,
    pub foreign_capital_owned: Vec<f64>,
    pub trust_equity_share: Vec<f64>,
    pub net_foreign_income: Vec<f64>,
    pub solution: EquilibriumSolution,
}

/// Full trajectory result for a single path (either BAU or counterfactual).
#[derive(Debug, Clone)]
pub struct DynamicTrajectory {
    pub periods: Vec<DynamicPeriodState>,
}

/// Complete BAU vs Policy dynamic simulation comparison.
#[derive(Debug, Clone)]
pub struct DynamicComparison {
    pub bau: DynamicTrajectory,
    pub policy: DynamicTrajectory,
    /// Period-by-period Hicksian Equivalent Variation `EV_{t, r}` (`T x R`), comparing policy vs BAU.
    pub period_ev: Vec<Vec<f64>>,
    /// Cumulative present-value discounted EV per region (`R`).
    pub cumulative_discounted_ev: Vec<f64>,
    /// Final-period capital stock percentage divergence `100 * (K_pol - K_bau) / K_bau` (`R`).
    pub final_capital_pct_diff: Vec<f64>,
    /// Final-period real utility percentage divergence `100 * (U_pol - U_bau) / U_bau` (`R`).
    pub final_utility_pct_diff: Vec<f64>,
}

/// Run a single recursive dynamic trajectory (either BAU or policy).
pub fn run_dynamic_trajectory(
    model: &CalibratedModel,
    target_policy: Option<&PolicyShock>,
    dyn_cfg: &DynamicConfig,
    mcp_cfg: &McpConfig,
) -> Result<DynamicTrajectory> {
    let nr = model.sam.n_regions();
    let ns = model.sam.n_sectors();
    if dyn_cfg.periods == 0 {
        return Err(CgeError::InvalidParameter {
            name: "periods",
            reason: "dynamic simulation requires periods >= 1".to_string(),
        });
    }
    if dyn_cfg.labor_growth.len() != nr
        || dyn_cfg.tfp_growth.len() != nr * ns
        || dyn_cfg.initial_foreign_cap_share.len() != nr
    {
        return Err(CgeError::DimensionMismatch {
            context: "run_dynamic_trajectory",
            expected: nr,
            actual: dyn_cfg.labor_growth.len(),
        });
    }

    if !dyn_cfg.discount_rate.is_finite()
        || dyn_cfg.discount_rate <= -1.
        || !dyn_cfg.rorflex.is_finite()
        || dyn_cfg.rorflex < 0.
        || !(0.0..=1.0).contains(&dyn_cfg.ror_error_correction)
        || !dyn_cfg.inv_allocation_gamma.is_finite()
        || dyn_cfg.inv_allocation_gamma < 0.
        || dyn_cfg
            .labor_growth
            .iter()
            .chain(&dyn_cfg.tfp_growth)
            .any(|&g| !g.is_finite() || g <= -1.)
        || dyn_cfg
            .initial_foreign_cap_share
            .iter()
            .any(|f| !(0.0..=1.0).contains(f))
    {
        return Err(CgeError::InvalidParameter {
            name: "dynamic",
            reason: "invalid rate, growth or equity fraction".into(),
        });
    }
    let base_shock = PolicyShock::baseline(model);
    if let Some(policy) = target_policy
        && (policy.capital_endow != base_shock.capital_endow
            || policy.investment_shares != base_shock.investment_shares)
    {
        return Err(CgeError::InvalidParameter {
            name: "dynamic",
            reason: "capital and investment shares are endogenous".into(),
        });
    }
    let mut capital = model.sam.capital_endow.clone();
    let mut labor = model.sam.labor_endow.clone();
    let mut tfp = vec![1.0_f64; nr * ns];

    // Initialize international equity ownership
    let mut k_for: Vec<f64> = (0..nr)
        .map(|r| capital[r] * dyn_cfg.initial_foreign_cap_share[r])
        .collect();
    let mut k_dom: Vec<f64> = (0..nr).map(|r| capital[r] - k_for[r]).collect();

    // Initial Global Trust equity claims proportional to initial foreign-owned capital
    let mut trust_value = k_for.clone();
    let mut trust_share = normalize_shares(&trust_value);

    // Base investment-to-capital ratios and initial RoR expectations
    let base_i_over_k: Vec<f64> = (0..nr)
        .map(|r| {
            let i0: f64 = (0..ns)
                .map(|s| model.sam.investment[model.sam.rs_idx(r, s)])
                .sum();
            i0 / model.sam.capital_endow[r].max(1e-12)
        })
        .collect();

    let mut inv_shares = model.base_inv_shares.clone();
    let mut expected_ror: Vec<f64> = (0..nr).map(|r| 1.0 - model.sam.depreciation[r]).collect();
    let mut prev_sol: Option<EquilibriumSolution> = None;

    let mut periods = Vec::with_capacity(dyn_cfg.periods);

    for t in 0..dyn_cfg.periods {
        // Compute policy phase-in factor lambda in [0, 1]
        let lambda = if target_policy.is_some() && t >= dyn_cfg.shock_start_period {
            let elapsed = (t - dyn_cfg.shock_start_period + 1) as f64;
            let phase = dyn_cfg.shock_phase_in_periods.max(1) as f64;
            (elapsed / phase).min(1.0)
        } else {
            0.0
        };

        let mut shock = match target_policy {
            Some(tp) if lambda > 0.0 => base_shock.interpolate_for_model(tp, lambda, model),
            _ => base_shock.clone(),
        };

        shock.capital_endow = capital.clone();
        for (i, l) in shock.labor_endow.iter_mut().enumerate() {
            *l *= labor[i] / model.sam.labor_endow[i];
        }
        for (a, growth) in shock.tfp.iter_mut().zip(&tfp) {
            *a *= growth;
        }
        shock.investment_shares = inv_shares.clone();

        // Estimate period-t Net Foreign Income using previous period rental rates (1-lag GDyn recursive NFI)
        let prev_rental = prev_sol
            .as_ref()
            .map(|s| s.rental.as_slice())
            .unwrap_or(&[]);
        let mut nfi = vec![0.0_f64; nr];
        if !prev_rental.is_empty() {
            let trust_pool_terms: Vec<f64> = (0..nr).map(|r| prev_rental[r] * k_for[r]).collect();
            let trust_pool = neumaier_sum(&trust_pool_terms);
            for r in 0..nr {
                nfi[r] = trust_share[r] * trust_pool - prev_rental[r] * k_for[r];
            }
            // Enforce exact zero sum against floating-point rounding
            let drift = neumaier_sum(&nfi);
            nfi[0] -= drift;
        }
        for (v, flow) in shock.net_foreign_income.iter_mut().zip(&nfi) {
            *v += flow;
        }

        let sol = solve_equilibrium(model, &shock, mcp_cfg, prev_sol.as_ref())?;

        // Actual net rate of return r^a_{r,t} = rental / P_inv - delta
        let actual_ror: Vec<f64> = (0..nr)
            .map(|r| sol.rental[r] / sol.p_inv[r] - model.sam.depreciation[r])
            .collect();

        if t == 0 {
            expected_ror = actual_ror.clone();
        }

        periods.push(DynamicPeriodState {
            period: t,
            capital_stock: capital.clone(),
            labor_supply: shock.labor_endow.clone(),
            actual_ror: actual_ror.clone(),
            expected_ror: expected_ror.clone(),
            investment_shares: inv_shares.clone(),
            domestic_capital_owned: k_dom.clone(),
            foreign_capital_owned: k_for.clone(),
            trust_equity_share: trust_share.clone(),
            net_foreign_income: shock.net_foreign_income,
            solution: sol.clone(),
        });

        // Advance stocks to period t + 1
        // Price surviving assets at the host investment price before issuing new claims.
        let surviving = (0..nr)
            .map(|r| (1. - model.sam.depreciation[r]) * k_for[r] * sol.p_inv[r])
            .sum::<f64>();
        let mut next_expected_ror = vec![0.0_f64; nr];
        for r in 0..nr {
            let delta = model.sam.depreciation[r];
            let real_inv = sol.real_investment[r];
            let i_over_k = real_inv / capital[r].max(1e-12);

            // Adaptive RoR update with GDyn RORFLEX dampening
            next_expected_ror[r] = expected_ror[r]
                + dyn_cfg.ror_error_correction * (actual_ror[r] - expected_ror[r])
                - dyn_cfg.rorflex * (i_over_k - base_i_over_k[r]);

            // Physical capital & equity ownership update
            let k_dom_dep = (1.0 - delta) * k_dom[r];
            let k_for_dep = (1.0 - delta) * k_for[r];
            let ca = sol.savings[r] - sol.investment_exp[r];
            trust_value[r] = trust_share[r] * surviving + ca.max(0.);
            if ca >= 0.0 {
                // Current account surplus: domestic funds all local investment + buys Global Trust claims
                k_dom[r] = k_dom_dep + real_inv;
                k_for[r] = k_for_dep;
            } else {
                // Current account deficit: Global Trust funds foreign share of new local investment
                let dom_inv = (sol.savings[r] / sol.p_inv[r]).max(0.0).min(real_inv);
                let for_inv = (real_inv - dom_inv).max(0.0);
                k_dom[r] = k_dom_dep + dom_inv;
                k_for[r] = k_for_dep + for_inv;
            }

            capital[r] = (1.0 - delta) * capital[r] + real_inv;
            labor[r] *= 1.0 + dyn_cfg.labor_growth[r];
            for s in 0..ns {
                let rs = r * ns + s;
                tfp[rs] *= 1.0 + dyn_cfg.tfp_growth[rs];
            }
        }

        // Normalize trust shares
        trust_share = normalize_shares(&trust_value);

        // Update global investment pool allocation shares via expected RoR differentials
        let peak = next_expected_ror
            .iter()
            .copied()
            .fold(f64::NEG_INFINITY, f64::max);
        let raw_inv_weights: Vec<f64> = (0..nr)
            .map(|r| {
                let diff = next_expected_ror[r] - peak;
                model.base_inv_shares[r] * (dyn_cfg.inv_allocation_gamma * diff).exp()
            })
            .collect();
        inv_shares = normalize_shares(&raw_inv_weights);
        expected_ror = next_expected_ror;
        prev_sol = Some(sol);
    }

    Ok(DynamicTrajectory { periods })
}

/// Run both BAU and counterfactual dynamic trajectories and compute welfare and macro divergence.
pub fn run_dynamic_counterfactual(
    model: &CalibratedModel,
    policy_shock: &PolicyShock,
    dyn_cfg: &DynamicConfig,
    mcp_cfg: &McpConfig,
) -> Result<DynamicComparison> {
    let bau = run_dynamic_trajectory(model, None, dyn_cfg, mcp_cfg)?;
    let policy = run_dynamic_trajectory(model, Some(policy_shock), dyn_cfg, mcp_cfg)?;

    let nr = model.sam.n_regions();
    let t_len = dyn_cfg.periods;

    let mut period_ev = Vec::with_capacity(t_len);
    let mut cumulative_discounted_ev = vec![0.0_f64; nr];

    for t in 0..t_len {
        let b = &bau.periods[t].solution;
        let p = &policy.periods[t].solution;
        let disc = (1.0 + dyn_cfg.discount_rate).powi(-(t as i32));
        let mut ev_t = vec![0.0_f64; nr];
        for r in 0..nr {
            // Hicksian EV evaluated at BAU period-t prices: CPI_bau * (U_pol - U_bau)
            ev_t[r] = b.cpi[r] * (p.utility[r] - b.utility[r]);
            cumulative_discounted_ev[r] += disc * ev_t[r];
        }
        period_ev.push(ev_t);
    }

    let last = t_len - 1;
    let final_capital_pct_diff: Vec<f64> = (0..nr)
        .map(|r| {
            let kb = bau.periods[last].capital_stock[r];
            let kp = policy.periods[last].capital_stock[r];
            100.0 * (kp - kb) / kb.max(1e-12)
        })
        .collect();
    let final_utility_pct_diff: Vec<f64> = (0..nr)
        .map(|r| {
            let ub = bau.periods[last].solution.utility[r];
            let up = policy.periods[last].solution.utility[r];
            100.0 * (up - ub) / ub.max(1e-12)
        })
        .collect();

    Ok(DynamicComparison {
        bau,
        policy,
        period_ev,
        cumulative_discounted_ev,
        final_capital_pct_diff,
        final_utility_pct_diff,
    })
}

fn normalize_shares(raw: &[f64]) -> Vec<f64> {
    let s = neumaier_sum(raw);
    if s > 1e-15 {
        raw.iter().map(|&v| v / s).collect()
    } else {
        let n = raw.len().max(1) as f64;
        vec![1.0 / n; raw.len()]
    }
}
