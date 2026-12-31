//! Multi-region, multi-sector general equilibrium (CGE) engine combining:
//! - Armington nested-CES trade blocks with optional CET export transformation
//! - Melitz (2003) / BHR (2011) / GTAP-HET heterogeneous-firm monopolistic competition
//! - Bilateral tariffs, CBAM carbon border adjustments, binding import quotas (MCP),
//!   and regional minimum real wage floors (MCP)
//! - Exact Walras' Law closure with independent checksum verification.

use crate::error::{CgeError, Result};
use crate::math::neumaier_sum;
use crate::mcp::{McpConfig, McpSolution, solve_mcp};
use crate::melitz::{MelitzSectorParams, MelitzSectorState};
use crate::trade::{armington_nested_block, ces_unit_cost, cet_supplies, cet_unit_revenue};

/// Market structure of a sector.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(
    feature = "files",
    derive(serde::Serialize, serde::Deserialize),
    serde(deny_unknown_fields)
)]
pub enum SectorStructure {
    /// Constant-returns-to-scale nested Armington CES trade with optional CET export supply.
    Armington {
        /// Top-level domestic vs import elasticity `sigma_d`.
        sigma_d: f64,
        /// Lower-level bilateral import elasticity `sigma_m`.
        sigma_m: f64,
        /// Optional CET transformation elasticity `omega > 0` between domestic & export markets.
        cet_omega: Option<f64>,
    },
    /// Increasing-returns-to-scale Melitz heterogeneous-firm monopolistic competition.
    Melitz {
        /// Dixit-Stiglitz elasticity of substitution across varieties (`sigma > 1`).
        sigma: f64,
        /// Pareto shape parameter (`k > sigma - 1`).
        pareto_k: f64,
    },
}

/// A binding bilateral import quota enforced via MCP complementarity:
/// `max_qty - q_{origin, dest, sector} >= 0  perp  rent >= 0`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BilateralQuota {
    pub origin: usize,
    pub dest: usize,
    pub sector: usize,
    /// Maximum allowed physical import quantity.
    pub max_qty: f64,
    /// Share of quota rent captured by importer `[0, 1]` (`1.0` = auctioned import license, `0.0` = VER).
    pub importer_rent_share: f64,
}

/// Social Accounting Matrix (SAM) & structural parameterization for a multi-region CGE model.
#[derive(Debug, Clone)]
#[cfg_attr(
    feature = "files",
    derive(serde::Serialize, serde::Deserialize),
    serde(deny_unknown_fields)
)]
pub struct SamDataset {
    pub name: String,
    pub regions: Vec<String>,
    pub sectors: Vec<String>,
    pub sector_structures: Vec<SectorStructure>,
    /// Value-added CES elasticity between labor and capital per sector (`S`).
    pub sigma_va: Vec<f64>,
    /// Household final consumption CES elasticity per region (`R`).
    pub sigma_cons: Vec<f64>,
    /// Benchmark labor endowment `L^0_r` (`R`).
    pub labor_endow: Vec<f64>,
    /// Benchmark capital endowment `K^0_r` (`R`).
    pub capital_endow: Vec<f64>,
    /// Benchmark labor payments by `(r, s)` (`R x S`).
    pub va_labor: Vec<f64>,
    /// Benchmark capital payments by `(r, s)` (`R x S`).
    pub va_capital: Vec<f64>,
    /// Benchmark intermediate purchases `int_use[r][s_in][s_out]` (`R x S x S`, flattened).
    pub intermediate_use: Vec<f64>,
    /// Benchmark bilateral FOB trade flows `trade_fob[s][r][d]` (`S x R x R`, flattened; `r==d` is domestic).
    pub trade_fob: Vec<f64>,
    /// Benchmark ad valorem bilateral import tariffs `base_tariffs[s][r][d]` (`S x R x R`, `0` on `r==d`).
    pub base_tariffs: Vec<f64>,
    /// Benchmark final consumption expenditure by `(r, s)` (`R x S`).
    pub consumption: Vec<f64>,
    /// Benchmark investment expenditure by `(r, s)` (`R x S`).
    pub investment: Vec<f64>,
    /// Emissions intensity `co2_intensity[r][s]` in tCO2 per unit FOB value (`R x S`).
    pub co2_intensity: Vec<f64>,
    /// Capital depreciation rate `delta_r` per period (`R`).
    pub depreciation: Vec<f64>,
}

impl SamDataset {
    #[inline]
    pub fn n_regions(&self) -> usize {
        self.regions.len()
    }

    #[inline]
    pub fn n_sectors(&self) -> usize {
        self.sectors.len()
    }

    #[inline]
    pub fn rs_idx(&self, r: usize, s: usize) -> usize {
        r * self.n_sectors() + s
    }

    #[inline]
    pub fn int_idx(&self, r: usize, s_in: usize, s_out: usize) -> usize {
        let ns = self.n_sectors();
        (r * ns + s_in) * ns + s_out
    }

    #[inline]
    pub fn trade_idx(&self, s: usize, r: usize, d: usize) -> usize {
        let nr = self.n_regions();
        (s * nr + r) * nr + d
    }

    /// Validate dimensions and accounting balance of the SAM.
    pub fn validate(&self) -> Result<()> {
        let nr = self.n_regions();
        let ns = self.n_sectors();
        if nr == 0 || ns == 0 {
            return Err(CgeError::InvalidParameter {
                name: "dimensions",
                reason: "regions and sectors must both be >= 1".to_string(),
            });
        }
        if self.sector_structures.len() != ns
            || self.sigma_va.len() != ns
            || self.sigma_cons.len() != nr
            || self.labor_endow.len() != nr
            || self.capital_endow.len() != nr
            || self.va_labor.len() != nr * ns
            || self.va_capital.len() != nr * ns
            || self.intermediate_use.len() != nr * ns * ns
            || self.trade_fob.len() != ns * nr * nr
            || self.base_tariffs.len() != ns * nr * nr
            || self.consumption.len() != nr * ns
            || self.investment.len() != nr * ns
            || self.co2_intensity.len() != nr * ns
            || self.depreciation.len() != nr
        {
            return Err(CgeError::CalibrationError {
                message: "SAM array lengths do not match n_regions x n_sectors".to_string(),
            });
        }

        for labels in [&self.regions, &self.sectors] {
            if labels.iter().any(|s| s.trim().is_empty())
                || labels
                    .iter()
                    .collect::<std::collections::HashSet<_>>()
                    .len()
                    != labels.len()
            {
                return Err(CgeError::CalibrationError {
                    message: "empty or duplicate SAM label".into(),
                });
            }
        }
        let amounts = [
            &self.va_labor,
            &self.va_capital,
            &self.intermediate_use,
            &self.consumption,
            &self.investment,
            &self.trade_fob,
            &self.co2_intensity,
            &self.sigma_va,
            &self.sigma_cons,
        ];
        if amounts
            .into_iter()
            .flatten()
            .any(|&v| !v.is_finite() || v < 0.)
            || self
                .labor_endow
                .iter()
                .chain(&self.capital_endow)
                .any(|&v| !v.is_finite() || v <= 0.)
            || self
                .base_tariffs
                .iter()
                .any(|&v| !v.is_finite() || v <= -1.)
            || self.depreciation.iter().any(|v| !(0.0..=1.0).contains(v))
            || self.sector_structures.iter().any(|s| match *s {
                SectorStructure::Armington {
                    sigma_d,
                    sigma_m,
                    cet_omega,
                } => {
                    [sigma_d, sigma_m].iter().any(|&v| !v.is_finite() || v < 0.)
                        || cet_omega.is_some_and(|v| !v.is_finite() || v <= 0.)
                }
                SectorStructure::Melitz { sigma, pareto_k } => {
                    !sigma.is_finite()
                        || !pareto_k.is_finite()
                        || sigma <= 1.05
                        || pareto_k <= sigma - 1. + 0.05
                }
            })
        {
            return Err(CgeError::CalibrationError {
                message: "invalid SAM amount, elasticity, endowment or rate".into(),
            });
        }
        // Check factor market balance
        for r in 0..nr {
            let l_sum: f64 = (0..ns).map(|s| self.va_labor[self.rs_idx(r, s)]).sum();
            let k_sum: f64 = (0..ns).map(|s| self.va_capital[self.rs_idx(r, s)]).sum();
            if (l_sum - self.labor_endow[r]).abs() > 1e-10 * self.labor_endow[r].max(1.0) {
                return Err(CgeError::CalibrationError {
                    message: format!(
                        "region {} labor endowment ({:.6}) != sum of sector VA labor ({:.6})",
                        self.regions[r], self.labor_endow[r], l_sum
                    ),
                });
            }
            if (k_sum - self.capital_endow[r]).abs() > 1e-10 * self.capital_endow[r].max(1.0) {
                return Err(CgeError::CalibrationError {
                    message: format!(
                        "region {} capital endowment ({:.6}) != sum of sector VA capital ({:.6})",
                        self.regions[r], self.capital_endow[r], k_sum
                    ),
                });
            }
        }

        // Check zero-profit output balance and commodity demand/supply balance
        for r in 0..nr {
            for s in 0..ns {
                let va = self.va_labor[self.rs_idx(r, s)] + self.va_capital[self.rs_idx(r, s)];
                let ints: f64 = (0..ns)
                    .map(|si| self.intermediate_use[self.int_idx(r, si, s)])
                    .sum();
                let cost_total = va + ints;
                let rev_total: f64 = (0..nr)
                    .map(|d| self.trade_fob[self.trade_idx(s, r, d)])
                    .sum();
                if (cost_total - rev_total).abs() > 1e-10 * rev_total.max(1.0) {
                    return Err(CgeError::CalibrationError {
                        message: format!(
                            "zero-profit violation in ({}, {}): cost={cost_total:.6} vs FOB revenue={rev_total:.6}",
                            self.regions[r], self.sectors[s]
                        ),
                    });
                }

                // Destination composite supply (including tariffs) == intermediate + C + I demand
                let supply_buyer: f64 = (0..nr)
                    .map(|orig| {
                        let idx = self.trade_idx(s, orig, r);
                        self.trade_fob[idx] * (1.0 + self.base_tariffs[idx])
                    })
                    .sum();
                let int_dem: f64 = (0..ns)
                    .map(|so| self.intermediate_use[self.int_idx(r, s, so)])
                    .sum();
                let final_dem =
                    self.consumption[self.rs_idx(r, s)] + self.investment[self.rs_idx(r, s)];
                let dem_total = int_dem + final_dem;
                if (supply_buyer - dem_total).abs() > 1e-10 * supply_buyer.max(1.0) {
                    return Err(CgeError::CalibrationError {
                        message: format!(
                            "composite balance violation in ({}, {}): supply={supply_buyer:.6} vs demand={dem_total:.6}",
                            self.regions[r], self.sectors[s]
                        ),
                    });
                }
            }
        }
        Ok(())
    }
}

/// Policy shock & macroeconomic closure specification for counterfactual solves.
#[derive(Debug, Clone)]
pub struct PolicyShock {
    /// Counterfactual bilateral ad valorem tariffs (`S x R x R`).
    pub tariffs: Vec<f64>,
    /// Regional domestic carbon price (`$/tCO2`) for CBAM calculation (`R`).
    /// Border adjustment on imports from `r` to `d` in sector `s` is
    /// `max(0, carbon_price[d] - carbon_price[r]) * co2_intensity[r, s]`.
    pub carbon_price: Vec<f64>,
    /// Optional bilateral import quotas enforced via MCP complementarity.
    pub quotas: Vec<BilateralQuota>,
    /// Optional minimum real wage floor (`w_r >= floor_r * CPI_r`) per region (`R`, `0.0` = disabled).
    pub real_wage_floor: Vec<f64>,
    /// Labor endowment multiplier or absolute endowment per region (`R`).
    pub labor_endow: Vec<f64>,
    /// Capital endowment per region (`R`).
    pub capital_endow: Vec<f64>,
    /// Hicks-neutral TFP multiplier `A_{r,s}` (`R x S`, default `1.0`).
    pub tfp: Vec<f64>,
    /// Net Foreign Income transfers `NFI_r` from GDyn international equity holdings (`R`, must sum to 0).
    pub net_foreign_income: Vec<f64>,
    /// Global investment pool allocation shares `xi_r` (`R`, must sum to 1).
    pub investment_shares: Vec<f64>,
    /// Override regional savings rates (if `None`, uses calibrated benchmark rates).
    pub savings_rates: Option<Vec<f64>>,
}

impl PolicyShock {
    /// Construct the baseline (no-shock) policy matching the calibrated model.
    pub fn baseline(model: &CalibratedModel) -> Self {
        let nr = model.sam.n_regions();
        let ns = model.sam.n_sectors();
        Self {
            tariffs: model.sam.base_tariffs.clone(),
            carbon_price: vec![0.0; nr],
            quotas: Vec::new(),
            real_wage_floor: vec![0.0; nr],
            labor_endow: model.sam.labor_endow.clone(),
            capital_endow: model.sam.capital_endow.clone(),
            tfp: vec![1.0; nr * ns],
            net_foreign_income: vec![0.0; nr],
            investment_shares: model.base_inv_shares.clone(),
            savings_rates: None,
        }
    }

    pub(crate) fn interpolate_for_model(
        &self,
        target: &Self,
        lambda: f64,
        model: &CalibratedModel,
    ) -> Self {
        if lambda == 1. {
            return target.clone();
        }
        let mut result = self.interpolate(target, lambda);
        if self.savings_rates.is_some() || target.savings_rates.is_some() {
            let a = self
                .savings_rates
                .as_ref()
                .unwrap_or(&model.base_savings_rate);
            let b = target
                .savings_rates
                .as_ref()
                .unwrap_or(&model.base_savings_rate);
            result.savings_rates =
                Some(a.iter().zip(b).map(|(x, y)| x + lambda * (y - x)).collect());
        }
        result
    }

    /// Linearly interpolate between `self` (`lambda = 0`) and `target` (`lambda = 1`)
    /// for homotopy continuation. Quota lists switch at the first positive step.
    pub fn interpolate(&self, target: &Self, lambda: f64) -> Self {
        let lerp = |a: &[f64], b: &[f64]| -> Vec<f64> {
            a.iter()
                .zip(b.iter())
                .map(|(&x, &y)| x + lambda * (y - x))
                .collect()
        };
        Self {
            tariffs: lerp(&self.tariffs, &target.tariffs),
            carbon_price: lerp(&self.carbon_price, &target.carbon_price),
            quotas: if lambda > 0.0 {
                target.quotas.clone()
            } else {
                self.quotas.clone()
            },
            real_wage_floor: lerp(&self.real_wage_floor, &target.real_wage_floor),
            labor_endow: lerp(&self.labor_endow, &target.labor_endow),
            capital_endow: lerp(&self.capital_endow, &target.capital_endow),
            tfp: lerp(&self.tfp, &target.tfp),
            net_foreign_income: lerp(&self.net_foreign_income, &target.net_foreign_income),
            investment_shares: lerp(&self.investment_shares, &target.investment_shares),
            savings_rates: match (&self.savings_rates, &target.savings_rates) {
                (Some(a), Some(b)) => Some(lerp(a, b)),
                (None, Some(b)) if lambda >= 0.5 => Some(b.clone()),
                (Some(a), None) => Some(a.clone()),
                (None, Some(_)) | (None, None) => None,
            },
        }
    }
}

/// Calibrated CGE model holding exact share parameters and Melitz sector calibrations.
#[derive(Debug, Clone)]
pub struct CalibratedModel {
    pub sam: SamDataset,
    /// Benchmark gross output `Y^0_{r,s}` (`R x S`).
    pub base_output: Vec<f64>,
    /// Value-added share in gross output `theta_va[r, s]` (`R x S`).
    pub theta_va: Vec<f64>,
    /// Labor share inside Value-Added `theta_l[r, s]` (`R x S`).
    pub theta_l: Vec<f64>,
    /// Capital share inside Value-Added `theta_k[r, s]` (`R x S`).
    pub theta_k: Vec<f64>,
    /// Leontief intermediate input-output coefficients `a_io[r][s_in][s_out]` (`R x S x S`).
    pub a_io: Vec<f64>,
    /// Consumption budget shares `beta_c[r][s]` (`R x S`).
    pub beta_c: Vec<f64>,
    /// Investment bundle shares `beta_i[r][s]` (`R x S`).
    pub beta_i: Vec<f64>,
    /// Benchmark regional gross income `Y_inc^0_r` (`R`).
    pub base_income: Vec<f64>,
    /// Benchmark regional savings rate `s_sav^0_r` (`R`).
    pub base_savings_rate: Vec<f64>,
    /// Benchmark regional share of global investment pool `xi^0_r` (`R`).
    pub base_inv_shares: Vec<f64>,
    /// Benchmark current-account balance `BOP^0_r = I^0_r - S^0_r` (`R`, sums to 0 if using fixed BOP).
    pub base_bop: Vec<f64>,
    /// Armington domestic shares `arm_dom_share[s][d]` (`S x R`).
    pub arm_dom_share: Vec<f64>,
    /// Armington bilateral import shares `arm_imp_share[s][d][r]` (`S x R x R`, 0 on `r==d`).
    pub arm_imp_share: Vec<f64>,
    /// Benchmark bilateral buyer prices `base_buyer_price[s][r][d] = 1 + t^0[s][r][d]` (`S x R x R`).
    pub base_buyer_price: Vec<f64>,
    /// CET domestic output share `cet_dom_share[s][r]` (`S x R`).
    pub cet_dom_share: Vec<f64>,
    /// Calibrated Melitz parameters for each sector (`Some` for Melitz sectors, `None` for Armington).
    pub melitz_params: Vec<Option<MelitzSectorParams>>,
}

impl CalibratedModel {
    /// Calibrate a [`CalibratedModel`] directly from a balanced [`SamDataset`].
    pub fn from_sam(sam: SamDataset) -> Result<Self> {
        sam.validate()?;
        let nr = sam.n_regions();
        let ns = sam.n_sectors();

        let mut base_output = vec![0.0_f64; nr * ns];
        let mut theta_va = vec![0.0_f64; nr * ns];
        let mut theta_l = vec![0.0_f64; nr * ns];
        let mut theta_k = vec![0.0_f64; nr * ns];
        let mut a_io = vec![0.0_f64; nr * ns * ns];

        for r in 0..nr {
            for s in 0..ns {
                let idx = sam.rs_idx(r, s);
                let l = sam.va_labor[idx];
                let k = sam.va_capital[idx];
                let va = l + k;
                let ints: f64 = (0..ns)
                    .map(|si| sam.intermediate_use[sam.int_idx(r, si, s)])
                    .sum();
                let y0 = va + ints;
                if y0 <= 0.0 || va <= 0.0 {
                    return Err(CgeError::CalibrationError {
                        message: format!(
                            "non-positive output or VA in ({}, {})",
                            sam.regions[r], sam.sectors[s]
                        ),
                    });
                }
                base_output[idx] = y0;
                theta_va[idx] = va / y0;
                theta_l[idx] = l / va;
                theta_k[idx] = k / va;
                for si in 0..ns {
                    let i_idx = sam.int_idx(r, si, s);
                    a_io[i_idx] = sam.intermediate_use[i_idx] / y0;
                }
            }
        }

        // Consumption, Investment, Income, Savings
        let mut beta_c = vec![0.0_f64; nr * ns];
        let mut beta_i = vec![0.0_f64; nr * ns];
        let mut base_income = vec![0.0_f64; nr];
        let mut base_savings_rate = vec![0.0_f64; nr];
        let mut base_inv_exp = vec![0.0_f64; nr];
        let mut base_bop = vec![0.0_f64; nr];

        for r in 0..nr {
            let c_tot: f64 = (0..ns).map(|s| sam.consumption[sam.rs_idx(r, s)]).sum();
            let i_tot: f64 = (0..ns).map(|s| sam.investment[sam.rs_idx(r, s)]).sum();
            if c_tot <= 0.0 || i_tot <= 0.0 {
                return Err(CgeError::CalibrationError {
                    message: format!(
                        "non-positive consumption or investment in {}",
                        sam.regions[r]
                    ),
                });
            }
            for s in 0..ns {
                let idx = sam.rs_idx(r, s);
                beta_c[idx] = sam.consumption[idx] / c_tot;
                beta_i[idx] = sam.investment[idx] / i_tot;
            }
            let tariff_rev: f64 = (0..ns)
                .map(|s| {
                    (0..nr)
                        .map(|orig| {
                            let ti = sam.trade_idx(s, orig, r);
                            sam.base_tariffs[ti] * sam.trade_fob[ti]
                        })
                        .sum::<f64>()
                })
                .sum();
            let inc = sam.labor_endow[r] + sam.capital_endow[r] + tariff_rev;
            let sav = inc - c_tot;
            if sav <= 0.0 || sav >= inc {
                return Err(CgeError::CalibrationError {
                    message: format!(
                        "implied benchmark savings ({sav:.4}) out of (0, income={inc:.4}) in {}",
                        sam.regions[r]
                    ),
                });
            }
            base_income[r] = inc;
            base_savings_rate[r] = sav / inc;
            base_inv_exp[r] = i_tot;
            base_bop[r] = i_tot - sav;
        }

        let total_inv = neumaier_sum(&base_inv_exp);
        let base_inv_shares: Vec<f64> = base_inv_exp.iter().map(|&v| v / total_inv).collect();

        // Trade blocks: Armington shares, CET shares, and Melitz calibration
        let mut arm_dom_share = vec![0.0_f64; ns * nr];
        let mut arm_imp_share = vec![0.0_f64; ns * nr * nr];
        let mut base_buyer_price = vec![1.0_f64; ns * nr * nr];
        let mut cet_dom_share = vec![0.0_f64; ns * nr];
        let mut melitz_params = Vec::with_capacity(ns);

        for s in 0..ns {
            let mut sector_fob = vec![0.0_f64; nr * nr];
            let mut sector_wedges = vec![1.0_f64; nr * nr];

            for r in 0..nr {
                let mut row_sum = 0.0_f64;
                for d in 0..nr {
                    let ti = sam.trade_idx(s, r, d);
                    let v = sam.trade_fob[ti];
                    let w = 1.0 + sam.base_tariffs[ti];
                    base_buyer_price[ti] = w;
                    sector_fob[r * nr + d] = v;
                    sector_wedges[r * nr + d] = w;
                    row_sum += v;
                }
                let dom_v = sam.trade_fob[sam.trade_idx(s, r, r)];
                cet_dom_share[s * nr + r] = if row_sum > 0.0 { dom_v / row_sum } else { 1.0 };
            }

            for d in 0..nr {
                let dom_buyer = sam.trade_fob[sam.trade_idx(s, d, d)]
                    * (1.0 + sam.base_tariffs[sam.trade_idx(s, d, d)]);
                let mut imp_buyer_tot = 0.0_f64;
                for r in 0..nr {
                    if r != d {
                        let ti = sam.trade_idx(s, r, d);
                        imp_buyer_tot += sam.trade_fob[ti] * (1.0 + sam.base_tariffs[ti]);
                    }
                }
                let tot_buyer = dom_buyer + imp_buyer_tot;
                arm_dom_share[s * nr + d] = if tot_buyer > 0.0 {
                    dom_buyer / tot_buyer
                } else {
                    1.0
                };
                if imp_buyer_tot > 1e-14 {
                    for r in 0..nr {
                        if r != d {
                            let ti = sam.trade_idx(s, r, d);
                            let vb = sam.trade_fob[ti] * (1.0 + sam.base_tariffs[ti]);
                            arm_imp_share[(s * nr + d) * nr + r] = vb / imp_buyer_tot;
                        }
                    }
                }
            }

            match sam.sector_structures[s] {
                SectorStructure::Armington { .. } => melitz_params.push(None),
                SectorStructure::Melitz { sigma, pareto_k } => {
                    let mp = MelitzSectorParams::calibrate(
                        nr,
                        sigma,
                        pareto_k,
                        &sector_fob,
                        &sector_wedges,
                    )?;
                    melitz_params.push(Some(mp));
                }
            }
        }

        Ok(Self {
            sam,
            base_output,
            theta_va,
            theta_l,
            theta_k,
            a_io,
            beta_c,
            beta_i,
            base_income,
            base_savings_rate,
            base_inv_shares,
            base_bop,
            arm_dom_share,
            arm_imp_share,
            base_buyer_price,
            cet_dom_share,
            melitz_params,
        })
    }
}

/// Complete general equilibrium solution returned by [`solve_equilibrium`].
#[derive(Debug, Clone)]
pub struct EquilibriumSolution {
    /// Regional nominal wages `w_r` (`R`).
    pub wage: Vec<f64>,
    /// Regional nominal capital rental rates `r^k_r` (`R`).
    pub rental: Vec<f64>,
    /// Destination composite prices `P_{r, s}` (`R x S`).
    pub composite_price: Vec<f64>,
    /// Unit production costs `c_{r, s}` (`R x S`).
    pub unit_cost: Vec<f64>,
    /// Gross real output `Y_{r, s}` (`R x S`).
    pub output: Vec<f64>,
    /// Regional gross nominal income `Y_inc_r` (`R`).
    pub income: Vec<f64>,
    /// Regional Consumer Price Index `CPI_r` (`R`).
    pub cpi: Vec<f64>,
    /// Regional Investment Price Index `P_inv_r` (`R`).
    pub p_inv: Vec<f64>,
    /// Real household utility / consumption volume `U_r = C_exp_r / CPI_r` (`R`).
    pub utility: Vec<f64>,
    /// Nominal household consumption expenditure `C_exp_r` (`R`).
    pub consumption_exp: Vec<f64>,
    /// Nominal regional savings `S_r` (`R`).
    pub savings: Vec<f64>,
    /// Nominal regional investment expenditure `I_exp_r` (`R`).
    pub investment_exp: Vec<f64>,
    /// Real physical investment `I_r = I_exp_r / P_inv_r` (`R`).
    pub real_investment: Vec<f64>,
    /// Regional tariff revenue (`R`).
    pub tariff_revenue: Vec<f64>,
    /// Regional CBAM carbon border revenue (`R`).
    pub cbam_revenue: Vec<f64>,
    /// Regional quota rent revenue (`R`).
    pub quota_revenue: Vec<f64>,
    /// Endogenous regional unemployment `u_r` from wage floors (`R`).
    pub unemployment: Vec<f64>,
    /// Endogenous bilateral quota rents (`quotas.len()`).
    pub quota_rents: Vec<f64>,
    /// Bilateral FOB trade values `V_{s, r, d}` (`S x R x R`).
    pub bilateral_fob_value: Vec<f64>,
    /// Bilateral physical trade quantities `Q_{s, r, d}` (`S x R x R`).
    pub bilateral_qty: Vec<f64>,
    /// Bilateral gross tariff+CBAM+quota wedges `T_{s, r, d}` (`S x R x R`).
    pub bilateral_wedges: Vec<f64>,
    /// Melitz state per sector (`Some` for Melitz sectors).
    pub melitz_states: Vec<Option<MelitzSectorState>>,
    /// Melitz entrant mass `M_{r, s}` (`R x S`, `1.0` for Armington sectors).
    pub melitz_entry_mass: Vec<f64>,
    /// CET domestic prices `p_dom[r, s]` (`R x S`, equals `unit_cost` when non-CET).
    pub cet_dom_price: Vec<f64>,
    /// CET export prices `p_exp[r, s]` (`R x S`, equals `unit_cost` when non-CET).
    pub cet_exp_price: Vec<f64>,
    /// Independent Walras' Law check: dropped region-0 capital excess demand.
    pub walras_residual: f64,
    /// Underlying MCP solver diagnostics.
    pub mcp: McpSolution,
}

/// Internal variable layout indexing for packing/unpacking the MCP vector `x`.
struct VarLayout {
    nr: usize,
    ns: usize,
    w_off: usize,
    rk_off: usize,
    pcomp_off: usize,
    yout_off: usize,
    inc_off: usize,
    /// `(sector_idx, var_offset)` for each Melitz sector (`nr` vars each).
    melitz_blocks: Vec<(usize, usize)>,
    /// `(sector_idx, dom_off, exp_off)` for each CET Armington sector (`nr` vars each).
    cet_blocks: Vec<(usize, usize, usize)>,
    /// `(region_idx, var_idx)` for each region with active `real_wage_floor > 0`.
    wage_floor_vars: Vec<(usize, usize)>,
    /// `(quota_idx, var_idx)` for each active bilateral quota.
    quota_vars: Vec<(usize, usize)>,
    total_vars: usize,
}

impl VarLayout {
    fn build(model: &CalibratedModel, shock: &PolicyShock) -> Self {
        let nr = model.sam.n_regions();
        let ns = model.sam.n_sectors();
        let mut cursor = 0usize;

        let w_off = cursor;
        cursor += nr;
        let rk_off = cursor;
        cursor += nr;
        let pcomp_off = cursor;
        cursor += nr * ns;
        let yout_off = cursor;
        cursor += nr * ns;
        let inc_off = cursor;
        cursor += nr;

        let mut melitz_blocks = Vec::new();
        let mut cet_blocks = Vec::new();
        for s in 0..ns {
            match model.sam.sector_structures[s] {
                SectorStructure::Melitz { .. } => {
                    melitz_blocks.push((s, cursor));
                    cursor += nr;
                }
                SectorStructure::Armington {
                    cet_omega: Some(_), ..
                } => {
                    let dom_off = cursor;
                    cursor += nr;
                    let exp_off = cursor;
                    cursor += nr;
                    cet_blocks.push((s, dom_off, exp_off));
                }
                SectorStructure::Armington {
                    cet_omega: None, ..
                } => {}
            }
        }

        let mut wage_floor_vars = Vec::new();
        for (r, &fl) in shock.real_wage_floor.iter().enumerate() {
            if fl > 0.0 {
                wage_floor_vars.push((r, cursor));
                cursor += 1;
            }
        }

        let mut quota_vars = Vec::new();
        for (q_idx, _) in shock.quotas.iter().enumerate() {
            quota_vars.push((q_idx, cursor));
            cursor += 1;
        }

        Self {
            nr,
            ns,
            w_off,
            rk_off,
            pcomp_off,
            yout_off,
            inc_off,
            melitz_blocks,
            cet_blocks,
            wage_floor_vars,
            quota_vars,
            total_vars: cursor,
        }
    }
}

struct EvalOutput {
    residuals: Vec<f64>,
    walras_residual: f64,
    unit_cost: Vec<f64>,
    cpi: Vec<f64>,
    p_inv: Vec<f64>,
    utility: Vec<f64>,
    consumption_exp: Vec<f64>,
    savings: Vec<f64>,
    investment_exp: Vec<f64>,
    real_investment: Vec<f64>,
    tariff_revenue: Vec<f64>,
    cbam_revenue: Vec<f64>,
    quota_revenue: Vec<f64>,
    unemployment: Vec<f64>,
    quota_rents: Vec<f64>,
    bilateral_fob_value: Vec<f64>,
    bilateral_qty: Vec<f64>,
    bilateral_wedges: Vec<f64>,
    melitz_states: Vec<Option<MelitzSectorState>>,
    melitz_entry_mass: Vec<f64>,
    cet_dom_price: Vec<f64>,
    cet_exp_price: Vec<f64>,
}

fn evaluate_cge_system(
    model: &CalibratedModel,
    shock: &PolicyShock,
    layout: &VarLayout,
    x: &[f64],
) -> Result<EvalOutput> {
    let nr = layout.nr;
    let ns = layout.ns;

    let w = &x[layout.w_off..layout.w_off + nr];
    let rk = &x[layout.rk_off..layout.rk_off + nr];
    let p_comp = &x[layout.pcomp_off..layout.pcomp_off + nr * ns];
    let y_out = &x[layout.yout_off..layout.yout_off + nr * ns];
    let y_inc = &x[layout.inc_off..layout.inc_off + nr];

    let mut unemployment = vec![0.0_f64; nr];
    for &(r, idx) in &layout.wage_floor_vars {
        unemployment[r] = x[idx];
    }

    let mut quota_rents = vec![0.0_f64; shock.quotas.len()];
    for &(q_idx, idx) in &layout.quota_vars {
        quota_rents[q_idx] = x[idx];
    }

    let sav_rates = shock
        .savings_rates
        .as_deref()
        .unwrap_or(&model.base_savings_rate);

    // 1. Unit costs and conditional factor/intermediate demands
    let mut unit_cost = vec![0.0_f64; nr * ns];
    let mut labor_dem = vec![0.0_f64; nr];
    let mut cap_dem = vec![0.0_f64; nr];
    let mut int_cost_terms = Vec::with_capacity(ns);
    let ones = vec![1.; ns];
    let mut int_dem = vec![0.0_f64; nr * ns];

    for r in 0..nr {
        for s in 0..ns {
            let rs = r * ns + s;
            let tfp = shock.tfp[rs];
            let va_shares = [model.theta_l[rs], model.theta_k[rs]];
            let va_prices = [w[r], rk[r]];
            let va_base = [1.0, 1.0];
            let p_va_raw = ces_unit_cost(&va_shares, &va_prices, &va_base, model.sam.sigma_va[s])?;
            let p_va = p_va_raw / tfp;

            int_cost_terms.clear();
            for si in 0..ns {
                let a = model.a_io[(r * ns + si) * ns + s];
                int_cost_terms.push(a * p_comp[r * ns + si]);
                int_dem[r * ns + si] += a * y_out[rs];
            }
            unit_cost[rs] = model.theta_va[rs] * p_va + neumaier_sum(&int_cost_terms);

            let va_qty = (model.theta_va[rs] * y_out[rs]) / tfp;
            labor_dem[r] += va_qty * va_shares[0] * (p_va_raw / w[r]).powf(model.sam.sigma_va[s]);
            cap_dem[r] += va_qty * va_shares[1] * (p_va_raw / rk[r]).powf(model.sam.sigma_va[s]);
        }
    }

    // 2. Final demand (Consumption + Investment) and total destination composite demand Q_tot[d, s]
    let mut cpi = vec![0.0_f64; nr];
    let mut p_inv = vec![0.0_f64; nr];
    let mut consumption_exp = vec![0.0_f64; nr];
    let mut savings = vec![0.0_f64; nr];
    let mut utility = vec![0.0_f64; nr];

    for r in 0..nr {
        let p_reg = &p_comp[r * ns..(r + 1) * ns];
        let bc = &model.beta_c[r * ns..(r + 1) * ns];
        let bi = &model.beta_i[r * ns..(r + 1) * ns];

        cpi[r] = ces_unit_cost(bc, p_reg, &ones, model.sam.sigma_cons[r])?;
        // Investment is Leontief composite (sigma = 0): P_inv = sum_s beta_i[r,s] * P[r,s]
        p_inv[r] = crate::math::neumaier_dot(bi, p_reg)?;

        consumption_exp[r] = (1.0 - sav_rates[r]) * y_inc[r];
        savings[r] = sav_rates[r] * y_inc[r];
        utility[r] = consumption_exp[r] / cpi[r];
    }

    let global_savings = neumaier_sum(&savings);
    let mut investment_exp = vec![0.0_f64; nr];
    let mut real_investment = vec![0.0_f64; nr];
    let mut q_comp_tot = int_dem;

    for r in 0..nr {
        investment_exp[r] = shock.investment_shares[r] * global_savings;
        real_investment[r] = investment_exp[r] / p_inv[r];

        let p_reg = &p_comp[r * ns..(r + 1) * ns];
        let bc = &model.beta_c[r * ns..(r + 1) * ns];
        let bi = &model.beta_i[r * ns..(r + 1) * ns];

        for s in 0..ns {
            q_comp_tot[r * ns + s] +=
                utility[r] * bc[s] * (cpi[r] / p_reg[s]).powf(model.sam.sigma_cons[r])
                    + bi[s] * real_investment[r];
        }
    }

    // 3. Build bilateral gross wedges T_{s,r,d} = 1 + tariff + cbam + quota_rent
    let mut bilateral_wedges = vec![1.0_f64; ns * nr * nr];
    let mut cbam_rate = vec![0.0_f64; ns * nr * nr];
    let mut quota_rate = vec![0.0_f64; ns * nr * nr];
    let mut quota_imp_share = vec![1.0_f64; ns * nr * nr];

    for s in 0..ns {
        for r in 0..nr {
            let co2_r = model.sam.co2_intensity[r * ns + s];
            for d in 0..nr {
                let ti = (s * nr + r) * nr + d;
                let t = shock.tariffs[ti];
                let cbam = if r != d {
                    (shock.carbon_price[d] - shock.carbon_price[r]).max(0.0) * co2_r
                } else {
                    0.0
                };
                cbam_rate[ti] = cbam;
                bilateral_wedges[ti] = 1.0 + t + cbam;
            }
        }
    }

    for (q_idx, q) in shock.quotas.iter().enumerate() {
        let ti = (q.sector * nr + q.origin) * nr + q.dest;
        quota_rate[ti] += quota_rents[q_idx];
        quota_imp_share[ti] = q.importer_rent_share;
        bilateral_wedges[ti] += quota_rents[q_idx];
    }

    // 4. Trade blocks (Armington/CET & Melitz)
    let mut residuals = vec![0.0_f64; layout.total_vars];
    let mut bilateral_fob_value = vec![0.0_f64; ns * nr * nr];
    let mut bilateral_qty = vec![0.0_f64; ns * nr * nr];
    let mut tariff_revenue = vec![0.0_f64; nr];
    let mut cbam_revenue = vec![0.0_f64; nr];
    let mut quota_revenue = vec![0.0_f64; nr];
    let mut melitz_states: Vec<Option<MelitzSectorState>> = vec![None; ns];
    let mut melitz_entry_mass = vec![1.0_f64; nr * ns];
    let mut cet_dom_price = unit_cost.clone();
    let mut cet_exp_price = unit_cost.clone();

    let mut melitz_cursor = 0usize;
    let mut cet_cursor = 0usize;

    for s in 0..ns {
        match model.sam.sector_structures[s] {
            SectorStructure::Armington {
                sigma_d,
                sigma_m,
                cet_omega,
            } => {
                // Determine producer FOB prices (domestic vs export)
                let mut cet_info: Option<(usize, usize, f64)> = None;
                if let Some(omega) = cet_omega {
                    let (_, dom_off, exp_off) = layout.cet_blocks[cet_cursor];
                    cet_cursor += 1;
                    for r in 0..nr {
                        cet_dom_price[r * ns + s] = x[dom_off + r];
                        cet_exp_price[r * ns + s] = x[exp_off + r];
                    }
                    cet_info = Some((dom_off, exp_off, omega));
                }

                let mut dom_dem_origin = vec![0.0_f64; nr];
                let mut exp_dem_origin = vec![0.0_f64; nr];

                let mut buyer_p = vec![0.0_f64; nr];
                let mut base_bp = vec![0.0_f64; nr];
                for d in 0..nr {
                    let start = (s * nr + d) * nr;
                    let imp_shares = &model.arm_imp_share[start..start + nr];
                    for r in 0..nr {
                        let ti = (s * nr + r) * nr + d;
                        let p_fob = if r == d {
                            cet_dom_price[r * ns + s]
                        } else {
                            cet_exp_price[r * ns + s]
                        };
                        buyer_p[r] = p_fob * bilateral_wedges[ti];
                        base_bp[r] = model.base_buyer_price[ti];
                    }

                    let q_d = q_comp_tot[d * ns + s];
                    let (p_impl, _p_imp, q_bilat) = armington_nested_block(
                        d,
                        model.arm_dom_share[s * nr + d],
                        imp_shares,
                        &buyer_p,
                        &base_bp,
                        sigma_d,
                        sigma_m,
                        q_d,
                    )?;

                    // Composite price index clearing
                    residuals[layout.pcomp_off + d * ns + s] = p_comp[d * ns + s] - p_impl;

                    for r in 0..nr {
                        let ti = (s * nr + r) * nr + d;
                        let p_fob = if r == d {
                            cet_dom_price[r * ns + s]
                        } else {
                            cet_exp_price[r * ns + s]
                        };
                        let q_rd = q_bilat[r];
                        let v_fob = p_fob * q_rd;
                        bilateral_qty[ti] = q_rd;
                        bilateral_fob_value[ti] = v_fob;

                        if r == d {
                            dom_dem_origin[r] += q_rd;
                        } else {
                            exp_dem_origin[r] += q_rd;
                        }

                        tariff_revenue[d] += shock.tariffs[ti] * v_fob;
                        cbam_revenue[d] += cbam_rate[ti] * v_fob;
                        if quota_rate[ti] > 0.0 {
                            let rent_val = quota_rate[ti] * v_fob;
                            let imp_s = quota_imp_share[ti];
                            quota_revenue[d] += imp_s * rent_val;
                            quota_revenue[r] += (1.0 - imp_s) * rent_val;
                        }
                    }
                }

                // Output & CET clearing
                if let Some((dom_off, exp_off, omega)) = cet_info {
                    for r in 0..nr {
                        let alpha_dom = model.cet_dom_share[s * nr + r];
                        let alpha_exp = (1.0 - alpha_dom).max(0.0);
                        let shares = [alpha_dom, alpha_exp];
                        let prices = [cet_dom_price[r * ns + s], cet_exp_price[r * ns + s]];
                        let base = [1.0, 1.0];
                        let p_rev = cet_unit_revenue(&shares, &prices, &base, omega)?;
                        let sup =
                            cet_supplies(&shares, &prices, &base, omega, y_out[r * ns + s], p_rev)?;

                        // 1. CET zero-profit: unit_cost - P_rev >= 0 perpendicular to output
                        residuals[layout.yout_off + r * ns + s] = unit_cost[r * ns + s] - p_rev;
                        // 2. Domestic sales clearing
                        residuals[dom_off + r] = sup[0] - dom_dem_origin[r];
                        // 3. Export sales clearing
                        residuals[exp_off + r] = sup[1] - exp_dem_origin[r];
                    }
                } else {
                    for r in 0..nr {
                        let tot_dem = dom_dem_origin[r] + exp_dem_origin[r];
                        residuals[layout.yout_off + r * ns + s] = y_out[r * ns + s] - tot_dem;
                    }
                }
            }
            SectorStructure::Melitz { .. } => {
                let (_, m_off) = layout.melitz_blocks[melitz_cursor];
                melitz_cursor += 1;

                let mp =
                    model.melitz_params[s]
                        .as_ref()
                        .ok_or_else(|| CgeError::CalibrationError {
                            message: format!("missing Melitz calibration for sector {s}"),
                        })?;

                let mut c_vec = vec![0.0_f64; nr];
                let mut e_vec = vec![0.0_f64; nr];
                let mut p_vec = vec![0.0_f64; nr];
                let mut m_vec = vec![0.0_f64; nr];
                let w_mat = &bilateral_wedges[s * nr * nr..(s + 1) * nr * nr];

                for r in 0..nr {
                    c_vec[r] = unit_cost[r * ns + s];
                    p_vec[r] = p_comp[r * ns + s];
                    e_vec[r] = p_vec[r] * q_comp_tot[r * ns + s];
                    m_vec[r] = x[m_off + r];
                    melitz_entry_mass[r * ns + s] = m_vec[r];
                }

                let m_state = mp.evaluate(&c_vec, &e_vec, &p_vec, &m_vec, w_mat)?;

                for d in 0..nr {
                    residuals[layout.pcomp_off + d * ns + s] =
                        p_comp[d * ns + s] - m_state.implied_price_index[d];
                }
                for r in 0..nr {
                    residuals[layout.yout_off + r * ns + s] =
                        y_out[r * ns + s] - m_state.total_input_demand[r];
                    // MCP Free-Entry complementarity: entry_cost - E[pi] >= 0  perp  M_r >= 0
                    residuals[m_off + r] = m_state.free_entry_residual[r];

                    for d in 0..nr {
                        let ti = (s * nr + r) * nr + d;
                        let v_fob = m_state.bilateral_fob_value[r * nr + d];
                        bilateral_fob_value[ti] = v_fob;
                        bilateral_qty[ti] = m_state.bilateral_fob_qty[r * nr + d];

                        tariff_revenue[d] += shock.tariffs[ti] * v_fob;
                        cbam_revenue[d] += cbam_rate[ti] * v_fob;
                        if quota_rate[ti] > 0.0 {
                            let rent_val = quota_rate[ti] * v_fob;
                            let imp_s = quota_imp_share[ti];
                            quota_revenue[d] += imp_s * rent_val;
                            quota_revenue[r] += (1.0 - imp_s) * rent_val;
                        }
                    }
                }
                melitz_states[s] = Some(m_state);
            }
        }
    }

    // 5. Regional income, factor markets, numeraire, wage floors, and quotas
    let mut walras_residual = 0.0_f64;
    for r in 0..nr {
        let eff_labor = shock.labor_endow[r] - unemployment[r];
        let implied_inc = w[r] * eff_labor
            + rk[r] * shock.capital_endow[r]
            + shock.net_foreign_income[r]
            + tariff_revenue[r]
            + cbam_revenue[r]
            + quota_revenue[r];

        residuals[layout.inc_off + r] = y_inc[r] - implied_inc;
        residuals[layout.w_off + r] = eff_labor - labor_dem[r];

        let cap_ed = shock.capital_endow[r] - cap_dem[r];
        if r == 0 {
            // Exact numeraire equation: CPI[0] == 1.0 (region-0 capital market is redundant by Walras' Law)
            residuals[layout.rk_off] = cpi[0] - 1.0;
            walras_residual = cap_ed;
        } else {
            residuals[layout.rk_off + r] = cap_ed;
        }
    }

    // Wage floor MCP complementarity: w_r - floor_r * CPI_r >= 0  perp  u_r >= 0
    for &(r, idx) in &layout.wage_floor_vars {
        residuals[idx] = w[r] - shock.real_wage_floor[r] * cpi[r];
    }

    // Bilateral import quota MCP complementarity: max_qty - q_bilat >= 0  perp  rent >= 0
    for &(q_idx, idx) in &layout.quota_vars {
        let q = &shock.quotas[q_idx];
        let ti = (q.sector * nr + q.origin) * nr + q.dest;
        residuals[idx] = q.max_qty - bilateral_qty[ti];
    }

    Ok(EvalOutput {
        residuals,
        walras_residual,
        unit_cost,
        cpi,
        p_inv,
        utility,
        consumption_exp,
        savings,
        investment_exp,
        real_investment,
        tariff_revenue,
        cbam_revenue,
        quota_revenue,
        unemployment,
        quota_rents,
        bilateral_fob_value,
        bilateral_qty,
        bilateral_wedges,
        melitz_states,
        melitz_entry_mass,
        cet_dom_price,
        cet_exp_price,
    })
}

/// Build the initial guess vector `x0` and bounds `(lower, upper)` for the CGE MCP.
fn build_initial_guess_and_bounds(
    model: &CalibratedModel,
    shock: &PolicyShock,
    layout: &VarLayout,
    warm_start: Option<&EquilibriumSolution>,
) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let nr = layout.nr;
    let ns = layout.ns;
    let n = layout.total_vars;

    let mut x0 = vec![1.0_f64; n];
    let mut lower = vec![f64::NEG_INFINITY; n];
    let mut upper = vec![f64::INFINITY; n];

    // Interior positive economic variables (free in MCP with domain guard during line search,
    // or strictly positive lower bound far below equilibrium; keep free so FB doesn't distort interior equations)
    for r in 0..nr {
        x0[layout.w_off + r] = warm_start.map_or(1.0, |s| s.wage[r]);
        x0[layout.rk_off + r] = warm_start.map_or(1.0, |s| s.rental[r]);
        x0[layout.inc_off + r] = warm_start.map_or(model.base_income[r], |s| s.income[r]);
        lower[layout.w_off + r] = 1e-6;
        lower[layout.rk_off + r] = 1e-6;
        lower[layout.inc_off + r] = 1e-6;
    }

    for r in 0..nr {
        for s in 0..ns {
            let rs = r * ns + s;
            x0[layout.pcomp_off + rs] = warm_start.map_or(1.0, |sol| sol.composite_price[rs]);
            x0[layout.yout_off + rs] =
                warm_start.map_or(model.base_output[rs], |sol| sol.output[rs]);
            lower[layout.pcomp_off + rs] = 1e-6;
            lower[layout.yout_off + rs] = 0.;
        }
    }

    for &(s, m_off) in &layout.melitz_blocks {
        for r in 0..nr {
            x0[m_off + r] = warm_start.map_or(1.0, |sol| sol.melitz_entry_mass[r * ns + s]);
            lower[m_off + r] = 0.0;
        }
    }

    for &(s, dom_off, exp_off) in &layout.cet_blocks {
        for r in 0..nr {
            x0[dom_off + r] = warm_start.map_or(1.0, |sol| sol.cet_dom_price[r * ns + s]);
            x0[exp_off + r] = warm_start.map_or(1.0, |sol| sol.cet_exp_price[r * ns + s]);
            lower[dom_off + r] = 1e-6;
            lower[exp_off + r] = 1e-6;
        }
    }

    for &(r, idx) in &layout.wage_floor_vars {
        x0[idx] = warm_start.map_or(0.0, |sol| sol.unemployment[r]);
        lower[idx] = 0.0;
        upper[idx] = 0.95 * shock.labor_endow[r];
    }

    for &(q_idx, idx) in &layout.quota_vars {
        x0[idx] = warm_start.map_or(0.0, |sol| {
            sol.quota_rents.get(q_idx).copied().unwrap_or(0.0)
        });
        lower[idx] = 0.0;
    }

    (x0, lower, upper)
}

/// Solve the full static (or single-period dynamic) CGE equilibrium using the
/// semismooth Fischer-Burmeister MCP solver.
pub fn solve_equilibrium(
    model: &CalibratedModel,
    shock: &PolicyShock,
    mcp_config: &McpConfig,
    warm_start: Option<&EquilibriumSolution>,
) -> Result<EquilibriumSolution> {
    let nr = model.sam.n_regions();
    let ns = model.sam.n_sectors();
    if shock.tariffs.len() != ns * nr * nr
        || shock.carbon_price.len() != nr
        || shock.labor_endow.len() != nr
        || shock.capital_endow.len() != nr
        || shock.tfp.len() != nr * ns
        || shock.net_foreign_income.len() != nr
        || shock.investment_shares.len() != nr
    {
        return Err(CgeError::DimensionMismatch {
            context: "solve_equilibrium(PolicyShock)",
            expected: nr * ns,
            actual: shock.tfp.len(),
        });
    }
    if shock.real_wage_floor.len() != nr
        || shock
            .savings_rates
            .as_ref()
            .is_some_and(|v| v.len() != nr || v.iter().any(|s| !(0.0..1.0).contains(s)))
        || shock
            .investment_shares
            .iter()
            .chain(&shock.carbon_price)
            .chain(&shock.real_wage_floor)
            .any(|&v| !v.is_finite() || v < 0.)
        || shock
            .labor_endow
            .iter()
            .chain(&shock.capital_endow)
            .chain(&shock.tfp)
            .any(|&v| !v.is_finite() || v <= 0.)
        || shock.tariffs.iter().any(|&v| !v.is_finite() || v <= -1.)
        || shock.net_foreign_income.iter().any(|v| !v.is_finite())
    {
        return Err(CgeError::InvalidParameter {
            name: "policy",
            reason: "invalid vector length, level or rate".into(),
        });
    }
    let mut links = std::collections::HashSet::new();
    for q in &shock.quotas {
        if q.origin >= nr
            || q.dest >= nr
            || q.sector >= ns
            || q.origin == q.dest
            || !q.max_qty.is_finite()
            || q.max_qty <= 0.
            || !(0.0..=1.0).contains(&q.importer_rent_share)
            || !links.insert((q.origin, q.dest, q.sector))
        {
            return Err(CgeError::InvalidParameter {
                name: "quota",
                reason: "invalid or duplicate import quota".into(),
            });
        }
    }
    if let Some(sol) = warm_start
        && ([&sol.wage, &sol.rental, &sol.income, &sol.unemployment]
            .iter()
            .any(|v| v.len() != nr)
            || [
                &sol.composite_price,
                &sol.output,
                &sol.melitz_entry_mass,
                &sol.cet_dom_price,
                &sol.cet_exp_price,
            ]
            .iter()
            .any(|v| v.len() != nr * ns))
    {
        return Err(CgeError::InvalidParameter {
            name: "warm_start",
            reason: "incompatible solution dimensions".into(),
        });
    }
    let inv_share_sum = neumaier_sum(&shock.investment_shares);
    if (inv_share_sum - 1.0).abs() > 1e-12 {
        return Err(CgeError::InvalidParameter {
            name: "investment_shares",
            reason: format!("must sum to 1.0, got {inv_share_sum:.10}"),
        });
    }
    let nfi_sum = neumaier_sum(&shock.net_foreign_income);
    if nfi_sum.abs() > 1e-10 {
        return Err(CgeError::InvalidParameter {
            name: "net_foreign_income",
            reason: format!("global NFI must sum to 0.0, got {nfi_sum:.10}"),
        });
    }

    let layout = VarLayout::build(model, shock);
    let (x0, lower, upper) = build_initial_guess_and_bounds(model, shock, &layout, warm_start);

    let mut cfg = mcp_config.clone();
    cfg.project_to_bounds = true;

    let mcp_sol = solve_mcp(&x0, &lower, &upper, &cfg, |x| {
        Ok(evaluate_cge_system(model, shock, &layout, x)?.residuals)
    })?;

    let out = evaluate_cge_system(model, shock, &layout, &mcp_sol.x)?;
    let wage = mcp_sol.x[layout.w_off..layout.w_off + nr].to_vec();
    let rental = mcp_sol.x[layout.rk_off..layout.rk_off + nr].to_vec();
    let composite_price = mcp_sol.x[layout.pcomp_off..layout.pcomp_off + nr * ns].to_vec();
    let output = mcp_sol.x[layout.yout_off..layout.yout_off + nr * ns].to_vec();
    let income = mcp_sol.x[layout.inc_off..layout.inc_off + nr].to_vec();

    Ok(EquilibriumSolution {
        wage,
        rental,
        composite_price,
        unit_cost: out.unit_cost,
        output,
        income,
        cpi: out.cpi,
        p_inv: out.p_inv,
        utility: out.utility,
        consumption_exp: out.consumption_exp,
        savings: out.savings,
        investment_exp: out.investment_exp,
        real_investment: out.real_investment,
        tariff_revenue: out.tariff_revenue,
        cbam_revenue: out.cbam_revenue,
        quota_revenue: out.quota_revenue,
        unemployment: out.unemployment,
        quota_rents: out.quota_rents,
        bilateral_fob_value: out.bilateral_fob_value,
        bilateral_qty: out.bilateral_qty,
        bilateral_wedges: out.bilateral_wedges,
        melitz_states: out.melitz_states,
        melitz_entry_mass: out.melitz_entry_mass,
        cet_dom_price: out.cet_dom_price,
        cet_exp_price: out.cet_exp_price,
        walras_residual: out.walras_residual,
        mcp: mcp_sol,
    })
}
