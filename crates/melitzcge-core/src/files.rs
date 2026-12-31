//! Lossless JSON and keyed, dense ICIO extract ingestion.
use std::{collections::HashSet, path::Path};

use crate::{CgeError, Result, SamDataset, SectorStructure};

fn invalid(message: impl ToString) -> CgeError {
    CgeError::FormatError {
        format: "SAM",
        message: message.to_string(),
    }
}

fn table(dir: &Path, kind: &str, header: &str) -> Result<Vec<csv::StringRecord>> {
    let path = dir.join(format!("oecd_icio_2020_sam_{kind}.csv"));
    let mut reader = csv::ReaderBuilder::new()
        .trim(csv::Trim::All)
        .from_path(&path)
        .map_err(|e| invalid(format!("{}: {e}", path.display())))?;
    if !reader
        .headers()
        .map_err(invalid)?
        .iter()
        .eq(header.split(','))
    {
        return Err(invalid(format!("expected {kind} columns {header}")));
    }
    let mut keys = HashSet::new();
    let nkeys = if kind == "factors_fd" { 2 } else { 3 };
    reader
        .records()
        .enumerate()
        .map(|(i, row)| {
            let row = row.map_err(invalid)?;
            let key: Vec<_> = row.iter().take(nkeys).map(String::from).collect();
            if key
                .iter()
                .any(|s| s.is_empty() || s.eq_ignore_ascii_case("nan"))
                || !keys.insert(key)
            {
                return Err(invalid(format!(
                    "{kind} record {}: missing or duplicate key",
                    i + 1
                )));
            }
            Ok(row)
        })
        .collect()
}

fn value(row: &csv::StringRecord, i: usize) -> Result<f64> {
    row[i]
        .parse::<f64>()
        .ok()
        .filter(|n| n.is_finite() && *n >= 0.)
        .ok_or_else(|| {
            invalid(format!(
                "missing, negative or invalid amount in column {} of {row:?}",
                i + 1
            ))
        })
}

fn index(labels: &[String], key: &str) -> Result<usize> {
    labels
        .iter()
        .position(|x| x == key)
        .ok_or_else(|| invalid(format!("unknown label {key}")))
}

impl SamDataset {
    pub fn from_json(bytes: &[u8]) -> Result<Self> {
        let sam: Self = serde_json::from_slice(bytes).map_err(invalid)?;
        sam.validate()?;
        Ok(sam)
    }

    /// The extract reports aggregate final demand. Its investment fraction is a scenario parameter.
    pub fn from_icio_dir(dir: &Path, investment_share: f64) -> Result<Self> {
        if !(0.0 < investment_share && investment_share < 1.0) {
            return Err(invalid("investment share must be between zero and one"));
        }
        let factors = table(
            dir,
            "factors_fd",
            "region,sector,labor_usd_tn,capital_usd_tn,final_demand_usd_tn,gross_output_usd_tn",
        )?;
        let inputs = table(
            dir,
            "intermediate",
            "region,input_commodity,using_sector,flow_usd_tn",
        )?;
        let trade = table(
            dir,
            "bilateral",
            "origin,destination,sector,flow_usd_tn,tariff_power_t0",
        )?;
        let labels = |col: usize| {
            let mut seen = HashSet::new();
            factors
                .iter()
                .map(|row| row[col].to_string())
                .filter(|s| seen.insert(s.clone()))
                .collect::<Vec<_>>()
        };
        let regions = labels(0);
        let sectors = labels(1);
        let (nr, ns) = (regions.len(), sectors.len());
        let n = nr * ns;
        if n == 0 || factors.len() != n || inputs.len() != n * ns || trade.len() != n * nr {
            return Err(invalid("incomplete region by sector grid"));
        }
        let sector_structures = sectors
            .iter()
            .map(|s| match s.as_str() {
                "HMF" | "LMF" => SectorStructure::Melitz {
                    sigma: 3.8,
                    pareto_k: 4.582,
                },
                _ => SectorStructure::Armington {
                    sigma_d: 2.0,
                    sigma_m: 4.0,
                    cet_omega: None,
                },
            })
            .collect();
        let mut sam = Self {
            name: "ICIO 2020".into(),
            regions,
            sectors,
            sector_structures,
            sigma_va: vec![0.8; ns],
            sigma_cons: vec![0.85; nr],
            labor_endow: vec![0.; nr],
            capital_endow: vec![0.; nr],
            va_labor: vec![0.; n],
            va_capital: vec![0.; n],
            intermediate_use: vec![0.; n * ns],
            trade_fob: vec![0.; n * nr],
            base_tariffs: vec![0.; n * nr],
            consumption: vec![0.; n],
            investment: vec![0.; n],
            co2_intensity: vec![0.; n],
            depreciation: vec![0.05; nr],
        };
        for row in inputs {
            let i = sam.int_idx(
                index(&sam.regions, &row[0])?,
                index(&sam.sectors, &row[1])?,
                index(&sam.sectors, &row[2])?,
            );
            sam.intermediate_use[i] = value(&row, 3)?;
        }
        for row in trade {
            let i = sam.trade_idx(
                index(&sam.sectors, &row[2])?,
                index(&sam.regions, &row[0])?,
                index(&sam.regions, &row[1])?,
            );
            sam.trade_fob[i] = value(&row, 3)?;
            sam.base_tariffs[i] = value(&row, 4)? - 1.;
        }
        for row in factors {
            let r = index(&sam.regions, &row[0])?;
            let s = index(&sam.sectors, &row[1])?;
            let i = sam.rs_idx(r, s);
            sam.va_labor[i] = value(&row, 2)?;
            sam.va_capital[i] = value(&row, 3)?;
            sam.labor_endow[r] += sam.va_labor[i];
            sam.capital_endow[r] += sam.va_capital[i];
            let fd = value(&row, 4)?;
            sam.investment[i] = fd * investment_share;
            sam.consumption[i] = fd - sam.investment[i];
            let sales: f64 = (0..nr).map(|d| sam.trade_fob[sam.trade_idx(s, r, d)]).sum();
            if (sales - value(&row, 5)?).abs() > 1e-10 * sales.max(1.) {
                return Err(invalid(format!(
                    "gross output disagrees with sales at {row:?}"
                )));
            }
        }
        sam.validate()?;
        Ok(sam)
    }
}
