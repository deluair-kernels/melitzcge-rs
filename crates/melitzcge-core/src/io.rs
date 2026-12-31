//! Compact f64 archive readers/writers, SAM JSON export,
//! and calibrated benchmark dataset constructors (`gtap_3x3`, `bhr_2x2`, `scalable_gtap`).
//!
//! Compact archives share the framing of GEMPACK Fortran unformatted sequential records:
//! each record is framed by a 4-byte little-endian byte length before and after the payload.

use std::fs;
use std::path::Path;

use crate::error::{CgeError, Result};
use crate::math::{DeterministicRng, neumaier_sum};
use crate::model::{CalibratedModel, EquilibriumSolution, SamDataset, SectorStructure};

/// Array payloads in row-major order.
#[derive(Debug, Clone, PartialEq)]
pub enum HarData {
    /// `1C`: fixed-width ASCII set labels.
    CharSet { width: usize, items: Vec<String> },
    /// `RE`, `RL` and standard `2R` use single precision.
    Real32(Vec<f32>),
    /// Compact archive only. GEMPACK table export rounds to single precision.
    Real64(Vec<f64>),
    /// `2I`: 32-bit signed integer array.
    Int32(Vec<i32>),
}

/// A single header entry inside a GTAP `.har` archive.
#[derive(Debug, Clone, PartialEq)]
pub struct HarHeader {
    /// 4-character GTAP header code (e.g. `"VIMS"`, `"VDFM"`, `"EVFA"`, `"REG "`).
    pub name: [u8; 4],
    /// Up to 70-character human-readable description.
    pub description: String,
    /// Array dimensions in Fortran order.
    pub dims: Vec<usize>,
    /// Typed array data.
    pub data: HarData,
}

impl HarHeader {
    /// Construct a header from a `&str` name (truncated or right-padded with spaces to 4 bytes).
    pub fn new(name: &str, description: &str, dims: Vec<usize>, data: HarData) -> Self {
        let mut key = [b' '; 4];
        for (i, b) in name.as_bytes().iter().take(4).enumerate() {
            key[i] = *b;
        }
        Self {
            name: key,
            description: description.to_string(),
            dims,
            data,
        }
    }

    /// 4-character ASCII header string (trimmed).
    pub fn name_str(&self) -> String {
        String::from_utf8_lossy(&self.name).trim().to_string()
    }
}

/// In-memory representation of a GTAP `.har` (Header Array) binary file.
#[derive(Debug, Clone, PartialEq)]
pub struct HarFile {
    pub headers: Vec<HarHeader>,
}

impl HarFile {
    pub fn new() -> Self {
        Self {
            headers: Vec::new(),
        }
    }

    pub fn push(&mut self, header: HarHeader) {
        self.headers.push(header);
    }

    pub fn get(&self, name: &str) -> Option<&HarHeader> {
        let mut key = [b' '; 4];
        for (i, b) in name.as_bytes().iter().take(4).enumerate() {
            key[i] = *b;
        }
        self.headers.iter().find(|h| h.name == key)
    }

    /// Serialize the project-specific f64 format. Use to_gempack for interchange.
    pub fn to_bytes(&self) -> Result<Vec<u8>> {
        let mut buf = Vec::new();
        for h in &self.headers {
            // Record 1: 4-byte header name
            write_fortran_record(&mut buf, &h.name);

            // Record 2: descriptor (4-byte empty prefix + 2-char type + 4-char "FULL" + 70-char desc + i32 ndims + ndims*i32)
            let type_code: &[u8; 2] = match &h.data {
                HarData::CharSet { .. } => b"1C",
                HarData::Real32(_) => b"RE",
                HarData::Real64(_) => b"2R",
                HarData::Int32(_) => b"2I",
            };
            let mut desc_rec = Vec::with_capacity(4 + 2 + 4 + 70 + 4 + 4 * h.dims.len());
            desc_rec.extend_from_slice(b"    ");
            desc_rec.extend_from_slice(type_code);
            desc_rec.extend_from_slice(b"FULL");

            let mut desc70 = [b' '; 70];
            for (i, b) in h.description.as_bytes().iter().take(70).enumerate() {
                desc70[i] = *b;
            }
            desc_rec.extend_from_slice(&desc70);
            desc_rec.extend_from_slice(&(h.dims.len() as i32).to_le_bytes());
            for &d in &h.dims {
                desc_rec.extend_from_slice(&(d as i32).to_le_bytes());
            }
            write_fortran_record(&mut buf, &desc_rec);

            // Record 3: data payload
            let mut payload = Vec::new();
            match &h.data {
                HarData::CharSet { width, items } => {
                    payload.extend_from_slice(&(*width as i32).to_le_bytes());
                    payload.extend_from_slice(&(items.len() as i32).to_le_bytes());
                    for item in items {
                        let mut fixed = vec![b' '; *width];
                        for (i, b) in item.as_bytes().iter().take(*width).enumerate() {
                            fixed[i] = *b;
                        }
                        payload.extend_from_slice(&fixed);
                    }
                }
                HarData::Real32(vals) => {
                    let expected: usize = h.dims.iter().product::<usize>().max(1);
                    if vals.len() != expected && !h.dims.is_empty() {
                        return Err(CgeError::FormatError {
                            format: "HAR",
                            message: format!(
                                "header `{}` RE length {} != dims product {expected}",
                                h.name_str(),
                                vals.len()
                            ),
                        });
                    }
                    payload.reserve(vals.len() * 4);
                    for &v in vals {
                        payload.extend_from_slice(&v.to_le_bytes());
                    }
                }
                HarData::Real64(vals) => {
                    let expected: usize = h.dims.iter().product::<usize>().max(1);
                    if vals.len() != expected && !h.dims.is_empty() {
                        return Err(CgeError::FormatError {
                            format: "HAR",
                            message: format!(
                                "header `{}` 2R length {} != dims product {expected}",
                                h.name_str(),
                                vals.len()
                            ),
                        });
                    }
                    payload.reserve(vals.len() * 8);
                    for &v in vals {
                        payload.extend_from_slice(&v.to_le_bytes());
                    }
                }
                HarData::Int32(vals) => {
                    payload.reserve(vals.len() * 4);
                    for &v in vals {
                        payload.extend_from_slice(&v.to_le_bytes());
                    }
                }
            }
            write_fortran_record(&mut buf, &payload);
        }
        Ok(buf)
    }

    /// Parse a compact f64 archive. Use from_gempack for standard HAR.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        let mut cursor = 0usize;
        let mut headers = Vec::new();
        while cursor < bytes.len() {
            let name_rec = read_fortran_record(bytes, &mut cursor, "HAR")?;
            if name_rec.len() != 4 {
                return Err(CgeError::FormatError {
                    format: "HAR",
                    message: format!("header name record too short ({} bytes)", name_rec.len()),
                });
            }
            let mut name = [b' '; 4];
            name.copy_from_slice(&name_rec[0..4]);

            let desc_rec = read_fortran_record(bytes, &mut cursor, "HAR")?;
            if desc_rec.len() < 84
                || &desc_rec[..4] != b"    "
                || &desc_rec[6..10] != b"FULL"
                || headers.iter().any(|h: &HarHeader| h.name == name)
            {
                return Err(CgeError::FormatError {
                    format: "HAR",
                    message: format!("descriptor record too short ({} bytes)", desc_rec.len()),
                });
            }
            let type_code = &desc_rec[4..6];
            let description = String::from_utf8_lossy(&desc_rec[10..80])
                .trim()
                .to_string();
            let ndims =
                i32::from_le_bytes([desc_rec[80], desc_rec[81], desc_rec[82], desc_rec[83]]);
            if !(0..=7).contains(&ndims) || desc_rec.len() != 84 + (ndims as usize) * 4 {
                return Err(CgeError::FormatError {
                    format: "HAR",
                    message: format!("invalid ndims={ndims} in descriptor"),
                });
            }
            let mut dims = Vec::with_capacity(ndims as usize);
            for d in 0..(ndims as usize) {
                let off = 84 + d * 4;
                let dim = i32::from_le_bytes([
                    desc_rec[off],
                    desc_rec[off + 1],
                    desc_rec[off + 2],
                    desc_rec[off + 3],
                ]);
                if dim < 0 {
                    return Err(CgeError::FormatError {
                        format: "HAR",
                        message: format!("negative dimension {dim}"),
                    });
                }
                dims.push(dim as usize);
            }

            let data_rec = read_fortran_record(bytes, &mut cursor, "HAR")?;
            let size = dims
                .iter()
                .try_fold(1usize, |a, &d| a.checked_mul(d))
                .ok_or_else(|| CgeError::FormatError {
                    format: "HAR",
                    message: "dimension overflow".into(),
                })?;
            if type_code != b"1C"
                && size.checked_mul(if type_code == b"2R" { 8 } else { 4 }) != Some(data_rec.len())
            {
                return Err(CgeError::FormatError {
                    format: "HAR",
                    message: "numeric shape mismatch".into(),
                });
            }
            let data = match type_code {
                b"1C" => {
                    if data_rec.len() < 8 {
                        return Err(CgeError::FormatError {
                            format: "HAR",
                            message: "1C payload shorter than 8 bytes".to_string(),
                        });
                    }
                    let width =
                        i32::from_le_bytes([data_rec[0], data_rec[1], data_rec[2], data_rec[3]])
                            as usize;
                    let count =
                        i32::from_le_bytes([data_rec[4], data_rec[5], data_rec[6], data_rec[7]])
                            as usize;
                    if width == 0
                        || width > i32::MAX as usize
                        || count != size
                        || width.checked_mul(count) != Some(data_rec.len() - 8)
                    {
                        return Err(CgeError::FormatError {
                            format: "HAR",
                            message: "1C payload truncated".to_string(),
                        });
                    }
                    let mut items = Vec::with_capacity(count);
                    for i in 0..count {
                        let start = 8 + i * width;
                        let s = String::from_utf8_lossy(&data_rec[start..start + width])
                            .trim()
                            .to_string();
                        items.push(s);
                    }
                    HarData::CharSet { width, items }
                }
                b"RE" => {
                    if data_rec.len() % 4 != 0 {
                        return Err(CgeError::FormatError {
                            format: "HAR",
                            message: "RE payload not a multiple of 4 bytes".to_string(),
                        });
                    }
                    let mut vals = Vec::with_capacity(data_rec.len() / 4);
                    for chunk in data_rec.as_chunks::<4>().0 {
                        vals.push(f32::from_le_bytes(*chunk));
                    }
                    HarData::Real32(vals)
                }
                b"2R" => {
                    if data_rec.len() % 8 != 0 {
                        return Err(CgeError::FormatError {
                            format: "HAR",
                            message: "2R payload not a multiple of 8 bytes".to_string(),
                        });
                    }
                    let mut vals = Vec::with_capacity(data_rec.len() / 8);
                    for chunk in data_rec.as_chunks::<8>().0 {
                        vals.push(f64::from_le_bytes(*chunk));
                    }
                    HarData::Real64(vals)
                }
                b"2I" => {
                    if data_rec.len() % 4 != 0 {
                        return Err(CgeError::FormatError {
                            format: "HAR",
                            message: "2I payload not a multiple of 4 bytes".to_string(),
                        });
                    }
                    let mut vals = Vec::with_capacity(data_rec.len() / 4);
                    for chunk in data_rec.as_chunks::<4>().0 {
                        vals.push(i32::from_le_bytes(*chunk));
                    }
                    HarData::Int32(vals)
                }
                other => {
                    return Err(CgeError::FormatError {
                        format: "HAR",
                        message: format!(
                            "unsupported HAR type code `{}`",
                            String::from_utf8_lossy(other)
                        ),
                    });
                }
            };

            headers.push(HarHeader {
                name,
                description,
                dims,
                data,
            });
        }
        Ok(Self { headers })
    }

    pub fn write_to_path(&self, path: &Path) -> Result<()> {
        let bytes = self.to_bytes()?;
        fs::write(path, bytes).map_err(|e| CgeError::IoError {
            path: path.display().to_string(),
            message: e.to_string(),
        })
    }

    pub fn read_from_path(path: &Path) -> Result<Self> {
        let bytes = fs::read(path).map_err(|e| CgeError::IoError {
            path: path.display().to_string(),
            message: e.to_string(),
        })?;
        Self::from_bytes(&bytes)
    }

    /// Map SAM arrays to named tables for compact or GEMPACK export.
    /// (`REG `, `COMM`, `VLAB`, `VCAP`, `VINT`, `VFOB`, `TMS `, `CONS`, `INV `, `CO2I`, `DEPR`, `ELAS`).
    pub fn from_sam(sam: &SamDataset) -> Self {
        let nr = sam.n_regions();
        let ns = sam.n_sectors();
        let mut har = Self::new();

        har.push(HarHeader::new(
            "REG ",
            "GTAP Regions set",
            vec![nr],
            HarData::CharSet {
                width: 12,
                items: sam.regions.clone(),
            },
        ));
        har.push(HarHeader::new(
            "COMM",
            "GTAP Tradable Commodities / Sectors set",
            vec![ns],
            HarData::CharSet {
                width: 12,
                items: sam.sectors.clone(),
            },
        ));
        har.push(HarHeader::new(
            "VLAB",
            "Value of labor payments by region and sector",
            vec![nr, ns],
            HarData::Real64(sam.va_labor.clone()),
        ));
        har.push(HarHeader::new(
            "VCAP",
            "Value of capital payments by region and sector",
            vec![nr, ns],
            HarData::Real64(sam.va_capital.clone()),
        ));
        har.push(HarHeader::new(
            "VINT",
            "Intermediate input matrix (R x S_in x S_out)",
            vec![nr, ns, ns],
            HarData::Real64(sam.intermediate_use.clone()),
        ));
        har.push(HarHeader::new(
            "VFOB",
            "Bilateral trade flows at FOB prices (S x R_orig x R_dest)",
            vec![ns, nr, nr],
            HarData::Real64(sam.trade_fob.clone()),
        ));
        har.push(HarHeader::new(
            "TMS ",
            "Bilateral ad valorem import tariffs (S x R_orig x R_dest)",
            vec![ns, nr, nr],
            HarData::Real64(sam.base_tariffs.clone()),
        ));
        har.push(HarHeader::new(
            "CONS",
            "Final consumption expenditure (R x S)",
            vec![nr, ns],
            HarData::Real64(sam.consumption.clone()),
        ));
        har.push(HarHeader::new(
            "INV ",
            "Investment expenditure (R x S)",
            vec![nr, ns],
            HarData::Real64(sam.investment.clone()),
        ));
        har.push(HarHeader::new(
            "CO2I",
            "CO2 emissions intensity per unit FOB output (R x S)",
            vec![nr, ns],
            HarData::Real64(sam.co2_intensity.clone()),
        ));
        har.push(HarHeader::new(
            "DEPR",
            "Regional capital depreciation rate",
            vec![nr],
            HarData::Real64(sam.depreciation.clone()),
        ));
        har.push(HarHeader::new(
            "ESUB",
            "Value-added substitution elasticities by sector",
            vec![ns],
            HarData::Real64(sam.sigma_va.clone()),
        ));
        har
    }
}

impl Default for HarFile {
    fn default() -> Self {
        Self::new()
    }
}

/// Project-specific lossless solution archive storing percentage-change results.
#[derive(Debug, Clone, PartialEq)]
pub struct Sl4Archive {
    pub model_name: String,
    pub regions: Vec<String>,
    pub sectors: Vec<String>,
    /// Percentage change in sectoral real output `qo` (`R x S`).
    pub qo_pct: Vec<f64>,
    /// Percentage change in composite prices `pm` (`R x S`).
    pub pm_pct: Vec<f64>,
    /// Percentage change in regional wages (`R`).
    pub pw_pct: Vec<f64>,
    /// Percentage change in regional capital rentals (`R`).
    pub pk_pct: Vec<f64>,
    /// Hicksian Equivalent Variation `EV` (`R`).
    pub ev: Vec<f64>,
    /// Percentage change in Melitz entrant mass `M` (`R x S`).
    pub melitz_entry_pct: Vec<f64>,
}

impl Sl4Archive {
    /// Build an SL4 archive by comparing a counterfactual solution against the baseline.
    pub fn from_solutions(
        model: &CalibratedModel,
        base: &EquilibriumSolution,
        cf: &EquilibriumSolution,
    ) -> Self {
        let pct = |a: &[f64], b: &[f64]| -> Vec<f64> {
            a.iter()
                .zip(b.iter())
                .map(|(&x0, &x1)| 100.0 * (x1 - x0) / x0.max(1e-12))
                .collect()
        };
        let ev: Vec<f64> = base
            .cpi
            .iter()
            .zip(base.utility.iter())
            .zip(cf.utility.iter())
            .map(|((&cpi0, &u0), &u1)| cpi0 * (u1 - u0))
            .collect();

        Self {
            model_name: model.sam.name.clone(),
            regions: model.sam.regions.clone(),
            sectors: model.sam.sectors.clone(),
            qo_pct: pct(&base.output, &cf.output),
            pm_pct: pct(&base.composite_price, &cf.composite_price),
            pw_pct: pct(&base.wage, &cf.wage),
            pk_pct: pct(&base.rental, &cf.rental),
            ev,
            melitz_entry_pct: pct(&base.melitz_entry_mass, &cf.melitz_entry_mass),
        }
    }

    /// Encode into Fortran-record SL4 binary format.
    pub fn to_bytes(&self) -> Result<Vec<u8>> {
        let mut har = HarFile::new();
        har.push(HarHeader::new(
            "SL4M",
            &self.model_name,
            vec![1],
            HarData::CharSet {
                width: 32,
                items: vec![self.model_name.clone()],
            },
        ));
        har.push(HarHeader::new(
            "REG ",
            "Regions",
            vec![self.regions.len()],
            HarData::CharSet {
                width: 12,
                items: self.regions.clone(),
            },
        ));
        har.push(HarHeader::new(
            "COMM",
            "Sectors",
            vec![self.sectors.len()],
            HarData::CharSet {
                width: 12,
                items: self.sectors.clone(),
            },
        ));
        let nr = self.regions.len();
        let ns = self.sectors.len();
        har.push(HarHeader::new(
            "QO  ",
            "Percentage change in sectoral output",
            vec![nr, ns],
            HarData::Real64(self.qo_pct.clone()),
        ));
        har.push(HarHeader::new(
            "PM  ",
            "Percentage change in composite market prices",
            vec![nr, ns],
            HarData::Real64(self.pm_pct.clone()),
        ));
        har.push(HarHeader::new(
            "PW  ",
            "Percentage change in regional wages",
            vec![nr],
            HarData::Real64(self.pw_pct.clone()),
        ));
        har.push(HarHeader::new(
            "PK  ",
            "Percentage change in regional capital rentals",
            vec![nr],
            HarData::Real64(self.pk_pct.clone()),
        ));
        har.push(HarHeader::new(
            "EV  ",
            "Hicksian Equivalent Variation",
            vec![nr],
            HarData::Real64(self.ev.clone()),
        ));
        har.push(HarHeader::new(
            "MELM",
            "Percentage change in Melitz firm entrant mass",
            vec![nr, ns],
            HarData::Real64(self.melitz_entry_pct.clone()),
        ));
        har.to_bytes()
    }

    /// Decode from SL4 binary bytes.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        let har = HarFile::from_bytes(bytes)?;
        let get_str_list = |key: &str| -> Result<Vec<String>> {
            match har.get(key) {
                Some(HarHeader {
                    data: HarData::CharSet { items, .. },
                    ..
                }) => Ok(items.clone()),
                _ => Err(CgeError::FormatError {
                    format: "SL4",
                    message: format!("missing CharSet header `{key}`"),
                }),
            }
        };
        let get_f64 = |key: &str| -> Result<Vec<f64>> {
            match har.get(key) {
                Some(HarHeader {
                    data: HarData::Real64(v),
                    ..
                }) => Ok(v.clone()),
                _ => Err(CgeError::FormatError {
                    format: "SL4",
                    message: format!("missing Real64 header `{key}`"),
                }),
            }
        };

        let meta = get_str_list("SL4M")?;
        let model_name = meta.first().cloned().unwrap_or_default();
        let nr = get_str_list("REG")?.len();
        let ns = get_str_list("COMM")?.len();
        for key in ["QO", "PM", "PW", "PK", "EV", "MELM"] {
            let expected = if matches!(key, "QO" | "PM" | "MELM") {
                vec![nr, ns]
            } else {
                vec![nr]
            };
            if har.get(key).is_none_or(|h| h.dims != expected) {
                return Err(CgeError::FormatError {
                    format: "SL4",
                    message: format!("shape mismatch for {key}"),
                });
            }
        }
        Ok(Self {
            model_name,
            regions: get_str_list("REG ")?,
            sectors: get_str_list("COMM")?,
            qo_pct: get_f64("QO  ")?,
            pm_pct: get_f64("PM  ")?,
            pw_pct: get_f64("PW  ")?,
            pk_pct: get_f64("PK  ")?,
            ev: get_f64("EV  ")?,
            melitz_entry_pct: get_f64("MELM")?,
        })
    }
}

pub(crate) fn write_fortran_record(buf: &mut Vec<u8>, payload: &[u8]) {
    let len = payload.len() as u32;
    buf.extend_from_slice(&len.to_le_bytes());
    buf.extend_from_slice(payload);
    buf.extend_from_slice(&len.to_le_bytes());
}

pub(crate) fn read_fortran_record<'a>(
    bytes: &'a [u8],
    cursor: &mut usize,
    fmt: &'static str,
) -> Result<&'a [u8]> {
    if *cursor + 4 > bytes.len() {
        return Err(CgeError::FormatError {
            format: fmt,
            message: "unexpected EOF reading Fortran record prefix".to_string(),
        });
    }
    let len = u32::from_le_bytes([
        bytes[*cursor],
        bytes[*cursor + 1],
        bytes[*cursor + 2],
        bytes[*cursor + 3],
    ]) as usize;
    *cursor += 4;
    if *cursor + len + 4 > bytes.len() {
        return Err(CgeError::FormatError {
            format: fmt,
            message: format!("record length {len} exceeds remaining buffer"),
        });
    }
    let payload = &bytes[*cursor..*cursor + len];
    *cursor += len;
    let suffix = u32::from_le_bytes([
        bytes[*cursor],
        bytes[*cursor + 1],
        bytes[*cursor + 2],
        bytes[*cursor + 3],
    ]) as usize;
    *cursor += 4;
    if suffix != len {
        return Err(CgeError::FormatError {
            format: fmt,
            message: format!("Fortran record marker mismatch: prefix={len}, suffix={suffix}"),
        });
    }
    Ok(payload)
}

/// Construct a balanced, zero-profit-exact synthetic GTAP-style `SamDataset` for any
/// `(n_regions, n_sectors)` using a deterministic PRNG seed.
///
/// Useful both for canonical small benchmarks (`bhr_2x2`, `gtap_3x3`) and large-scale
/// GTAP-11-style performance scaling sweeps.
pub fn build_balanced_sam(
    name: &str,
    regions: Vec<String>,
    sectors: Vec<String>,
    sector_structures: Vec<SectorStructure>,
    base_tariff_rate: f64,
    seed: u64,
) -> Result<SamDataset> {
    let nr = regions.len();
    let ns = sectors.len();
    if nr == 0 || ns == 0 {
        return Err(CgeError::InvalidParameter {
            name: "build_balanced_sam",
            reason: "regions and sectors must be >= 1".to_string(),
        });
    }

    let mut rng = DeterministicRng::from_seed(seed);

    // 1. Generate bilateral FOB trade matrix V[s, r, d] and tariffs t[s, r, d]
    let mut trade_fob = vec![0.0_f64; ns * nr * nr];
    let mut base_tariffs = vec![0.0_f64; ns * nr * nr];

    // Region GDP scale weights
    let reg_scale: Vec<f64> = (0..nr).map(|_| rng.uniform(0.7, 1.8)).collect();
    let sec_scale: Vec<f64> = (0..ns).map(|_| rng.uniform(0.8, 1.5)).collect();

    for (s, &s_scale) in sec_scale.iter().enumerate() {
        for (r, &r_scale) in reg_scale.iter().enumerate() {
            for (d, &d_scale) in reg_scale.iter().enumerate() {
                let ti = (s * nr + r) * nr + d;
                if r == d {
                    // Domestic sales ~65-75% of absorption
                    trade_fob[ti] = 100.0 * r_scale * s_scale * rng.uniform(0.9, 1.15);
                    base_tariffs[ti] = 0.0;
                } else {
                    let intl_share = 35.0 / ((nr - 1).max(1) as f64);
                    trade_fob[ti] =
                        intl_share * (r_scale * d_scale).sqrt() * s_scale * rng.uniform(0.75, 1.25);
                    base_tariffs[ti] = (base_tariff_rate * rng.uniform(0.7, 1.3)).max(0.0);
                }
            }
        }
    }

    // 2. Compute exact gross output Y[r, s] = sum_d V[s, r, d] and destination buyer supply S_buy[d, s]
    let mut gross_out = vec![0.0_f64; nr * ns];
    let mut buyer_supply = vec![0.0_f64; nr * ns];
    for s in 0..ns {
        for r in 0..nr {
            let mut rev = 0.0_f64;
            for d in 0..nr {
                let ti = (s * nr + r) * nr + d;
                rev += trade_fob[ti];
                buyer_supply[d * ns + s] += trade_fob[ti] * (1.0 + base_tariffs[ti]);
            }
            gross_out[r * ns + s] = rev;
        }
    }

    // 3. Allocate gross output between intermediate inputs (35%) and Value-Added (65%)
    // Ensure intermediate demand never exceeds destination buyer_supply!
    let mut intermediate_use = vec![0.0_f64; nr * ns * ns];
    let mut va_labor = vec![0.0_f64; nr * ns];
    let mut va_capital = vec![0.0_f64; nr * ns];

    for r in 0..nr {
        // Compute desired intermediate matrix for region r
        let mut raw_int = vec![0.0_f64; ns * ns];
        for s_out in 0..ns {
            let target_int_tot = 0.30 * gross_out[r * ns + s_out];
            let mut weights = vec![0.0_f64; ns];
            for (s_in, w_slot) in weights.iter_mut().enumerate() {
                *w_slot = if s_in == s_out {
                    1.5
                } else {
                    rng.uniform(0.5, 1.2)
                };
            }
            let wsum = neumaier_sum(&weights);
            for s_in in 0..ns {
                raw_int[s_in * ns + s_out] = target_int_tot * weights[s_in] / wsum;
            }
        }

        // Cap each row s_in so intermediate demand <= 55% of destination buyer_supply[r, s_in]
        for s_in in 0..ns {
            let row_sum: f64 = (0..ns).map(|so| raw_int[s_in * ns + so]).sum();
            let max_allowed = 0.50 * buyer_supply[r * ns + s_in];
            if row_sum > max_allowed && row_sum > 0.0 {
                let scale = max_allowed / row_sum;
                for so in 0..ns {
                    raw_int[s_in * ns + so] *= scale;
                }
            }
        }

        // Assign intermediate_use and residual VA (split L/K) so zero-profit holds to 1e-15
        for s_out in 0..ns {
            let mut col_int = 0.0_f64;
            for s_in in 0..ns {
                let v = raw_int[s_in * ns + s_out];
                intermediate_use[(r * ns + s_in) * ns + s_out] = v;
                col_int += v;
            }
            let va = gross_out[r * ns + s_out] - col_int;
            let l_share = rng.uniform(0.45, 0.65);
            va_labor[r * ns + s_out] = va * l_share;
            va_capital[r * ns + s_out] = va * (1.0 - l_share);
        }
    }

    // 4. Factor endowments = exact sum of sector VA payments
    let mut labor_endow = vec![0.0_f64; nr];
    let mut capital_endow = vec![0.0_f64; nr];
    for r in 0..nr {
        labor_endow[r] = (0..ns).map(|s| va_labor[r * ns + s]).sum();
        capital_endow[r] = (0..ns).map(|s| va_capital[r * ns + s]).sum();
    }

    // 5. Final demand F[r, s] = buyer_supply[r, s] - sum_{s_out} int_use[r, s, s_out]
    // Split into Consumption (~78%) and Investment (~22%) such that regional savings > 0
    let mut consumption = vec![0.0_f64; nr * ns];
    let mut investment = vec![0.0_f64; nr * ns];

    for r in 0..nr {
        let mut tariff_rev = 0.0_f64;
        for s in 0..ns {
            for o in 0..nr {
                let ti = (s * nr + o) * nr + r;
                tariff_rev += base_tariffs[ti] * trade_fob[ti];
            }
        }
        let reg_inc = labor_endow[r] + capital_endow[r] + tariff_rev;

        let mut final_avail = vec![0.0_f64; ns];
        for s in 0..ns {
            let int_row: f64 = (0..ns)
                .map(|so| intermediate_use[(r * ns + s) * ns + so])
                .sum();
            final_avail[s] = buyer_supply[r * ns + s] - int_row;
        }
        let tot_final = neumaier_sum(&final_avail);

        // Choose consumption share so 0 < savings = reg_inc - C_tot < reg_inc
        // Specifically target C_tot = min(0.80 * reg_inc, 0.80 * tot_final)
        let target_c = (0.78 * reg_inc).min(0.82 * tot_final);
        let c_frac = (target_c / tot_final).clamp(0.55, 0.88);
        for s in 0..ns {
            consumption[r * ns + s] = c_frac * final_avail[s];
            investment[r * ns + s] = (1.0 - c_frac) * final_avail[s];
        }
    }

    let sigma_va = vec![0.8; ns];
    let sigma_cons = vec![0.85; nr];
    let depreciation = vec![0.05; nr];
    let mut co2_intensity = vec![0.0_f64; nr * ns];
    for r in 0..nr {
        for s in 0..ns {
            // Higher carbon intensity in region >= 1 & manufacturing/heavy sectors
            co2_intensity[r * ns + s] = if s == 0 {
                0.0015 * (1.0 + 0.4 * r as f64)
            } else if s == 1 % ns {
                0.0035 * (1.0 + 0.5 * r as f64)
            } else {
                0.0005 * (1.0 + 0.2 * r as f64)
            };
        }
    }

    let sam = SamDataset {
        name: name.to_string(),
        regions,
        sectors,
        sector_structures,
        sigma_va,
        sigma_cons,
        labor_endow,
        capital_endow,
        va_labor,
        va_capital,
        intermediate_use,
        trade_fob,
        base_tariffs,
        consumption,
        investment,
        co2_intensity,
        depreciation,
    };
    sam.validate()?;
    Ok(sam)
}

/// Canonical 3-region (`USA`, `EU`, `ROW`) x 3-sector (`Agri` Armington+CET,
/// `Manuf` Melitz heterogeneous firms, `Serv` Armington) GTAP-HET benchmark.
pub fn preset_gtap_3x3() -> Result<SamDataset> {
    build_balanced_sam(
        "GTAP-HET-3x3",
        vec!["USA".into(), "EU".into(), "ROW".into()],
        vec!["Agri".into(), "Manuf".into(), "Serv".into()],
        vec![
            SectorStructure::Armington {
                sigma_d: 2.5,
                sigma_m: 5.0,
                cet_omega: Some(2.0),
            },
            SectorStructure::Melitz {
                sigma: 3.8,
                pareto_k: 4.582,
            },
            SectorStructure::Armington {
                sigma_d: 2.0,
                sigma_m: 4.0,
                cet_omega: None,
            },
        ],
        0.12,
        2026_0303,
    )
}

/// Synthetic 2-region x 2-sector Balistreri-Hillberry-Rutherford (2011) benchmark
/// parameterized either as Melitz (`melitz = true`) or static Armington (`melitz = false`)
/// on the exact same underlying SAM for direct welfare amplification comparison.
pub fn preset_bhr_2x2(melitz: bool) -> Result<SamDataset> {
    let manuf_struct = if melitz {
        SectorStructure::Melitz {
            sigma: 3.8,
            pareto_k: 4.582,
        }
    } else {
        SectorStructure::Armington {
            sigma_d: 3.8,
            sigma_m: 3.8,
            cet_omega: None,
        }
    };
    build_balanced_sam(
        if melitz {
            "BHR-2x2-Melitz"
        } else {
            "BHR-2x2-Armington"
        },
        vec!["Home".into(), "Foreign".into()],
        vec!["Manuf".into(), "Services".into()],
        vec![
            manuf_struct,
            SectorStructure::Armington {
                sigma_d: 2.5,
                sigma_m: 5.0,
                cet_omega: None,
            },
        ],
        0.15,
        2011_0202,
    )
}

/// Export the full SAM with the same schema accepted by SamDataset::from_json.
#[cfg(feature = "files")]
pub fn sam_to_json(sam: &SamDataset) -> String {
    serde_json::json!(sam).to_string()
}
