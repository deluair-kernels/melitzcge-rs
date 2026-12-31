//! GEMPACK version 1 sequential files, little endian. Numeric data in memory
//! are row-major. Record bounds and sparse indices are one-based Fortran order.
use crate::io::{read_fortran_record, write_fortran_record};
use crate::{CgeError, HarData, HarFile, HarHeader, Result};

fn bad() -> CgeError {
    CgeError::FormatError {
        format: "GEMPACK",
        message: "invalid or unsupported array record".into(),
    }
}

fn word(bytes: &[u8], offset: usize) -> Result<usize> {
    let field = bytes.get(offset..offset + 4).ok_or_else(bad)?;
    let n = i32::from_le_bytes(field.try_into().map_err(|_| bad())?);
    usize::try_from(n).map_err(|_| bad())
}

fn put(bytes: &mut Vec<u8>, value: usize) -> Result<()> {
    bytes.extend_from_slice(&i32::try_from(value).map_err(|_| bad())?.to_le_bytes());
    Ok(())
}

fn index(mut pos: usize, dims: &[usize]) -> usize {
    let mut result = 0;
    for &size in dims {
        result = result * size + pos % size;
        pos /= size;
    }
    result
}

struct Records<'a> {
    buf: &'a [u8],
    pos: usize,
}
impl<'a> Records<'a> {
    fn record(&mut self) -> Result<&'a [u8]> {
        let bytes = read_fortran_record(self.buf, &mut self.pos, "GEMPACK")?;
        if !bytes.starts_with(b"    ") {
            return Err(bad());
        }
        Ok(bytes)
    }
    fn labels(&mut self, count: usize, width: usize) -> Result<Vec<String>> {
        if width == 0 {
            return Err(bad());
        }
        let mut labels = Vec::new();
        loop {
            let r = self.record()?;
            let n = word(r, 12)?;
            if word(r, 8)? != count || r.len() != 16 + n * width || n + labels.len() > count {
                return Err(bad());
            }
            labels.extend(
                r[16..]
                    .chunks_exact(width)
                    .map(|s| String::from_utf8_lossy(s).trim().to_string()),
            );
            if word(r, 4)? == 1 {
                break;
            }
        }
        if labels.len() != count {
            return Err(bad());
        }
        Ok(labels)
    }

    fn sets(&mut self, dims: &[usize]) -> Result<()> {
        let metadata = self.record()?;
        let n = word(metadata, 12)?;
        if n > dims.len() {
            return Err(bad());
        }
        if metadata.get(28..32).ok_or_else(bad)? != [0; 4] {
            let names = metadata.get(32..32 + 12 * n).ok_or_else(bad)?;
            let status = metadata.get(32 + 12 * n..32 + 13 * n).ok_or_else(bad)?;
            let mut seen = std::collections::HashSet::new();
            for (i, name) in names.as_chunks::<12>().0.iter().enumerate() {
                if status[i] == b'k' && seen.insert(name) {
                    self.labels(dims[i], 12)?;
                }
            }
        }
        Ok(())
    }

    fn matrix(&mut self, rows: usize, cols: usize, integer: bool) -> Result<HarData> {
        let size = rows * cols;
        if size > (self.buf.len() - self.pos) / 4 {
            return Err(bad());
        }
        let mut bits = vec![0_i32; size];
        let mut seen = vec![false; size];
        loop {
            let r = self.record()?;
            if r.len() < 32 || word(r, 8)? != rows || word(r, 12)? != cols {
                return Err(bad());
            }
            if size == 0 {
                if r.len() != 32 {
                    return Err(bad());
                }
                break;
            }
            let (i0, i1, j0, j1) = (word(r, 16)?, word(r, 20)?, word(r, 24)?, word(r, 28)?);
            if i0 == 0
                || j0 == 0
                || i1 < i0
                || j1 < j0
                || i1 > rows
                || j1 > cols
                || r.len() != 32 + 4 * (i1 - i0 + 1) * (j1 - j0 + 1)
            {
                return Err(bad());
            }
            let mut data = r[32..].as_chunks::<4>().0.iter();
            for j in j0 - 1..j1 {
                for i in i0 - 1..i1 {
                    let k = i * cols + j;
                    if seen[k] {
                        return Err(bad());
                    }
                    bits[k] = i32::from_le_bytes(*data.next().ok_or_else(bad)?);
                    seen[k] = true;
                }
            }
            if word(r, 4)? == 1 {
                break;
            }
        }
        if seen.contains(&false) {
            return Err(bad());
        }
        Ok(if integer {
            HarData::Int32(bits)
        } else {
            HarData::Real32(bits.into_iter().map(|v| f32::from_bits(v as u32)).collect())
        })
    }

    fn real(&mut self, dims: &[usize], sparse: bool) -> Result<HarData> {
        let size = dims
            .iter()
            .try_fold(1usize, |n, &d| n.checked_mul(d))
            .ok_or_else(bad)?;
        let header = self.record()?;
        // Cap expansion of compressed arrays before allocating from untrusted dimensions.
        if size > 64 * 1024 * 1024 || (!sparse && size > (self.buf.len() - self.pos) / 4) {
            return Err(bad());
        }
        let mut values = vec![0_f32; size];
        let mut seen = vec![false; size];
        if sparse {
            if header.len() != 96 || word(header, 8)? != 4 || word(header, 12)? != 4 {
                return Err(bad());
            }
            let total = word(header, 4)?;
            let mut count = 0;
            loop {
                let r = self.record()?;
                let n = word(r, 12)?;
                if r.len() != 16 + 8 * n || word(r, 8)? != total {
                    return Err(bad());
                }
                for (j, bytes) in r[16 + 4 * n..].as_chunks::<4>().0.iter().enumerate() {
                    let pos = word(r, 16 + j * 4)?;
                    if pos == 0 || pos > size {
                        return Err(bad());
                    }
                    let k = index(pos - 1, dims);
                    if seen[k] {
                        return Err(bad());
                    }
                    seen[k] = true;
                    values[k] = f32::from_le_bytes(*bytes);
                }
                count += n;
                if word(r, 4)? == 1 {
                    break;
                }
            }
            if count != total {
                return Err(bad());
            }
        } else {
            if word(header, 8)? != dims.len() {
                return Err(bad());
            }
            for (i, &d) in dims.iter().enumerate() {
                if word(header, 12 + 4 * i)? != d {
                    return Err(bad());
                }
            }
            let mut left = word(header, 4)?;
            while left > 1 {
                let bounds = self.record()?;
                let r = self.record()?;
                if bounds.len() != 64 || word(bounds, 4)? + 1 != left || word(r, 4)? + 2 != left {
                    return Err(bad());
                }
                left -= 2;
                let mut starts = [0; 7];
                let mut extents = [0; 7];
                let mut count = 1_usize;
                for (i, &d) in dims.iter().enumerate() {
                    let (lo, hi) = (word(bounds, 8 + 8 * i)?, word(bounds, 12 + 8 * i)?);
                    if lo == 0 || hi < lo || hi > d {
                        return Err(bad());
                    }
                    starts[i] = lo - 1;
                    extents[i] = hi - lo + 1;
                    count *= extents[i];
                }
                if r.len() != 8 + count * 4 {
                    return Err(bad());
                }
                for (mut pos, v) in r[8..].as_chunks::<4>().0.iter().enumerate() {
                    let mut k = 0;
                    for (i, &d) in dims.iter().enumerate() {
                        k = k * d + starts[i] + pos % extents[i];
                        pos /= extents[i];
                    }
                    if seen[k] {
                        return Err(bad());
                    }
                    seen[k] = true;
                    values[k] = f32::from_le_bytes(*v);
                }
            }
            if seen.contains(&false) {
                return Err(bad());
            }
        }
        Ok(HarData::Real32(values))
    }
}

impl HarFile {
    /// Read standard 1C/2I/2R/RE/RL headers, including the array directory of SL4 files.
    pub fn from_gempack(bytes: &[u8]) -> Result<Self> {
        let mut input = Records { buf: bytes, pos: 0 };
        let mut archive = Self::new();
        let mut names = std::collections::HashSet::new();
        while input.pos < bytes.len() {
            let name: [u8; 4] = read_fortran_record(bytes, &mut input.pos, "GEMPACK")?
                .try_into()
                .map_err(|_| bad())?;
            if !names.insert(name) {
                return Err(bad());
            }
            let desc = input.record()?;
            let rank = word(desc, 80)?;
            if rank > 7 || desc.len() != 84 + 4 * rank {
                return Err(bad());
            }
            let mut dims = (0..rank)
                .map(|i| word(desc, 84 + 4 * i))
                .collect::<Result<Vec<_>>>()?;
            let data = match &desc[4..10] {
                b"1CFULL" if rank == 2 => {
                    let width = dims[1];
                    dims.truncate(1);
                    HarData::CharSet {
                        width,
                        items: input.labels(dims[0], width)?,
                    }
                }
                b"2IFULL" | b"2RFULL" if rank == 2 => {
                    input.matrix(dims[0], dims[1], desc[5] == b'I')?
                }
                b"REFULL" | b"RLFULL" | b"RESPSE" | b"RLSPSE" => {
                    if desc[5] == b'E' {
                        input.sets(&dims)?;
                    }
                    input.real(&dims, &desc[6..10] == b"SPSE")?
                }
                _ => return Err(bad()),
            };
            archive.push(HarHeader {
                name,
                description: String::from_utf8_lossy(&desc[10..80]).trim().into(),
                dims,
                data,
            });
        }
        if archive.headers.is_empty() {
            return Err(bad());
        }
        Ok(archive)
    }

    /// Write GEMPACK tables. Higher axes are folded into columns in row-major order.
    pub fn to_gempack(&self) -> Result<Vec<u8>> {
        let mut out = Vec::new();
        for h in &self.headers {
            let rows = h.dims.first().copied().unwrap_or(1);
            let cols = h
                .dims
                .iter()
                .skip(1)
                .try_fold(1usize, |n, &d| n.checked_mul(d))
                .ok_or_else(bad)?;
            if rows == 0 || cols == 0 {
                return Err(bad());
            }
            let (code, width) = match &h.data {
                HarData::CharSet { width, .. } => (b"1CFULL", *width),
                HarData::Int32(_) => (b"2IFULL", cols),
                _ => (b"2RFULL", cols),
            };
            write_fortran_record(&mut out, &h.name);
            let mut desc = vec![b' '; 80];
            desc[4..10].copy_from_slice(code);
            if !h.description.is_ascii() || h.description.len() > 70 {
                return Err(bad());
            }
            desc[10..10 + h.description.len()].copy_from_slice(h.description.as_bytes());
            for d in [2, rows, width] {
                put(&mut desc, d)?;
            }
            write_fortran_record(&mut out, &desc);
            if let HarData::CharSet { items, .. } = &h.data {
                if width == 0 || width > 29996 || items.len() != rows {
                    return Err(bad());
                }
                let blocks = items.chunks(29996 / width);
                let records = blocks.len();
                for (i, chunk) in blocks.enumerate() {
                    let mut payload = b"    ".to_vec();
                    for v in [records - i, rows, chunk.len()] {
                        put(&mut payload, v)?;
                    }
                    for label in chunk {
                        if !label.is_ascii() || label.len() > width {
                            return Err(bad());
                        }
                        payload.extend_from_slice(label.as_bytes());
                        payload.resize(payload.len() + width - label.len(), b' ');
                    }
                    write_fortran_record(&mut out, &payload);
                }
            } else {
                let size = rows.checked_mul(cols).ok_or_else(bad)?;
                let count = match &h.data {
                    HarData::Int32(x) => x.len(),
                    HarData::Real32(x) => x.len(),
                    HarData::Real64(x) => x.len(),
                    _ => return Err(bad()),
                };
                if size != count {
                    return Err(bad());
                }
                let height = rows.min(7991);
                let span = (7991 / height).min(cols);
                let mut records = rows.div_ceil(height) * cols.div_ceil(span);
                for j in (0..cols).step_by(span) {
                    for i in (0..rows).step_by(height) {
                        let mut payload = b"    ".to_vec();
                        let end = (i + height).min(rows);
                        let right = (j + span).min(cols);
                        for v in [records, rows, cols, i + 1, end, j + 1, right] {
                            put(&mut payload, v)?;
                        }
                        for col in j..right {
                            for row in i..end {
                                let k = row * cols + col;
                                let bytes = match &h.data {
                                    HarData::Int32(x) => x[k].to_le_bytes(),
                                    HarData::Real32(x) => x[k].to_le_bytes(),
                                    HarData::Real64(x) if (x[k] as f32).is_finite() => {
                                        (x[k] as f32).to_le_bytes()
                                    }
                                    _ => return Err(bad()),
                                };
                                payload.extend_from_slice(&bytes);
                            }
                        }
                        records -= 1;
                        write_fortran_record(&mut out, &payload);
                    }
                }
            }
        }
        Ok(out)
    }
}

impl HarFile {
    /// Assemble cumulative SL4 solution vectors in GEMPACK set order. Subtotal
    /// solutions are separate headers and are not included in these vectors.
    pub fn sl4_cumulative(&self) -> Result<Vec<(String, Vec<f32>)>> {
        let integers = |key: &str| match &self.get(key).ok_or_else(bad)?.data {
            HarData::Int32(v) => Ok(v.as_slice()),
            _ => Err(bad()),
        };
        let floats = |key: &str| match &self.get(key).ok_or_else(bad)?.data {
            HarData::Real32(v) => Ok(v.as_slice()),
            _ => Err(bad()),
        };
        let HarData::CharSet { items, .. } = &self.get("VARS").ok_or_else(bad)?.data else {
            return Err(bad());
        };
        let values = floats("CUMS")?;
        let shocks = floats("SHOC")?;
        let mut exo_locations = integers("OREL")?.iter();
        let mut shock_locations = integers("SHCL")?.iter();
        let offset = |v: i32| {
            usize::try_from(v)
                .ok()
                .and_then(|x| x.checked_sub(1))
                .ok_or_else(bad)
        };
        let mut results = Vec::new();
        for (i, label) in items.iter().enumerate() {
            let field = |key: &str| {
                usize::try_from(*integers(key)?.get(i).ok_or_else(bad)?).map_err(|_| bad())
            };
            let endo = field("ORND")?;
            let exo = field("OREX")?;
            let count = field("SHCK")?;
            if field("CMND")? != endo || count > exo || exo + endo > 16 * 1024 * 1024 {
                return Err(bad());
            }
            let portion = |data: &[f32], key: &str, n: usize| -> Result<Vec<f32>> {
                if n == 0 {
                    return Ok(Vec::new());
                }
                let start = field(key)?.checked_sub(1).ok_or_else(bad)?;
                Ok(data.get(start..start + n).ok_or_else(bad)?.to_vec())
            };
            let mut x = vec![0.; endo + exo];
            let mut fixed = vec![endo == 0; endo + exo];
            if endo > 0 {
                for _ in 0..exo {
                    let j = offset(*exo_locations.next().ok_or_else(bad)?)?;
                    let flag = fixed.get_mut(j).ok_or_else(bad)?;
                    if *flag {
                        return Err(bad());
                    }
                    *flag = true;
                }
                let mut free = portion(values, "PCUM", endo)?.into_iter();
                for (j, v) in x.iter_mut().enumerate() {
                    if !fixed[j] {
                        *v = free.next().ok_or_else(bad)?;
                    }
                }
            }
            for (j, v) in portion(shocks, "PSHK", count)?.into_iter().enumerate() {
                let k = if count == exo && endo == 0 {
                    j
                } else {
                    offset(*shock_locations.next().ok_or_else(bad)?)?
                };
                if !fixed.get(k).copied().unwrap_or(false) {
                    return Err(bad());
                }
                fixed[k] = false;
                x[k] = v;
            }
            results.push((label.clone(), x));
        }
        Ok(results)
    }
}
