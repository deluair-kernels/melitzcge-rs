//! Numerical primitives: Neumaier compensated summation, deterministic PRNG,
//! dense LU with partial pivoting and iterative refinement, and sparse CSR
//! linear algebra with preconditioned GMRES(m).

use crate::error::{CgeError, Result};

/// Neumaier (1974) compensated summation for strict IEEE-754 `f64` accuracy.
#[inline]
pub fn neumaier_sum(values: &[f64]) -> f64 {
    let mut sum = 0.0_f64;
    let mut c = 0.0_f64;
    for &x in values {
        let t = sum + x;
        if sum.abs() >= x.abs() {
            c += (sum - t) + x;
        } else {
            c += (x - t) + sum;
        }
        sum = t;
    }
    sum + c
}

/// Compensated dot product of two equal-length slices.
pub fn neumaier_dot(a: &[f64], b: &[f64]) -> Result<f64> {
    if a.len() != b.len() {
        return Err(CgeError::DimensionMismatch {
            context: "neumaier_dot",
            expected: a.len(),
            actual: b.len(),
        });
    }
    let mut sum = 0.0_f64;
    let mut c = 0.0_f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let prod = x * y;
        let t = sum + prod;
        if sum.abs() >= prod.abs() {
            c += (sum - t) + prod;
        } else {
            c += (prod - t) + sum;
        }
        sum = t;
    }
    Ok(sum + c)
}

/// Euclidean L2 norm using scaling to avoid overflow/underflow.
#[inline]
pub fn norm2(v: &[f64]) -> f64 {
    let mut scale = 0.0_f64;
    for &x in v {
        let ax = x.abs();
        if ax > scale {
            scale = ax;
        }
    }
    if scale == 0.0 {
        return 0.0;
    }
    let mut sum = 0.0_f64;
    let mut c = 0.0_f64;
    for &x in v {
        let r = x / scale;
        let sq = r * r;
        let t = sum + sq;
        if sum.abs() >= sq.abs() {
            c += (sum - t) + sq;
        } else {
            c += (sq - t) + sum;
        }
        sum = t;
    }
    scale * (sum + c).sqrt()
}

/// Infinity norm (`max_i |v_i|`).
#[inline]
pub fn norm_inf(v: &[f64]) -> f64 {
    let mut m = 0.0_f64;
    for &x in v {
        let ax = x.abs();
        if ax > m {
            m = ax;
        }
    }
    m
}

/// Verify every element in slice is finite (`!is_nan && !is_infinite`).
pub fn check_finite(v: &[f64], context: &'static str) -> Result<()> {
    for &x in v {
        if !x.is_finite() {
            return Err(CgeError::NonFiniteValue { context, value: x });
        }
    }
    Ok(())
}

/// Deterministic Xoshiro256++ PRNG seeded via SplitMix64 (zero external dependencies).
#[derive(Debug, Clone)]
pub struct DeterministicRng {
    s: [u64; 4],
}

impl DeterministicRng {
    /// Create a reproducible PRNG stream from a 64-bit seed.
    pub fn from_seed(mut seed: u64) -> Self {
        let mut next_sm64 = || {
            seed = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = seed;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^ (z >> 31)
        };
        Self {
            s: [next_sm64(), next_sm64(), next_sm64(), next_sm64()],
        }
    }

    /// Generate the next `u64`.
    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        let result = self.s[0]
            .wrapping_add(self.s[3])
            .rotate_left(23)
            .wrapping_add(self.s[0]);
        let t = self.s[1] << 17;
        self.s[2] ^= self.s[0];
        self.s[3] ^= self.s[1];
        self.s[1] ^= self.s[2];
        self.s[0] ^= self.s[3];
        self.s[2] ^= t;
        self.s[3] = self.s[3].rotate_left(45);
        result
    }

    /// Uniform `f64` in `[0, 1)`.
    #[inline]
    pub fn next_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1_u64 << 53) as f64))
    }

    /// Uniform `f64` in `[low, high)`.
    #[inline]
    pub fn uniform(&mut self, low: f64, high: f64) -> f64 {
        low + (high - low) * self.next_f64()
    }
}

/// Solve a dense `n x n` linear system `A x = b` using LU decomposition with scaled
/// partial pivoting and one step of compensated iterative refinement.
///
/// `a` is row-major of length `n * n`.
pub fn solve_dense_lu(n: usize, a: &[f64], b: &[f64]) -> Result<Vec<f64>> {
    if a.len() != n * n {
        return Err(CgeError::DimensionMismatch {
            context: "solve_dense_lu(A)",
            expected: n * n,
            actual: a.len(),
        });
    }
    if b.len() != n {
        return Err(CgeError::DimensionMismatch {
            context: "solve_dense_lu(b)",
            expected: n,
            actual: b.len(),
        });
    }
    if n == 0 {
        return Ok(Vec::new());
    }

    let mut lu = a.to_vec();
    let mut piv: Vec<usize> = (0..n).collect();

    // Row scaling for equilibrated partial pivoting
    let mut row_scale = vec![0.0_f64; n];
    for (i, rs_slot) in row_scale.iter_mut().enumerate() {
        let mut max_abs = 0.0_f64;
        let row_off = i * n;
        for j in 0..n {
            let v = lu[row_off + j].abs();
            if v > max_abs {
                max_abs = v;
            }
        }
        if max_abs < 1e-300 {
            return Err(CgeError::SingularMatrix {
                context: "solve_dense_lu(zero row)",
                pivot_row: i,
                pivot_abs: max_abs,
            });
        }
        *rs_slot = 1.0 / max_abs;
    }

    for k in 0..n {
        let mut best_row = k;
        let mut best_val = 0.0_f64;
        for i in k..n {
            let v = lu[i * n + k].abs() * row_scale[i];
            if v > best_val {
                best_val = v;
                best_row = i;
            }
        }
        let raw_pivot = lu[best_row * n + k].abs();
        if raw_pivot < 1e-15 || !raw_pivot.is_finite() {
            return Err(CgeError::SingularMatrix {
                context: "solve_dense_lu(pivot)",
                pivot_row: k,
                pivot_abs: raw_pivot,
            });
        }
        if best_row != k {
            for j in 0..n {
                lu.swap(k * n + j, best_row * n + j);
            }
            piv.swap(k, best_row);
            row_scale.swap(k, best_row);
        }

        let diag = lu[k * n + k];
        let (upper_part, lower_part) = lu.split_at_mut((k + 1) * n);
        let pivot_row_slice = &upper_part[k * n + k + 1..(k + 1) * n];
        for i_rel in 0..(n - k - 1) {
            let row_slice = &mut lower_part[i_rel * n..(i_rel + 1) * n];
            let factor = row_slice[k] / diag;
            row_slice[k] = factor;
            let tail = &mut row_slice[k + 1..];
            for (dst, &src) in tail.iter_mut().zip(pivot_row_slice.iter()) {
                *dst -= factor * src;
            }
        }
    }

    let backsub = |rhs: &[f64]| -> Vec<f64> {
        let mut y = vec![0.0_f64; n];
        for i in 0..n {
            let mut sum = rhs[piv[i]];
            let row_i = i * n;
            for j in 0..i {
                sum -= lu[row_i + j] * y[j];
            }
            y[i] = sum;
        }
        let mut x = vec![0.0_f64; n];
        for i in (0..n).rev() {
            let mut sum = y[i];
            let row_i = i * n;
            for j in (i + 1)..n {
                sum -= lu[row_i + j] * x[j];
            }
            x[i] = sum / lu[row_i + i];
        }
        x
    };

    let mut x = backsub(b);

    // One step of compensated iterative refinement
    let mut res = vec![0.0_f64; n];
    for i in 0..n {
        let row_i = &a[i * n..(i + 1) * n];
        let ax_i = neumaier_dot(row_i, &x)?;
        res[i] = b[i] - ax_i;
    }
    if norm_inf(&res) > 1e-14 * norm_inf(b).max(1.0) {
        let dx = backsub(&res);
        if check_finite(&dx, "solve_dense_lu(refinement)").is_ok() {
            for i in 0..n {
                x[i] += dx[i];
            }
        }
    }

    check_finite(&x, "solve_dense_lu")?;
    Ok(x)
}

/// Compressed Sparse Row (CSR) matrix for large-scale sparse CGE/MCP Jacobians.
#[derive(Debug, Clone)]
pub struct CsrMatrix {
    pub nrows: usize,
    pub ncols: usize,
    pub row_ptr: Vec<usize>,
    pub col_idx: Vec<usize>,
    pub values: Vec<f64>,
}

impl CsrMatrix {
    /// Build a CSR matrix from row-major dense storage, dropping entries with `|v| <= drop_tol`.
    pub fn from_dense(nrows: usize, ncols: usize, dense: &[f64], drop_tol: f64) -> Result<Self> {
        if dense.len() != nrows * ncols {
            return Err(CgeError::DimensionMismatch {
                context: "CsrMatrix::from_dense",
                expected: nrows * ncols,
                actual: dense.len(),
            });
        }
        let mut row_ptr = Vec::with_capacity(nrows + 1);
        let mut col_idx = Vec::new();
        let mut values = Vec::new();
        row_ptr.push(0);
        for i in 0..nrows {
            let off = i * ncols;
            for j in 0..ncols {
                let v = dense[off + j];
                if v.abs() > drop_tol {
                    col_idx.push(j);
                    values.push(v);
                }
            }
            row_ptr.push(col_idx.len());
        }
        Ok(Self {
            nrows,
            ncols,
            row_ptr,
            col_idx,
            values,
        })
    }

    /// Build a CSR matrix from COO triplets `(row, col, val)`, summing duplicate entries.
    pub fn from_triplets(
        nrows: usize,
        ncols: usize,
        triplets: &[(usize, usize, f64)],
        drop_tol: f64,
    ) -> Result<Self> {
        let mut rows: Vec<Vec<(usize, f64)>> = vec![Vec::new(); nrows];
        for &(r, c, v) in triplets {
            if r >= nrows || c >= ncols {
                return Err(CgeError::DimensionMismatch {
                    context: "CsrMatrix::from_triplets",
                    expected: nrows.max(ncols),
                    actual: r.max(c),
                });
            }
            if v.abs() > drop_tol {
                rows[r].push((c, v));
            }
        }
        let mut row_ptr = Vec::with_capacity(nrows + 1);
        let mut col_idx = Vec::new();
        let mut values = Vec::new();
        row_ptr.push(0);
        for row in &mut rows {
            row.sort_by_key(|&(c, _)| c);
            let mut idx = 0;
            while idx < row.len() {
                let c = row[idx].0;
                let mut acc = row[idx].1;
                idx += 1;
                while idx < row.len() && row[idx].0 == c {
                    acc += row[idx].1;
                    idx += 1;
                }
                if acc.abs() > drop_tol {
                    col_idx.push(c);
                    values.push(acc);
                }
            }
            row_ptr.push(col_idx.len());
        }
        Ok(Self {
            nrows,
            ncols,
            row_ptr,
            col_idx,
            values,
        })
    }

    /// Number of stored nonzeros.
    #[inline]
    pub fn nnz(&self) -> usize {
        self.values.len()
    }

    /// Sparse matrix-vector multiply `y = A * x`.
    pub fn matvec(&self, x: &[f64]) -> Result<Vec<f64>> {
        if x.len() != self.ncols {
            return Err(CgeError::DimensionMismatch {
                context: "CsrMatrix::matvec",
                expected: self.ncols,
                actual: x.len(),
            });
        }
        let mut y = vec![0.0_f64; self.nrows];
        self.multiply_into(x, &mut y);
        Ok(y)
    }

    fn multiply_into(&self, x: &[f64], y: &mut [f64]) {
        for (i, y_slot) in y.iter_mut().enumerate() {
            let start = self.row_ptr[i];
            let end = self.row_ptr[i + 1];
            let mut sum = 0.0_f64;
            let mut c = 0.0_f64;
            for k in start..end {
                let prod = self.values[k] * x[self.col_idx[k]];
                let t = sum + prod;
                if sum.abs() >= prod.abs() {
                    c += (sum - t) + prod;
                } else {
                    c += (prod - t) + sum;
                }
                sum = t;
            }
            *y_slot = sum + c;
        }
    }

    /// Transpose matrix-vector multiply `y = A^T * x`.
    pub fn matvec_t(&self, x: &[f64]) -> Result<Vec<f64>> {
        if x.len() != self.nrows {
            return Err(CgeError::DimensionMismatch {
                context: "CsrMatrix::matvec_t",
                expected: self.nrows,
                actual: x.len(),
            });
        }
        let mut y = vec![0.0_f64; self.ncols];
        for (i, &xi) in x.iter().enumerate() {
            if xi == 0.0 {
                continue;
            }
            let start = self.row_ptr[i];
            let end = self.row_ptr[i + 1];
            for k in start..end {
                y[self.col_idx[k]] += self.values[k] * xi;
            }
        }
        Ok(y)
    }

    /// Extract diagonal vector (with fallback `1.0` where missing).
    pub fn diagonal(&self) -> Vec<f64> {
        let n = self.nrows.min(self.ncols);
        let mut d = vec![0.0_f64; n];
        for (i, d_slot) in d.iter_mut().enumerate() {
            let start = self.row_ptr[i];
            let end = self.row_ptr[i + 1];
            for k in start..end {
                if self.col_idx[k] == i {
                    *d_slot = self.values[k];
                    break;
                }
            }
        }
        d
    }

    /// Convert back to dense row-major vector.
    pub fn to_dense(&self) -> Vec<f64> {
        let mut dense = vec![0.0_f64; self.nrows * self.ncols];
        for i in 0..self.nrows {
            let off = i * self.ncols;
            for k in self.row_ptr[i]..self.row_ptr[i + 1] {
                dense[off + self.col_idx[k]] = self.values[k];
            }
        }
        dense
    }
}

/// Restarted right-preconditioned GMRES(m) solver for sparse linear systems `A x = b`
/// using Jacobi diagonal preconditioning.
pub fn solve_sparse_gmres(
    a: &CsrMatrix,
    b: &[f64],
    tol: f64,
    restart: usize,
    max_iters: usize,
) -> Result<Vec<f64>> {
    let n = a.nrows;
    if a.ncols != n || b.len() != n {
        return Err(CgeError::DimensionMismatch {
            context: "solve_sparse_gmres",
            expected: n,
            actual: b.len(),
        });
    }
    if n == 0 {
        return Ok(Vec::new());
    }

    check_finite(b, "GMRES rhs")?;
    check_finite(&a.values, "GMRES matrix")?;
    if !tol.is_finite() || tol <= 0. {
        return Err(CgeError::InvalidParameter {
            name: "GMRES tolerance",
            reason: "must be finite and positive".into(),
        });
    }
    let b_norm = norm2(b);
    if b_norm == 0.0 {
        return Ok(vec![0.0; n]);
    }

    let diag = a.diagonal();
    let inv_diag: Vec<f64> = diag
        .iter()
        .map(|&d| if d.abs() > 1e-12 { 1.0 / d } else { 1.0 })
        .collect();

    let m = restart.clamp(1, n);
    let mut x = vec![0.0_f64; n];
    let mut total_iters = 0usize;

    let mut v_basis = vec![vec![0.; n]; m + 1];
    let mut h = vec![vec![0.; m]; m + 1];
    let mut cs = vec![0.; m];
    let mut sn = vec![0.; m];
    let mut g = vec![0.; m + 1];
    let mut z = vec![0.; n];
    let mut w = vec![0.; n];
    let mut y = vec![0.; m];
    while total_iters < max_iters {
        a.multiply_into(&x, &mut w);
        for i in 0..n {
            w[i] = b[i] - w[i];
        }
        let beta = norm2(&w);
        if beta <= tol * b_norm {
            return Ok(x);
        }
        for (v, &r) in v_basis[0].iter_mut().zip(&w) {
            *v = r / beta;
        }
        g[0] = beta;

        let mut k_done = 0usize;
        for j in 0..m {
            if total_iters >= max_iters {
                break;
            }
            total_iters += 1;

            // Right preconditioning z = M^{-1} v_j

            for i in 0..n {
                z[i] = inv_diag[i] * v_basis[j][i];
            }
            a.multiply_into(&z, &mut w);
            let before = norm2(&w);

            // Modified Gram-Schmidt with re-orthogonalization
            for i in 0..=j {
                let hij = neumaier_dot(&w, &v_basis[i])?;
                h[i][j] = hij;
                for l in 0..n {
                    w[l] -= hij * v_basis[i][l];
                }
            }
            if norm2(&w) < 0.7 * before {
                for i in 0..=j {
                    let correction = neumaier_dot(&w, &v_basis[i])?;
                    h[i][j] += correction;
                    for (v, &q) in w.iter_mut().zip(&v_basis[i]) {
                        *v -= correction * q;
                    }
                }
            }
            let h_next = norm2(&w);
            h[j + 1][j] = h_next;
            let breakdown = h_next <= f64::EPSILON * before;
            if !breakdown {
                for (v, &r) in v_basis[j + 1].iter_mut().zip(&w) {
                    *v = r / h_next;
                }
            }

            // Apply previous Givens rotations to column j
            for i in 0..j {
                let temp = cs[i] * h[i][j] + sn[i] * h[i + 1][j];
                h[i + 1][j] = -sn[i] * h[i][j] + cs[i] * h[i + 1][j];
                h[i][j] = temp;
            }

            // Compute new Givens rotation
            let a_g = h[j][j];
            let b_g = h[j + 1][j];
            let denom = a_g.hypot(b_g);
            if denom < 1e-30 {
                cs[j] = 1.0;
                sn[j] = 0.0;
            } else {
                cs[j] = a_g / denom;
                sn[j] = b_g / denom;
            }
            h[j][j] = cs[j] * a_g + sn[j] * b_g;
            h[j + 1][j] = 0.0;

            let g_next = -sn[j] * g[j];
            g[j] *= cs[j];
            g[j + 1] = g_next;

            k_done = j + 1;
            if breakdown || g[j + 1].abs() <= tol * b_norm {
                break;
            }
        }

        // Back-substitution for y in upper-triangular H[0..k_done, 0..k_done]
        y.fill(0.);
        for i in (0..k_done).rev() {
            let mut sum = g[i];
            for j in (i + 1)..k_done {
                sum -= h[i][j] * y[j];
            }
            let diag_h = h[i][i];
            if diag_h.abs() > 1e-15 {
                y[i] = sum / diag_h;
            }
        }

        // Update x += M^{-1} * V * y
        for j in 0..k_done {
            let yj = y[j];
            for i in 0..n {
                x[i] += inv_diag[i] * v_basis[j][i] * yj;
            }
        }

        // Recheck the true residual at restart, including after Krylov breakdown.
        check_finite(&x, "solve_sparse_gmres")?;
    }

    let ax = a.matvec(&x)?;
    let mut final_res = vec![0.0_f64; n];
    for i in 0..n {
        final_res[i] = b[i] - ax[i];
    }
    let rel_err = norm2(&final_res) / b_norm;
    if rel_err <= tol {
        check_finite(&x, "solve_sparse_gmres")?;
        return Ok(x);
    }
    Err(CgeError::ConvergenceFailure {
        solver: "GMRES",
        iterations: total_iters,
        residual: rel_err,
        tolerance: tol,
    })
}

/// 8-point Gauss-Legendre quadrature nodes and weights on `[0, 1]`
/// (exact for polynomials up to degree 15).
pub const GAUSS_LEGENDRE_8_NODES: [f64; 8] = [
    0.019_855_071_751_231_884,
    0.101_666_761_293_186_63,
    0.237_233_795_041_835_5,
    0.408_282_678_752_175_1,
    0.591_717_321_247_825,
    0.762_766_204_958_164_5,
    0.898_333_238_706_813_4,
    0.980_144_928_248_768_1,
];

pub const GAUSS_LEGENDRE_8_WEIGHTS: [f64; 8] = [
    0.050_614_268_145_188_13,
    0.111_190_517_226_687_23,
    0.156_853_322_938_943_65,
    0.181_341_891_689_181,
    0.181_341_891_689_181,
    0.156_853_322_938_943_65,
    0.111_190_517_226_687_23,
    0.050_614_268_145_188_13,
];

/// Column-pivoted Householder QR. Returns a basic least-squares solution and
/// numerical rank, setting unresolved pivot coordinates to zero.
pub fn solve_pivoted_qr(n: usize, a: &[f64], b: &[f64]) -> Result<(Vec<f64>, usize)> {
    if n == 0 || n.checked_mul(n) != Some(a.len()) || b.len() != n {
        return Err(CgeError::DimensionMismatch {
            context: "pivoted QR",
            expected: n,
            actual: b.len(),
        });
    }
    check_finite(a, "QR matrix")?;
    check_finite(b, "QR rhs")?;
    let mut r = a.to_vec();
    let mut y = b.to_vec();
    let mut perm: Vec<_> = (0..n).collect();
    let mut v = vec![0.; n];
    let mut rank = 0;
    let mut threshold = 0.;
    for k in 0..n {
        let (mut pivot, mut largest) = (k, 0.);
        for j in k..n {
            let norm = (k..n).fold(0_f64, |acc, i| acc.hypot(r[i * n + j]));
            if norm > largest {
                pivot = j;
                largest = norm;
            }
        }
        if k == 0 {
            threshold = f64::EPSILON * n as f64 * largest;
        }
        if largest <= threshold {
            break;
        }
        for i in 0..n {
            r.swap(i * n + k, i * n + pivot);
        }
        perm.swap(k, pivot);
        for i in k..n {
            v[i] = r[i * n + k] / largest;
        }
        v[k] += 1_f64.copysign(v[k]);
        let beta = 2. / neumaier_dot(&v[k..], &v[k..])?;
        for j in k..n {
            let proj = beta * (k..n).map(|i| v[i] * r[i * n + j]).sum::<f64>();
            for i in k..n {
                r[i * n + j] -= proj * v[i];
            }
        }
        let proj = beta * neumaier_dot(&v[k..], &y[k..])?;
        for i in k..n {
            y[i] -= proj * v[i];
        }
        rank += 1;
    }
    let mut x = vec![0.; n];
    for i in (0..rank).rev() {
        let tail = (i + 1..rank)
            .map(|j| r[i * n + j] * x[perm[j]])
            .sum::<f64>();
        x[perm[i]] = (y[i] - tail) / r[i * n + i];
    }
    check_finite(&x, "QR solution")?;
    Ok((x, rank))
}
