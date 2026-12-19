//! Pure-Rust FP64 linear algebra, orthonormalization, Jacobi symmetric
//! eigendecomposition, SVD, and SHA-256 utilities for Weight-Space Programming.
//!
//! Zero external BLAS or Python runtime dependency; deterministic across CPUs.

use anyhow::{bail, Result};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

/// Dense row-major FP64 matrix.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Matrix {
    pub rows: usize,
    pub cols: usize,
    pub data: Vec<f64>,
}

impl Matrix {
    pub fn zeros(rows: usize, cols: usize) -> Self {
        Self {
            rows,
            cols,
            data: vec![0.0; rows * cols],
        }
    }

    pub fn identity(n: usize) -> Self {
        let mut m = Self::zeros(n, n);
        for i in 0..n {
            m.set(i, i, 1.0);
        }
        m
    }

    pub fn from_vec(rows: usize, cols: usize, data: Vec<f64>) -> Result<Self> {
        if rows * cols != data.len() {
            bail!(
                "matrix shape mismatch: {rows}x{cols} expects {} elements, got {}",
                rows * cols,
                data.len()
            );
        }
        Ok(Self { rows, cols, data })
    }

    pub fn from_rows(rows_data: &[Vec<f64>]) -> Result<Self> {
        if rows_data.is_empty() {
            return Ok(Self::zeros(0, 0));
        }
        let cols = rows_data[0].len();
        let mut data = Vec::with_capacity(rows_data.len() * cols);
        for (idx, row) in rows_data.iter().enumerate() {
            if row.len() != cols {
                bail!("row {idx} has length {}, expected {cols}", row.len());
            }
            data.extend_from_slice(row);
        }
        Ok(Self {
            rows: rows_data.len(),
            cols,
            data,
        })
    }

    pub fn from_f32_slice(rows: usize, cols: usize, slice: &[f32]) -> Result<Self> {
        if rows * cols != slice.len() {
            bail!(
                "f32 slice shape mismatch: {rows}x{cols} expects {}, got {}",
                rows * cols,
                slice.len()
            );
        }
        Ok(Self {
            rows,
            cols,
            data: slice.iter().map(|&v| f64::from(v)).collect(),
        })
    }

    pub fn to_f32_vec(&self) -> Vec<f32> {
        self.data.iter().map(|&v| v as f32).collect()
    }

    #[inline]
    pub fn get(&self, r: usize, c: usize) -> f64 {
        self.data[r * self.cols + c]
    }

    #[inline]
    pub fn set(&mut self, r: usize, c: usize, val: f64) {
        self.data[r * self.cols + c] = val;
    }

    #[inline]
    pub fn row(&self, r: usize) -> &[f64] {
        let start = r * self.cols;
        &self.data[start..start + self.cols]
    }

    #[inline]
    pub fn row_mut(&mut self, r: usize) -> &mut [f64] {
        let start = r * self.cols;
        &mut self.data[start..start + self.cols]
    }

    pub fn col(&self, c: usize) -> Vec<f64> {
        (0..self.rows).map(|r| self.get(r, c)).collect()
    }

    pub fn transpose(&self) -> Self {
        let mut out = Self::zeros(self.cols, self.rows);
        for r in 0..self.rows {
            let row = self.row(r);
            for (c, &v) in row.iter().enumerate() {
                out.data[c * self.rows + r] = v;
            }
        }
        out
    }

    pub fn frob_norm(&self) -> f64 {
        self.data.iter().map(|v| v * v).sum::<f64>().sqrt()
    }

    pub fn has_non_finite(&self) -> bool {
        self.data.iter().any(|v| !v.is_finite())
    }

    pub fn add(&self, other: &Self) -> Result<Self> {
        if self.rows != other.rows || self.cols != other.cols {
            bail!(
                "add shape mismatch: {}x{} vs {}x{}",
                self.rows,
                self.cols,
                other.rows,
                other.cols
            );
        }
        Ok(Self {
            rows: self.rows,
            cols: self.cols,
            data: self
                .data
                .iter()
                .zip(&other.data)
                .map(|(a, b)| a + b)
                .collect(),
        })
    }

    pub fn sub(&self, other: &Self) -> Result<Self> {
        if self.rows != other.rows || self.cols != other.cols {
            bail!(
                "sub shape mismatch: {}x{} vs {}x{}",
                self.rows,
                self.cols,
                other.rows,
                other.cols
            );
        }
        Ok(Self {
            rows: self.rows,
            cols: self.cols,
            data: self
                .data
                .iter()
                .zip(&other.data)
                .map(|(a, b)| a - b)
                .collect(),
        })
    }

    pub fn scale(&self, factor: f64) -> Self {
        Self {
            rows: self.rows,
            cols: self.cols,
            data: self.data.iter().map(|v| v * factor).collect(),
        }
    }

    pub fn matmul(&self, rhs: &Self) -> Result<Self> {
        if self.cols != rhs.rows {
            bail!(
                "matmul shape mismatch: {}x{} * {}x{}",
                self.rows,
                self.cols,
                rhs.rows,
                rhs.cols
            );
        }
        let mut out = Self::zeros(self.rows, rhs.cols);
        for i in 0..self.rows {
            let a_row = self.row(i);
            let c_row = out.row_mut(i);
            for (k, &aik) in a_row.iter().enumerate() {
                if aik == 0.0 {
                    continue;
                }
                let b_row = rhs.row(k);
                for (j, &bkj) in b_row.iter().enumerate() {
                    c_row[j] += aik * bkj;
                }
            }
        }
        Ok(out)
    }

    pub fn matvec(&self, x: &[f64]) -> Result<Vec<f64>> {
        if self.cols != x.len() {
            bail!(
                "matvec shape mismatch: {}x{} * {}",
                self.rows,
                self.cols,
                x.len()
            );
        }
        let mut out = vec![0.0; self.rows];
        for (i, slot) in out.iter_mut().enumerate() {
            *slot = dot(self.row(i), x);
        }
        Ok(out)
    }

    /// Canonical SHA-256 over shape header + little-endian IEEE 754 FP64 bytes.
    pub fn sha256_hex(&self) -> String {
        let mut hasher = Sha256::new();
        hasher.update((self.rows as u64).to_le_bytes());
        hasher.update((self.cols as u64).to_le_bytes());
        for &v in &self.data {
            hasher.update(v.to_le_bytes());
        }
        hex_encode(&hasher.finalize())
    }
}

#[inline]
pub fn dot(a: &[f64], b: &[f64]) -> f64 {
    debug_assert_eq!(a.len(), b.len());
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

#[inline]
pub fn l2_norm(v: &[f64]) -> f64 {
    dot(v, v).sqrt()
}

pub fn normalize(v: &[f64]) -> Result<Vec<f64>> {
    let n = l2_norm(v);
    if !n.is_finite() || n <= 1e-15 {
        bail!("cannot normalize near-zero or non-finite vector");
    }
    Ok(v.iter().map(|x| x / n).collect())
}

pub fn outer(u: &[f64], v: &[f64]) -> Matrix {
    let mut out = Matrix::zeros(u.len(), v.len());
    for (i, &ui) in u.iter().enumerate() {
        let row = out.row_mut(i);
        for (j, &vj) in v.iter().enumerate() {
            row[j] = ui * vj;
        }
    }
    out
}

pub fn rel_frob_diff(delta: &Matrix, base: &Matrix) -> f64 {
    let denom = base.frob_norm();
    if denom <= 1e-15 {
        delta.frob_norm()
    } else {
        delta.frob_norm() / denom
    }
}

/// Twice-reorthogonalized Modified Gram-Schmidt producing an orthonormal column
/// basis `Q` (shape `d x r`) spanning the non-degenerate columns of `cols`.
pub fn orthonormal_basis_from_columns(cols: &[Vec<f64>], tol: f64) -> Result<Matrix> {
    if cols.is_empty() {
        return Ok(Matrix::zeros(0, 0));
    }
    let d = cols[0].len();
    for (idx, c) in cols.iter().enumerate() {
        if c.len() != d {
            bail!("basis column {idx} has len {}, expected {d}", c.len());
        }
    }
    let mut basis: Vec<Vec<f64>> = Vec::new();
    for col in cols {
        let mut v = col.clone();
        // Two passes of MGS guarantee orthogonality to ~1e-15.
        for _ in 0..2 {
            for q in &basis {
                let proj = dot(q, &v);
                for (vi, &qi) in v.iter_mut().zip(q) {
                    *vi -= proj * qi;
                }
            }
        }
        let n = l2_norm(&v);
        if n > tol {
            for vi in &mut v {
                *vi /= n;
            }
            basis.push(v);
        }
    }
    let r = basis.len();
    let mut out = Matrix::zeros(d, r);
    for (j, q) in basis.iter().enumerate() {
        for (i, &val) in q.iter().enumerate() {
            out.set(i, j, val);
        }
    }
    Ok(out)
}

/// Cyclic Jacobi symmetric eigendecomposition for an `n x n` symmetric matrix.
/// Returns `(eigenvalues_desc, eigenvectors_as_columns)`.
pub fn jacobi_symmetric_eigen(sym: &Matrix) -> Result<(Vec<f64>, Matrix)> {
    if sym.rows != sym.cols {
        bail!(
            "jacobi eigendecomposition requires square matrix, got {}x{}",
            sym.rows,
            sym.cols
        );
    }
    let n = sym.rows;
    if n == 0 {
        return Ok((Vec::new(), Matrix::zeros(0, 0)));
    }
    let mut a = sym.clone();
    // Symmetrize defensively.
    for i in 0..n {
        for j in (i + 1)..n {
            let avg = 0.5 * (a.get(i, j) + a.get(j, i));
            a.set(i, j, avg);
            a.set(j, i, avg);
        }
    }
    let mut v = Matrix::identity(n);
    let max_sweeps = 64;
    for _ in 0..max_sweeps {
        let mut max_off = 0.0_f64;
        for p in 0..n {
            for q in (p + 1)..n {
                max_off = max_off.max(a.get(p, q).abs());
            }
        }
        if max_off < 1e-14 {
            break;
        }
        for p in 0..n {
            for q in (p + 1)..n {
                let apq = a.get(p, q);
                if apq.abs() < 1e-15 {
                    continue;
                }
                let app = a.get(p, p);
                let aqq = a.get(q, q);
                let tau = (aqq - app) / (2.0 * apq);
                let t = if tau >= 0.0 {
                    1.0 / (tau + (1.0 + tau * tau).sqrt())
                } else {
                    -1.0 / (-tau + (1.0 + tau * tau).sqrt())
                };
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = t * c;

                a.set(p, p, app - t * apq);
                a.set(q, q, aqq + t * apq);
                a.set(p, q, 0.0);
                a.set(q, p, 0.0);

                for r in 0..n {
                    if r == p || r == q {
                        continue;
                    }
                    let arp = a.get(r, p);
                    let arq = a.get(r, q);
                    let nrp = c * arp - s * arq;
                    let nrq = s * arp + c * arq;
                    a.set(r, p, nrp);
                    a.set(p, r, nrp);
                    a.set(r, q, nrq);
                    a.set(q, r, nrq);
                }
                for r in 0..n {
                    let vrp = v.get(r, p);
                    let vrq = v.get(r, q);
                    v.set(r, p, c * vrp - s * vrq);
                    v.set(r, q, s * vrp + c * vrq);
                }
            }
        }
    }

    let mut pairs: Vec<(f64, usize)> = (0..n).map(|i| (a.get(i, i), i)).collect();
    pairs.sort_by(|x, y| y.0.total_cmp(&x.0));

    let mut evals = Vec::with_capacity(n);
    let mut evecs = Matrix::zeros(n, n);
    for (new_col, (val, old_col)) in pairs.into_iter().enumerate() {
        evals.push(val);
        for r in 0..n {
            evecs.set(r, new_col, v.get(r, old_col));
        }
    }
    Ok((evals, evecs))
}

/// Singular values of `m` in descending order via Gram matrix Jacobi eigensolver.
pub fn singular_values(m: &Matrix) -> Result<Vec<f64>> {
    if m.rows == 0 || m.cols == 0 {
        return Ok(Vec::new());
    }
    let gram = if m.rows <= m.cols {
        m.matmul(&m.transpose())?
    } else {
        m.transpose().matmul(m)?
    };
    let (evals, _) = jacobi_symmetric_eigen(&gram)?;
    Ok(evals.into_iter().map(|e| e.max(0.0).sqrt()).collect())
}

/// Gauss-Jordan inversion of a small symmetric positive-definite matrix `a`.
pub fn invert_spd(a: &Matrix, ridge: f64) -> Result<Matrix> {
    if a.rows != a.cols {
        bail!("invert_spd requires square matrix");
    }
    let n = a.rows;
    let mut aug = vec![vec![0.0_f64; 2 * n]; n];
    for (i, row) in aug.iter_mut().enumerate() {
        for (j, slot) in row.iter_mut().take(n).enumerate() {
            *slot = a.get(i, j) + if i == j { ridge } else { 0.0 };
        }
        row[n + i] = 1.0;
    }
    for col in 0..n {
        let mut pivot_row = col;
        let mut max_val = aug[col][col].abs();
        for (r, row) in aug.iter().enumerate().skip(col + 1) {
            if row[col].abs() > max_val {
                max_val = row[col].abs();
                pivot_row = r;
            }
        }
        if max_val < 1e-15 {
            bail!("singular matrix encountered at pivot {col}");
        }
        aug.swap(col, pivot_row);
        let piv = aug[col][col];
        for v in &mut aug[col] {
            *v /= piv;
        }
        let piv_row = aug[col].clone();
        for (r, row) in aug.iter_mut().enumerate() {
            if r == col {
                continue;
            }
            let factor = row[col];
            if factor.abs() < 1e-18 {
                continue;
            }
            for (entry, &pv) in row.iter_mut().zip(&piv_row) {
                *entry -= factor * pv;
            }
        }
    }
    let mut inv = Matrix::zeros(n, n);
    for (i, row) in aug.iter().enumerate() {
        for j in 0..n {
            inv.set(i, j, row[n + j]);
        }
    }
    Ok(inv)
}

pub fn sha256_hex_bytes(bytes: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(bytes);
    hex_encode(&hasher.finalize())
}

pub fn hex_encode(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}
