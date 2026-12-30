//! Fused evaluation of the mutual potential and all its partials.
//!
//! [`crate::potential`] evaluates the Hou (2016) series term by term: one
//! pass for U, one per position component (each recomputing ũ_n) and one per
//! rotation-matrix entry, after nine separate passes that build ∂T'_B/∂C_ij.
//! That is 3·2 + 9 passes over the eleven-fold nested sums per right-hand side.
//!
//! [`mutual_partials`] gives the same U, ∂U/∂r and ∂U/∂C in one pass:
//!
//! 1. The non-zero terms of the series are listed once per expansion order
//!    ([`Series::new`], cached by [`series`]), with equal terms merged.  Each
//!    term is `coef · e^(p,q,r) · T_A[α] · T'_B[β]`.
//! 2. One sweep over the terms contracts everything that does not depend on
//!    the secondary: per index β of T'_B it accumulates the weights of U, of
//!    the radial part of ∂U/∂r and of the three e-gradient parts.
//! 3. One sweep over the monomials of the rotation T'_B = rot(C, T_B) builds
//!    T'_B and, with the weights of step 2, ∂U/∂C_ij directly (power rule on
//!    each monomial), so the nine ∂T'_B/∂C_ij cubes are never formed.
//!
//! Everything is generic over [`Scalar`], so dual numbers flow through for
//! the exact Jacobians.

use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};

use num_traits::NumCast;

use crate::coefficients::{a_calc, b_calc, t_ind, tk_calc};
use crate::math3::{Mat3, Scalar, Vec3};
use crate::types::Cube;

/// One merged term `coef · e^(p,q,r) · T_A[ta] · T'_B[tb]` of order n.
#[derive(Clone, Copy, Debug)]
struct Term {
    coef: f64,
    pqr:  [u8; 3],
    ta:   [u8; 3],
    /// Flat index of β in a cube of the series order.
    tb:   u16,
}

/// One monomial of the rotation T'_B[out] += coef · Π C_k^{e_k} · T_B[src].
#[derive(Clone, Copy, Debug)]
struct RotTerm {
    coef: f64,
    out:  u16,
    src:  [u8; 3],
    /// Non-zero exponents as (flat index k = 3·row + col of C, exponent).
    nz:   [(u8, u8); 9],
    nnz:  u8,
}

/// The non-zero terms of the mutual-potential series and of the rotation of
/// the secondary's inertia integrals, for one expansion order.
#[derive(Debug)]
pub struct Series {
    order: usize,
    /// `terms[n]` — the terms of ũ_n.
    terms: Vec<Vec<Term>>,
    rot:   Vec<RotTerm>,
}

impl Series {
    /// Build the term lists for expansion order `order` from the Hou
    /// coefficients t_k, a and b.
    pub fn new(order: usize) -> Self {
        assert!(order <= 30, "expansion order {order} is beyond any practical use");
        let dim = order + 1;
        let (tk, a, b) = (tk_calc(order), a_calc(order), b_calc(order));
        let flat = |i: usize, j: usize, k: usize| (i * dim * dim + j * dim + k) as u16;

        let mut terms = Vec::with_capacity(order + 1);
        for n in 0..=order {
            let mut merged: HashMap<([u8; 3], [u8; 3], u16), f64> = HashMap::new();
            let mut ku = n as i64;
            while ku >= 0 {
                let k = ku as usize;
                let nk = n - k;
                let t = tk[n][k / 2];
                for_each_split6(k, |i| {
                    let a_v = a[t_ind(k, i[0], i[1], i[2], i[3], i[4], i[5], dim)];
                    if a_v == 0.0 { return; }
                    for_each_split6(nk, |j| {
                        let b_v = b[t_ind(nk, j[0], j[1], j[2], j[3], j[4], j[5], dim)];
                        if b_v == 0.0 { return; }
                        let pqr = [(i[0] + i[3]) as u8, (i[1] + i[4]) as u8, (i[2] + i[5]) as u8];
                        let ta  = [(i[0] + j[0]) as u8, (i[1] + j[1]) as u8, (i[2] + j[2]) as u8];
                        let tb  = flat(i[3] + j[3], i[4] + j[4], i[5] + j[5]);
                        *merged.entry((pqr, ta, tb)).or_insert(0.0) += t * a_v * b_v;
                    });
                });
                ku -= 2;
            }
            let mut list: Vec<Term> = merged.into_iter()
                .filter(|&(_, c)| c != 0.0)
                .map(|((pqr, ta, tb), coef)| Term { coef, pqr, ta, tb })
                .collect();
            // Deterministic order, so results do not depend on hashing.
            list.sort_by_key(|t| (t.tb, t.ta, t.pqr));
            terms.push(list);
        }

        let mut rot = Vec::new();
        let ifact = crate::coefficients::ifact;
        let tri = |n: usize, i: usize, j: usize| ifact(n) / (ifact(i) * ifact(j) * ifact(n - i - j));
        for l in 0..=order {
            for m in 0..=(order - l) {
                for n in 0..=(order - l - m) {
                    for i1 in 0..=l { for j1 in 0..=(l - i1) {
                    for i2 in 0..=m { for j2 in 0..=(m - i2) {
                    for i3 in 0..=n { for j3 in 0..=(n - i3) {
                        let e = [i1, j1, l - i1 - j1, i2, j2, m - i2 - j2, i3, j3, n - i3 - j3];
                        let mut nz = [(0u8, 0u8); 9];
                        let mut nnz = 0u8;
                        for (k, &ek) in e.iter().enumerate() {
                            if ek > 0 { nz[nnz as usize] = (k as u8, ek as u8); nnz += 1; }
                        }
                        let si = i1 + i2 + i3;
                        let sj = j1 + j2 + j3;
                        rot.push(RotTerm {
                            coef: tri(l, i1, j1) * tri(m, i2, j2) * tri(n, i3, j3),
                            out:  flat(l, m, n),
                            src:  [si as u8, sj as u8, (l + m + n - si - sj) as u8],
                            nz, nnz,
                        });
                    }}}}}}
                }
            }
        }
        Series { order, terms, rot }
    }

    /// Expansion order of the series.
    pub fn order(&self) -> usize { self.order }

    /// Number of merged series terms (all orders) and rotation monomials.
    pub fn len(&self) -> (usize, usize) {
        (self.terms.iter().map(Vec::len).sum(), self.rot.len())
    }
}

/// Call `f` with every (x0..x5) of non-negative integers summing to `k`.
fn for_each_split6(k: usize, mut f: impl FnMut([usize; 6])) {
    for x0 in 0..=k { for x1 in 0..=(k - x0) { for x2 in 0..=(k - x0 - x1) {
    for x3 in 0..=(k - x0 - x1 - x2) { for x4 in 0..=(k - x0 - x1 - x2 - x3) {
        f([x0, x1, x2, x3, x4, k - x0 - x1 - x2 - x3 - x4]);
    }}}}}
}

/// The [`Series`] of expansion order `order`, built on first use and shared.
pub fn series(order: usize) -> Arc<Series> {
    static CACHE: OnceLock<Mutex<HashMap<usize, Arc<Series>>>> = OnceLock::new();
    let cache = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    let mut map = cache.lock().unwrap_or_else(|e| e.into_inner());
    map.entry(order).or_insert_with(|| Arc::new(Series::new(order))).clone()
}

/// The mutual potential and its partials at one configuration.
#[derive(Clone, Copy, Debug)]
pub struct MutualPartials<T> {
    /// Mutual potential energy U (kg·km²/s²).
    pub u: T,
    /// ∂U/∂r, A frame (kg·km/s²).  The relative acceleration is −(1/m)·∂U/∂r.
    pub du_dr: Vec3<T>,
    /// ∂U/∂C_ij for the B-to-A rotation C (kg·km²/s²).
    pub du_dc: Mat3<T>,
}

/// U, ∂U/∂r and ∂U/∂C of the mutual potential of two bodies with inertia
/// integrals `ta` (primary, A frame) and `tb` (secondary, B frame), at
/// relative position `r` (A frame, km) and relative attitude `c` (B to A).
///
/// Equal, up to rounding, to [`crate::potential::potential`],
/// [`crate::potential::du_x`] and [`crate::potential::du_c`] evaluated with
/// T'_B = rot(C, T_B) and the nine ∂T'_B/∂C_ij.
pub fn mutual_partials<T: Scalar>(
    g: T, s: &Series, r: Vec3<T>, c: Mat3<T>, ta: &Cube<T>, tb: &Cube<T>,
) -> MutualPartials<T> {
    let to_t = |x: f64| -> T { <T as NumCast>::from(x).unwrap() };
    let order = s.order;
    let dim = order + 1;
    let r_mag = crate::math3::norm(r).max(to_t(1e-30));
    let inv_r = T::one() / r_mag;
    let e = [r[0] * inv_r, r[1] * inv_r, r[2] * inv_r];

    // Powers e_c^k and r^-k.
    let mut pe = vec![[T::one(); 3]; dim];
    for k in 1..dim { for cc in 0..3 { pe[k][cc] = pe[k - 1][cc] * e[cc]; } }
    let mut rinv = vec![T::one(); dim + 2];
    for k in 1..dim + 2 { rinv[k] = rinv[k - 1] * inv_r; }

    // Step 2: per β, the weights of U (w_u), of the radial part (w_r) and of
    // the three e-gradient parts (w_g) of ∂U/∂r.
    let size = dim * dim * dim;
    let mut w_u = vec![T::zero(); size];
    let mut w_r = vec![T::zero(); size];
    let mut w_g = vec![[T::zero(); 3]; size];
    for (n, terms) in s.terms.iter().enumerate() {
        let (f_u, f_g) = (rinv[n + 1], rinv[n + 2]);
        let f_r = to_t((n + 1) as f64) * f_g;
        for t in terms {
            let [p, q, rr] = [t.pqr[0] as usize, t.pqr[1] as usize, t.pqr[2] as usize];
            let w = to_t(t.coef) * ta.get(t.ta[0] as usize, t.ta[1] as usize, t.ta[2] as usize);
            let (e0, e1, e2) = (pe[p][0], pe[q][1], pe[rr][2]);
            let we = w * e0 * e1 * e2;
            let b = t.tb as usize;
            w_u[b] += f_u * we;
            w_r[b] += f_r * we;
            let wg = w * f_g;
            if p > 0 { w_g[b][0] += wg * to_t(p as f64) * pe[p - 1][0] * e1 * e2; }
            if q > 0 { w_g[b][1] += wg * to_t(q as f64) * e0 * pe[q - 1][1] * e2; }
            if rr > 0 { w_g[b][2] += wg * to_t(rr as f64) * e0 * e1 * pe[rr - 1][2]; }
        }
    }

    // Step 3: T'_B and ∂U/∂C (up to the factor −G) from the rotation monomials.
    let ck: [T; 9] = [c[0][0], c[0][1], c[0][2], c[1][0], c[1][1], c[1][2], c[2][0], c[2][1], c[2][2]];
    let mut pc = vec![[T::one(); 9]; dim];
    for k in 1..dim { for i in 0..9 { pc[k][i] = pc[k - 1][i] * ck[i]; } }
    let mut tbp = vec![T::zero(); size];
    let mut dudc = [T::zero(); 9];
    for t in &s.rot {
        let nz = &t.nz[..t.nnz as usize];
        let cw = to_t(t.coef) * tb.get(t.src[0] as usize, t.src[1] as usize, t.src[2] as usize);
        let mut mono = cw;
        for &(k, ek) in nz { mono = mono * pc[ek as usize][k as usize]; }
        tbp[t.out as usize] += mono;
        let wt = w_u[t.out as usize] * cw;
        for (a, &(k, ek)) in nz.iter().enumerate() {
            let mut d = wt * to_t(ek as f64) * pc[ek as usize - 1][k as usize];
            for (b, &(kb, eb)) in nz.iter().enumerate() {
                if b != a { d = d * pc[eb as usize][kb as usize]; }
            }
            dudc[k as usize] += d;
        }
    }

    // Contract the weights with T'_B.
    let mut u = T::zero();
    let mut s_r = T::zero();
    let mut s_g = [T::zero(); 3];
    for b in 0..size {
        let v = tbp[b];
        u += w_u[b] * v;
        s_r += w_r[b] * v;
        for cc in 0..3 { s_g[cc] += w_g[b][cc] * v; }
    }
    let e_dot_s = e[0] * s_g[0] + e[1] * s_g[1] + e[2] * s_g[2];
    let du_dr = std::array::from_fn(|d| -g * (s_g[d] - e[d] * (s_r + e_dot_s)));
    let du_dc = std::array::from_fn(|i| std::array::from_fn(|j| -g * dudc[3 * i + j]));
    MutualPartials { u: -g * u, du_dr, du_dc }
}

/// Gravitational acceleration of a point at `r` (km, body frame) due to a body
/// with inertia integrals `t`, expanded to order `order` (km/s²).
///
/// It is the mutual potential with a unit point mass as the second body, so
/// it uses the same series as the binary dynamics.  Valid outside the body's
/// circumscribing sphere.
pub fn field_acceleration<T: Scalar>(g: T, order: usize, t: &Cube<T>, r: Vec3<T>) -> Vec3<T> {
    let mut unit = Cube::new(order);
    unit.set(0, 0, 0, T::one());
    let s = series(order);
    let mp = mutual_partials(g, &s, r, crate::math3::eye(), t, &unit);
    // U(r) with r from the body to the point mass; the force on the point is −∂U/∂r.
    [-mp.du_dr[0], -mp.du_dr[1], -mp.du_dr[2]]
}

// ── tests ─────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use crate::coefficients::{a_calc, b_calc, tk_calc};
    use crate::dual::Dual;
    use crate::inertia::{dt_dc, ell_mass_params_met, inertia_rot};
    use crate::math3::*;
    use crate::potential::{du_c, du_x, potential};

    fn rot(axis: usize, a: f64) -> Mat3 {
        let (s, c) = a.sin_cos();
        let (i, j) = ((axis + 1) % 3, (axis + 2) % 3);
        let mut m = IDENTITY;
        m[i][i] = c; m[i][j] = -s; m[j][i] = s; m[j][j] = c;
        m
    }

    /// Integrals with every entry up to `order` non-zero (odd and mixed ones
    /// too), of the size of a body of mass 1e12 kg and radius ~`scale` km.
    fn lumpy(order: usize, scale: f64) -> Cube {
        let mut t = Cube::new(order);
        for l in 0..=order { for m in 0..=(order - l) { for n in 0..=(order - l - m) {
            let d = (l + m + n) as i32;
            let shape = 0.2 + 0.1 * ((3 * l + 5 * m + 7 * n) as f64).sin().abs()
                      + if l % 2 == 0 && m % 2 == 0 && n % 2 == 0 { 0.3 } else { 0.0 };
            t.set(l, m, n, 1e12 * scale.powi(d) * shape * if d == 0 { 1.0 / 0.2 } else { 1.0 });
        }}}
        t
    }

    #[test]
    fn fused_matches_reference_series() {
        for order in [0usize, 1, 2, 3, 4, 5] {
            let (tk, a, b) = (tk_calc(order), a_calc(order), b_calc(order));
            let g = 6.674e-20_f64;
            let ta = lumpy(order, 0.5);
            let tb = lumpy(order, 0.1);
            let c = mat_mul(rot(2, 0.4), mat_mul(rot(0, -0.3), rot(1, 0.7)));
            let r = [1.05, -0.42, 0.31];
            let r_mag = norm(r);
            let e = scale_v(1.0 / r_mag, r);
            let tbp = inertia_rot(c, order, &tb);

            let s = Series::new(order);
            let mp = mutual_partials(g, &s, r, c, &ta, &tb);

            let u_ref = potential(g, order, &tk, &a, &b, e, r_mag, &ta, &tbp);
            assert!((mp.u - u_ref).abs() <= 1e-12 * u_ref.abs(), "order {order}: U {} vs {u_ref}", mp.u);
            let scale_r = (0..3).map(|d| du_x(g, order, &tk, &a, &b, e, r_mag, d, &ta, &tbp).abs()).fold(0.0_f64, f64::max);
            for d in 0..3 {
                let refv = du_x(g, order, &tk, &a, &b, e, r_mag, d, &ta, &tbp);
                assert!((mp.du_dr[d] - refv).abs() <= 1e-12 * scale_r, "order {order}: dU/dr[{d}] {} vs {refv}", mp.du_dr[d]);
            }
            let mut refs = [[0.0_f64; 3]; 3];
            for i in 0..3 { for j in 0..3 {
                refs[i][j] = du_c(g, order, &tk, &a, &b, e, r_mag, &ta, &dt_dc(i, j, c, order, &tb));
            }}
            let scale_c = refs.iter().flatten().fold(0.0_f64, |m, v| m.max(v.abs())).max(1e-300);
            for i in 0..3 { for j in 0..3 {
                assert!((mp.du_dc[i][j] - refs[i][j]).abs() <= 1e-11 * scale_c,
                        "order {order}: dU/dC[{i}][{j}] {} vs {}", mp.du_dc[i][j], refs[i][j]);
            }}
        }
    }

    #[test]
    fn fused_works_with_dual_numbers() {
        // d/dr_x of U by AD equals the fused ∂U/∂r_x.
        let order = 4;
        let ta = lumpy(order, 1.0);
        let tb = lumpy(order, 0.25);
        let c = rot(2, 0.3);
        let s = Series::new(order);
        let r = [1.1, 0.2, -0.1];
        let mp = mutual_partials(6.674e-20, &s, r, c, &ta, &tb);
        let rd = [Dual::new(r[0], 1.0), Dual::from_re(r[1]), Dual::from_re(r[2])];
        let mpd = mutual_partials(Dual::from_re(6.674e-20), &s, rd, c.map(|row| row.map(Dual::from_re)),
                                  &ta.promote::<Dual>(), &tb.promote::<Dual>());
        assert!((mpd.u.eps - mp.du_dr[0]).abs() <= 1e-10 * mp.du_dr[0].abs());
    }

    #[test]
    fn point_field_is_newtonian_for_point_mass() {
        let mut t = Cube::new(2);
        t.set(0, 0, 0, 5e11);
        let a = field_acceleration(6.674e-20_f64, 2, &t, [2.0, 0.0, 0.0]);
        let expected = -6.674e-20_f64 * 5e11 / 4.0;
        assert!((a[0] - expected).abs() < 1e-14 * expected.abs());
        assert!(a[1].abs() < 1e-30 && a[2].abs() < 1e-30);
    }

    #[test]
    fn point_field_matches_j2_of_oblate_body() {
        // Oblate spheroid a = b > c: on the equator at distance d the radial
        // acceleration is −μ/d² · (1 + 3/2 · J2 · (R/d)²) with
        // J2·M·R² = T_200 − T_002 (= C − A for the moments of inertia).
        let (_, t) = ell_mass_params_met(2, 2, 2e12, 500.0, 500.0, 400.0);
        let g = 6.674e-20_f64;
        let m = t.get(0, 0, 0);
        let j2_mr2 = t.get(2, 0, 0) - t.get(0, 0, 2);
        let d = 3.0;
        let a = field_acceleration(g, 2, &t, [d, 0.0, 0.0]);
        let expected = -g * m / (d * d) * (1.0 + 1.5 * j2_mr2 / (m * d * d));
        assert!((a[0] - expected).abs() < 1e-12 * expected.abs(), "{} vs {expected}", a[0]);
    }
}
