//! Q4_K, Q5_K and Q6_K weight products on the CPU: `y = x * W^T` with one kernel for prefill
//! tiles and single decode rows.
//!
//! Weights are repacked once into groups of [`COLS`] output columns with 4 consecutive input values
//! per column side by side, the shape a 4-way int8 dot product consumes. Activations are quantized
//! per row to signed 8 bits in blocks of 256 (ggml's Q8_K scheme). For output `(row, col)`:
//!
//! ```text
//! per block of 256:  i = sum over sub-blocks of scale * dot(q, x),   j = sum of min * sum(x)
//! y += (d_w * d_x) * i;   y -= (dmin_w * d_x) * j        (each product and sum rounded)
//! ```
//!
//! `i` and `j` are exact integers and blocks are added in order, so the result does not depend on
//! how many rows or columns are computed together, on threads, or on the instruction set.

#![allow(unsafe_code)] // SIMD kernels; each is checked bit for bit against `tile_ref`.

use candle_core::quantized::{GgmlDType, QTensor};
use candle_core::{bail, Result};

/// Values per block, output columns per group, query rows per tile.
const BLOCK: usize = 256;
const COLS: usize = 8;
const ROWS: usize = 4;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Kind {
    /// 4-bit codes, two per byte; 8 sub-blocks of 32 with scale and min.
    Q4,
    /// 5-bit codes, one per byte; 8 sub-blocks of 32 with scale and min.
    Q5,
    /// 6-bit codes offset by 32, one per byte; 16 sub-blocks of 16 with a signed scale.
    Q6,
}

/// A weight matrix of `n` output columns and `k` inputs, packed for [`Packed::matmul`].
pub struct Packed {
    kind: Kind,
    n: usize,
    k: usize,
    /// Per (group, block): block scales of the 8 columns, and min scales (Q4, Q5).
    d: Vec<[f32; COLS]>,
    dmin: Vec<[f32; COLS]>,
    /// Per (group, block, sub-block).
    scales: Vec<[i8; COLS]>,
    mins: Vec<[u8; COLS]>,
    /// Codes: a line holds 4 consecutive inputs for each of the 8 columns; in `Q4` its high
    /// nibbles hold the next 4.
    q: Vec<[u8; 32]>,
}

/// Activations quantized to Q8_K rows.
struct Acts {
    q: Vec<i8>,
    d: Vec<f32>,
    /// Sums of 16 consecutive codes.
    sums: Vec<i16>,
}

fn f16_at(b: &[u8]) -> f32 {
    half::f16::from_le_bytes([b[0], b[1]]).to_f32()
}

/// Codes, (scale, min) per sub-block, `d` and `dmin` of one GGUF block.
type Block = ([u8; BLOCK], [(i8, u8); 16], f32, f32);

fn decode_block(kind: Kind, b: &[u8]) -> Block {
    let mut q = [0u8; BLOCK];
    let mut sm = [(0i8, 0u8); 16];
    if kind == Kind::Q6 {
        let (ql, rest) = b.split_at(128);
        let (qh, rest) = rest.split_at(64);
        for (i, q) in q.iter_mut().enumerate() {
            let (half, i) = (i / 128, i % 128);
            let (lane, l) = (i / 32, i % 32);
            let low = ql[half * 64 + (lane % 2) * 32 + l] >> (4 * (lane / 2)) & 15;
            *q = low | (qh[half * 32 + l] >> (2 * lane) & 3) << 4;
        }
        for (s, &x) in sm.iter_mut().zip(&rest[..16]) {
            s.0 = x as i8;
        }
        return (q, sm, f16_at(&rest[16..]), 0.0);
    }
    let (d, dmin, s) = (f16_at(b), f16_at(&b[2..]), &b[4..16]);
    let (qh, ql) = if kind == Kind::Q5 {
        b[16..].split_at(32)
    } else {
        (&[][..], &b[16..])
    };
    for (i, q) in q.iter_mut().enumerate() {
        let (part, l) = (i / 32, i % 32);
        *q = ql[part / 2 * 32 + l] >> (4 * (part % 2)) & 15;
        if kind == Kind::Q5 {
            *q |= (qh[l] >> part & 1) << 4;
        }
    }
    for (j, sm) in sm.iter_mut().take(8).enumerate() {
        *sm = if j < 4 {
            ((s[j] & 63) as i8, s[j + 4] & 63)
        } else {
            let hi = |x: u8| (x >> 6) << 4;
            (
                (s[j + 4] & 15 | hi(s[j - 4])) as i8,
                s[j + 4] >> 4 | hi(s[j]),
            )
        };
    }
    (q, sm, d, dmin)
}

impl Packed {
    /// Packs a `(n, k)` weight, or returns `None` when its format is not handled here.
    pub fn new(w: &QTensor) -> Result<Option<Self>> {
        let (kind, bytes_per_block) = match w.dtype() {
            GgmlDType::Q4K => (Kind::Q4, 144),
            GgmlDType::Q5K => (Kind::Q5, 176),
            GgmlDType::Q6K => (Kind::Q6, 210),
            _ => return Ok(None),
        };
        let (n, k) = w.shape().dims2()?;
        let data = w.data()?;
        let kb = k / BLOCK;
        if !k.is_multiple_of(BLOCK) || data.len() != n * kb * bytes_per_block {
            bail!(
                "{:?} weight ({n}, {k}) holds {} bytes",
                w.dtype(),
                data.len()
            );
        }
        let groups = n.div_ceil(COLS);
        let mut p = Packed {
            kind,
            n,
            k,
            d: vec![[0.0; COLS]; groups * kb],
            dmin: vec![[0.0; COLS]; if kind == Kind::Q6 { 0 } else { groups * kb }],
            scales: vec![[0; COLS]; groups * kb * kind.subs()],
            mins: vec![[0; COLS]; if kind == Kind::Q6 { 0 } else { groups * kb * 8 }],
            q: vec![[0; 32]; groups * kb * kind.lines()],
        };
        let (subs, lines) = (kind.subs(), kind.lines());
        for (i, b) in data.chunks_exact(bytes_per_block).enumerate() {
            let (col, blk) = (i / kb, i % kb);
            let (at, c) = (col / COLS * kb + blk, col % COLS);
            let (q, sm, d, dmin) = decode_block(kind, b);
            p.d[at][c] = d;
            for (j, &(s, m)) in sm[..subs].iter().enumerate() {
                p.scales[at * subs + j][c] = s;
                if kind != Kind::Q6 {
                    p.mins[at * subs + j][c] = m;
                }
            }
            if kind != Kind::Q6 {
                p.dmin[at][c] = dmin;
            }
            let out = &mut p.q[at * lines..(at + 1) * lines];
            for (e, &q) in q.iter().enumerate() {
                let (four, b) = (e / 4, c * 4 + e % 4);
                if kind == Kind::Q4 {
                    out[four / 2][b] |= q << (4 * (four % 2));
                } else {
                    out[four][b] = q;
                }
            }
        }
        Ok(Some(p))
    }

    pub fn dims(&self) -> (usize, usize) {
        (self.n, self.k)
    }

    pub fn bytes(&self) -> usize {
        (self.d.len() + self.dmin.len()) * 32
            + (self.scales.len() + self.mins.len()) * 8
            + self.q.len() * 32
    }

    /// `x` (`m x k`) times the transposed weight: `m x n`.
    pub fn matmul(&self, x: &[f32]) -> Vec<f32> {
        Self::matmul_all(&[self], x).pop().expect("one weight")
    }

    /// [`Self::matmul`] for several weights with the same `k`: the activations are quantized once.
    pub fn matmul_all(ws: &[&Packed], x: &[f32]) -> Vec<Vec<f32>> {
        // Work item: 16 rows x 32 columns.
        const ITEM_ROWS: usize = 4 * ROWS;
        const ITEM_GROUPS: usize = 4;
        let k = ws[0].k;
        let m = x.len() / k;
        assert!(x.len() == m * k && ws.iter().all(|w| w.k == k));
        let acts = quantize(x);
        let mut ys: Vec<Vec<f32>> = ws.iter().map(|w| vec![0f32; m * w.n]).collect();
        let outs: Vec<SharedOut> = ys
            .iter_mut()
            .map(|y| SharedOut {
                p: y.as_mut_ptr(),
                len: y.len(),
            })
            .collect();
        let row_items = m.div_ceil(ITEM_ROWS);
        // (weight, first group) of each column item.
        let cols: Vec<(usize, usize)> = ws
            .iter()
            .enumerate()
            .flat_map(|(i, w)| {
                (0..w.n.div_ceil(COLS))
                    .step_by(ITEM_GROUPS)
                    .map(move |g| (i, g))
            })
            .collect();
        candle_core::utils::barrier_pool().execute_chunked(row_items * cols.len(), |range| {
            for item in range {
                let (r0, (wi, g0)) = (item % row_items * ITEM_ROWS, cols[item / row_items]);
                let (w, out) = (ws[wi], &outs[wi]);
                for g in g0..(g0 + ITEM_GROUPS).min(w.n.div_ceil(COLS)) {
                    let width = COLS.min(w.n - g * COLS);
                    for r in (r0..(r0 + ITEM_ROWS).min(m)).step_by(ROWS) {
                        let rows = ROWS.min(m - r);
                        let mut t = [[0f32; COLS]; ROWS];
                        tile(w, g, &acts, r, rows, &mut t);
                        for (i, t) in t[..rows].iter().enumerate() {
                            // SAFETY: each (weight, row, group) belongs to exactly one item.
                            unsafe { out.write((r + i) * w.n + g * COLS, &t[..width]) };
                        }
                    }
                }
            }
        });
        ys
    }

    /// The dequantized weights of output column `col` (an embedding vector when the weight is a tied
    /// token embedding), as Candle dequantizes them.
    pub fn row(&self, col: usize, out: &mut [f32]) {
        assert!(col < self.n && out.len() == self.k);
        let (kb, subs, lines) = (self.k / BLOCK, self.kind.subs(), self.kind.lines());
        let c = col % COLS;
        for (b, out) in out.chunks_exact_mut(BLOCK).enumerate() {
            let at = col / COLS * kb + b;
            for (e, y) in out.iter_mut().enumerate() {
                let sub = at * subs + e * subs / BLOCK;
                let line = &self.q[at * lines + e * lines / BLOCK];
                let q = line[c * 4 + e % 4];
                let d = self.d[at][c] * self.scales[sub][c] as f32;
                *y = match self.kind {
                    Kind::Q6 => d * (q as i32 - 32) as f32,
                    Kind::Q5 => d * q as f32 - self.dmin[at][c] * self.mins[sub][c] as f32,
                    Kind::Q4 => {
                        let q = q >> (4 * (e / 4 % 2)) & 15;
                        d * q as f32 - self.dmin[at][c] * self.mins[sub][c] as f32
                    }
                };
            }
        }
    }

    /// Whether this CPU has a SIMD kernel for these formats.
    pub fn available() -> bool {
        #[cfg(target_arch = "aarch64")]
        return std::arch::is_aarch64_feature_detected!("dotprod");
        #[cfg(not(target_arch = "aarch64"))]
        false
    }
}

/// The output buffer, written by several workers at disjoint places.
struct SharedOut {
    p: *mut f32,
    len: usize,
}
// SAFETY: only `write` touches the pointer, whose contract excludes overlapping writes.
unsafe impl Sync for SharedOut {}

impl SharedOut {
    /// # Safety
    /// The buffer is alive and no other thread accesses `at..at + v.len()`.
    unsafe fn write(&self, at: usize, v: &[f32]) {
        assert!(at + v.len() <= self.len);
        // SAFETY: in bounds by the assert, exclusive by the caller.
        unsafe { std::ptr::copy_nonoverlapping(v.as_ptr(), self.p.add(at), v.len()) }
    }
}

impl Kind {
    /// Sub-blocks per block.
    fn subs(self) -> usize {
        if self == Kind::Q6 {
            16
        } else {
            8
        }
    }
    /// 32-byte code lines per block.
    fn lines(self) -> usize {
        if self == Kind::Q4 {
            32
        } else {
            64
        }
    }
}

/// Quantizes each block of 256 to codes in [-127, 127] with `d = max / -127`, `max` being the value
/// of largest magnitude (the positive one of a tie). Blocks are independent, so splitting the work changes nothing.
fn quantize(x: &[f32]) -> Acts {
    let blocks = x.len() / BLOCK;
    let mut a = Acts {
        q: vec![0; x.len()],
        d: vec![0.0; blocks],
        sums: vec![0; blocks * 16],
    };
    let one = |((x, q), (d, s)): ((&[f32], &mut [i8]), (&mut f32, &mut [i16]))| {
        *d = quantize_block(x.try_into().expect("256"), q.try_into().expect("256"), s);
    };
    let parts = x
        .chunks_exact(BLOCK)
        .zip(a.q.chunks_exact_mut(BLOCK))
        .zip(a.d.iter_mut().zip(a.sums.chunks_exact_mut(16)));
    if blocks < 64 {
        parts.for_each(one);
        return a;
    }
    let mut lists: Vec<Vec<_>> = Vec::new();
    for (i, p) in parts.enumerate() {
        if i % 32 == 0 {
            lists.push(Vec::with_capacity(32));
        }
        lists.last_mut().expect("pushed").push(p);
    }
    let lists: Vec<std::sync::Mutex<Vec<_>>> =
        lists.into_iter().map(std::sync::Mutex::new).collect();
    candle_core::utils::barrier_pool().execute_chunked(lists.len(), |range| {
        for l in &lists[range] {
            l.lock().expect("no panic").drain(..).for_each(one);
        }
    });
    drop(lists);
    a
}

fn quantize_block(x: &[f32; BLOCK], q: &mut [i8; BLOCK], sums: &mut [i16]) -> f32 {
    let (mut hi, mut lo) = ([0f32; 16], [0f32; 16]);
    for x in x.as_chunks::<16>().0 {
        for i in 0..16 {
            hi[i] = if x[i] > hi[i] { x[i] } else { hi[i] };
            lo[i] = if x[i] < lo[i] { x[i] } else { lo[i] };
        }
    }
    let hi = hi.iter().fold(0f32, |a, &x| a.max(x));
    let lo = lo.iter().fold(0f32, |a, &x| a.min(x));
    let max = if hi >= -lo { hi } else { lo };
    if max == 0.0 {
        return 0.0;
    }
    let scale = -127.0 / max;
    // Adding 1.5 * 2^23 rounds to an integer (ties to even) held in the low mantissa bits.
    const MAGIC: f32 = 12_582_912.0;
    for (q, x) in q.iter_mut().zip(x) {
        *q = (scale * x + MAGIC).to_bits() as i8;
    }
    for (s, q) in sums.iter_mut().zip(q.as_chunks::<16>().0) {
        *s = q.iter().map(|&q| q as i16).sum();
    }
    1.0 / scale
}

/// Rows `r..r + rows` of the activations against group `g`.
#[inline]
fn tile(w: &Packed, g: usize, x: &Acts, r: usize, rows: usize, out: &mut [[f32; COLS]; ROWS]) {
    #[cfg(target_arch = "aarch64")]
    if std::arch::is_aarch64_feature_detected!("dotprod") {
        // SAFETY: the feature was just detected.
        return unsafe { neon::tile(w, g, x, r, rows, out) };
    }
    tile_ref(w, g, x, r, rows, out)
}

/// The final float step of a block; the only rounding in the kernel.
#[inline(always)]
fn add_block(y: f32, dw: f32, dmin: f32, dx: f32, i: i32, j: i32) -> f32 {
    y + dw * dx * i as f32 - dmin * dx * j as f32
}

/// Portable definition of [`tile`].
fn tile_ref(w: &Packed, g: usize, x: &Acts, r: usize, rows: usize, out: &mut [[f32; COLS]; ROWS]) {
    let (kb, subs, lines) = (w.k / BLOCK, w.kind.subs(), w.kind.lines());
    for (r, out) in (r..r + rows).zip(out.iter_mut()) {
        *out = [0.0; COLS];
        for b in 0..kb {
            let (wb, xb) = (g * kb + b, r * kb + b);
            let xq = &x.q[xb * BLOCK..(xb + 1) * BLOCK];
            let xs = &x.sums[xb * 16..(xb + 1) * 16];
            let wq = &w.q[wb * lines..(wb + 1) * lines];
            for (c, y) in out.iter_mut().enumerate() {
                let (mut i, mut j) = (0i32, 0i32);
                for s in 0..subs {
                    let len = BLOCK / subs;
                    let mut dot = 0i32;
                    for e in s * len..(s + 1) * len {
                        let b = c * 4 + e % 4;
                        let code = match w.kind {
                            Kind::Q4 => wq[e / 8][b] >> (4 * (e / 4 % 2)) & 15,
                            _ => wq[e / 4][b],
                        };
                        dot += code as i32 * xq[e] as i32;
                    }
                    let sum: i32 = xs[s * 16 / subs..(s + 1) * 16 / subs]
                        .iter()
                        .map(|&s| s as i32)
                        .sum();
                    if w.kind == Kind::Q6 {
                        dot -= 32 * sum;
                    } else {
                        j += w.mins[wb * subs + s][c] as i32 * sum;
                    }
                    i += w.scales[wb * subs + s][c] as i32 * dot;
                }
                let dmin = if w.kind == Kind::Q6 {
                    0.0
                } else {
                    w.dmin[wb][c]
                };
                *y = add_block(*y, w.d[wb][c], dmin, x.d[xb], i, j);
            }
        }
    }
}

#[cfg(target_arch = "aarch64")]
mod neon {
    use super::{Acts, Kind, Packed, BLOCK, COLS, ROWS};
    use std::arch::aarch64::*;

    /// See [`super::tile_ref`].
    #[target_feature(enable = "dotprod")]
    pub fn tile(
        w: &Packed,
        g: usize,
        x: &Acts,
        r: usize,
        rows: usize,
        out: &mut [[f32; COLS]; ROWS],
    ) {
        match (w.kind, rows) {
            (Kind::Q4, 4) => run::<4, 0>(w, g, x, r, out),
            (Kind::Q4, 3) => run::<3, 0>(w, g, x, r, out),
            (Kind::Q4, 2) => run::<2, 0>(w, g, x, r, out),
            (Kind::Q4, _) => run::<1, 0>(w, g, x, r, out),
            (Kind::Q5, 4) => run::<4, 1>(w, g, x, r, out),
            (Kind::Q5, 3) => run::<3, 1>(w, g, x, r, out),
            (Kind::Q5, 2) => run::<2, 1>(w, g, x, r, out),
            (Kind::Q5, _) => run::<1, 1>(w, g, x, r, out),
            (Kind::Q6, 4) => run::<4, 2>(w, g, x, r, out),
            (Kind::Q6, 3) => run::<3, 2>(w, g, x, r, out),
            (Kind::Q6, 2) => run::<2, 2>(w, g, x, r, out),
            (Kind::Q6, _) => run::<1, 2>(w, g, x, r, out),
        }
    }

    /// `KIND`: 0 = Q4, 1 = Q5, 2 = Q6. A sub-block's dot products are summed in several registers to
    /// keep the multiply units busy; they are integers, so that changes nothing.
    #[target_feature(enable = "dotprod")]
    fn run<const M: usize, const KIND: usize>(
        w: &Packed,
        g: usize,
        x: &Acts,
        r: usize,
        out: &mut [[f32; COLS]; ROWS],
    ) {
        let kb = w.k / BLOCK;
        let (subs, lines) = if KIND == 2 {
            (16, 64)
        } else {
            (8, if KIND == 0 { 32 } else { 64 })
        };
        let parts = if M == 1 { 4 } else { 2 };
        let zero = vdupq_n_s32(0);
        let nib = vdupq_n_u8(15);
        // One bounds check for everything the pointers below reach.
        let at = g * kb;
        let d = w.d[at..at + kb].as_ptr();
        let scales = w.scales[at * subs..(at + kb) * subs].as_ptr();
        let codes = w.q[at * lines..(at + kb) * lines].as_ptr();
        let (dmin, mins) = if KIND == 2 {
            (d, std::ptr::null())
        } else {
            (
                w.dmin[at..at + kb].as_ptr(),
                w.mins[at * subs..(at + kb) * subs].as_ptr(),
            )
        };
        let xq: [_; M] = std::array::from_fn(|i| x.q[(r + i) * w.k..(r + i + 1) * w.k].as_ptr());
        let xs: [_; M] =
            std::array::from_fn(|i| x.sums[(r + i) * kb * 16..(r + i + 1) * kb * 16].as_ptr());
        let xd: [_; M] = std::array::from_fn(|i| x.d[(r + i) * kb..(r + i + 1) * kb].as_ptr());
        let mut y = [[vdupq_n_f32(0.0); 2]; M];
        for b in 0..kb {
            let mut isum = [[zero; 2]; M];
            let mut msum = [[zero; 2]; M];
            // SAFETY (all blocks below): `b < kb`, `s < subs`, `l < lines / subs` and 16-value steps
            // stay inside the slices taken above: `kb` blocks of `subs` scale rows (8 bytes), `lines`
            // code lines (32 bytes), 256 activation codes and 16 sums.
            for s in 0..subs {
                let mut dot = [[[zero; 2]; 4]; M];
                let line0 = unsafe { codes.add(b * lines + s * lines / subs) };
                let e0 = b * BLOCK + s * BLOCK / subs;
                for h in 0..BLOCK / subs / 16 {
                    let xv: [int8x16_t; M] =
                        std::array::from_fn(|i| unsafe { vld1q_s8(xq[i].add(e0 + h * 16)) });
                    let line = |l: usize| unsafe {
                        let p = line0.add(l) as *const u8;
                        (vld1q_u8(p), vld1q_u8(p.add(16)))
                    };
                    macro_rules! four {
                        ($lane:literal, $lo:expr, $hi:expr) => {
                            let (lo, hi) = (vreinterpretq_s8_u8($lo), vreinterpretq_s8_u8($hi));
                            for i in 0..M {
                                let a = &mut dot[i][$lane % parts];
                                a[0] = vdotq_laneq_s32::<$lane>(a[0], lo, xv[i]);
                                a[1] = vdotq_laneq_s32::<$lane>(a[1], hi, xv[i]);
                            }
                        };
                    }
                    if KIND == 0 {
                        let (a, b) = line(h * 2);
                        four!(0, vandq_u8(a, nib), vandq_u8(b, nib));
                        four!(1, vshrq_n_u8::<4>(a), vshrq_n_u8::<4>(b));
                        let (a, b) = line(h * 2 + 1);
                        four!(2, vandq_u8(a, nib), vandq_u8(b, nib));
                        four!(3, vshrq_n_u8::<4>(a), vshrq_n_u8::<4>(b));
                    } else {
                        let (a, b) = line(h * 4);
                        four!(0, a, b);
                        let (a, b) = line(h * 4 + 1);
                        four!(1, a, b);
                        let (a, b) = line(h * 4 + 2);
                        four!(2, a, b);
                        let (a, b) = line(h * 4 + 3);
                        four!(3, a, b);
                    }
                }
                let sc = unsafe { vmovl_s8(vld1_s8(scales.add(b * subs + s) as *const i8)) };
                let sc = [vmovl_s16(vget_low_s16(sc)), vmovl_high_s16(sc)];
                for i in 0..M {
                    for h in 0..2 {
                        let mut t = vaddq_s32(dot[i][0][h], dot[i][1][h]);
                        if parts == 4 {
                            t = vaddq_s32(t, vaddq_s32(dot[i][2][h], dot[i][3][h]));
                        }
                        if KIND == 2 {
                            let sum = unsafe { *xs[i].add(b * 16 + s) };
                            t = vsubq_s32(t, vdupq_n_s32(32 * sum as i32));
                        }
                        isum[i][h] = vmlaq_s32(isum[i][h], t, sc[h]);
                    }
                }
                if KIND != 2 {
                    let mn = unsafe { vmovl_u8(vld1_u8(mins.add(b * subs + s) as *const u8)) };
                    let mn = vreinterpretq_s16_u16(mn);
                    for i in 0..M {
                        let sum =
                            unsafe { *xs[i].add(b * 16 + 2 * s) + *xs[i].add(b * 16 + 2 * s + 1) };
                        msum[i][0] = vmlal_n_s16(msum[i][0], vget_low_s16(mn), sum);
                        msum[i][1] = vmlal_high_n_s16(msum[i][1], mn, sum);
                    }
                }
            }
            for i in 0..M {
                let dx = unsafe { vdupq_n_f32(*xd[i].add(b)) };
                for h in 0..2 {
                    let dw = unsafe { vld1q_f32((d.add(b) as *const f32).add(4 * h)) };
                    let t = vmulq_f32(vmulq_f32(dw, dx), vcvtq_f32_s32(isum[i][h]));
                    y[i][h] = vaddq_f32(y[i][h], t);
                    if KIND != 2 {
                        let dm = unsafe { vld1q_f32((dmin.add(b) as *const f32).add(4 * h)) };
                        let t = vmulq_f32(vmulq_f32(dm, dx), vcvtq_f32_s32(msum[i][h]));
                        y[i][h] = vsubq_f32(y[i][h], t);
                    }
                }
            }
        }
        for (o, y) in out.iter_mut().zip(&y) {
            // SAFETY: `o` is 8 floats.
            unsafe {
                vst1q_f32(o.as_mut_ptr(), y[0]);
                vst1q_f32(o.as_mut_ptr().add(4), y[1]);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::{Device, Tensor};

    fn noise(seed: usize, n: usize) -> Vec<f32> {
        (0..n)
            .map(|i| ((i * 7 + seed) as f32 * 1.7).sin() * (1 + (i * 31 + seed) % 17) as f32 * 0.1)
            .collect()
    }

    fn packed(t: GgmlDType, n: usize, k: usize) -> (Packed, Vec<f32>) {
        let w = Tensor::from_vec(noise(3, n * k), (n, k), &Device::Cpu).unwrap();
        let q = QTensor::quantize(&w, t).unwrap();
        let deq = q.dequantize(&Device::Cpu).unwrap().flatten_all().unwrap();
        (Packed::new(&q).unwrap().unwrap(), deq.to_vec1().unwrap())
    }

    const KINDS: [GgmlDType; 3] = [GgmlDType::Q4K, GgmlDType::Q5K, GgmlDType::Q6K];

    /// The kernel computes `quantized x * dequantized W`, against f64, for full and partial tiles.
    #[test]
    fn matches_the_dequantized_weights() {
        for t in KINDS {
            for (m, n, k) in [(1, 8, 256), (3, 13, 512), (21, 70, 768)] {
                let (p, w) = packed(t, n, k);
                let x = noise(5, m * k);
                let a = quantize(&x);
                let y = p.matmul(&x);
                for i in 0..m {
                    for j in 0..n {
                        let (mut want, mut size) = (0f64, 0f64);
                        for e in 0..k {
                            let xq = a.q[i * k + e] as f64 * a.d[(i * k + e) / BLOCK] as f64;
                            assert!((xq - x[i * k + e] as f64).abs() < 0.007, "activation");
                            want += xq * w[j * k + e] as f64;
                            size += (xq * w[j * k + e] as f64).abs();
                        }
                        let e = (y[i * n + j] as f64 - want).abs();
                        assert!(
                            e < 1e-5 * size,
                            "{t:?} ({m},{n},{k}) at {i},{j}: {e} of {size}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn rows_are_candles_dequantized_weights() {
        for t in KINDS {
            let (p, w) = packed(t, 11, 512);
            let mut row = vec![0f32; 512];
            for j in 0..11 {
                p.row(j, &mut row);
                assert_eq!(row, w[j * 512..(j + 1) * 512], "{t:?} row {j}");
            }
        }
    }

    /// The SIMD tile equals the portable definition for every kind and number of rows.
    #[test]
    fn simd_tiles_equal_the_definition_bit_for_bit() {
        for t in KINDS {
            let (p, _) = packed(t, 24, 1024);
            let a = quantize(&noise(9, 7 * 1024));
            for g in 0..3 {
                for (r, rows) in [(0, 4), (3, 4), (1, 3), (5, 2), (6, 1)] {
                    let (mut s, mut d) = ([[0f32; COLS]; ROWS], [[0f32; COLS]; ROWS]);
                    tile(&p, g, &a, r, rows, &mut s);
                    tile_ref(&p, g, &a, r, rows, &mut d);
                    assert_eq!(
                        s.map(|r| r.map(f32::to_bits)),
                        d.map(|r| r.map(f32::to_bits)),
                        "{t:?} rows {rows}"
                    );
                }
            }
        }
    }
}
