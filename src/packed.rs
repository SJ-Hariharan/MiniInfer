//! Q8_0, Q4_K, Q5_K and Q6_K weight products on the CPU: `y = x * W^T` with one kernel for prefill
//! tiles and single decode rows.
//!
//! Weights are repacked once into groups of [`COLS`] output columns with 4 consecutive input values
//! per column side by side, the shape a 4-way int8 dot product consumes. Activations are quantized
//! per row to signed 8 bits, in blocks of 256 for the K-quants (ggml's Q8_K scheme) and of 32 for
//! Q8_0 (its Q8_0 scheme). For output `(row, col)`, per block:
//!
//! ```text
//! i = sum over sub-blocks of scale * dot(q, x),   j = sum of min * sum(x)      (Q8_0: i = dot, j = 0)
//! y += (d_w * d_x) * i;   y -= (dmin_w * d_x) * j                (each product and sum rounded)
//! ```
//!
//! `i` and `j` are exact integers and blocks are added in order, so the result does not depend on
//! how many rows or columns are computed together, on threads, or on the instruction set.

#![allow(clippy::needless_range_loop)] // parallel arrays of registers read better indexed
#![allow(unsafe_code)] // SIMD kernels; each is checked bit for bit against `tile_ref`.

use std::ops::Range;
use std::sync::OnceLock;

use candle_core::quantized::{GgmlDType, QTensor};
use candle_core::{bail, Result};

/// Output columns per group; most groups and query rows that a kernel computes at once.
const COLS: usize = 8;
const GROUPS: usize = 2;
const ROWS: usize = 8;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Kind {
    /// 4-bit codes, two per byte; 8 sub-blocks of 32 with scale and min.
    Q4 = 0,
    /// 5-bit codes, one per byte; 8 sub-blocks of 32 with scale and min.
    Q5 = 1,
    /// 6-bit codes offset by 32, one per byte; 16 sub-blocks of 16 with a signed scale.
    Q6 = 2,
    /// Signed 8-bit codes; blocks of 32 with one scale.
    Q8 = 3,
}

impl Kind {
    /// Values per block.
    const fn block(self) -> usize {
        if matches!(self, Kind::Q8) {
            32
        } else {
            256
        }
    }
    /// Sub-blocks per block.
    const fn subs(self) -> usize {
        match self {
            Kind::Q4 | Kind::Q5 => 8,
            Kind::Q6 => 16,
            Kind::Q8 => 1,
        }
    }
    /// 32-byte code lines per block.
    const fn lines(self) -> usize {
        match self {
            Kind::Q4 => 32,
            Kind::Q5 | Kind::Q6 => 64,
            Kind::Q8 => 8,
        }
    }
    const fn has_mins(self) -> bool {
        matches!(self, Kind::Q4 | Kind::Q5)
    }
}

/// The instruction set the kernels use, chosen once per process.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Isa {
    /// Portable code: correct but slow, so [`Packed::available`] is false.
    Scalar,
    NeonDot,
    /// `NeonDot`, and `smmla` for two rows or more.
    NeonI8mm,
    Avx2,
    AvxVnni,
    /// AVX-512 VNNI in 256-bit registers.
    Avx512Vnni,
    /// AVX-512 VNNI in 512-bit registers, for the formats of [`tile_groups`].
    Avx512,
}

impl Isa {
    /// The name that selects it in `MININFER_CPU_ISA`.
    pub fn name(self) -> &'static str {
        match self {
            Isa::Scalar => "scalar",
            Isa::NeonDot => "neon",
            Isa::NeonI8mm => "neon-i8mm",
            Isa::Avx2 => "avx2",
            Isa::AvxVnni => "avxvnni",
            Isa::Avx512Vnni => "avx512vnni",
            Isa::Avx512 => "avx512",
        }
    }

    /// The best supported one, or the one that `MININFER_CPU_ISA` names (tests, comparisons).
    /// `force-avx2` runs AVX2 + FMA without detection, for emulators that execute them but do not
    /// report them (Rosetta 2).
    pub fn current() -> Self {
        static ISA: OnceLock<Isa> = OnceLock::new();
        *ISA.get_or_init(|| {
            let all = Self::supported();
            let best = *all.last().expect("scalar at least");
            match std::env::var("MININFER_CPU_ISA").as_deref() {
                Ok("" | "force-avx2") | Err(_) => best,
                Ok(name) => all.into_iter().find(|i| i.name() == name).unwrap_or_else(|| {
                    eprintln!("warning: MININFER_CPU_ISA={name} is unknown or not supported by this CPU; using {best:?}");
                    best
                }),
            }
        })
    }

    /// Whether the kernels for Q8_0 make the signed weight codes unsigned by adding 128, and take 128 times the sum of the
    /// activation codes off again. The dot product instruction wants one unsigned factor.
    fn shifts_q8(self) -> bool {
        matches!(self, Isa::AvxVnni | Isa::Avx512Vnni | Isa::Avx512)
    }

    /// Everything this CPU can run, slowest first.
    pub fn supported() -> Vec<Isa> {
        #[allow(unused_mut)]
        let mut v = vec![Isa::Scalar];
        #[cfg(target_arch = "aarch64")]
        if std::arch::is_aarch64_feature_detected!("dotprod") {
            v.push(Isa::NeonDot);
            if std::arch::is_aarch64_feature_detected!("i8mm") {
                v.push(Isa::NeonI8mm);
            }
        }
        #[cfg(target_arch = "x86_64")]
        if std::env::var("MININFER_CPU_ISA").is_ok_and(|v| v == "force-avx2")
            || std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma")
        {
            v.push(Isa::Avx2);
            if std::is_x86_feature_detected!("avxvnni") {
                v.push(Isa::AvxVnni);
            }
            if std::is_x86_feature_detected!("avx512vnni")
                && std::is_x86_feature_detected!("avx512vl")
            {
                v.push(Isa::Avx512Vnni);
                if std::is_x86_feature_detected!("avx512f")
                    && std::is_x86_feature_detected!("avx512bw")
                {
                    v.push(Isa::Avx512);
                }
            }
        }
        v
    }
}

/// A weight matrix of `n` output columns and `k` inputs, packed for [`Packed::matmul`].
pub struct Packed {
    kind: Kind,
    n: usize,
    k: usize,
    /// Per (group, block): block scales of the 8 columns, and min scales (Q4, Q5).
    d: Vec<[f32; COLS]>,
    dmin: Vec<[f32; COLS]>,
    /// Per (group, block, sub-block); empty for Q8, `mins` also for Q6.
    scales: Vec<[i8; COLS]>,
    mins: Vec<[u8; COLS]>,
    /// Codes: a line holds 4 consecutive inputs for each of the 8 columns; in `Q4` its high
    /// nibbles hold the next 4.
    q: Vec<[u8; 32]>,
}

/// Quantized activation rows.
struct Acts {
    q: Vec<i8>,
    /// Per block.
    d: Vec<f32>,
    /// Sums of 16 consecutive codes (K-quants), or of whole blocks (Q8_0, only for kernels that need them).
    sums: Vec<i16>,
}

fn f16_at(b: &[u8]) -> f32 {
    half::f16::from_le_bytes([b[0], b[1]]).to_f32()
}

/// Codes, (scale, min) per sub-block, `d` and `dmin` of one GGUF block.
type Block = ([u8; 256], [(i8, u8); 16], f32, f32);

fn decode_block(kind: Kind, b: &[u8]) -> Block {
    let mut q = [0u8; 256];
    let mut sm = [(0i8, 0u8); 16];
    if kind == Kind::Q8 {
        q[..32].copy_from_slice(&b[2..34]);
        return (q, sm, f16_at(b), 0.0);
    }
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
            GgmlDType::Q8_0 => (Kind::Q8, 34),
            _ => return Ok(None),
        };
        let (block, subs, lines) = (kind.block(), kind.subs(), kind.lines());
        let (n, k) = w.shape().dims2()?;
        let data = w.data()?;
        let kb = k / block;
        if k == 0 || !k.is_multiple_of(block) || data.len() != n * kb * bytes_per_block {
            bail!(
                "{:?} weight ({n}, {k}) holds {} bytes",
                w.dtype(),
                data.len()
            );
        }
        let at = n.div_ceil(COLS) * kb;
        let some = |yes: bool, len: usize| if yes { len } else { 0 };
        let mut p = Packed {
            kind,
            n,
            k,
            d: vec![[0.0; COLS]; at],
            dmin: vec![[0.0; COLS]; some(kind.has_mins(), at)],
            scales: vec![[0; COLS]; some(kind != Kind::Q8, at * subs)],
            mins: vec![[0; COLS]; some(kind.has_mins(), at * subs)],
            q: vec![[0; 32]; at * lines],
        };
        for (i, b) in data.chunks_exact(bytes_per_block).enumerate() {
            let (col, blk) = (i / kb, i % kb);
            let (at, c) = (col / COLS * kb + blk, col % COLS);
            let (q, sm, d, dmin) = decode_block(kind, b);
            p.d[at][c] = d;
            if kind.has_mins() {
                p.dmin[at][c] = dmin;
            }
            for (j, &(s, m)) in sm[..subs].iter().enumerate() {
                if kind != Kind::Q8 {
                    p.scales[at * subs + j][c] = s;
                }
                if kind.has_mins() {
                    p.mins[at * subs + j][c] = m;
                }
            }
            let out = &mut p.q[at * lines..(at + 1) * lines];
            for (e, &q) in q[..block].iter().enumerate() {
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

    /// The GGUF format it was packed from.
    pub fn dtype(&self) -> GgmlDType {
        match self.kind {
            Kind::Q4 => GgmlDType::Q4K,
            Kind::Q5 => GgmlDType::Q5K,
            Kind::Q6 => GgmlDType::Q6K,
            Kind::Q8 => GgmlDType::Q8_0,
        }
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
        let m = x.len() / ws[0].k;
        assert_eq!(x.len(), m * ws[0].k);
        let mut ys: Vec<Vec<f32>> = ws.iter().map(|w| vec![0f32; m * w.n]).collect();
        let mut outs: Vec<&mut [f32]> = ys.iter_mut().map(|y| &mut y[..]).collect();
        Self::products(ws, m, Input::Values(x), &mut outs, false);
        ys
    }

    /// The products of `m` rows with each weight, written to its output (`m x n`), or added to it.
    pub(crate) fn products(ws: &[&Packed], m: usize, x: Input, outs: &mut [&mut [f32]], add: bool) {
        // Work item: 24 rows x 32 columns. The rows of every kernel's tile divide it, so no tile reaches into the next item.
        const ITEM_ROWS: usize = 24;
        const ITEM_GROUPS: usize = 4;
        let k = ws[0].k;
        assert!(ws.len() == outs.len() && ws.iter().all(|w| w.k == k));
        assert!(ws.iter().zip(outs.iter()).all(|(w, y)| y.len() == m * w.n));
        // One quantization per scheme in use.
        let acts = quantize_rows(
            m,
            k,
            x,
            [Kind::Q4, Kind::Q8].map(|scheme| {
                let same = |w: &&Packed| (w.kind == Kind::Q8) == (scheme == Kind::Q8);
                ws.iter().any(same).then_some(scheme)
            }),
            Isa::current().shifts_q8(),
        );
        let outs: Vec<SharedOut> = outs
            .iter_mut()
            .map(|y| SharedOut {
                p: y.as_mut_ptr(),
                len: y.len(),
            })
            .collect();
        let isa = Isa::current();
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
                let acts = acts[usize::from(w.kind == Kind::Q8)]
                    .as_ref()
                    .expect("in use");
                let (mut g, end) = (g0, (g0 + ITEM_GROUPS).min(w.n.div_ceil(COLS)));
                let mut t = [[0f32; COLS * GROUPS]; ROWS];
                while g < end {
                    let groups = tile_groups(isa, w.kind).min(end - g);
                    let width = (COLS * groups).min(w.n - g * COLS);
                    let step = tile_rows(isa, w.kind, groups);
                    assert!(ITEM_ROWS.is_multiple_of(step));
                    for r in (r0..(r0 + ITEM_ROWS).min(m)).step_by(step) {
                        let rows = step.min(m - r);
                        tile(isa, w, g..g + groups, acts, r, rows, &mut t);
                        for (i, t) in t[..rows].iter().enumerate() {
                            // SAFETY: each (weight, row, group) belongs to exactly one item.
                            unsafe { out.write((r + i) * w.n + g * COLS, &t[..width], add) };
                        }
                    }
                    g += groups;
                }
            }
        });
    }

    /// The dequantized weights of output column `col` (an embedding vector when the weight is a tied
    /// token embedding), as Candle dequantizes them.
    pub fn row(&self, col: usize, out: &mut [f32]) {
        assert!(col < self.n && out.len() == self.k);
        let (block, subs, lines) = (self.kind.block(), self.kind.subs(), self.kind.lines());
        let kb = self.k / block;
        let c = col % COLS;
        for (b, out) in out.chunks_exact_mut(block).enumerate() {
            let at = col / COLS * kb + b;
            for (e, y) in out.iter_mut().enumerate() {
                let sub = at * subs + e * subs / block;
                let q = self.q[at * lines + e * lines / block][c * 4 + e % 4];
                if self.kind == Kind::Q8 {
                    *y = self.d[at][c] * q as i8 as f32;
                    continue;
                }
                let d = self.d[at][c] * self.scales[sub][c] as f32;
                *y = match self.kind {
                    Kind::Q6 | Kind::Q8 => d * (q as i32 - 32) as f32,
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
        Isa::current() != Isa::Scalar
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
    #[inline(always)]
    unsafe fn write(&self, at: usize, v: &[f32], add: bool) {
        assert!(at + v.len() <= self.len);
        // SAFETY: in bounds by the assert, exclusive by the caller.
        let out = unsafe { std::slice::from_raw_parts_mut(self.p.add(at), v.len()) };
        if add {
            out.iter_mut().zip(v).for_each(|(o, v)| *o += v);
        } else {
            out.copy_from_slice(v);
        }
    }
}

/// Activation codes per entry of [`Acts::sums`].
const fn summed(scheme: Kind) -> usize {
    if matches!(scheme, Kind::Q8) {
        32
    } else {
        16
    }
}

/// The rows a product multiplies.
#[derive(Clone, Copy)]
pub(crate) enum Input<'a> {
    Values(&'a [f32]),
    /// `f(first, rows)` computes consecutive rows from row `first`, on whichever thread needs them.
    Rows(&'a (dyn Fn(usize, &mut [f32]) + Sync)),
}

/// Quantizes `m` rows of `k` values for each scheme (Q8, or any K-quant). Blocks are independent, so
/// splitting the work changes nothing. `q8_sums` asks for the sums of Q8_0 blocks.
fn quantize_rows(
    m: usize,
    k: usize,
    x: Input,
    schemes: [Option<Kind>; 2],
    q8_sums: bool,
) -> [Option<Acts>; 2] {
    /// Values per work item, at least one row.
    const PART: usize = 8192;
    let rows = (PART / k).max(1);
    if let Input::Values(x) = x {
        assert_eq!(x.len(), m * k);
    }
    let mut acts = schemes.map(|scheme| {
        scheme.map(|scheme| Acts {
            q: vec![0; m * k],
            d: vec![0.0; m * k / scheme.block()],
            sums: match scheme {
                Kind::Q8 if !q8_sums => Vec::new(),
                _ => vec![0; m * k / summed(scheme)],
            },
        })
    });
    type Part<'a> = Vec<(Kind, &'a mut [i8], &'a mut [f32], &'a mut [i16])>;
    let mut parts: Vec<Part> = (0..m.div_ceil(rows)).map(|_| Vec::new()).collect();
    for (a, scheme) in acts.iter_mut().zip(schemes) {
        let (Some(a), Some(scheme)) = (a, scheme) else {
            continue;
        };
        let mut sums = a.sums.chunks_mut(rows * k / summed(scheme));
        let qd = (a.q.chunks_mut(rows * k)).zip(a.d.chunks_mut(rows * k / scheme.block()));
        for (part, (q, d)) in parts.iter_mut().zip(qd) {
            part.push((scheme, q, d, sums.next().unwrap_or_default()));
        }
    }
    let isa = Isa::current();
    let run = |i: usize, part: &mut Part, buf: &mut Vec<f32>| {
        let n = rows.min(m - i * rows) * k;
        let x = match x {
            Input::Values(x) => &x[i * rows * k..][..n],
            Input::Rows(f) => {
                buf.resize(rows * k, 0.0);
                f(i * rows, &mut buf[..n]);
                &buf[..n]
            }
        };
        for (scheme, q, d, s) in part {
            match isa {
                // SAFETY: `Isa::current` only returns instruction sets this CPU has.
                #[cfg(target_arch = "x86_64")]
                Isa::Avx2 | Isa::AvxVnni | Isa::Avx512Vnni | Isa::Avx512 => unsafe {
                    avx2::quantize(*scheme, x, q, d, s)
                },
                _ => quantize_blocks(*scheme, x, q, d, s),
            }
        }
    };
    if let [part] = &mut parts[..] {
        run(0, part, &mut Vec::new());
    } else {
        let parts: Vec<_> = parts.into_iter().map(std::sync::Mutex::new).collect();
        candle_core::utils::barrier_pool().execute_chunked(parts.len(), |range| {
            let mut buf = Vec::new();
            for i in range {
                run(
                    i,
                    &mut parts[i].lock().expect("no panic while locked"),
                    &mut buf,
                );
            }
        });
    }
    acts
}

/// [`quantize_rows`] of one row, for one scheme.
#[cfg(test)]
fn quantize(x: &[f32], scheme: Kind) -> Acts {
    let [a, _] = quantize_rows(1, x.len(), Input::Values(x), [Some(scheme), None], true);
    a.expect("one scheme")
}

#[inline(always)]
fn quantize_blocks(scheme: Kind, x: &[f32], q: &mut [i8], d: &mut [f32], sums: &mut [i16]) {
    if scheme == Kind::Q8 {
        let blocks = x.as_chunks::<32>().0.iter().zip(q.as_chunks_mut::<32>().0);
        for ((x, q), d) in blocks.zip(d) {
            #[cfg(target_arch = "aarch64")]
            let step = neon::quantize_block_q8_0(x, q);
            #[cfg(not(target_arch = "aarch64"))]
            let step = quantize_block_q8_0(x, q);
            *d = step;
        }
        for (s, q) in sums.iter_mut().zip(q.as_chunks::<32>().0) {
            *s = q.iter().map(|&q| q as i16).sum();
        }
    } else {
        let blocks = x
            .as_chunks::<256>()
            .0
            .iter()
            .zip(q.as_chunks_mut::<256>().0);
        for ((x, q), (d, s)) in blocks.zip(d.iter_mut().zip(sums.as_chunks_mut::<16>().0)) {
            *d = quantize_block_q8_k(x, q, s);
        }
    }
}

/// Largest and smallest value, at least and at most 0.
#[inline(always)]
fn extremes<const N: usize>(x: &[f32; N]) -> (f32, f32) {
    let (mut hi, mut lo) = ([0f32; 16], [0f32; 16]);
    for x in x.as_chunks::<16>().0 {
        for i in 0..16 {
            hi[i] = if x[i] > hi[i] { x[i] } else { hi[i] };
            lo[i] = if x[i] < lo[i] { x[i] } else { lo[i] };
        }
    }
    (
        hi.iter().fold(0f32, |a, &x| if x > a { x } else { a }),
        lo.iter().fold(0f32, |a, &x| if x < a { x } else { a }),
    )
}

/// ggml's Q8_K: codes in [-127, 127], `d = max / -127` with `max` the value of largest magnitude (the
/// positive one of a tie).
#[inline(always)]
fn quantize_block_q8_k(x: &[f32; 256], q: &mut [i8; 256], sums: &mut [i16; 16]) -> f32 {
    let (hi, lo) = extremes(x);
    let max = if hi >= -lo { hi } else { lo };
    if max == 0.0 {
        return 0.0; // codes and sums are zero already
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

/// ggml's Q8_0: `d = max |x| / 127` (kept in half precision), codes rounded half away from zero.
#[cfg_attr(target_arch = "aarch64", allow(dead_code))]
#[inline(always)]
fn quantize_block_q8_0(x: &[f32; 32], q: &mut [i8; 32]) -> f32 {
    let (hi, lo) = extremes(x);
    let d = if hi >= -lo { hi } else { -lo } / 127.0;
    let id = if d != 0.0 { 1.0 / d } else { 0.0 };
    for (q, x) in q.iter_mut().zip(x) {
        // The largest float below 0.5 makes truncation round half away from zero exactly.
        let t = x * id;
        *q = (t + 0.499_999_97_f32.copysign(t)) as i32 as i8;
    }
    half::f16::from_f32(d).to_f32()
}

/// Groups that the kernel of this format computes at once. Speed only. A single last group goes to the kernel for one.
fn tile_groups(isa: Isa, kind: Kind) -> usize {
    match (isa, kind) {
        (Isa::Avx512, Kind::Q8 | Kind::Q4 | Kind::Q5 | Kind::Q6) => 2,
        _ => 1,
    }
}

/// Rows that the kernel for `groups` groups of this format computes at once. Speed only.
fn tile_rows(isa: Isa, kind: Kind, groups: usize) -> usize {
    match (isa, kind, groups) {
        (Isa::NeonDot, Kind::Q8, _) => 6,
        (Isa::NeonI8mm, _, _) => 8,
        (Isa::Avx512, _, 2) => 8,
        _ => 4,
    }
}

/// Rows `r..r + rows` of the activations against `groups`: row `i`, column `c` goes to `out[i][c]`.
#[inline]
fn tile(
    isa: Isa,
    w: &Packed,
    groups: Range<usize>,
    x: &Acts,
    r: usize,
    rows: usize,
    out: &mut Tile,
) {
    // The kernels would take any other number for one row.
    assert!((1..=tile_rows(isa, w.kind, groups.len())).contains(&rows));
    if isa == Isa::Scalar {
        return tile_ref(w, groups, x, r, rows, out);
    }
    assert!((1..=tile_groups(isa, w.kind)).contains(&groups.len()));
    let g = groups.start;
    match isa {
        // SAFETY (all arms): `isa` comes from `Isa::supported`, so this CPU has the features.
        #[cfg(target_arch = "aarch64")]
        Isa::NeonDot => unsafe { neon::tile(w, g, x, r, rows, out) },
        #[cfg(target_arch = "aarch64")]
        Isa::NeonI8mm => unsafe { i8mm::tile(w, g, x, r, rows, out) },
        #[cfg(target_arch = "x86_64")]
        Isa::Avx2 => unsafe { avx2::tile(w, g, x, r, rows, out) },
        #[cfg(target_arch = "x86_64")]
        Isa::AvxVnni => unsafe { avx2::tile_avxvnni(w, g, x, r, rows, out) },
        #[cfg(target_arch = "x86_64")]
        Isa::Avx512 if groups.len() == 2 => unsafe { avx512::tile(w, g, x, r, rows, out) },
        #[cfg(target_arch = "x86_64")]
        Isa::Avx512Vnni | Isa::Avx512 => unsafe { avx2::tile_avx512vnni(w, g, x, r, rows, out) },
        _ => tile_ref(w, groups, x, r, rows, out),
    }
}

type Tile = [[f32; COLS * GROUPS]; ROWS];

/// The slices of group `g` and of rows `r..r + M` that a tile reads. Taking them up front is the
/// bounds check for the unchecked reads in the SIMD kernels.
struct View<'a, const M: usize> {
    d: &'a [[f32; COLS]],
    dmin: &'a [[f32; COLS]],
    scales: &'a [[i8; COLS]],
    mins: &'a [[u8; COLS]],
    q: &'a [[u8; 32]],
    xq: [&'a [i8]; M],
    xd: [&'a [f32]; M],
    xs: [&'a [i16]; M],
}

impl<'a, const M: usize> View<'a, M> {
    #[inline(always)]
    fn new(w: &'a Packed, g: usize, x: &'a Acts, r: usize) -> Self {
        let (kind, kb) = (w.kind, w.k / w.kind.block());
        let (a, b) = (g * kb, (g + 1) * kb);
        let (subs, lines) = (kind.subs(), kind.lines());
        let row = |i: usize, n: usize| (r + i) * n..(r + i + 1) * n;
        let k_quant = kind != Kind::Q8;
        View {
            d: &w.d[a..b],
            dmin: if kind.has_mins() { &w.dmin[a..b] } else { &[] },
            scales: if k_quant {
                &w.scales[a * subs..b * subs]
            } else {
                &[]
            },
            mins: if kind.has_mins() {
                &w.mins[a * subs..b * subs]
            } else {
                &[]
            },
            q: &w.q[a * lines..b * lines],
            xq: std::array::from_fn(|i| &x.q[row(i, w.k)]),
            xd: std::array::from_fn(|i| &x.d[row(i, kb)]),
            xs: std::array::from_fn(|i| match x.sums.is_empty() {
                true => &[][..],
                false => &x.sums[row(i, w.k / summed(kind))],
            }),
        }
    }
}

/// `run::<rows, KIND>` for run-time `rows` and `kind`.
#[allow(unused_macros)]
macro_rules! by_shape {
    ($kind:expr, $rows:expr, $run:ident, $args:tt) => {
        match ($kind, $rows) {
            (Kind::Q4, 4) => $run::<4, 0>$args,
            (Kind::Q4, 3) => $run::<3, 0>$args,
            (Kind::Q4, 2) => $run::<2, 0>$args,
            (Kind::Q4, _) => $run::<1, 0>$args,
            (Kind::Q5, 4) => $run::<4, 1>$args,
            (Kind::Q5, 3) => $run::<3, 1>$args,
            (Kind::Q5, 2) => $run::<2, 1>$args,
            (Kind::Q5, _) => $run::<1, 1>$args,
            (Kind::Q6, 4) => $run::<4, 2>$args,
            (Kind::Q6, 3) => $run::<3, 2>$args,
            (Kind::Q6, 2) => $run::<2, 2>$args,
            (Kind::Q6, _) => $run::<1, 2>$args,
            (Kind::Q8, 4) => $run::<4, 3>$args,
            (Kind::Q8, 3) => $run::<3, 3>$args,
            (Kind::Q8, 2) => $run::<2, 3>$args,
            (Kind::Q8, _) => $run::<1, 3>$args,
        }
    };
}
#[allow(dead_code)] // unused without a SIMD kernel
const KINDS: [Kind; 4] = [Kind::Q4, Kind::Q5, Kind::Q6, Kind::Q8];

/// The final float step of a block; the only rounding in the kernel.
#[inline(always)]
fn add_block(y: f32, dw: f32, dmin: f32, dx: f32, i: i32, j: i32) -> f32 {
    y + dw * dx * i as f32 - dmin * dx * j as f32
}

/// Portable definition of [`tile`].
fn tile_ref(w: &Packed, groups: Range<usize>, x: &Acts, r: usize, rows: usize, out: &mut Tile) {
    let (block, subs, lines) = (w.kind.block(), w.kind.subs(), w.kind.lines());
    let cells = out.iter_mut().zip(r..r + rows).flat_map(|(out, r)| {
        let out = out.as_chunks_mut::<COLS>().0;
        groups.clone().zip(out).map(move |(g, out)| (r, g, out))
    });
    for (r, g, out) in cells {
        let v = View::<1>::new(w, g, x, r);
        *out = [0.0; COLS];
        for b in 0..w.k / block {
            for (c, y) in out.iter_mut().enumerate() {
                let (mut i, mut j) = (0i32, 0i32);
                for s in 0..subs {
                    let len = block / subs;
                    let mut dot = 0i32;
                    for e in s * len..(s + 1) * len {
                        let code = v.q[b * lines + e * lines / block][c * 4 + e % 4];
                        let code = match w.kind {
                            Kind::Q4 => (code >> (4 * (e / 4 % 2)) & 15) as i32,
                            Kind::Q8 => code as i8 as i32,
                            _ => code as i32,
                        };
                        dot += code * v.xq[0][b * block + e] as i32;
                    }
                    if w.kind == Kind::Q8 {
                        i = dot;
                        continue;
                    }
                    let sums = &v.xs[0][b * 16 + s * 16 / subs..b * 16 + (s + 1) * 16 / subs];
                    let sum: i32 = sums.iter().map(|&s| s as i32).sum();
                    if w.kind == Kind::Q6 {
                        dot -= 32 * sum;
                    } else {
                        j += v.mins[b * subs + s][c] as i32 * sum;
                    }
                    i += v.scales[b * subs + s][c] as i32 * dot;
                }
                let dmin = if w.kind.has_mins() { v.dmin[b][c] } else { 0.0 };
                *y = add_block(*y, v.d[b][c], dmin, v.xd[0][b], i, j);
            }
        }
    }
}

#[cfg(target_arch = "aarch64")]
mod neon {
    use super::{Acts, Kind, Packed, Tile, View, KINDS};
    use std::arch::aarch64::*;

    /// [`super::quantize_block_q8_0`]; the compiler does not vectorize that one well.
    #[inline(always)]
    pub fn quantize_block_q8_0(x: &[f32; 32], q: &mut [i8; 32]) -> f32 {
        // SAFETY: NEON is part of the aarch64 baseline; `x` and `q` hold 32 values.
        unsafe {
            let x: [float32x4_t; 8] = std::array::from_fn(|i| vld1q_f32(x.as_ptr().add(4 * i)));
            // Like the comparisons in `extremes`, "maximum number" passes over NaN.
            let m = x.map(|x| vabsq_f32(x));
            let m: [_; 4] = std::array::from_fn(|i| vmaxnmq_f32(m[i], m[i + 4]));
            let m = vmaxnmq_f32(vmaxnmq_f32(m[0], m[1]), vmaxnmq_f32(m[2], m[3]));
            let max = vmaxnmvq_f32(vmaxnmq_f32(m, vdupq_n_f32(0.0)));
            let d = max / 127.0;
            let id = if d != 0.0 { 1.0 / d } else { 0.0 };
            // Convert, rounding half away from zero.
            let i = x.map(|x| vcvtaq_s32_f32(vmulq_n_f32(x, id)));
            for h in 0..2 {
                let i = &i[4 * h..];
                let lo = vcombine_s16(vmovn_s32(i[0]), vmovn_s32(i[1]));
                let hi = vcombine_s16(vmovn_s32(i[2]), vmovn_s32(i[3]));
                vst1q_s8(
                    q.as_mut_ptr().add(16 * h),
                    vcombine_s8(vmovn_s16(lo), vmovn_s16(hi)),
                );
            }
            half::f16::from_f32(d).to_f32()
        }
    }

    /// See [`super::tile_ref`].
    #[target_feature(enable = "dotprod")]
    pub fn tile(w: &Packed, g: usize, x: &Acts, r: usize, rows: usize, out: &mut Tile) {
        match (w.kind, rows) {
            (Kind::Q8, 6) => run_q8::<6>(w, g, x, r, out),
            (Kind::Q8, 5) => run_q8::<5>(w, g, x, r, out),
            _ => by_shape!(w.kind, rows, run, (w, g, x, r, out)),
        }
    }

    /// [`run`] for Q8_0 and five or six rows. That many rows keep the multiply units busy with one register per sum, so no partial
    /// sums have to be added up.
    #[target_feature(enable = "dotprod")]
    fn run_q8<const M: usize>(w: &Packed, g: usize, x: &Acts, r: usize, out: &mut Tile) {
        let v = View::<M>::new(w, g, x, r);
        let mut y = [[0f32; 8]; M];
        for b in 0..w.k / 32 {
            let mut sum = [[vdupq_n_s32(0); 2]; M];
            for h in 0..2 {
                // SAFETY: `View` holds `k` activations per row and 8 lines of weights per block.
                let xv: [int8x16_t; M] = std::array::from_fn(|i| unsafe {
                    vld1q_s8(v.xq[i].as_ptr().add(b * 32 + h * 16))
                });
                macro_rules! four {
                    ($lane:literal) => {
                        // SAFETY: as above.
                        let (lo, hi) = unsafe {
                            let p = v.q.as_ptr().add(b * 8 + h * 4 + $lane) as *const i8;
                            (vld1q_s8(p), vld1q_s8(p.add(16)))
                        };
                        for i in 0..M {
                            sum[i][0] = vdotq_laneq_s32::<$lane>(sum[i][0], lo, xv[i]);
                            sum[i][1] = vdotq_laneq_s32::<$lane>(sum[i][1], hi, xv[i]);
                        }
                    };
                }
                four!(0);
                four!(1);
                four!(2);
                four!(3);
            }
            // SAFETY: `d` has 8 values per block, `xd` one per block and row, `y` 8 per row.
            unsafe {
                let d = v.d.as_ptr().add(b) as *const f32;
                let d = [vld1q_f32(d), vld1q_f32(d.add(4))];
                for i in 0..M {
                    let dx = *v.xd[i].as_ptr().add(b);
                    for h in 0..2 {
                        let y = y[i].as_mut_ptr().add(4 * h);
                        let t = vmulq_f32(vmulq_n_f32(d[h], dx), vcvtq_f32_s32(sum[i][h]));
                        vst1q_f32(y, vaddq_f32(vld1q_f32(y), t));
                    }
                }
            }
        }
        for (o, y) in out.iter_mut().zip(&y) {
            o[..8].copy_from_slice(y);
        }
    }

    /// A sub-block's dot products are summed in several registers to keep the multiply units busy;
    /// they are integers, so that changes nothing.
    #[target_feature(enable = "dotprod")]
    fn run<const M: usize, const KIND: usize>(
        w: &Packed,
        g: usize,
        x: &Acts,
        r: usize,
        out: &mut Tile,
    ) {
        let kind = const { KINDS[KIND] };
        let (block, subs, lines) =
            const { (KINDS[KIND].block(), KINDS[KIND].subs(), KINDS[KIND].lines()) };
        let parts = if M == 1 { 4 } else { 2 };
        let (zero, nib) = (vdupq_n_s32(0), vdupq_n_u8(15));
        let v = View::<M>::new(w, g, x, r);
        let mut y = [[vdupq_n_f32(0.0); 2]; M];
        // SAFETY (all blocks below): with `b` below the number of blocks, `s < subs` and
        // `l < lines / subs`, every pointer stays inside the slice of `v` it comes from.
        for b in 0..w.k / block {
            let mut isum = [[zero; 2]; M];
            let mut msum = [[zero; 2]; M];
            for s in 0..subs {
                let mut dot = [[[zero; 2]; 4]; M];
                let line0 = unsafe { v.q.as_ptr().add(b * lines + s * lines / subs) };
                let e0 = b * block + s * block / subs;
                for h in 0..block / subs / 16 {
                    let xv: [int8x16_t; M] = std::array::from_fn(|i| unsafe {
                        vld1q_s8(v.xq[i].as_ptr().add(e0 + h * 16))
                    });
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
                    if kind == Kind::Q4 {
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
                let sc = if kind == Kind::Q8 {
                    [zero; 2]
                } else {
                    let sc = unsafe {
                        vmovl_s8(vld1_s8(v.scales.as_ptr().add(b * subs + s) as *const i8))
                    };
                    [vmovl_s16(vget_low_s16(sc)), vmovl_high_s16(sc)]
                };
                for i in 0..M {
                    for h in 0..2 {
                        let mut t = vaddq_s32(dot[i][0][h], dot[i][1][h]);
                        if parts == 4 {
                            t = vaddq_s32(t, vaddq_s32(dot[i][2][h], dot[i][3][h]));
                        }
                        if kind == Kind::Q8 {
                            isum[i][h] = t;
                            continue;
                        }
                        if kind == Kind::Q6 {
                            let sum = unsafe { *v.xs[i].as_ptr().add(b * 16 + s) };
                            t = vsubq_s32(t, vdupq_n_s32(32 * sum as i32));
                        }
                        isum[i][h] = vmlaq_s32(isum[i][h], t, sc[h]);
                    }
                }
                if kind.has_mins() {
                    let mn = unsafe {
                        vmovl_u8(vld1_u8(v.mins.as_ptr().add(b * subs + s) as *const u8))
                    };
                    let mn = vreinterpretq_s16_u16(mn);
                    for i in 0..M {
                        let sum = unsafe {
                            let p = v.xs[i].as_ptr().add(b * 16 + 2 * s);
                            *p + *p.add(1)
                        };
                        msum[i][0] = vmlal_n_s16(msum[i][0], vget_low_s16(mn), sum);
                        msum[i][1] = vmlal_high_n_s16(msum[i][1], mn, sum);
                    }
                }
            }
            for i in 0..M {
                let dx = unsafe { vdupq_n_f32(*v.xd[i].as_ptr().add(b)) };
                for h in 0..2 {
                    let dw = unsafe { vld1q_f32((v.d.as_ptr().add(b) as *const f32).add(4 * h)) };
                    let t = vmulq_f32(vmulq_f32(dw, dx), vcvtq_f32_s32(isum[i][h]));
                    y[i][h] = vaddq_f32(y[i][h], t);
                    if kind.has_mins() {
                        let dm =
                            unsafe { vld1q_f32((v.dmin.as_ptr().add(b) as *const f32).add(4 * h)) };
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

#[cfg(target_arch = "x86_64")]
mod avx2 {
    use super::{Acts, Kind, Packed, Tile, View, KINDS};
    use std::arch::x86_64::*;

    #[target_feature(enable = "avx2,fma")]
    pub fn quantize(scheme: Kind, x: &[f32], q: &mut [i8], d: &mut [f32], sums: &mut [i16]) {
        super::quantize_blocks(scheme, x, q, d, sums)
    }

    /// The kernel for one instruction set. `$dot(acc, u, s)` adds the 4-way dot products of unsigned
    /// `u` and signed `s` to 32-bit lanes; without it they are summed in 16 bits as long as they fit.
    ///
    /// Q8_0 codes are signed. With `$dot`, `code ^ 0x80` is `code + 128` as an unsigned byte, so the sum is too large by
    /// `128 * sum(x)`, the same for every column. Without it, the 16-bit sums of such large factors would saturate; there the
    /// sign moves from the code to `x`.
    macro_rules! kernel {
        ($tile:ident, $run:ident, $features:literal, $vnni:literal, $dot:expr) => {
            /// See [`super::tile_ref`].
            #[target_feature(enable = $features)]
            pub fn $tile(w: &Packed, g: usize, x: &Acts, r: usize, rows: usize, out: &mut Tile) {
                by_shape!(w.kind, rows, $run, (w, g, x, r, out))
            }

            #[target_feature(enable = $features)]
            fn $run<const M: usize, const KIND: usize>(
                w: &Packed,
                g: usize,
                x: &Acts,
                r: usize,
                out: &mut Tile,
            ) {
                let kind = const { KINDS[KIND] };
                let (block, subs, lines) =
                    const { (KINDS[KIND].block(), KINDS[KIND].subs(), KINDS[KIND].lines()) };
                // 16-bit sums of `code * x` pairs stay below 2^15 for this many additions:
                // 2 * 127 * (15, 31, 63, 128) times (8, 4, 2, 1).
                let widen = const { [8, 4, 2, 1][KIND] };
                let (zero, ones, nib) = (
                    _mm256_setzero_si256(),
                    _mm256_set1_epi16(1),
                    _mm256_set1_epi8(15),
                );
                let shift = $vnni && kind == Kind::Q8;
                let v = View::<M>::new(w, g, x, r);
                assert!(!shift || v.xs.iter().all(|s| s.len() == w.k / block));
                let mut y = [_mm256_setzero_ps(); M];
                // SAFETY (all blocks below): with `b` below the number of blocks, `s < subs` and
                // `f < block / subs / 4`, every pointer stays inside the slice of `v` it comes from.
                for b in 0..w.k / block {
                    let mut isum = [zero; M];
                    let mut msum = [zero; M];
                    for s in 0..subs {
                        let (mut dot, mut dot16) = ([zero; M], [zero; M]);
                        let line0 = unsafe { v.q.as_ptr().add(b * lines + s * lines / subs) };
                        let e0 = b * block + s * block / subs;
                        for f in 0..block / subs / 4 {
                            let l = if kind == Kind::Q4 { f / 2 } else { f };
                            let mut codes =
                                unsafe { _mm256_loadu_si256(line0.add(l) as *const __m256i) };
                            if kind == Kind::Q4 {
                                if f % 2 == 1 {
                                    codes = _mm256_srli_epi16::<4>(codes);
                                }
                                codes = _mm256_and_si256(codes, nib);
                            }
                            let u = if shift {
                                _mm256_xor_si256(codes, _mm256_set1_epi8(-128))
                            } else if kind == Kind::Q8 {
                                _mm256_abs_epi8(codes)
                            } else {
                                codes
                            };
                            for i in 0..M {
                                let four = unsafe {
                                    (v.xq[i].as_ptr().add(e0 + 4 * f) as *const i32)
                                        .read_unaligned()
                                };
                                let mut xv = _mm256_set1_epi32(four);
                                if kind == Kind::Q8 && !shift {
                                    xv = _mm256_sign_epi8(xv, codes);
                                }
                                if $vnni {
                                    dot[i] = $dot(dot[i], u, xv);
                                } else {
                                    dot16[i] =
                                        _mm256_add_epi16(dot16[i], _mm256_maddubs_epi16(u, xv));
                                    if (f + 1) % widen == 0 {
                                        dot[i] = _mm256_add_epi32(
                                            dot[i],
                                            _mm256_madd_epi16(dot16[i], ones),
                                        );
                                        dot16[i] = zero;
                                    }
                                }
                            }
                        }
                        if kind == Kind::Q8 {
                            isum = dot;
                            if shift {
                                for i in 0..M {
                                    let sum = unsafe { *v.xs[i].as_ptr().add(b) };
                                    isum[i] = _mm256_sub_epi32(
                                        isum[i],
                                        _mm256_set1_epi32(128 * sum as i32),
                                    );
                                }
                            }
                            continue;
                        }
                        let eight = |p: *const u8| unsafe { _mm_loadl_epi64(p as *const __m128i) };
                        let sc = unsafe { v.scales.as_ptr().add(b * subs + s) } as *const u8;
                        let sc = _mm256_cvtepi8_epi32(eight(sc));
                        for i in 0..M {
                            if kind == Kind::Q6 {
                                let sum = unsafe { *v.xs[i].as_ptr().add(b * 16 + s) };
                                dot[i] =
                                    _mm256_sub_epi32(dot[i], _mm256_set1_epi32(32 * sum as i32));
                            }
                            isum[i] = _mm256_add_epi32(isum[i], _mm256_mullo_epi32(dot[i], sc));
                        }
                        if kind.has_mins() {
                            let mn = unsafe { v.mins.as_ptr().add(b * subs + s) } as *const u8;
                            let mn = _mm256_cvtepu8_epi32(eight(mn));
                            for i in 0..M {
                                let sum = unsafe {
                                    let p = v.xs[i].as_ptr().add(b * 16 + 2 * s);
                                    *p + *p.add(1)
                                };
                                // The upper half of each min is 0, so this is min * sum.
                                let t = _mm256_madd_epi16(mn, _mm256_set1_epi16(sum));
                                msum[i] = _mm256_add_epi32(msum[i], t);
                            }
                        }
                    }
                    let dw = unsafe { _mm256_loadu_ps(v.d.as_ptr().add(b) as *const f32) };
                    for i in 0..M {
                        let dx = unsafe { _mm256_set1_ps(*v.xd[i].as_ptr().add(b)) };
                        let t = _mm256_mul_ps(_mm256_mul_ps(dw, dx), _mm256_cvtepi32_ps(isum[i]));
                        y[i] = _mm256_add_ps(y[i], t);
                        if kind.has_mins() {
                            let dm =
                                unsafe { _mm256_loadu_ps(v.dmin.as_ptr().add(b) as *const f32) };
                            let t =
                                _mm256_mul_ps(_mm256_mul_ps(dm, dx), _mm256_cvtepi32_ps(msum[i]));
                            y[i] = _mm256_sub_ps(y[i], t);
                        }
                    }
                }
                for (o, y) in out.iter_mut().zip(&y) {
                    // SAFETY: `o` is 8 floats.
                    unsafe { _mm256_storeu_ps(o.as_mut_ptr(), *y) };
                }
            }
        };
    }
    kernel!(tile, run, "avx2,fma", false, |a, _, _| a);
    kernel!(
        tile_avxvnni,
        run_avxvnni,
        "avx2,fma,avxvnni",
        true,
        _mm256_dpbusd_avx_epi32
    );
    kernel!(
        tile_avx512vnni,
        run_avx512vnni,
        "avx2,fma,avx512vnni,avx512vl",
        true,
        _mm256_dpbusd_epi32
    );
}

/// Two activation rows against two columns per instruction (`smmla`: eight products per sum instead of four). It wants eight consecutive
/// inputs of a column side by side; zipping two lines of four gives that, so the packing stays the same. A single row goes to [`neon`].
#[cfg(target_arch = "aarch64")]
mod i8mm {
    use super::{neon, Acts, Kind, Packed, Tile, View, COLS, GROUPS, KINDS, ROWS};
    use std::arch::aarch64::*;

    /// `vmmlaq_s32`, which is not stable in this version of Rust: the products of the two rows of `a` and the two rows of `b`, eight
    /// values each, added to `[a0 b0, a0 b1, a1 b0, a1 b1]`.
    #[inline]
    #[target_feature(enable = "neon,i8mm")]
    fn smmla(mut sum: int32x4_t, a: int8x16_t, b: int8x16_t) -> int32x4_t {
        // SAFETY: the instruction only touches these registers, and the CPU has it by `target_feature`.
        unsafe {
            std::arch::asm!("smmla {s:v}.4s, {a:v}.16b, {b:v}.16b", s = inout(vreg) sum, a = in(vreg) a, b = in(vreg) b,
                options(pure, nomem, nostack, preserves_flags));
        }
        sum
    }

    /// See [`super::tile_ref`].
    #[target_feature(enable = "neon,dotprod,i8mm")]
    pub fn tile(w: &Packed, g: usize, x: &Acts, r: usize, rows: usize, out: &mut Tile) {
        if rows > 1 {
            by_shape!(w.kind, rows / 2, run, (w, g, x, r, out));
        }
        if rows % 2 == 1 {
            let mut last = [[0f32; COLS * GROUPS]; ROWS];
            neon::tile(w, g, x, r + rows - 1, 1, &mut last);
            out[rows - 1] = last[0];
        }
    }

    /// `P` pairs of rows: `r + i` with `r + P + i`.
    #[target_feature(enable = "neon,i8mm")]
    fn run<const P: usize, const KIND: usize>(
        w: &Packed,
        g: usize,
        x: &Acts,
        r: usize,
        out: &mut Tile,
    ) {
        let kind = const { KINDS[KIND] };
        let (block, subs, lines) =
            const { (KINDS[KIND].block(), KINDS[KIND].subs(), KINDS[KIND].lines()) };
        let (zero, nib) = (vdupq_n_s32(0), vdupq_n_u8(15));
        let v = [View::<P>::new(w, g, x, r), View::<P>::new(w, g, x, r + P)];
        let w = &v[0];
        // Indices: pair, row of the pair, half of the columns.
        let mut y = [[[vdupq_n_f32(0.0); 2]; 2]; P];
        // SAFETY (all blocks below): with `b` below the number of blocks, `s < subs` and `h < block / subs / 8`, every pointer stays
        // inside the slice of a `View` it comes from.
        for b in 0..w.d.len() {
            let mut isum = [[[zero; 2]; 2]; P];
            let mut msum = [[[zero; 2]; 2]; P];
            for s in 0..subs {
                let mut dot = [[zero; 4]; P];
                let line0 = unsafe { w.q.as_ptr().add(b * lines + s * lines / subs) };
                let e0 = b * block + s * block / subs;
                for h in 0..block / subs / 8 {
                    let line = |l: usize| unsafe {
                        let p = line0.add(l) as *const u8;
                        [vld1q_u8(p), vld1q_u8(p.add(16))]
                    };
                    let (a, b) = if kind == Kind::Q4 {
                        let l = line(h);
                        (l.map(|l| vandq_u8(l, nib)), l.map(|l| vshrq_n_u8::<4>(l)))
                    } else {
                        (line(2 * h), line(2 * h + 1))
                    };
                    let (a, b) = (
                        a.map(|a| vreinterpretq_s32_u8(a)),
                        b.map(|b| vreinterpretq_s32_u8(b)),
                    );
                    let cols = [
                        vzip1q_s32(a[0], b[0]),
                        vzip2q_s32(a[0], b[0]),
                        vzip1q_s32(a[1], b[1]),
                        vzip2q_s32(a[1], b[1]),
                    ]
                    .map(|c| vreinterpretq_s8_s32(c));
                    for i in 0..P {
                        let [x0, x1] = [0, 1].map(|q: usize| unsafe {
                            vld1_s8(v[q].xq[i].as_ptr().add(e0 + 8 * h))
                        });
                        let x = vcombine_s8(x0, x1);
                        for c in 0..4 {
                            dot[i][c] = smmla(dot[i][c], x, cols[c]);
                        }
                    }
                }
                let sc = if kind == Kind::Q8 {
                    [zero; 2]
                } else {
                    let sc = unsafe {
                        vmovl_s8(vld1_s8(w.scales.as_ptr().add(b * subs + s) as *const i8))
                    };
                    [vmovl_s16(vget_low_s16(sc)), vmovl_high_s16(sc)]
                };
                for i in 0..P {
                    let d = dot[i].map(|d| vreinterpretq_s64_s32(d));
                    let t = [
                        [vzip1q_s64(d[0], d[1]), vzip1q_s64(d[2], d[3])],
                        [vzip2q_s64(d[0], d[1]), vzip2q_s64(d[2], d[3])],
                    ];
                    for q in 0..2 {
                        for h in 0..2 {
                            let mut t = vreinterpretq_s32_s64(t[q][h]);
                            if kind == Kind::Q8 {
                                isum[i][q][h] = t;
                                continue;
                            }
                            if kind == Kind::Q6 {
                                let sum = unsafe { *v[q].xs[i].as_ptr().add(b * 16 + s) };
                                t = vsubq_s32(t, vdupq_n_s32(32 * sum as i32));
                            }
                            isum[i][q][h] = vmlaq_s32(isum[i][q][h], t, sc[h]);
                        }
                    }
                }
                if kind.has_mins() {
                    let mn = unsafe {
                        vmovl_u8(vld1_u8(w.mins.as_ptr().add(b * subs + s) as *const u8))
                    };
                    let mn = vreinterpretq_s16_u16(mn);
                    for i in 0..P {
                        for q in 0..2 {
                            let sum = unsafe {
                                let p = v[q].xs[i].as_ptr().add(b * 16 + 2 * s);
                                *p + *p.add(1)
                            };
                            let m = &mut msum[i][q];
                            m[0] = vmlal_n_s16(m[0], vget_low_s16(mn), sum);
                            m[1] = vmlal_high_n_s16(m[1], mn, sum);
                        }
                    }
                }
            }
            for i in 0..P {
                for q in 0..2 {
                    let dx = unsafe { vdupq_n_f32(*v[q].xd[i].as_ptr().add(b)) };
                    for h in 0..2 {
                        let y = &mut y[i][q][h];
                        let dw =
                            unsafe { vld1q_f32((w.d.as_ptr().add(b) as *const f32).add(4 * h)) };
                        let t = vmulq_f32(vmulq_f32(dw, dx), vcvtq_f32_s32(isum[i][q][h]));
                        *y = vaddq_f32(*y, t);
                        if kind.has_mins() {
                            let dm = unsafe {
                                vld1q_f32((w.dmin.as_ptr().add(b) as *const f32).add(4 * h))
                            };
                            let t = vmulq_f32(vmulq_f32(dm, dx), vcvtq_f32_s32(msum[i][q][h]));
                            *y = vsubq_f32(*y, t);
                        }
                    }
                }
            }
        }
        for i in 0..P {
            for q in 0..2 {
                let o = out[q * P + i].as_mut_ptr();
                // SAFETY: a row of `out` is at least 8 floats.
                unsafe {
                    vst1q_f32(o, y[i][q][0]);
                    vst1q_f32(o.add(4), y[i][q][1]);
                }
            }
        }
    }
}

/// Two groups at once in 512-bit registers: the lines of neighbouring groups side by side, so the packing is the same as for the
/// other kernels. Up to eight rows share each loaded line. See [`avx2`] for `code ^ 0x80`.
#[cfg(target_arch = "x86_64")]
mod avx512 {
    use super::{Acts, Kind, Packed, Tile, View, KINDS};
    use std::arch::x86_64::*;

    /// See [`super::tile_ref`]; for groups `g` and `g + 1`.
    #[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
    pub fn tile(w: &Packed, g: usize, x: &Acts, r: usize, rows: usize, out: &mut Tile) {
        macro_rules! by_rows {
            ($kind:literal) => {
                match rows {
                    8 => run::<8, $kind>(w, g, x, r, out),
                    7 => run::<7, $kind>(w, g, x, r, out),
                    6 => run::<6, $kind>(w, g, x, r, out),
                    5 => run::<5, $kind>(w, g, x, r, out),
                    4 => run::<4, $kind>(w, g, x, r, out),
                    3 => run::<3, $kind>(w, g, x, r, out),
                    2 => run::<2, $kind>(w, g, x, r, out),
                    _ => run::<1, $kind>(w, g, x, r, out),
                }
            };
        }
        match w.kind {
            Kind::Q4 => by_rows!(0),
            Kind::Q5 => by_rows!(1),
            Kind::Q6 => by_rows!(2),
            Kind::Q8 => by_rows!(3),
        }
    }

    /// The 32 bytes at `a`, then those at `b`.
    ///
    /// # Safety
    /// Both are readable.
    #[inline]
    #[target_feature(enable = "avx512f")]
    unsafe fn pair(a: *const __m256i, b: *const __m256i) -> __m512i {
        // SAFETY: by the caller.
        unsafe {
            let a = _mm512_castsi256_si512(_mm256_loadu_si256(a));
            _mm512_inserti64x4::<1>(a, _mm256_loadu_si256(b))
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
    fn run<const M: usize, const KIND: usize>(
        w: &Packed,
        g: usize,
        x: &Acts,
        r: usize,
        out: &mut Tile,
    ) {
        let kind = const { KINDS[KIND] };
        let (block, subs, lines) =
            const { (KINDS[KIND].block(), KINDS[KIND].subs(), KINDS[KIND].lines()) };
        let kb = w.k / block;
        let (v, next) = (View::<M>::new(w, g, x, r), View::<1>::new(w, g + 1, x, r));
        assert!(kind != Kind::Q8 || v.xs.iter().all(|s| s.len() == kb));
        let (zero, nib) = (_mm512_setzero_si512(), _mm512_set1_epi8(15));
        let mut y = [_mm512_setzero_ps(); M];
        // SAFETY (all blocks below): with `b < kb`, `s < subs` and `f < block / subs / 4`, every pointer stays inside the slice of
        // `v` or `next` it comes from.
        for b in 0..kb {
            let (mut isum, mut msum) = ([zero; M], [zero; M]);
            for s in 0..subs {
                let mut dot = [zero; M];
                let (line0, e0) = (b * lines + s * lines / subs, b * block + s * block / subs);
                for f in 0..block / subs / 4 {
                    let l = line0 + if kind == Kind::Q4 { f / 2 } else { f };
                    let mut codes =
                        unsafe { pair(v.q.as_ptr().add(l).cast(), next.q.as_ptr().add(l).cast()) };
                    if kind == Kind::Q4 {
                        if f % 2 == 1 {
                            codes = _mm512_srli_epi16::<4>(codes);
                        }
                        codes = _mm512_and_si512(codes, nib);
                    }
                    if kind == Kind::Q8 {
                        codes = _mm512_xor_si512(codes, _mm512_set1_epi8(-128));
                    }
                    for i in 0..M {
                        let four = unsafe {
                            (v.xq[i].as_ptr().add(e0 + 4 * f) as *const i32).read_unaligned()
                        };
                        dot[i] = _mm512_dpbusd_epi32(dot[i], codes, _mm512_set1_epi32(four));
                    }
                }
                if kind == Kind::Q8 {
                    for i in 0..M {
                        let sum = unsafe { *v.xs[i].as_ptr().add(b) };
                        isum[i] = _mm512_sub_epi32(dot[i], _mm512_set1_epi32(128 * sum as i32));
                    }
                    continue;
                }
                let j = b * subs + s;
                let sixteen = |a: *const [i8; 8], b: *const [i8; 8]| unsafe {
                    _mm_unpacklo_epi64(_mm_loadl_epi64(a.cast()), _mm_loadl_epi64(b.cast()))
                };
                let sc = unsafe { sixteen(v.scales.as_ptr().add(j), next.scales.as_ptr().add(j)) };
                let sc = _mm512_cvtepi8_epi32(sc);
                for i in 0..M {
                    if kind == Kind::Q6 {
                        let sum = unsafe { *v.xs[i].as_ptr().add(b * 16 + s) };
                        dot[i] = _mm512_sub_epi32(dot[i], _mm512_set1_epi32(32 * sum as i32));
                    }
                    isum[i] = _mm512_add_epi32(isum[i], _mm512_mullo_epi32(dot[i], sc));
                }
                if kind.has_mins() {
                    let mn = unsafe {
                        sixteen(
                            v.mins.as_ptr().add(j).cast(),
                            next.mins.as_ptr().add(j).cast(),
                        )
                    };
                    let mn = _mm512_cvtepu8_epi32(mn);
                    for i in 0..M {
                        let sum = unsafe {
                            let p = v.xs[i].as_ptr().add(b * 16 + 2 * s);
                            *p + *p.add(1)
                        };
                        // The upper half of each min is 0, so this is min * sum.
                        let t = _mm512_madd_epi16(mn, _mm512_set1_epi16(sum));
                        msum[i] = _mm512_add_epi32(msum[i], t);
                    }
                }
            }
            let floats = |a: *const [f32; 8], b: *const [f32; 8]| unsafe {
                _mm512_castsi512_ps(pair(a.cast(), b.cast()))
            };
            let dw = unsafe { floats(v.d.as_ptr().add(b), next.d.as_ptr().add(b)) };
            for i in 0..M {
                let dx = unsafe { _mm512_set1_ps(*v.xd[i].as_ptr().add(b)) };
                let t = _mm512_mul_ps(_mm512_mul_ps(dw, dx), _mm512_cvtepi32_ps(isum[i]));
                y[i] = _mm512_add_ps(y[i], t);
                if kind.has_mins() {
                    let dm = unsafe { floats(v.dmin.as_ptr().add(b), next.dmin.as_ptr().add(b)) };
                    let t = _mm512_mul_ps(_mm512_mul_ps(dm, dx), _mm512_cvtepi32_ps(msum[i]));
                    y[i] = _mm512_sub_ps(y[i], t);
                }
            }
        }
        for (o, y) in out.iter_mut().zip(&y) {
            // SAFETY: `o` is 16 floats.
            unsafe { _mm512_storeu_ps(o.as_mut_ptr(), *y) };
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

    const TYPES: [GgmlDType; 4] = [
        GgmlDType::Q4K,
        GgmlDType::Q5K,
        GgmlDType::Q6K,
        GgmlDType::Q8_0,
    ];

    /// The kernel computes `quantized x * dequantized W`, against f64, for full and partial tiles.
    #[test]
    fn matches_the_dequantized_weights() {
        for t in TYPES {
            for (m, n, k) in [(1, 8, 256), (3, 13, 512), (21, 70, 768)] {
                let (p, w) = packed(t, n, k);
                let x = noise(5, m * k);
                let a = quantize(&x, p.kind);
                let y = p.matmul(&x);
                for i in 0..m {
                    for j in 0..n {
                        let (mut want, mut size) = (0f64, 0f64);
                        for e in 0..k {
                            let xq =
                                a.q[i * k + e] as f64 * a.d[(i * k + e) / p.kind.block()] as f64;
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
        for t in TYPES {
            let (p, w) = packed(t, 11, 512);
            let mut row = vec![0f32; 512];
            for j in 0..11 {
                p.row(j, &mut row);
                assert_eq!(row, w[j * 512..(j + 1) * 512], "{t:?} row {j}");
            }
        }
    }

    /// Every value and scale of the vectorized Q8_0 quantizer equals the portable definition's, also for the values that lie
    /// halfway between two codes.
    #[test]
    fn quantizer_equals_the_definition_bit_for_bit() {
        let mut blocks: Vec<[f32; 32]> = noise(4, 32 * 4000).as_chunks::<32>().0.to_vec();
        for i in 0..4000 {
            // d = 1, or next to it: codes are the values themselves.
            let near = f32::from_bits((i as f32 / 16.0).to_bits() + i % 5);
            let mut x = [near, -near, 0.5, -0.5, 1.5, 2.5, 126.5, -126.5].repeat(4);
            x[31] = if i % 2 == 0 { 127.0 } else { -127.0 };
            blocks.push(std::array::from_fn(|j| x[j].clamp(-127.0, 127.0)));
        }
        blocks.push([0.0; 32]);
        blocks.push([1e-42; 32]);
        for x in &blocks {
            let (mut a, mut b, mut d) = ([0i8; 32], [0i8; 32], [0f32]);
            let want = quantize_block_q8_0(x, &mut a);
            quantize_blocks(Kind::Q8, x, &mut b, &mut d, &mut []);
            assert_eq!((want.to_bits(), a), (d[0].to_bits(), b), "{x:?}");
        }
    }

    /// The SIMD tile equals the portable definition for every kind and every number of rows and groups.
    #[test]
    fn simd_tiles_equal_the_definition_bit_for_bit() {
        eprintln!("instruction sets: {:?}", Isa::supported());
        for t in TYPES {
            let (p, _) = packed(t, 24, 1024);
            let a = quantize(&noise(9, 11 * 1024), p.kind);
            for isa in Isa::supported() {
                for groups in [0..1, 1..2, 2..3, 0..2, 1..3] {
                    if groups.len() > tile_groups(isa, p.kind) {
                        continue;
                    }
                    for rows in 1..=tile_rows(isa, p.kind, groups.len()) {
                        assert_equals_definition(isa, &p, groups.clone(), &a, 11 - rows, rows);
                    }
                }
            }
        }
    }

    fn assert_equals_definition(
        isa: Isa,
        p: &Packed,
        groups: Range<usize>,
        a: &Acts,
        r: usize,
        rows: usize,
    ) {
        let bits = |t: &Tile| -> Vec<u32> {
            let cols = groups.len() * COLS;
            t[..rows]
                .iter()
                .flat_map(|r| r[..cols].iter().map(|x| x.to_bits()))
                .collect()
        };
        // What a kernel fails to write shows up as NaN.
        let (mut want, mut got) = (
            [[f32::NAN; COLS * GROUPS]; ROWS],
            [[f32::NAN; COLS * GROUPS]; ROWS],
        );
        tile_ref(p, groups.clone(), a, r, rows, &mut want);
        tile(isa, p, groups.clone(), a, r, rows, &mut got);
        assert_eq!(
            bits(&got),
            bits(&want),
            "{:?} {isa:?} groups {groups:?} rows {rows}",
            p.dtype()
        );
    }

    /// All tiles together: every number of rows and an odd last group land in their places, also when they are added.
    #[test]
    fn products_put_every_tile_in_its_place() {
        for t in TYPES {
            for n in [8, 70, 77] {
                let (p, _) = packed(t, n, 512);
                for m in [1, 5, 23, 24, 25, 33, 49] {
                    let x = noise(2, m * 512);
                    let a = quantize(&x, p.kind);
                    let mut want = vec![0f32; m * n];
                    for (r, g) in (0..m).flat_map(|r| (0..n.div_ceil(COLS)).map(move |g| (r, g))) {
                        let mut t = [[0f32; COLS * GROUPS]; ROWS];
                        tile_ref(&p, g..g + 1, &a, r, 1, &mut t);
                        let to = g * COLS..n.min((g + 1) * COLS);
                        want[r * n..][to.clone()].copy_from_slice(&t[0][..to.len()]);
                    }
                    let same = |a: &[f32], b: &[f32]| {
                        a.iter().zip(b).all(|(a, b)| a.to_bits() == b.to_bits())
                    };
                    assert!(same(&p.matmul(&x), &want), "{t:?} {m} x {n}");
                    let mut y = vec![0.25f32; m * n];
                    Packed::products(&[&p], m, Input::Values(&x), &mut [&mut y], true);
                    want.iter_mut().for_each(|w| *w += 0.25);
                    assert!(same(&y, &want), "{t:?} {m} x {n}, added");
                }
            }
        }
    }

    /// The largest codes, scales and mins everywhere: no intermediate sum may overflow.
    #[test]
    fn extreme_values_do_not_overflow() {
        for (t, bytes) in TYPES.into_iter().zip([144, 176, 210, 34]) {
            for fill in [0xffu8, 0x7f, 0x80, 0x81] {
                let n = COLS * GROUPS;
                let mut data = vec![fill; n * 256 / t.block_size() * bytes];
                // d (and dmin) = 1.0 in half precision, so that the result is finite.
                for b in data.chunks_exact_mut(bytes) {
                    let at = if t == GgmlDType::Q6K { 208 } else { 0 };
                    b[at..at + 2].copy_from_slice(&[0x00, 0x3c]);
                    if bytes == 144 || bytes == 176 {
                        b[2..4].copy_from_slice(&[0x00, 0x3c]);
                    }
                }
                let q = candle_core::quantized::ggml_file::qtensor_from_ggml(
                    t,
                    &data,
                    vec![n, 256],
                    &Device::Cpu,
                )
                .unwrap();
                let w: Vec<f32> = q
                    .dequantize(&Device::Cpu)
                    .unwrap()
                    .flatten_all()
                    .unwrap()
                    .to_vec1()
                    .unwrap();
                let p = Packed::new(&q).unwrap().unwrap();
                for x in [1f32, -1.0] {
                    let want: f64 = w[..256].iter().map(|&w| w as f64 * x as f64).sum();
                    let size: f64 = w[..256].iter().map(|&w| w.abs() as f64).sum();
                    let a = quantize(&[x; 256 * ROWS], p.kind);
                    for isa in Isa::supported() {
                        for groups in 1..=tile_groups(isa, p.kind) {
                            for rows in 1..=tile_rows(isa, p.kind, groups) {
                                assert_equals_definition(isa, &p, 0..groups, &a, 0, rows);
                            }
                            let mut got = [[0f32; COLS * GROUPS]; ROWS];
                            tile(isa, &p, 0..groups, &a, 0, 1, &mut got);
                            // Half precision of the activation scale (1/127) leaves up to 2^-11.
                            for &y in &got[0][..groups * COLS] {
                                let e = (y as f64 - want).abs();
                                assert!(
                                    e <= 5e-4 * size,
                                    "{t:?} {isa:?} {fill:x} {x}: {y} vs {want}"
                                );
                            }
                        }
                    }
                }
            }
        }
    }

    /// Where Candle runs its Q8_0 scheme, Q8_0 products are the same bits as Candle's.
    #[cfg(target_arch = "aarch64")]
    #[test]
    fn q8_0_equals_candle_bit_for_bit() {
        use candle_core::Module;
        let (n, k, m) = (72, 960, 9);
        let w = Tensor::from_vec(noise(3, n * k), (n, k), &Device::Cpu).unwrap();
        let q = || QTensor::quantize(&w, GgmlDType::Q8_0).unwrap();
        let candle = candle_core::quantized::QMatMul::from_qtensor(q()).unwrap();
        let mut x = noise(5, m * k);
        x[100..200].fill(0.0);
        let want = candle.forward(&Tensor::from_vec(x.clone(), (m, k), &Device::Cpu).unwrap());
        let want: Vec<f32> = want.unwrap().flatten_all().unwrap().to_vec1().unwrap();
        let got = Packed::new(&q()).unwrap().unwrap().matmul(&x);
        assert!(got
            .iter()
            .zip(&want)
            .all(|(a, b)| a.to_bits() == b.to_bits()));
    }
}
