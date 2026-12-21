//! How hidden states travel between nodes: in even steps, 1/22 of a row's median value each (about 1/32 of its standard
//! deviation), a byte a value, Huffman-coded by zstd: 7.5 bits a value on Qwen3.8's states, where llama.cpp has f32. The few
//! values over 127 steps go as bf16. Or exactly, as they are. The bytes: the coded part's size (u32), each row's step (f32), the
//! values over 127 steps, the coded part.
use anyhow::{ensure, Context};
use zstd::zstd_safe::{CParameter, ParamSwitch};

/// Steps to a row's median value. Through 32 nodes Qwen3.8's likeliest token changes for 0.46% of the tokens: for 0.37% with
/// twice as many, 0.69% with half as many, 0.33% with bf16, 0.71% with 8-bit weights
const STEPS: f32 = 22.0;
/// The byte of a value over 127 steps
const FAR: u8 = 0x80;

/// to nearest even, as ggml_fp32_to_bf16
fn bf16(x: f32) -> u16 {
    let b = x.to_bits();
    if b & 0x7fff_ffff > 0x7f80_0000 {
        return ((b >> 16) | 64) as u16; // NaN stays a (quiet) NaN
    }
    (b.wrapping_add(0x7fff + ((b >> 16) & 1)) >> 16) as u16
}

fn f32s(b: &[u8]) -> Vec<f32> {
    b.chunks_exact(4).map(|x| f32::from_le_bytes(x.try_into().unwrap())).collect()
}

/// One thread's zstd contexts, for rows of `width` values
pub struct Coder {
    width: usize,
    c: zstd::bulk::Compressor<'static>,
    d: zstd::bulk::Decompressor<'static>,
}

impl Coder {
    pub fn new(width: usize) -> anyhow::Result<Self> {
        let mut c = zstd::bulk::Compressor::new(-100)?; // hardly a match searched
        c.set_parameter(CParameter::LiteralCompressionMode(ParamSwitch::Enable))?;
        Ok(Coder { width, c, d: zstd::bulk::Decompressor::new()? })
    }

    pub fn encode(&mut self, rows: &[f32], exact: bool) -> Vec<u8> {
        if exact {
            return rows.iter().flat_map(|x| x.to_le_bytes()).collect();
        }
        let (mut out, mut far, mut steps) = (vec![0u8; 4], vec![], Vec::with_capacity(rows.len()));
        for row in rows.chunks_exact(self.width) {
            let mut size: Vec<f32> = row.iter().step_by(4).map(|x| x.abs()).collect(); // a quarter tells the median
            let mid = size.len() / 2;
            let step = *size.select_nth_unstable_by(mid, f32::total_cmp).1 / STEPS;
            out.extend(step.to_le_bytes());
            let at = steps.len();
            steps.extend(row.iter().map(|x| {
                let q = x / step;
                // the sum's last byte is q's nearest integer (a cast would take 5 times as long); FAR if it's NaN
                if q.abs() < 127.5 { (q + 12582912.0).to_bits() as u8 } else { FAR }
            }));
            far.extend(row.iter().zip(&steps[at..]).filter(|x| *x.1 == FAR).flat_map(|x| bf16(*x.0).to_le_bytes()));
        }
        let z = self.c.compress(&steps).ok().filter(|z| z.len() < steps.len());
        let coded = z.as_deref().unwrap_or(&steps);
        out[..4].copy_from_slice(&(coded.len() as u32).to_le_bytes());
        [&out[..], &far, coded].concat()
    }

    /// the n rows encode made b of
    pub fn decode(&mut self, b: &[u8], n: usize, exact: bool) -> anyhow::Result<Vec<f32>> {
        let len = n * self.width;
        if exact {
            ensure!(b.len() == 4 * len, "{} bytes for {len} exact values", b.len());
            return Ok(f32s(b));
        }
        let (head, rest) = b.split_at_checked(4 + 4 * n).context("a short payload")?;
        let coded = u32::from_le_bytes(head[..4].try_into()?) as usize;
        let (far, coded) = rest.split_at_checked(rest.len().wrapping_sub(coded)).context("a payload of the wrong size")?;
        let steps = if coded.len() == len { coded.to_vec() } else { self.d.decompress(coded, len)? };
        ensure!(steps.len() == len, "{} steps for {len} values", steps.len());
        let (mut far, mut out) = (far.chunks_exact(2), Vec::with_capacity(len));
        for (row, step) in steps.chunks_exact(self.width).zip(f32s(&head[4..])) {
            let at = out.len();
            out.extend(row.iter().map(|&q| q as i8 as f32 * step));
            for (x, _) in out[at..].iter_mut().zip(row).filter(|x| *x.1 == FAR) {
                let b = far.next().context("a value over 127 steps is missing")?;
                *x = f32::from_bits((u16::from_le_bytes([b[0], b[1]]) as u32) << 16);
            }
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trips() {
        let mut c = Coder::new(1024).unwrap();
        let mut v: Vec<f32> = (0..20480).map(|i| ((i as f32) * 0.37).sin() * (1.0 + (i / 1024) as f32)).collect();
        (v[5], v[6], v[7], v[8]) = (1e5, f32::NEG_INFINITY, f32::NAN, -0.0);
        let b = c.encode(&v, true);
        assert!(v.iter().zip(c.decode(&b, 20, true).unwrap()).all(|(x, y)| x.to_bits() == y.to_bits()));
        let b = c.encode(&v, false);
        assert!(b.len() < v.len());
        let got = c.decode(&b, 20, false).unwrap();
        for (i, (&x, &y)) in v.iter().zip(&got).enumerate() {
            let step = 0.72 * (1 + i / 1024) as f32 / STEPS; // a sine's median is 0.707 of its height
            assert!(match i { 5 => (x - y).abs() < x / 256.0, 6 => x == y, 7 => y.is_nan(), _ => (x - y).abs() <= step / 2.0 }, "{i}: {x} {y}");
        }
        assert!(c.decode(&b[..b.len() - 1], 20, false).is_err() && c.decode(&b, 19, false).is_err());
        let zeros = c.encode(&[0.0; 1024], false); // no median to count steps of
        assert_eq!(c.decode(&zeros, 1, false).unwrap(), [0.0; 1024]);
    }

    #[test]
    fn bf16_rounds_to_nearest_even() {
        assert_eq!(bf16(1.0), 0x3f80);
        assert_eq!(bf16(f32::from_bits(0x3f80_8000)), 0x3f80); // a tie: to even
        assert_eq!(bf16(f32::from_bits(0x3f81_8000)), 0x3f82);
        assert_eq!(bf16(f32::from_bits(0x3f80_8001)), 0x3f81);
        assert_eq!(bf16(f32::MAX), 0x7f80); // rounds up to infinity
    }
}
