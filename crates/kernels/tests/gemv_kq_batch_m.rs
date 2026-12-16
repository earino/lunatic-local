//! GPU-vs-CPU parity for `gemv_kq` (`pipe_kq_contig_m`) across `Q4_K`, `Q5_K`, `Q6_K`
//! for every batch size `M = 1..=8` at `K = 2304` (`n_blocks = 9 > TILE_K = 8`).
//!
//! Catches shared-memory overflow when `M = 3`: previously `SH_SB` was sized to `128`
//! for `M < 4`, while `TILE_K = 8` for `M <= 4` wrote `M * TILE_K * 8 = 192` sub-blocks into
//! `sh_af`, clobbering `sh_sa` and `sh_sum` on every `M = 3` draft/verify dispatch.

use kernels::inkling::*;
use kernels::PcL4t;
use quant::{gemv_ref, quantize_acts, segments, Canonical, STREAM_CODES};
use vk::{Buf, Gpu, Item};

fn buf_f32(gpu: &Gpu, data: &[f32]) -> Buf {
    let b = gpu.alloc((data.len().max(1) * 4) as u64).unwrap();
    if !data.is_empty() {
        gpu.write_buf(&b, bytemuck::cast_slice(data)).unwrap();
    }
    b
}

fn read_f32(gpu: &Gpu, b: &Buf, n: usize) -> Vec<f32> {
    let mut v = vec![0.0f32; n];
    gpu.read_buf(b, bytemuck::cast_slice_mut(&mut v)).unwrap();
    v
}

fn pack_q8(x: &[f32]) -> (Vec<i32>, Vec<f32>) {
    let (q, sa) = quantize_acts(x);
    let mut words = vec![0u32; x.len() / 4];
    for (i, &v) in q.iter().enumerate() {
        words[i / 4] |= (v as u8 as u32) << ((i % 4) * 8);
    }
    (words.into_iter().map(|w| w as i32).collect(), sa)
}

fn split_streams(c: Canonical, raw: &[u8]) -> (Vec<u8>, Vec<u8>) {
    let bb = c.block_bytes() as usize;
    let (mut codes, mut params) = (Vec::new(), Vec::new());
    for blk in raw.chunks_exact(bb) {
        for (stream, start, len) in segments(c) {
            let s = &blk[*start as usize..*start as usize + *len as usize];
            if *stream == STREAM_CODES {
                codes.extend_from_slice(s);
            } else {
                params.extend_from_slice(s);
            }
        }
    }
    (codes, params)
}

fn det_bytes(len: usize, seed: u64) -> Vec<u8> {
    let mut x = seed;
    let mut out = vec![0u8; len];
    for b in &mut out {
        x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        *b = (x >> 32) as u8;
    }
    out
}

fn sanitize_halves(raw: &mut [u8]) {
    for i in (0..raw.len().saturating_sub(1)).step_by(2) {
        raw[i + 1] = (raw[i + 1] & 0x83) | (6 << 2);
    }
}

fn try_vk_gpu() -> Option<Gpu> {
    if std::env::var_os("LUNATIC_FORCE_NO_GPU").is_some() {
        return None;
    }
    match Gpu::new() {
        Ok(g) => Some(g),
        Err(e) => {
            if std::env::var("LUNATIC_REQUIRE_GPU").ok().as_deref() == Some("1") {
                panic!("LUNATIC_REQUIRE_GPU=1 but vk::Gpu::new() failed: {e}");
            }
            eprintln!("skipping GPU kernel test: {e}");
            None
        }
    }
}

#[test]
fn gemv_kq_contig_all_batch_m_match_cpu_ref() {
    let Some(gpu) = try_vk_gpu() else { return };
    let rows = 32usize;
    let k = 2304usize;
    let nb = k / 256;

    let mut failures: Vec<String> = Vec::new();
    for canon in [Canonical::Q4K, Canonical::Q5K, Canonical::Q6K] {
        let bb = canon.block_bytes() as usize;
        let mut raw = det_bytes(rows * nb * bb, 0xBEEF + canon as u64 * 31);
        sanitize_halves(&mut raw);
        let (codes, params) = split_streams(canon, &raw);

        let bc = gpu.alloc(codes.len().next_multiple_of(4) as u64).unwrap();
        let mut cpad = codes.clone();
        cpad.resize(codes.len().next_multiple_of(4), 0);
        gpu.write_buf(&bc, &cpad).unwrap();

        let bp = gpu.alloc(params.len().next_multiple_of(4) as u64).unwrap();
        let mut ppad = params.clone();
        ppad.resize(params.len().next_multiple_of(4), 0);
        gpu.write_buf(&bp, &ppad).unwrap();

        for m in 1usize..=8 {
            let mut q8_all = Vec::new();
            let mut sa_all = Vec::new();
            let mut wants = Vec::with_capacity(m);
            for slot in 0..m {
                let x: Vec<f32> = (0..k)
                    .map(|i| (((i + 1) as f32) * (0.07 + 0.03 * slot as f32)).sin())
                    .collect();
                let (q8, sa) = pack_q8(&x);
                q8_all.extend_from_slice(&q8);
                sa_all.extend_from_slice(&sa);
                wants.push(gemv_ref(canon, &codes, &params, rows as u64, k as u64, &x));
            }

            let bq = gpu.alloc((q8_all.len() * 4) as u64).unwrap();
            gpu.write_buf(&bq, bytemuck::cast_slice(&q8_all)).unwrap();
            let bs = buf_f32(&gpu, &sa_all);
            let bo = buf_f32(&gpu, &vec![0.0; m * rows]);

            let pipe = pipe_kq_contig_m(&gpu, canon, m as u32, &bc, &bp, &bq, &bs, &bo).unwrap();
            let pc = PcL4t { n_rows: rows as u32, n_blocks: nb as u32 };
            gpu.run_items(
                &[Item::Dispatch2(&pipe, bytemuck::bytes_of(&pc), (rows as u32).div_ceil(8), 1, true)],
                1,
            )
            .unwrap();
            let got = read_f32(&gpu, &bo, m * rows);

            for (slot, want) in wants.iter().enumerate() {
                let slice = &got[slot * rows..(slot + 1) * rows];
                let nonfinite = slice.iter().any(|v| !v.is_finite());
                if nonfinite {
                    failures.push(format!("{canon:?} M={m} slot={slot}: nonfinite output"));
                    continue;
                }
                let scale = want.iter().map(|v| v.abs()).fold(1.0f32, f32::max);
                let worst = slice
                    .iter()
                    .zip(want)
                    .map(|(a, b)| (a - b).abs() / scale)
                    .fold(0.0f32, f32::max);
                if worst > 5e-3 {
                    failures.push(format!("{canon:?} M={m} slot={slot}: worst rel err {worst:.3e}"));
                }
            }
        }
    }
    if !failures.is_empty() {
        panic!("gemv_kq batch_m parity failures:\n{}", failures.join("\n"));
    }
}
