//! The one matrix product of the tower: `y[r][o] = sum_k x[r][k] * w[o][k]` in f32 (the Strata engine's cuBLAS calls
//! also accumulate in FP32). 2 x 2 rows at a time over 8 lanes, which the compiler turns into vector code.

const L: usize = 8;

/// `x`: `rows * k`, `w`: `out * k` (row-major) -> `rows * out`.
pub fn gemm(x: &[f32], w: &[f32], k: usize, threads: usize) -> Vec<f32> {
    assert!(k > 0 && x.len() % k == 0 && w.len() % k == 0);
    let (rows, out) = (x.len() / k, w.len() / k);
    let mut y = vec![0.0f32; rows * out];
    if y.is_empty() {
        return y;
    }
    let t = threads.clamp(1, rows);
    let per = (rows + t - 1) / t;
    std::thread::scope(|s| {
        for (ci, ch) in y.chunks_mut(per * out).enumerate() {
            let x = &x[ci * per * k..ci * per * k + ch.len() / out * k];
            s.spawn(move || part(x, w, k, out, ch));
        }
    });
    y
}

fn part(x: &[f32], w: &[f32], k: usize, out: usize, y: &mut [f32]) {
    const WB: usize = 8; // rows of w kept in the near cache while all of x passes over them
    let rows = x.len() / k;
    for o0 in (0..out).step_by(WB) {
        let oe = (o0 + WB).min(out);
        let mut r = 0;
        while r < rows {
            let x0 = &x[r * k..(r + 1) * k];
            let x1 = if r + 1 < rows { &x[(r + 1) * k..(r + 2) * k] } else { x0 };
            let mut o = o0;
            while o < oe {
                let w0 = &w[o * k..(o + 1) * k];
                let w1 = if o + 1 < oe { &w[(o + 1) * k..(o + 2) * k] } else { w0 };
                let d = dot2x2(x0, x1, w0, w1);
                y[r * out + o] = d[0];
                if o + 1 < oe {
                    y[r * out + o + 1] = d[1];
                }
                if r + 1 < rows {
                    y[(r + 1) * out + o] = d[2];
                    if o + 1 < oe {
                        y[(r + 1) * out + o + 1] = d[3];
                    }
                }
                o += 2;
            }
            r += 2;
        }
    }
}

/// `[x0.w0, x0.w1, x1.w0, x1.w1]`.
#[inline]
fn dot2x2(x0: &[f32], x1: &[f32], w0: &[f32], w1: &[f32]) -> [f32; 4] {
    let mut a = [[0.0f32; L]; 4];
    let (cx0, cx1) = (x0.chunks_exact(L), x1.chunks_exact(L));
    let (cw0, cw1) = (w0.chunks_exact(L), w1.chunks_exact(L));
    let tail = (cx0.remainder(), cx1.remainder(), cw0.remainder(), cw1.remainder());
    for (((p, q), u), v) in cx0.zip(cx1).zip(cw0).zip(cw1) {
        let p: &[f32; L] = p.try_into().unwrap();
        let q: &[f32; L] = q.try_into().unwrap();
        let u: &[f32; L] = u.try_into().unwrap();
        let v: &[f32; L] = v.try_into().unwrap();
        for l in 0..L {
            a[0][l] += p[l] * u[l];
            a[1][l] += p[l] * v[l];
            a[2][l] += q[l] * u[l];
            a[3][l] += q[l] * v[l];
        }
    }
    let mut d = [0.0f32; 4];
    for i in 0..4 {
        d[i] = a[i].iter().sum();
    }
    for i in 0..tail.0.len() {
        d[0] += tail.0[i] * tail.2[i];
        d[1] += tail.0[i] * tail.3[i];
        d[2] += tail.1[i] * tail.2[i];
        d[3] += tail.1[i] * tail.3[i];
    }
    d
}
