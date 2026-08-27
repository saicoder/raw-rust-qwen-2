use rayon::prelude::*;

#[derive(Clone, Debug)]
pub struct Tensor {
    pub shape: Vec<usize>,
    pub data: Vec<f32>,
}

pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

pub fn matvec(y: &mut [f32], w: &Tensor, x: &[f32]) {
    let (rows, cols) = (w.shape[0], w.shape[1]);
    assert_eq!(x.len(), cols);
    assert_eq!(y.len(), rows);
    y.par_iter_mut().enumerate().for_each(|(r, yr)| {
        *yr = dot(&w.data[r * cols..(r + 1) * cols], x);
    });
}

pub fn rmsnorm(out: &mut [f32], x: &[f32], weight: &[f32], eps: f32) {
    let d = x.len();
    assert_eq!(out.len(), d);
    assert_eq!(weight.len(), d);
    let ms = x.iter().map(|v| v * v).sum::<f32>() / d as f32;
    let scale = 1.0 / (ms + eps).sqrt();
    for i in 0..d {
        out[i] = x[i] * scale * weight[i];
    }
}

pub fn softmax(x: &mut [f32]) {
    let max = x.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0;
    for v in x.iter_mut() {
        *v = (*v - max).exp();
        sum += *v;
    }
    for v in x.iter_mut() {
        *v /= sum;
    }
}

/// RoPE, HF "rotate-half" convention: pairs (x[i], x[i + head_dim/2]) within each head.
pub fn rope(x: &mut [f32], pos: usize, head_dim: usize, theta: f32) {
    let half = head_dim / 2;
    for head in x.chunks_exact_mut(head_dim) {
        for i in 0..half {
            let freq = 1.0 / theta.powf(i as f32 / half as f32);
            let angle = pos as f32 * freq;
            let (sin, cos) = angle.sin_cos();
            let (a, b) = (head[i], head[i + half]);
            head[i] = a * cos - b * sin;
            head[i + half] = a * sin + b * cos;
        }
    }
}

impl Tensor {
    pub fn from_slice(shape: Vec<usize>, data: &[u8]) -> Tensor {
        let floats: Vec<f32> = data
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect();

        let product: usize = shape.iter().product();

        if floats.len() != product {
            panic!("Invalid vector length")
        }

        Tensor {
            shape,
            data: floats,
        }
    }

    // bf16 is the top 16 bits of an f32; widen and zero-pad the mantissa.
    pub fn from_bf16_slice(shape: Vec<usize>, data: &[u8]) -> Tensor {
        let floats: Vec<f32> = data
            .chunks_exact(2)
            .map(|c| f32::from_bits((u16::from_le_bytes([c[0], c[1]]) as u32) << 16))
            .collect();

        let product: usize = shape.iter().product();

        if floats.len() != product {
            panic!("Invalid vector length")
        }

        Tensor {
            shape,
            data: floats,
        }
    }
}

#[cfg(test)]
mod test {
    use crate::tensor::Tensor;

    #[test]
    fn test_dot() {
        let a: [f32; _] = [1.0, 2.0, 3.0];
        let b: [f32; _] = [4.0, 5.0, 6.0];

        assert_eq!(super::dot(&a, &b), 32.0);
    }

    #[test]
    fn test_matvec() {
        let w = Tensor {
            shape: vec![3, 3],
            data: vec![1.0, 0.0, 0.0, 0.0, 2.0, 0.0, 1.0, 1.0, 1.0],
        };

        let x: [f32; _] = [2.0, 5.0, 7.0];
        let mut y: [f32; _] = [0.0; 3];

        super::matvec(&mut y, &w, &x);

        let result: [f32; _] = [2.0, 10.0, 14.0];
        assert_eq!(y, result);
    }

    #[test]
    fn test_rs_norm() {
        let x = [3.0, 4.0];
        let weight = [1.0, 1.0];
        let eps = 0.0;

        let mut out = [0.0, 0.0];

        super::rmsnorm(&mut out, &x, &weight, eps);
        assert_eq!(out, [0.84852815, 1.1313709]);
    }
}
