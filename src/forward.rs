use crate::model::{Config, Layer, Model};
use crate::tensor::{dot, matvec, rmsnorm, rope, softmax};

/// All scratch buffers, allocated once.
pub struct RunState {
    pub x: Vec<f32>,       // residual stream            [d]
    pub xb: Vec<f32>,      // normed input scratch       [d]
    pub xb2: Vec<f32>,     // post-Wo scratch            [d]
    pub q: Vec<f32>,       //                            [d]
    pub k: Vec<f32>,       //                            [d]
    pub v: Vec<f32>,       //                            [d]
    pub att_out: Vec<f32>, // concatenated head outputs  [d]
    pub hb: Vec<f32>,      // FFN gate scratch           [intermediate]
    pub hb2: Vec<f32>,     // FFN up scratch             [intermediate]
    pub logits: Vec<f32>,  //                            [vocab]
}

impl RunState {
    pub fn new(cfg: &Config) -> Self {
        let d = cfg.hidden_size;
        RunState {
            x: vec![0.0; d],
            xb: vec![0.0; d],
            xb2: vec![0.0; d],
            q: vec![0.0; d],
            k: vec![0.0; d],
            v: vec![0.0; d],
            att_out: vec![0.0; d],
            hb: vec![0.0; cfg.intermediate_size],
            hb2: vec![0.0; cfg.intermediate_size],
            logits: vec![0.0; cfg.vocab_size],
        }
    }
}

pub struct LayerCache {
    pub k: Vec<f32>, // position p's key at p*d..(p+1)*d
    pub v: Vec<f32>,
}

pub struct KvCache {
    pub layers: Vec<LayerCache>,
}

impl KvCache {
    pub fn new(cfg: &Config) -> Self {
        let size = cfg.max_position_embeddings * cfg.hidden_size;
        KvCache {
            layers: (0..cfg.num_hidden_layers)
                .map(|_| LayerCache {
                    k: vec![0.0; size],
                    v: vec![0.0; size],
                })
                .collect(),
        }
    }
}

pub fn silu(x: &mut [f32]) {
    for v in x.iter_mut() {
        *v = *v / (1.0 + (-*v).exp());
    }
}

/// x is the residual stream; xb a scratch buffer for the normed input.
/// hb, hb2 are scratch buffers of len intermediate_size (768).
pub fn ffn(
    x: &mut [f32],
    layer: &Layer,
    cfg: &Config,
    xb: &mut [f32],
    hb: &mut [f32],
    hb2: &mut [f32],
) {
    rmsnorm(xb, x, &layer.norm_ffn.data, cfg.rms_norm_eps);

    matvec(hb, &layer.w_gate, xb); // 768 candidates' knobs
    matvec(hb2, &layer.w_up, xb); // 768 candidate features

    silu(hb);
    for i in 0..hb.len() {
        hb[i] *= hb2[i];
    } // gate ⊙ up

    matvec(xb, &layer.w_down, hb); // back to 288 (reusing xb as output scratch)
    for i in 0..x.len() {
        x[i] += xb[i];
    } // residual add
}

/// Attention block for one token at `pos`. Reads s.xb (normed input),
/// updates the cache, writes result into s.att_out.
fn attention(s: &mut RunState, layer: &Layer, cache: &mut LayerCache, cfg: &Config, pos: usize) {
    let d = cfg.hidden_size;
    let n_heads = cfg.num_attention_heads;
    let head_dim = d / n_heads;

    // 1. project
    matvec(&mut s.q, &layer.wq, &s.xb);
    matvec(&mut s.k, &layer.wk, &s.xb);
    matvec(&mut s.v, &layer.wv, &s.xb);
    for i in 0..d {
        s.q[i] += layer.bq.data[i];
        s.k[i] += layer.bk.data[i];
        s.v[i] += layer.bv.data[i];
    }

    // 2. position stamp
    rope(&mut s.q, pos, head_dim, cfg.rope_theta);
    rope(&mut s.k, pos, head_dim, cfg.rope_theta);

    // 3. write to cache
    cache.k[pos * d..(pos + 1) * d].copy_from_slice(&s.k);
    cache.v[pos * d..(pos + 1) * d].copy_from_slice(&s.v);

    // 4. per head: score, softmax, blend
    s.att_out.fill(0.0);
    let scale = (head_dim as f32).sqrt();
    for h in 0..n_heads {
        let hs = h * head_dim;
        let qh = &s.q[hs..hs + head_dim];

        let mut scores = vec![0.0f32; pos + 1];
        for p in 0..=pos {
            let kh = &cache.k[p * d + hs..p * d + hs + head_dim];
            scores[p] = dot(qh, kh) / scale;
        }
        softmax(&mut scores);

        let out = &mut s.att_out[hs..hs + head_dim];
        for p in 0..=pos {
            let vh = &cache.v[p * d + hs..p * d + hs + head_dim];
            let w = scores[p];
            for i in 0..head_dim {
                out[i] += w * vh[i];
            }
        }
    }
}

/// One full forward pass: token at position `pos` -> s.logits.
pub fn forward(model: &Model, s: &mut RunState, cache: &mut KvCache, token: usize, pos: usize) {
    let cfg = &model.config;
    let d = cfg.hidden_size;

    // embedding lookup
    s.x.copy_from_slice(&model.embed.data[token * d..(token + 1) * d]);

    for (layer, lcache) in model.layers.iter().zip(cache.layers.iter_mut()) {
        // ---- attention half ----
        rmsnorm(&mut s.xb, &s.x, &layer.norm_attn.data, cfg.rms_norm_eps);
        attention(s, layer, lcache, cfg, pos);
        matvec(&mut s.xb2, &layer.wo, &s.att_out);
        for i in 0..d {
            s.x[i] += s.xb2[i];
        }

        // ---- ffn half ----  (your existing ffn() does norm + residual internally)
        ffn(&mut s.x, layer, cfg, &mut s.xb, &mut s.hb, &mut s.hb2);
    }

    // final norm + logits
    rmsnorm(&mut s.xb, &s.x, &model.norm_final.data, cfg.rms_norm_eps);
    matvec(&mut s.logits, &model.lm_head, &s.xb);
}

pub fn sample(logits: &mut [f32], temperature: f32) -> usize {
    if temperature == 0.0 {
        // greedy
        return logits
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .unwrap()
            .0;
    }
    for v in logits.iter_mut() {
        *v /= temperature;
    }
    softmax(logits);

    // roll a dice in [0,1), walk the distribution until we've passed it
    let r: f32 = 0.3;
    let mut c = 0.0;
    for (i, &p) in logits.iter().enumerate() {
        c += p;
        if r < c {
            return i;
        }
    }
    logits.len() - 1 // float rounding fallback
}
