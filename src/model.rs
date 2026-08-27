use crate::tensor::Tensor;
use serde::Deserialize;

fn default_rope_theta() -> f32 {
    10000.0
}

#[derive(Deserialize, Debug, Clone)]
pub struct Config {
    pub vocab_size: usize,              // 32000
    pub hidden_size: usize,             // 288   — d
    pub intermediate_size: usize,       // 768   — FFN hidden size
    pub num_hidden_layers: usize,       // 6
    pub num_attention_heads: usize,     // 6
    pub num_key_value_heads: usize,     // 6 here; < num_attention_heads on GQA models
    pub max_position_embeddings: usize, // 256 — max sequence length it was trained for
    pub rms_norm_eps: f32,              // 1e-5
    #[serde(default = "default_rope_theta")]
    pub rope_theta: f32, // older configs omit it; 10000.0 is the Llama default
    #[serde(default)]
    pub tie_word_embeddings: bool, // true for this model
}

#[derive(Debug)]
pub struct Layer {
    pub wq: Tensor,
    pub bq: Tensor,
    pub wk: Tensor,
    pub bk: Tensor,
    pub wv: Tensor,
    pub bv: Tensor,
    pub wo: Tensor,
    pub w_gate: Tensor,
    pub w_up: Tensor,
    pub w_down: Tensor,
    pub norm_attn: Tensor,
    pub norm_ffn: Tensor,
}

#[derive(Debug)]
pub struct Model {
    pub config: Config,
    pub embed: Tensor,    // input embedding table
    pub lm_head: Tensor,  // = embed when tie_word_embeddings, separate otherwise
    pub norm_final: Tensor,
    pub layers: Vec<Layer>, // 6 of them
}
