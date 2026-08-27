use std::path::PathBuf;

use crate::{
    model::{Config, Layer, Model},
    tensor::Tensor,
};
use serde::Deserialize;
use std::collections::HashMap;

#[derive(Deserialize, Debug, PartialEq, Clone, Copy)]
enum Dtype {
    F32,
    F16,
    BF16,
    F64,
    I64,
    I32,
    I16,
    I8,
    U8,
    BOOL,
}

#[derive(Deserialize, Debug)]
struct Header {
    #[allow(dead_code)]
    #[serde(rename = "__metadata__", default)]
    metadata: Option<HashMap<String, String>>,

    #[serde(flatten)]
    tensors: HashMap<String, TensorMeta>,
}

#[derive(Deserialize, Debug)]
struct TensorMeta {
    dtype: Dtype,
    shape: Vec<usize>,
    data_offsets: [usize; 2], // serde handles fixed-size arrays: exactly 2 or error
}

fn tensor_from_meta(meta: &TensorMeta, data: &[u8]) -> Tensor {
    let bytes = &data[meta.data_offsets[0]..meta.data_offsets[1]];
    match meta.dtype {
        Dtype::F32 => Tensor::from_slice(meta.shape.clone(), bytes),
        Dtype::BF16 => Tensor::from_bf16_slice(meta.shape.clone(), bytes),
        other => panic!("dtype {other:?} not supported"),
    }
}

fn get_tensor(header: &Header, data: &[u8], key: &str) -> anyhow::Result<Tensor> {
    let block = header
        .tensors
        .get(key)
        .ok_or(anyhow::Error::msg("No tensor found"))?;

    Ok(tensor_from_meta(block, &data))
}

pub fn load_safe_tensors_model(root: PathBuf) -> anyhow::Result<Model> {
    let bytes = std::fs::read(root.join("model.safetensors"))?;
    let mut config: Config = serde_json::from_slice(&std::fs::read(root.join("config.json"))?)?;
    // Real max_position_embeddings (e.g. 32768) would blow up the KV cache,
    // which preallocates max_position_embeddings * hidden_size per layer.
    config.max_position_embeddings = config.max_position_embeddings.min(512);

    let header_len = u64::from_le_bytes(bytes[..8].try_into()?) as usize;
    let header: Header = serde_json::from_slice(&bytes[8..8 + header_len])?;
    let data = &bytes[8 + header_len..];

    // embedding table
    let embed = get_tensor(&header, data, "model.embed_tokens.weight")?;

    // output head: separate tensor unless tied, in which case it's absent from the file
    let lm_head = if config.tie_word_embeddings {
        embed.clone()
    } else {
        get_tensor(&header, data, "lm_head.weight")?
    };

    // norm
    let Some(norm) = header.tensors.get("model.norm.weight") else {
        anyhow::bail!("Norm tensor not present");
    };

    let norm = tensor_from_meta(norm, data);

    // layers
    let layers = (0..config.num_hidden_layers)
        .map(|i| {
            let p = format!("model.layers.{i}");
            Ok(Layer {
                wq: get_tensor(&header, data, &format!("{p}.self_attn.q_proj.weight"))?,
                bq: get_tensor(&header, data, &format!("{p}.self_attn.q_proj.bias"))?,
                wk: get_tensor(&header, data, &format!("{p}.self_attn.k_proj.weight"))?,
                bk: get_tensor(&header, data, &format!("{p}.self_attn.k_proj.bias"))?,
                wv: get_tensor(&header, data, &format!("{p}.self_attn.v_proj.weight"))?,
                bv: get_tensor(&header, data, &format!("{p}.self_attn.v_proj.bias"))?,
                wo: get_tensor(&header, data, &format!("{p}.self_attn.o_proj.weight"))?,
                w_gate: get_tensor(&header, data, &format!("{p}.mlp.gate_proj.weight"))?,
                w_up: get_tensor(&header, data, &format!("{p}.mlp.up_proj.weight"))?,
                w_down: get_tensor(&header, data, &format!("{p}.mlp.down_proj.weight"))?,
                norm_attn: get_tensor(&header, data, &format!("{p}.input_layernorm.weight"))?,
                norm_ffn: get_tensor(
                    &header,
                    data,
                    &format!("{p}.post_attention_layernorm.weight"),
                )?,
            })
        })
        .collect::<anyhow::Result<Vec<_>>>()?;

    let model = Model {
        config,
        embed,
        lm_head,
        norm_final: norm,
        layers,
    };

    Ok(model)
}
