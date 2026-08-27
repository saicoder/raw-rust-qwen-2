pub mod forward;
pub mod model;
pub mod model_loader;
pub mod tensor;
pub mod tokenizer;

use std::time::Instant;

use crate::{
    forward::{KvCache, RunState, forward, sample},
    model_loader::load_safe_tensors_model,
    tokenizer::Tokenizer,
};

fn main() {
    let tokenizer = Tokenizer::from_file("./qwen/tokenizer.json".into()).unwrap();

    let model = load_safe_tensors_model("qwen".into()).unwrap();
    println!("Model loaded");

    let mut state = RunState::new(&model.config);
    let mut cache = KvCache::new(&model.config);

    let ids = tokenizer.encode("The sky is");
    let mut pos = 0;

    println!("Prefill started");
    let start = Instant::now();

    // prefill
    for &tok in &ids {
        forward(&model, &mut state, &mut cache, tok, pos);
        pos += 1;

        let prog = (pos as f32) * 1.0 / (ids.len() as f32) * 100.0;
        println!("Prefill {}%", prog.round());
    }

    println!(
        "Prefill done: PF_TPS: {} ",
        (ids.len() as f64) / start.elapsed().as_secs_f64()
    );

    // decode
    let mut generated = ids.clone();
    let max_new = 50;
    const EOS: usize = 151643; // <|endoftext|>

    println!("Decode started");
    let start = Instant::now();

    for i in 0..max_new {
        let next = sample(&mut state.logits, 0.0);
        println!("Token {} of {}: {}", i, max_new, next);

        if next == EOS {
            break;
        }
        generated.push(next);
        forward(&model, &mut state, &mut cache, next, pos);
        pos += 1;
    }

    let new_tokens = generated.len() - ids.len();
    if new_tokens > 0 {
        println!(
            "Decode done: TPS: {} ",
            (new_tokens as f64) / start.elapsed().as_secs_f64()
        );
    } else {
        println!("Decode done: no tokens generated (EOS on first step)");
    }

    println!("{}", tokenizer.decode(&generated));
}
