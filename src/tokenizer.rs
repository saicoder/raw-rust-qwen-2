use std::path::PathBuf;

pub struct Tokenizer(tokenizers::Tokenizer);

impl Tokenizer {
    pub fn from_file(file: PathBuf) -> anyhow::Result<Tokenizer> {
        let ts = tokenizers::Tokenizer::from_file(file)
            .map_err(|e| anyhow::format_err!("Reading tokenizer json failed: {e}"))?;

        Ok(Tokenizer(ts))
    }

    pub fn encode(&self, text: &str) -> Vec<usize> {
        let tokens = self.0.encode(text, true).expect("tokenizer encode failed");
        let data = tokens.get_ids();

        let usize_vec: Vec<usize> = data.iter().map(|&x| x as usize).collect();

        return usize_vec;
    }

    pub fn decode(&self, ids: &[usize]) -> String {
        let u32s: Vec<u32> = ids.iter().map(|&x| x as u32).collect();
        self.0.decode(&u32s, false).expect("decode failed")
    }
}
