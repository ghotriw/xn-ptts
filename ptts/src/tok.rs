//! A [`crate::Tokenizer`] backed by Hugging Face [`tokenizers`].
//!
//! Each checkpoint supplies its own `tokenizer.json`. No tokenizer is bundled or guessed.
//!
//! Available with the `hf` feature.

/// A Hugging Face tokenizer.
pub struct Tok(tokenizers::Tokenizer);

impl Tok {
    /// Opens the checkpoint's explicitly supplied Hugging Face tokenizer JSON.
    pub fn open(path: &std::path::Path) -> xn::Result<Self> {
        tracing::info!(?path, "loading Hugging Face tokenizer");
        let tok = tokenizers::Tokenizer::from_file(path)
            .map_err(|e| xn::Error::wrap(e).with_path(path))?;
        Ok(Tok(tok))
    }

    /// Loads the contents of a `tokenizer.json`, for callers with no filesystem to read it from
    /// (the wasm demo fetches it over the network).
    pub fn from_bytes(json: &[u8]) -> xn::Result<Self> {
        let tok = tokenizers::Tokenizer::from_bytes(json).map_err(xn::Error::wrap)?;
        Ok(Tok(tok))
    }

    /// Convert byte offsets to the word-start convention used by the aligner.
    /// A token covering only a separator belongs to the following word.
    pub fn alignment_pieces(&self, prompt: &str, ids: &[u32]) -> crate::Result<Vec<String>> {
        let encoding = self.0.encode(prompt, false).map_err(xn::Error::wrap)?;
        let incompatible = || {
            crate::Error::invalid_argument(
                "tokenizer offsets do not preserve word boundaries for timestamps",
            )
        };
        if encoding.get_ids() != ids {
            return Err(incompatible());
        }
        let mut words = prompt.split_whitespace();
        let mut word = words.next().ok_or_else(incompatible)?;
        let mut end = word.len();
        let mut seen = false;
        let mut pieces = Vec::with_capacity(ids.len());
        for (token, &(a, b)) in encoding.get_tokens().iter().zip(encoding.get_offsets()) {
            let mut starts = pieces.is_empty();
            if a >= end {
                if !seen {
                    return Err(incompatible());
                }
                word = words.next().ok_or_else(incompatible)?;
                end += 1 + word.len();
                starts = true;
                seen = false;
            }
            if a >= b || b > end || a < (end - word.len()).saturating_sub(1) {
                return Err(incompatible());
            }
            seen |= b > end - word.len();
            let mut piece = token.trim_start_matches('▁').to_owned();
            if starts {
                piece.insert(0, '▁');
            }
            pieces.push(piece);
        }
        if !seen || words.next().is_some() {
            return Err(incompatible());
        }
        Ok(pieces)
    }

    /// The vocabulary piece for one token id, including the tokenizer's word-boundary marker.
    pub fn piece(&self, id: u32) -> Option<String> {
        self.0.id_to_token(id)
    }
}

impl crate::Tokenizer for Tok {
    fn alignment_pieces(&self, prompt: &str, ids: &[u32]) -> crate::Result<Vec<String>> {
        Tok::alignment_pieces(self, prompt, ids)
    }

    fn offsets(&self, text: &str) -> xn::Result<Option<Vec<std::ops::Range<usize>>>> {
        let encoded = self.0.encode(text, false).map_err(xn::Error::wrap)?;
        Ok(Some(encoded.get_offsets().iter().map(|&(a, b)| a..b).collect()))
    }

    fn encode(&self, text: &str) -> xn::Result<Vec<u32>> {
        let encoded = self.0.encode(text, false).map_err(xn::Error::wrap)?;
        Ok(encoded.get_ids().to_vec())
    }

    fn decode(&self, ids: &[u32]) -> xn::Result<String> {
        self.0.decode(ids, true).map_err(xn::Error::wrap)
    }
}

#[cfg(test)]
mod tests {
    const MINIMAL: &str = r#"{"version":"1.0","added_tokens":[],
      "model":{"type":"Unigram","unk_id":0,"vocab":[["<unk>",0.0],["ab",-1.0],["c",-2.0]]}}"#;

    #[test]
    fn offsets_supply_boundaries_without_sentencepiece_markers() {
        use crate::Tokenizer as _;
        let json = r#"{"version":"1.0","pre_tokenizer":{"type":"WhitespaceSplit"},
            "model":{"type":"WordLevel","unk_token":"?","vocab":{"?":0,"one":1,"two":2}}}"#;
        let tok = super::Tok::from_bytes(json.as_bytes()).unwrap();
        let ids = tok.encode("one two").unwrap();
        assert_eq!(tok.alignment_pieces("one two", &ids).unwrap(), ["▁one", "▁two"]);
        let tok = super::Tok::from_bytes(MINIMAL.as_bytes()).unwrap();
        let ids = tok.encode("x y").unwrap();
        assert!(tok.alignment_pieces("x y", &ids).is_err());
    }

    #[test]
    fn from_bytes_reads_a_tokenizer_json() {
        use crate::Tokenizer as _;
        let tok = super::Tok::from_bytes(MINIMAL.as_bytes()).unwrap();
        assert_eq!(tok.encode("abc").unwrap(), [1, 2]);
    }
}
