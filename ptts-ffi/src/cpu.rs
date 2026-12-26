//! The engine everywhere but Apple: [`ptts::synth::Synth`] on the CPU, with `dir` a checkpoint
//! folder as the other frontends read it.
//!
//! The folder holds `tokenizer.json`, the weights (q8_0 GGUF or f32 safetensors, named as in
//! [`WEIGHTS`]), its own `config.json` and its voices
//! in `voices/` or `embeddings/`, or as `default-voice.safetensors`.

use crate::{PTTS_UNIT_CPU, PttsResult};
use ptts::DurationDelta;
use ptts::checkpoint::read_config;
use ptts::preprocess::Normalize;
use ptts::synth::{DeviceKind, Quant, SpeechOptions, Synth, SynthBuilder};
use std::collections::HashMap;
use std::path::Path;

/// Weight files tried in order, with the format each loads as.
const WEIGHTS: [(&str, Quant); 2] =
    [("model.q8.gguf", Quant::Q80), ("model.safetensors", Quant::F32)];

pub struct Engine {
    /// Whether the config names the head word timestamps read. This engine takes a folder, so
    /// the heads known for published checkpoints, by their Hub name, do not apply.
    has_alignment: bool,
    /// Whether the model was trained with `duration_delta`.
    has_duration_delta: bool,
    /// Built-in voices with a `duration_delta` of their own, which no other value replaces.
    fixed_rate_voices: Vec<String>,
    synth: Synth,
    voices: Vec<String>,
    languages: Vec<String>,
    voice: Option<String>,
    /// Left `None`, the builder's defaults.
    temperature: Option<f32>,
    seed: Option<u64>,
    /// Passed per request so set_language can change it without a reload.
    normalize: Normalize,
    /// Samples per frame, to count frames in what the stream hands back.
    frame_size: usize,
}

impl Engine {
    pub fn open(dir: &Path, unit: u32, lang: &str) -> Result<Self, String> {
        if unit != PTTS_UNIT_CPU {
            return Err(format!("compute unit {unit} is Apple only; use PTTS_UNIT_CPU"));
        }
        let normalize = lang.parse::<Normalize>().map_err(|e| e.to_string())?;
        let config = dir.join("config.json");
        let cfg = read_config(&config).map_err(|e| e.to_string())?;
        let (weights, quant) =
            WEIGHTS.iter().map(|&(name, q)| (dir.join(name), q)).find(|(p, _)| p.is_file()).ok_or(
                format!(
                    "no weights in {}; expected one of {}",
                    dir.display(),
                    WEIGHTS.map(|(name, _)| name).join(", ")
                ),
            )?;
        let frame_rate = cfg.mimi.frame_rate;
        let has_alignment = cfg.alignment.is_some();
        let has_duration_delta = DurationDelta::config_in(&cfg).is_some();
        let fixed_rate_voices = (cfg.voices.iter())
            .filter(|v| v.conditions.contains_key("duration_delta"))
            .map(|v| v.name.clone())
            .collect();
        // A checkpoint that speaks only its built-in voices takes no voice file.
        let voices =
            if cfg.closed_voices() { vec![] } else { ptts::loader::checkpoint_voices(dir) };
        let mut builder = SynthBuilder::new(cfg, weights, Normalize::OFF)
            .tokenizer_file(dir.join("tokenizer.json"))
            .device(DeviceKind::Cpu)
            .quant(quant);
        for (name, path) in voices {
            builder = builder.add_voice(name, path);
        }
        let synth = builder.build().map_err(|e| e.to_string())?;
        let frame_size = (synth.sample_rate() as f64 / frame_rate).round() as usize;
        Ok(Self {
            has_alignment,
            has_duration_delta,
            fixed_rate_voices,
            voices: synth.voices(),
            languages: synth.languages().to_vec(),
            voice: synth.default_voice(),
            temperature: None,
            seed: None,
            normalize,
            synth,
            frame_size,
        })
    }

    pub fn voices(&self) -> &[String] {
        &self.voices
    }

    pub fn languages(&self) -> &[String] {
        &self.languages
    }

    /// Switch to one of [`Self::voices`].
    pub fn set_voice(&mut self, name: &str) -> Result<(), String> {
        self.voice = Some(name.to_string());
        Ok(())
    }

    /// Add the voice file at `path` as `name`, replacing a voice of that name. The loader
    /// refuses a file made for another model, by the encoder its metadata records.
    pub fn add_voice(&mut self, name: &str, path: &Path) -> Result<(), String> {
        self.synth.add_voice_file(name, path).map_err(|e| e.to_string())?;
        self.voices = self.synth.voices();
        Ok(())
    }

    /// Normalize text as `lang` from the next utterance on.
    pub fn set_language(&mut self, lang: &str) -> Result<(), String> {
        self.normalize = lang.parse::<Normalize>().map_err(|e| e.to_string())?;
        Ok(())
    }

    /// Speak at another rate from the next utterance on. The voice is primed again then.
    pub fn set_duration_delta(&mut self, value: f32) -> Result<(), String> {
        if !value.is_finite() {
            return Err(format!("duration_delta must be finite, got {value}"));
        }
        if !self.has_duration_delta {
            return Err("this checkpoint has no duration_delta".into());
        }
        if self.voice.as_ref().is_some_and(|voice| self.fixed_rate_voices.contains(voice)) {
            return Err("this voice carries its own duration_delta".into());
        }
        let conditions = HashMap::from([("duration_delta".to_owned(), value.to_string())]);
        self.synth.set_conditions(conditions).map_err(|e| e.to_string())
    }

    /// Sample at `temperature`, already checked, from the next utterance on.
    pub fn set_temperature(&mut self, temperature: f32) {
        self.temperature = Some(temperature);
    }

    /// Seed the sampling from the next utterance on.
    pub fn set_seed(&mut self, seed: u64) {
        self.seed = Some(seed);
    }

    pub fn speak(
        &mut self,
        text: &str,
        sink: &mut dyn FnMut(&[f32]) -> bool,
    ) -> Result<PttsResult, String> {
        self.speak_impl(text, sink, None)
    }

    pub fn speak_with_words(
        &mut self,
        text: &str,
        sink: &mut dyn FnMut(&[f32]) -> bool,
        word_sink: &mut dyn FnMut(&str, f64, f64),
    ) -> Result<PttsResult, String> {
        self.speak_impl(text, sink, Some(word_sink))
    }

    fn speak_impl(
        &mut self,
        text: &str,
        sink: &mut dyn FnMut(&[f32]) -> bool,
        mut word_sink: Option<&mut crate::WordSink<'_>>,
    ) -> Result<PttsResult, String> {
        // Said here: the library's message names Rust options, which a C caller does not have.
        if word_sink.is_some() && !self.has_alignment {
            return Err("no alignment head for word timestamps: add `alignment` to the \
                        checkpoint's config.json, with the values the \"Word timestamps\" \
                        section of ptts/README.md gives for it"
                .into());
        }
        let start = std::time::Instant::now();
        let opts = SpeechOptions {
            word_timestamps: word_sink.is_some(),
            normalize: Some(self.normalize),
            voice: self.voice.clone(),
            temperature: self.temperature,
            seed: self.seed,
            ..Default::default()
        };
        let mut stream = self.synth.stream_with(text, &opts).map_err(|e| e.to_string())?;
        let (mut samples, mut ttfa) = (0, None);
        // The stream publishes a chunk's words when its audio is decoded, which can be several
        // frames before a slow listener has it, so each waits here for its last sample.
        let rate = self.synth.sample_rate() as f64;
        let mut waiting = std::collections::VecDeque::new();
        // Dropping the stream on an early return stops generation.
        let mut cancelled = false;
        while let Some(pcm) = stream.next() {
            let pcm = pcm.map_err(|e| e.to_string())?;
            if pcm.is_empty() {
                continue;
            }
            ttfa.get_or_insert(start.elapsed());
            samples += pcm.len();
            if !sink(&pcm) {
                cancelled = true;
                break;
            }
            // Words as their audio goes out, not all at the end, so they can be followed while
            // it plays and are not lost to a later stop.
            if let Some(callback) = word_sink.as_mut() {
                waiting.extend(stream.take_word_timestamps());
                let heard = samples as f64 / rate + 1e-9;
                while let Some(word) = waiting.pop_front_if(|w| w.end <= heard) {
                    callback(&word.word, word.start, word.end);
                }
            }
        }
        if !cancelled && let Some(callback) = word_sink.as_mut() {
            waiting.extend(stream.take_word_timestamps());
            for word in waiting {
                callback(&word.word, word.start, word.end);
            }
        }
        Ok(PttsResult {
            frames: samples.div_ceil(self.frame_size) as u32,
            samples,
            ttfa_ms: ttfa.unwrap_or_default().as_secs_f64() * 1e3,
            total_ms: start.elapsed().as_secs_f64() * 1e3,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::PTTS_UNIT_ANE;

    #[test]
    #[ignore = "requires PTTS_TEST_CHECKPOINT pointing to an English Phonon checkpoint"]
    fn checkpoint_changes_its_rate_without_a_reload() {
        let dir = std::env::var_os("PTTS_TEST_CHECKPOINT").unwrap();
        let mut engine = Engine::open(Path::new(&dir), PTTS_UNIT_CPU, "en").unwrap();
        engine.set_seed(42);
        let text = "We walked along the river for a long while, talking about nothing. ".repeat(3);
        let mut samples = |delta: f32| {
            engine.set_duration_delta(delta).unwrap();
            engine.speak(&text, &mut |_| true).unwrap().samples
        };
        let (fast, usual, slow, again) = (samples(-0.4), samples(0.0), samples(0.4), samples(-0.4));
        assert!(fast < usual && usual < slow, "{fast} {usual} {slow}");
        assert_eq!(fast, again);
        assert!(engine.set_duration_delta(f32::NAN).is_err());
    }

    #[test]
    #[ignore = "requires PTTS_TEST_CHECKPOINT pointing to an English Phonon checkpoint"]
    fn checkpoint_voice_with_its_own_rate_refuses_another() {
        let from = std::path::PathBuf::from(std::env::var_os("PTTS_TEST_CHECKPOINT").unwrap());
        let dir = std::env::temp_dir().join(format!("ptts-fixed-rate-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        for name in ["model.q8.gguf", "tokenizer.json"] {
            std::fs::copy(from.join(name), dir.join(name)).unwrap();
        }
        let config = std::fs::read_to_string(from.join("config.json")).unwrap();
        let mut config: serde_json::Value = serde_json::from_str(&config).unwrap();
        config["voices"] = serde_json::json!([
            {"name": "fixed", "conditions": {"duration_delta": "0.0"}},
            {"name": "free", "conditions": {}},
        ]);
        std::fs::write(dir.join("config.json"), config.to_string()).unwrap();
        let engine = Engine::open(&dir, PTTS_UNIT_CPU, "en");
        std::fs::remove_dir_all(&dir).unwrap();
        let mut engine = engine.unwrap();
        engine.set_voice("fixed").unwrap();
        assert!(engine.set_duration_delta(-0.4).unwrap_err().contains("its own"));
        engine.set_voice("free").unwrap();
        engine.set_duration_delta(-0.4).unwrap();
    }

    #[test]
    #[ignore = "requires PTTS_TEST_CHECKPOINT pointing to an English Phonon checkpoint"]
    fn checkpoint_word_timestamps() {
        let dir = std::env::var_os("PTTS_TEST_CHECKPOINT").unwrap();
        let mut engine = Engine::open(Path::new(&dir), PTTS_UNIT_CPU, "en").unwrap();
        engine.set_seed(42);
        let mut words = Vec::new();
        let mut samples = 0;
        let result = engine
            .speak_with_words(
                "The cost—$2 million today.",
                &mut |pcm| {
                    samples += pcm.len();
                    true
                },
                &mut |word, start, end| words.push((word.to_owned(), start, end)),
            )
            .unwrap();
        assert_eq!(samples, result.samples);
        assert_eq!(
            words.iter().map(|w| w.0.as_str()).collect::<Vec<_>>(),
            ["The", "cost—$2 million", "today."]
        );
        assert!(
            words
                .iter()
                .all(|w| w.1 <= w.2 && w.2 <= samples as f64 / engine.synth.sample_rate() as f64)
        );
        assert!(words.windows(2).all(|w| w[0].2 <= w[1].1));
    }

    #[test]
    #[ignore = "requires PTTS_TEST_CHECKPOINT pointing to an English Phonon checkpoint"]
    fn checkpoint_word_timestamps_arrive_during_the_audio_and_outlast_a_cancel() {
        let dir = std::env::var_os("PTTS_TEST_CHECKPOINT").unwrap();
        let mut engine = Engine::open(Path::new(&dir), PTTS_UNIT_CPU, "en").unwrap();
        let text =
            "We walked along the river for a long while, talking about nothing much. ".repeat(8);
        // How much audio had gone out at each callback for it, and at each word.
        let heard = std::cell::Cell::new(0);
        let speak = |engine: &mut Engine, stop_at: usize| {
            engine.set_seed(42);
            heard.set(0);
            let mut at_word = Vec::new();
            engine
                .speak_with_words(
                    &text,
                    &mut |pcm| {
                        heard.set(heard.get() + pcm.len());
                        heard.get() < stop_at
                    },
                    &mut |_, _, _| at_word.push(heard.get()),
                )
                .unwrap();
            at_word
        };
        let whole = speak(&mut engine, usize::MAX);
        let total = heard.get();
        assert!(whole[0] < total / 2, "first word at {} of {total} samples", whole[0]);
        let cancelled = speak(&mut engine, total * 3 / 4);
        assert!(!cancelled.is_empty() && cancelled.len() < whole.len());
    }

    #[test]
    #[ignore = "requires PTTS_TEST_CHECKPOINT pointing to an English Phonon checkpoint"]
    fn checkpoint_no_word_arrives_before_a_slow_listener_has_its_audio() {
        let dir = std::env::var_os("PTTS_TEST_CHECKPOINT").unwrap();
        let mut engine = Engine::open(Path::new(&dir), PTTS_UNIT_CPU, "en").unwrap();
        engine.set_seed(42);
        let rate = engine.synth.sample_rate() as f64;
        let heard = std::cell::Cell::new(0);
        let (mut words, mut early) = (0, Vec::new());
        engine
            .speak_with_words(
                &"We walked along the river for a long while, talking about nothing. ".repeat(4),
                &mut |pcm| {
                    heard.set(heard.get() + pcm.len());
                    // Slower than the decoder, which then runs ahead by a full queue.
                    std::thread::sleep(std::time::Duration::from_millis(60));
                    true
                },
                &mut |word, _, end| {
                    words += 1;
                    let ahead = end - heard.get() as f64 / rate;
                    if ahead > 1e-6 {
                        early.push((word.to_owned(), ahead));
                    }
                },
            )
            .unwrap();
        assert!(words > 20, "{words}");
        assert!(early.is_empty(), "words before their audio, by seconds: {early:?}");
    }

    #[test]
    #[ignore = "requires PTTS_TEST_CHECKPOINT pointing to an English Phonon checkpoint"]
    fn checkpoint_without_an_alignment_head_says_what_to_add() {
        let from = std::path::PathBuf::from(std::env::var_os("PTTS_TEST_CHECKPOINT").unwrap());
        let dir = std::env::temp_dir().join(format!("ptts-no-head-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        // The files only, through any links: a checkpoint folder can also hold `voices/` or a
        // download's `.cache/`, and the call is refused before a voice is needed.
        for file in std::fs::read_dir(&from).unwrap() {
            let file = file.unwrap();
            if file.path().is_file() {
                std::fs::copy(file.path(), dir.join(file.file_name())).unwrap();
            }
        }
        let config = std::fs::read_to_string(dir.join("config.json")).unwrap();
        let mut config: serde_json::Value = serde_json::from_str(&config).unwrap();
        config.as_object_mut().unwrap().remove("alignment");
        std::fs::write(dir.join("config.json"), config.to_string()).unwrap();
        let mut engine = Engine::open(&dir, PTTS_UNIT_CPU, "en").unwrap();
        let error = engine.speak_with_words("Hello.", &mut |_| true, &mut |_, _, _| {});
        std::fs::remove_dir_all(&dir).unwrap();
        let error = error.err().unwrap();
        // What a C, Kotlin or Swift caller can do, which is not a Rust option or a flag.
        assert!(error.contains("config.json") && error.contains("ptts/README.md"), "{error}");
        assert!(!error.contains("SpeechOptions") && !error.contains("--"), "{error}");
    }

    fn open_error(unit: u32, lang: &str) -> String {
        match Engine::open(Path::new("no-such-checkpoint"), unit, lang) {
            Ok(_) => panic!("opened a checkpoint that does not exist"),
            Err(e) => e,
        }
    }

    // Each is refused before anything is loaded, so none needs weights.
    #[test]
    fn open_refuses_before_loading() {
        assert!(open_error(PTTS_UNIT_ANE, "en").contains("Apple only"));
        assert!(!open_error(PTTS_UNIT_CPU, "klingon").contains("no weights"));
        assert!(open_error(PTTS_UNIT_CPU, "en").contains("config.json"));
    }
}
