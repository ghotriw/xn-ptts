//! The engine on Apple platforms: the Core ML driver, with `dir` an exported bundle.
//!
//! Text preparation, normalization and tokenization are `ptts`'s, and generation is
//! `ptts_coreml`'s.

use crate::{PTTS_UNIT_ANE, PTTS_UNIT_CPU, PttsResult};
use ptts::alignment::TimestampPlan;
use ptts::plan::{Chunk, FadeIn};
use ptts::preprocess::Normalize;
use ptts::{ContinuousConditionerConfig, DurationDelta};
use ptts_coreml::Weights;
use ptts_coreml::phonon::driver::{Config, Phonon, Voice};
use ptts_coreml::run::Compute;
use std::path::{Path, PathBuf};

/// The rate of the audio the C API hands out.
const SAMPLE_RATE: usize = 24_000;

pub struct Engine {
    phonon: Phonon,
    tokenizer: ptts::tok::Tok,
    normalize: Normalize,
    dir: PathBuf,
    voices: Vec<String>,
    languages: Vec<String>,
    /// Seconds added to every word timestamp, from `bundle.json`'s `alignment`, which
    /// `export_coreml --alignment` writes; `None` for a bundle exported without it.
    alignment_shift: Option<f64>,
    /// Recomputes the frames' conditions for another `duration_delta`; `None` for a bundle
    /// without the data, such as one for a checkpoint that does not take it.
    duration_delta: Option<DurationDelta>,
}

/// What `export_coreml` writes for [`Engine::set_duration_delta`], if it did.
fn load_duration_delta(
    dir: &Path,
    meta: &serde_json::Value,
) -> Result<Option<DurationDelta>, String> {
    if meta["duration_delta"].is_null() {
        return Ok(None);
    }
    let cfg: ContinuousConditionerConfig =
        serde_json::from_value(meta["duration_delta"].clone())
            .map_err(|e| format!("bundle.json's duration_delta: {e}"))?;
    let host = Weights::open(&dir.join("host.safetensors"))?;
    let base = host.data("flow_lm.duration_delta.base")?.to_vec();
    let weight = host.data("flow_lm.duration_delta.weight").ok().map(<[f32]>::to_vec);
    DurationDelta::new(cfg, weight, base).map(Some)
}

/// The bundle's voices, its default first: the one `bundle.json` names, else the first by name.
fn voice_names(dir: &Path, meta: &serde_json::Value) -> Vec<String> {
    let mut names: Vec<String> =
        ptts::loader::voices_in(&dir.join("voices")).into_iter().map(|(name, _)| name).collect();
    let default = meta["default_voice"].as_str();
    if let Some(i) = default.and_then(|d| names.iter().position(|n| n == d)) {
        let name = names.remove(i);
        names.insert(0, name);
    }
    names
}

/// A voice as the exporter writes it: an `emb` tensor of `[1, T, D]` or `[T, D]`, and for a
/// voice baked into the checkpoint, the `conditions` it is spoken with.
fn load_voice(dir: &Path, name: &str) -> Result<Voice, String> {
    let w = Weights::open(&dir.join("voices").join(format!("{name}.safetensors")))?;
    let (shape, data) = w.get("emb").map_err(|_| format!("voice {name} has no `emb` tensor"))?;
    let len = if shape.len() == 3 { shape[1] } else { shape[0] };
    let conditions = w.data("conditions").ok().map(<[f32]>::to_vec);
    Ok(Voice { emb: data.to_vec(), len, conditions })
}

/// Mimi's frame rate, for the per-chunk frame budget.
const FRAME_RATE: f64 = 12.5;

impl Engine {
    pub fn open(dir: &Path, unit: u32, lang: &str) -> Result<Self, String> {
        let flow_unit = match unit {
            PTTS_UNIT_ANE => Compute::CpuAndNeuralEngine,
            PTTS_UNIT_CPU => Compute::CpuOnly,
            u => return Err(format!("unknown compute unit {u}")),
        };
        let meta: serde_json::Value = serde_json::from_slice(
            &std::fs::read(dir.join("bundle.json")).map_err(|e| format!("bundle.json: {e}"))?,
        )
        .map_err(|e| format!("bundle.json: {e}"))?;
        let get =
            |v: &serde_json::Value, k: &str| v[k].as_f64().ok_or(format!("bundle.json has no {k}"));
        let int = |k: &str| get(&meta, k).map(|v| v as usize);
        let dim = |k: &str| get(&meta["dims"], k).map(|v| v as usize);
        let cfg = Config {
            dims: ptts_coreml::phonon::flow_lm::Dims {
                d: dim("d")?,
                heads: dim("heads")?,
                // Bundles written before these were exported with their defaults.
                attn: dim("attn").or_else(|_| dim("d"))?,
                kv_heads: dim("kv_heads").or_else(|_| dim("heads"))?,
                layers: dim("layers")?,
                ff: dim("ff")?,
                ldim: dim("ldim")?,
                z: dim("z").ok(),
                flow_d: dim("flow_d")?,
                flow_blocks: dim("flow_blocks")?,
            },
            ctx: int("ctx")?,
            prefill_len: int("prefill_len")?,
            mimi: ptts_coreml::phonon::mimi::Dims::from_json(&meta["mimi"])?,
            mimi_window: int("mimi_window")?,
            max_frames: int("max_frames")?,
            eos_threshold: get(&meta, "eos_threshold")? as f32,
            temperature: get(&meta, "temperature")? as f32,
            seed: 0,
            flow_unit,
        };
        let voices = voice_names(dir, &meta);
        let languages = meta["languages"]
            .as_array()
            .map(|a| a.iter().filter_map(|l| l.as_str().map(str::to_string)).collect())
            .unwrap_or_default();
        let voice = load_voice(dir, voices.first().ok_or("no voices in the bundle")?)?;
        let tokenizer =
            ptts::tok::Tok::open(&dir.join("tokenizer.json")).map_err(|e| e.to_string())?;
        let normalize = lang.parse::<Normalize>().map_err(|e| e.to_string())?;
        let alignment_shift = meta["alignment"]["shift_s"].as_f64();
        let duration_delta = load_duration_delta(dir, &meta)?;
        Ok(Self {
            duration_delta,
            alignment_shift,
            phonon: Phonon::load(dir, cfg, voice)?,
            tokenizer,
            normalize,
            dir: dir.to_path_buf(),
            voices,
            languages,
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
        self.phonon.set_voice(load_voice(&self.dir, name)?)
    }

    /// Not supported yet: a bundle's voices are projected by the exporter, and the bundle
    /// carries no speaker projection to do it for a voice file such as the catalog's.
    pub fn add_voice(&mut self, _name: &str, _path: &Path) -> Result<(), String> {
        Err("adding a voice is not supported for Core ML bundles yet; export the bundle with \
             the voice in the checkpoint's voices/ folder"
            .into())
    }

    /// Normalize text as `lang` from the next utterance on.
    pub fn set_language(&mut self, lang: &str) -> Result<(), String> {
        self.normalize = lang.parse::<Normalize>().map_err(|e| e.to_string())?;
        Ok(())
    }

    /// Change the speaking rate from the next utterance on: negative is faster.
    pub fn set_duration_delta(&mut self, value: f32) -> Result<(), String> {
        if self.phonon.voice_has_conditions() {
            return Err("this voice carries its own conditions, so its duration_delta is fixed \
                        by the export"
                .into());
        }
        let duration = self.duration_delta.as_ref().ok_or(
            "this bundle cannot change duration_delta: export the bundle with a newer \
             export_coreml, from a checkpoint that takes it",
        )?;
        self.phonon.set_conditions(duration.conditions(value)?)
    }

    /// Sample at `temperature`, already checked, from the next utterance on.
    pub fn set_temperature(&mut self, temperature: f32) {
        self.phonon.set_temperature(temperature);
    }

    /// Seed the sampling from the next utterance on.
    pub fn set_seed(&mut self, seed: u64) {
        self.phonon.set_seed(seed);
    }

    /// Split `text` into chunks the prefill graph takes.
    ///
    /// The chunks every frontend makes, from [`ptts::plan::chunks`], with one addition the graph
    /// forces: it has a fixed number of rows, so a single sentence longer than that is cut by
    /// [`ptts::plan::fit`].
    fn plan(
        &self,
        text: &str,
        track_words: bool,
    ) -> Result<(Vec<Chunk>, Option<TimestampPlan>), String> {
        let max = self.phonon.max_tokens();
        // Sentences are grouped as `Synth` groups them, or at the graph's length when shorter.
        let group = max.min(ptts::tts_model::MAX_TOKENS_PER_CHUNK);
        // A bundle exported with a large `--max-tokens` would otherwise let through pieces
        // longer than the model says in one go.
        let fit_max = max.min(ptts::plan::MAX_FIT_TOKENS);
        // Timestamps are a by-product: text they cannot be planned for is still spoken.
        if track_words {
            match TimestampPlan::new(&self.tokenizer, text, self.normalize, group, max, FRAME_RATE)
            {
                Ok((chunks, plan)) => {
                    let shift = self.alignment_shift.unwrap_or_default();
                    return Ok((chunks, Some(plan.with_shift(shift))));
                }
                Err(e) => tracing::warn!("speaking without word timestamps: {e}"),
            }
        }
        let planned = ptts::plan::chunks(&self.tokenizer, text, self.normalize, group, FRAME_RATE)
            .map_err(|e| e.to_string())?;
        let planned =
            ptts::plan::fit_with_word_limit(planned, fit_max, max, &self.tokenizer, FRAME_RATE)
                .map_err(|e| e.to_string())?;
        let mut chunks = Vec::new();
        for chunk in planned.into_iter().filter(|c| !c.tokens.is_empty()) {
            // Only a single character that is too long is left uncut.
            if chunk.tokens.len() > max {
                return Err(format!(
                    "one character is {} tokens, over the {max} the model takes",
                    chunk.tokens.len()
                ));
            }
            chunks.push(chunk);
        }
        Ok((chunks, None))
    }

    pub fn speak(
        &mut self,
        text: &str,
        sink: &mut dyn FnMut(&[f32]) -> bool,
    ) -> Result<PttsResult, String> {
        self.speak_impl(text, sink, None, None, None)
    }

    /// Speak and emit original-text word spans with their audio times. The bundle must have
    /// been exported with `--alignment`.
    pub fn speak_with_words(
        &mut self,
        text: &str,
        sink: &mut dyn FnMut(&[f32]) -> bool,
        word_sink: &mut dyn FnMut(&str, f64, f64),
    ) -> Result<PttsResult, String> {
        self.speak_with_groups(text, sink, word_sink, &mut |_, _| true)
    }

    pub fn speak_with_groups(
        &mut self,
        text: &str,
        sink: &mut dyn FnMut(&[f32]) -> bool,
        word_sink: &mut crate::WordSink<'_>,
        group_sink: &mut dyn FnMut(usize, usize) -> bool,
    ) -> Result<PttsResult, String> {
        self.speak_progressive(text, sink, word_sink, group_sink, None)
    }

    pub fn speak_progressive(
        &mut self,
        text: &str,
        sink: &mut dyn FnMut(&[f32]) -> bool,
        word_sink: &mut crate::WordSink<'_>,
        group_sink: &mut dyn FnMut(usize, usize) -> bool,
        preview: Option<&mut crate::PreviewSink<'_>>,
    ) -> Result<PttsResult, String> {
        if !self.phonon.has_alignment_output() || self.alignment_shift.is_none() {
            return Err(
                "this bundle has no alignment head and shift; export it with --alignment".into()
            );
        }
        self.speak_impl(text, sink, Some(word_sink), Some(group_sink), preview)
    }

    fn speak_impl(
        &mut self,
        text: &str,
        sink: &mut dyn FnMut(&[f32]) -> bool,
        mut word_sink: Option<&mut crate::WordSink<'_>>,
        mut group_sink: Option<&mut dyn FnMut(usize, usize) -> bool>,
        mut preview: Option<&mut crate::PreviewSink<'_>>,
    ) -> Result<PttsResult, String> {
        let start = std::time::Instant::now();
        let (chunks, mut plan) = self.plan(text, word_sink.is_some())?;
        let track_words = plan.is_some();
        let (mut frames, mut samples, mut ttfa) = (0, 0, None);
        let mut pcm_buf = Vec::new();
        // What has been heard so far, for moving word boundaries out of pauses.
        let mut envelope = ptts::alignment::SpeechEnvelope::new(SAMPLE_RATE as u32);
        // Keep boundaries even if alignment fails mid-stream. Without a source
        // map only the end of the entire input is safe to report.
        let ends = plan.as_ref().map(TimestampPlan::group_ends);
        let count = chunks.len();
        let mut start_byte = 0;
        for (i, chunk) in chunks.into_iter().enumerate() {
            let (tokens, budget) = (&chunk.tokens, chunk.frame_budget);
            let rows = std::cell::RefCell::new(Vec::new());
            let mut consumed = 0;
            let mut delivered = samples;
            let mut enabled = plan.as_mut();
            let sample_offset = samples;
            // Mimi starts each chunk from a blank state; the fade hides the burst that makes.
            let mut fade = FadeIn::new(SAMPLE_RATE);
            let mut capture = |_frame: usize, range: std::ops::Range<usize>, all_probs: &[f32]| {
                let row: Vec<f32> = (range.start..range.end)
                    .map(|i| all_probs.get(i).copied().unwrap_or(0.0))
                    .collect();
                rows.borrow_mut().push(row);
            };
            let t = self.phonon.generate_with_alignment(
                tokens,
                chunk.frames_after_eos,
                budget,
                // Not for text spoken without them: there is nothing to read the rows for.
                if track_words && enabled.is_some() { Some(&mut capture) } else { None },
                &mut |pcm: &[f32]| {
                    // Core ML has been seen to hand back a stray non-finite sample; silence it
                    // rather than send it to the speaker.
                    pcm_buf.clear();
                    pcm_buf.extend(pcm.iter().map(|v| if v.is_finite() { *v } else { 0.0 }));
                    fade.apply(&mut pcm_buf);
                    if track_words {
                        envelope.push(&pcm_buf);
                    }
                    if !sink(&pcm_buf) {
                        return false;
                    }
                    delivered += pcm_buf.len();
                    if let (Some(cb), Some(p)) = (preview.as_mut(), enabled.as_deref_mut()) {
                        let rows = rows.borrow();
                        // The decoder can be several frames behind the attention tap.
                        let decoded = ((delivered - sample_offset) as f64 * FRAME_RATE
                            / SAMPLE_RATE as f64) as usize;
                        let ready = decoded.min(rows.len());
                        for row in &rows[consumed..ready] {
                            for (span, mut w) in
                                p.preview(row, sample_offset as f64 / SAMPLE_RATE as f64)
                            {
                                envelope.snap(std::slice::from_mut(&mut w));
                                if w.end <= delivered as f64 / SAMPLE_RATE as f64 {
                                    cb(span.start, span.end, w.start, w.end);
                                }
                            }
                        }
                        consumed = ready;
                    }
                    true
                },
            )?;
            ttfa.get_or_insert(start.elapsed() - t.total + t.ttfa);
            if !t.stopped
                && let (Some(callback), Some(p)) = (word_sink.as_deref_mut(), plan.as_mut())
            {
                let mut rows = rows.into_inner();
                rows.truncate(t.frames);
                match p.finish_chunk(&rows, sample_offset as f64 / SAMPLE_RATE as f64, t.saw_eos) {
                    Ok(mut words) => {
                        // Already shifted by the plan; now onto the audio, as `Synth` does.
                        envelope.snap(&mut words);
                        for word in words {
                            callback(&word.word, word.start, word.end);
                        }
                    }
                    // Stop timestamps, never the speech; the words already sent stand.
                    Err(e) => {
                        tracing::warn!("word timestamps stopped: {e}");
                        plan = None;
                    }
                }
            }
            frames += t.frames;
            samples += t.samples;
            if t.stopped {
                break;
            }
            if let Some(callback) = group_sink.as_deref_mut()
                && let Some(end) =
                    ends.as_ref().map_or_else(|| (i + 1 == count).then_some(text.len()), |v| v[i])
            {
                if !callback(start_byte, end) {
                    break;
                }
                start_byte = end;
            }
        }
        Ok(PttsResult {
            frames: frames as u32,
            samples,
            ttfa_ms: ttfa.unwrap_or_default().as_secs_f64() * 1e3,
            total_ms: start.elapsed().as_secs_f64() * 1e3,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "requires PTTS_TEST_BUNDLE with alignment"]
    fn group_stop_and_resume() {
        let dir = std::env::var_os("PTTS_TEST_BUNDLE").unwrap();
        let mut engine = Engine::open(Path::new(&dir), PTTS_UNIT_CPU, "en").unwrap();
        let sentence = "We walked along the river for a long while, talking about nothing much. ";
        let text = sentence.repeat(5);
        let mut offset = 0;
        let mut groups = 0;
        while offset < text.len() {
            let input = &text[offset..];
            let mut end = None;
            let samples = std::cell::Cell::new(0);
            let words = std::cell::Cell::new(0);
            let result = engine
                .speak_with_groups(
                    input,
                    &mut |pcm| {
                        samples.set(samples.get() + pcm.len());
                        true
                    },
                    &mut |_, _, _| words.set(words.get() + 1),
                    &mut |a, b| {
                        assert_eq!(a, 0);
                        assert!(b > a && input.is_char_boundary(b));
                        assert!(words.get() > 0);
                        assert!(end.replace((b, samples.get(), words.get())).is_none());
                        false
                    },
                )
                .unwrap();
            let (b, heard, timed) = end.unwrap();
            assert_eq!(heard, result.samples);
            assert_eq!(heard, samples.get());
            assert_eq!(timed, words.get());
            assert_eq!(b % sentence.len(), 0);
            offset += b;
            groups += 1;
        }
        assert!(groups > 1);
        engine
            .speak_with_groups(&text, &mut |_| false, &mut |_, _, _| panic!(), &mut |_, _| panic!())
            .unwrap();
    }

    /// Samples in a sentence at `delta`, with the same seed each time.
    fn samples(engine: &mut Engine, delta: f32) -> usize {
        engine.set_duration_delta(delta).unwrap();
        engine.set_seed(42);
        let text = "We walked along the river for a long while, talking about nothing much.";
        engine.speak(text, &mut |_| true).unwrap().samples
    }

    #[test]
    #[ignore = "requires PTTS_TEST_BUNDLE, a bundle with duration_delta"]
    fn bundle_speaking_rate_follows_duration_delta() {
        let dir = std::env::var_os("PTTS_TEST_BUNDLE").unwrap();
        let mut engine = Engine::open(Path::new(&dir), PTTS_UNIT_CPU, "en").unwrap();
        let as_exported = {
            engine.set_seed(42);
            let text = "We walked along the river for a long while, talking about nothing much.";
            engine.speak(text, &mut |_| true).unwrap().samples
        };
        let (fast, plain, slow) =
            (samples(&mut engine, -0.3), samples(&mut engine, 0.0), samples(&mut engine, 0.3));
        println!("samples at -0.3, 0, +0.3: {fast} {plain} {slow}");
        assert_eq!(plain, as_exported, "0 is what the bundle was exported with");
        assert!(fast < plain * 93 / 100 && slow > plain * 105 / 100, "{fast} {plain} {slow}");
        assert!(engine.set_duration_delta(f32::NAN).is_err());
        // Word timestamps keep to the audio at another pace.
        for delta in [-0.3, 0.3] {
            engine.set_duration_delta(delta).unwrap();
            engine.set_seed(42);
            let mut words = Vec::new();
            let result = engine
                .speak_with_words("We walked along the river.", &mut |_| true, &mut |w, a, b| {
                    words.push((w.to_owned(), a, b))
                })
                .unwrap();
            let duration = result.samples as f64 / SAMPLE_RATE as f64;
            assert_eq!(words.len(), 5, "{delta}: {words:?}");
            assert!(words.iter().all(|w| w.1 <= w.2 && w.2 <= duration), "{delta}: {words:?}");
        }
    }

    #[test]
    #[ignore = "requires PTTS_TEST_OLD_BUNDLE, a bundle exported without duration_delta data"]
    fn old_bundle_says_to_export_again() {
        let dir = std::env::var_os("PTTS_TEST_OLD_BUNDLE").unwrap();
        let mut engine = Engine::open(Path::new(&dir), PTTS_UNIT_CPU, "en").unwrap();
        let error = engine.set_duration_delta(0.1).unwrap_err();
        assert!(error.contains("newer export_coreml"), "{error}");
    }
}
