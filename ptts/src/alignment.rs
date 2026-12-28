//! Word timestamps from one Phonon flow-LM attention head's text-attention rows.
//!
//! This is a postprocessor for the optional attention callback. It does not alter synthesis;
//! callers provide the tokenizer pieces and one attention row per generated audio frame.

/// The flow-LM layer and head (both from zero) whose attention from each frame to the text
/// follows the word being spoken. Written and parsed as `L6H0`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct AlignmentHead {
    pub layer: usize,
    pub head: usize,
}

impl std::fmt::Display for AlignmentHead {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "L{}H{}", self.layer, self.head)
    }
}

impl std::str::FromStr for AlignmentHead {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, String> {
        let bad = || format!("{s:?} is not a head such as L6H0");
        let rest = s.strip_prefix(['L', 'l']).ok_or_else(bad)?;
        let (layer, head) = rest.split_once(['H', 'h']).ok_or_else(bad)?;
        Ok(Self {
            layer: layer.parse().map_err(|_| bad())?,
            head: head.parse().map_err(|_| bad())?,
        })
    }
}

/// What a checkpoint's word timestamps read, as `config.json` gives it under `alignment`:
/// the flow-LM layer and head (both from zero), and `shift_s`, seconds added to every word's
/// start and end before they are moved out of pauses. A head's attention runs ahead of the
/// audio, or behind it, by a steady amount, which the shift takes off.
#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct AlignmentConfig {
    pub layer: usize,
    pub head: usize,
    #[serde(default)]
    pub shift_s: f64,
}

impl AlignmentConfig {
    pub fn head(&self) -> AlignmentHead {
        AlignmentHead { layer: self.layer, head: self.head }
    }

    /// For a published checkpoint whose `config.json` has no `alignment` yet, by its Hub repo
    /// (`owner/name`, any revision). Found with `scripts/calibrate-alignment.py`: the head
    /// with the least 90th-percentile error against MMS forced alignment, the worse of read
    /// and paused speech, and the shift that takes off its median error on read speech.
    ///
    /// Measured on seven read texts and seven with pauses and lists per language, three seeds
    /// each, on Metal (which runs bf16); on the CPU with q8 weights the shift came out within
    /// 2 ms for English, French and Finnish, with the same heads. Phonon 40m Japanese is not calibrated yet: its words are its
    /// characters, which the alignment does not handle.
    pub fn published(repo: &str) -> Option<Self> {
        let (layer, head, shift_s) = match repo {
            "gradium/phonon-31m-en" => (3, 0, 0.235),
            "gradium/phonon-40m-en" => (6, 0, 0.225),
            "gradium/phonon-40m-fr" => (4, 4, 0.235),
            "gradium/phonon-40m-de" => (5, 5, 0.205),
            "gradium/phonon-40m-es" => (4, 6, 0.26),
            "gradium/phonon-40m-pt" => (4, 2, 0.305),
            "gradium/phonon-40m-it" => (1, 3, 0.115),
            "gradium/phonon-40m-nl" => (1, 3, 0.04),
            "gradium/phonon-40m-sv" => (1, 3, 0.04),
            "gradium/phonon-40m-no" => (1, 3, 0.05),
            "gradium/phonon-40m-ar" => (1, 3, 0.08),
            "gradium/phonon-40m-fi" => (3, 1, 0.41),
            "gradium/phonon-40m-pl" => (3, 1, 0.39),
            "gradium/phonon-40m-hi" => (3, 6, 0.225),
            "gradium/phonon-40m-ko" => (7, 1, 0.195),
            // One head and shift for its five languages: their shifts lie within 30 ms.
            "gradium/phonon-40m-multilingual" => (4, 4, 0.21),
            _ => return None,
        };
        Some(Self { layer, head, shift_s })
    }
}

/// A word boundary in seconds.
#[derive(Clone, Debug, PartialEq, serde::Serialize)]
pub struct WordTimestamp {
    pub word: String,
    pub start: f64,
    pub end: f64,
}

/// Turn per-frame probabilities over text tokens into monotonic word intervals.
///
/// `pieces` are SentencePiece-style tokenizer pieces (`▁` starts a word). Rows must contain
/// probabilities for those pieces only. Weak punctuation/continuations may be skipped cheaply;
/// skipping a new word is penalized. Skipped tokens receive interpolated boundaries so every
/// source word remains in the output.
pub fn align_attention(
    pieces: &[String],
    rows: &[Vec<f32>],
    frame_seconds: f64,
) -> Result<Vec<WordTimestamp>, crate::Error> {
    if pieces.is_empty() || rows.is_empty() || rows.iter().any(|r| r.len() != pieces.len()) {
        return Err(crate::Error::invalid_argument(
            "alignment needs nonempty text pieces and one probability per piece per frame",
        ));
    }
    let mut search = Search::new(pieces);
    for row in rows {
        search.push(row);
    }
    Ok(intervals(pieces, &search.path(), frame_seconds))
}

#[derive(Clone)]
struct Search {
    prefix: Vec<f32>,
    scores: Vec<f32>,
    back: Vec<Vec<usize>>,
    sent: usize,
    completed: usize,
}

impl Search {
    fn new(pieces: &[String]) -> Self {
        let n = pieces.len();
        // What skipping a piece costs the path: a word start dear, punctuation and the rest of a
        // word cheap. From the English prototype; halving or doubling each moved the 90th
        // percentile error by under 10 ms on English, French, German, Korean, Finnish and Polish,
        // with the calibrated heads.
        let mut skip_cost = Vec::with_capacity(n);
        for piece in pieces {
            let body = piece.trim_start_matches('▁');
            let cost = if piece.starts_with('▁') {
                0.55
            } else if body.chars().all(|c| "!?.,;:…".contains(c)) {
                0.02
            } else {
                0.06
            };
            skip_cost.push(cost);
        }
        let mut prefix = vec![0.0f32; n + 1];
        for i in 0..n {
            prefix[i + 1] = prefix[i] + skip_cost[i];
        }

        Self { prefix, scores: Vec::new(), back: Vec::new(), sent: 0, completed: 0 }
    }

    fn push(&mut self, row: &[f32]) {
        let n = row.len();
        let neg = f32::NEG_INFINITY;
        let previous = std::mem::replace(&mut self.scores, vec![neg; n]);
        if previous.is_empty() {
            self.scores[0] = row[0].max(1e-12).ln();
            return;
        }
        let prefix = &self.prefix;
        let mut parent = vec![0; n];
        for j in 0..n {
            let mut best = neg;
            let mut best_i = 0;
            for i in 0..=j {
                let skipped = if j > i + 1 { prefix[j] - prefix[i + 1] } else { 0.0 };
                let candidate = previous[i] - skipped;
                if candidate > best {
                    best = candidate;
                    best_i = i;
                }
            }
            parent[j] = best_i;
            self.scores[j] = best + row[j].max(1e-12).ln();
        }
        self.back.push(parent);
    }

    fn path(&self) -> Vec<usize> {
        let scores = &self.scores;
        let n = scores.len();
        let back = &self.back;
        let mut state = (0..n).max_by(|&a, &b| scores[a].total_cmp(&scores[b])).unwrap_or(0);
        let mut path = vec![state; back.len() + 1];
        for t in (1..=back.len()).rev() {
            state = back[t - 1][state];
            path[t - 1] = state;
        }

        path
    }
}

fn intervals(pieces: &[String], path: &[usize], frame_seconds: f64) -> Vec<WordTimestamp> {
    let n = pieces.len();
    let used = path.len();
    // The path is monotone, so each token occupies a single run.
    let mut observed = vec![None; n];
    let mut first = 0;
    for (i, &token) in path.iter().enumerate() {
        if i > 0 && path[i - 1] != token {
            first = i;
        }
        observed[token] = Some((first + i) as f64 / 2.0);
    }
    let known: Vec<usize> = observed.iter().enumerate().filter_map(|(i, x)| x.map(|_| i)).collect();
    let mut centers = vec![0.0; n];
    for i in 0..n {
        if let Some(center) = observed[i] {
            centers[i] = center;
            continue;
        }
        let before = known.iter().copied().take_while(|&k| k < i).last();
        let after = known.iter().copied().find(|&k| k > i);
        centers[i] = match (before, after) {
            (None, Some(b)) => (observed[b].unwrap() - (b - i) as f64).max(0.0),
            (Some(a), None) => (observed[a].unwrap() + (i - a) as f64).min(used as f64 - 1.0),
            (Some(a), Some(b)) => {
                let r = (i - a) as f64 / (b - a) as f64;
                observed[a].unwrap() + r * (observed[b].unwrap() - observed[a].unwrap())
            }
            (None, None) => 0.0,
        };
    }

    let mut ranges: Vec<(usize, usize, String)> = Vec::new();
    for (i, piece) in pieces.iter().enumerate() {
        if piece.starts_with('▁') && !ranges.is_empty() {
            ranges.push((i, i, piece.trim_start_matches('▁').to_string()));
        } else if let Some(last) = ranges.last_mut() {
            last.1 = i;
            last.2.push_str(piece);
        } else {
            ranges.push((i, i, piece.trim_start_matches('▁').to_string()));
        }
    }
    let mut out = Vec::with_capacity(ranges.len());
    for (first, last, word) in ranges {
        let raw_start = if first == 0 { 0.0 } else { (centers[first - 1] + centers[first]) / 2.0 };
        let raw_end =
            if last + 1 == n { used as f64 } else { (centers[last] + centers[last + 1]) / 2.0 };
        // No offset here: how far a head's attention runs ahead of the audio is the
        // checkpoint's calibrated shift, added later (`shift_words`). A chunk's first word
        // therefore starts on its first frame, where its audio begins.
        out.push(WordTimestamp {
            word,
            start: raw_start * frame_seconds,
            end: raw_end * frame_seconds,
        });
    }
    for i in 0..out.len().saturating_sub(1) {
        out[i].end = out[i].end.min(out[i + 1].start);
        // A skipped word can have a sub-frame interval. Keep its start ordered even when
        // neighboring token centers fall in the same codec frame.
        if out[i + 1].start <= out[i].start {
            out[i + 1].start = out[i].start + frame_seconds * 1e-6;
        }
        out[i].end = out[i].end.max(out[i].start);
    }
    let duration = used as f64 * frame_seconds;
    for word in &mut out {
        word.start = word.start.min(duration);
        word.end = word.end.max(word.start).min(duration);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pieces(xs: &[&str]) -> Vec<String> {
        xs.iter().map(|x| (*x).to_string()).collect()
    }

    #[test]
    fn alignment_comes_from_the_config_or_the_published_table() {
        let config: AlignmentConfig =
            serde_json::from_str(r#"{"layer": 4, "head": 4, "shift_s": 0.17}"#).unwrap();
        assert_eq!(config.head(), AlignmentHead { layer: 4, head: 4 });
        assert_eq!(config.shift_s, 0.17);
        let published = AlignmentConfig::published("gradium/phonon-40m-fr").unwrap();
        assert_eq!((published.layer, published.head), (4, 4));
        assert_eq!(AlignmentConfig::published("gradium/phonon-40m-ja"), None);
        assert_eq!(AlignmentConfig::published("someone/else"), None);
    }

    #[test]
    fn heads_read_and_print_as_layer_and_head() {
        let head: AlignmentHead = "L6H0".parse().unwrap();
        assert_eq!(head, AlignmentHead { layer: 6, head: 0 });
        assert_eq!("l12h3".parse::<AlignmentHead>().unwrap().to_string(), "L12H3");
        for bad in ["", "6H0", "L6", "LxH0", "L6H", "L6H0x"] {
            assert!(bad.parse::<AlignmentHead>().is_err(), "{bad:?}");
        }
    }

    #[test]
    fn short_audio_bounds_every_interval() {
        let toks = pieces(&["▁a", "▁b", "▁c"]);
        let got = align_attention(&toks, &[vec![1.0, 0.0, 0.0]], 0.08).unwrap();
        assert!(got.iter().all(|w| w.start <= w.end && w.end <= 0.08));
        assert_eq!(got.last().unwrap().end, 0.08);
    }

    #[test]
    fn stronger_continuation_beats_staying_on_word_start() {
        let toks = pieces(&["▁some", "one", "▁else"]);
        let mut rows = vec![vec![1.0, 0.0, 0.0]];
        rows.extend(vec![vec![0.45, 0.55, 0.0]; 4]);
        rows.push(vec![0.0, 0.0, 1.0]);
        let got = align_attention(&toks, &rows, 1.0).unwrap();
        assert_eq!(got[1].start, 3.75);
        assert_eq!(got[1].end, 6.0);
    }

    #[test]
    fn skipped_word_is_interpolated_and_output_stays_monotonic() {
        let toks = pieces(&["▁Wait", "▁and", "▁go"]);
        let rows = vec![vec![0.99, 0.005, 0.005], vec![0.005, 0.005, 0.99]];
        let got = align_attention(&toks, &rows, 0.08).unwrap();
        assert_eq!(got.iter().map(|w| w.word.as_str()).collect::<Vec<_>>(), ["Wait", "and", "go"]);
        assert!(got.windows(2).all(|w| w[0].start <= w[0].end && w[0].end <= w[1].start));
        assert!(got[1].end > got[1].start, "the skipped word has an interpolated interval");
    }

    #[test]
    fn punctuation_and_subpieces_do_not_force_separate_word_intervals() {
        let toks = pieces(&["▁Wait", "?", "▁some", "one"]);
        let rows = vec![
            vec![0.95, 0.02, 0.02, 0.01],
            vec![0.02, 0.01, 0.95, 0.02],
            vec![0.01, 0.01, 0.03, 0.95],
        ];
        let got = align_attention(&toks, &rows, 0.08).unwrap();
        assert_eq!(got.iter().map(|w| w.word.as_str()).collect::<Vec<_>>(), ["Wait?", "someone"]);
    }

    #[test]
    fn intervals_never_overlap_after_first_word_shift() {
        let toks = pieces(&["▁Wait", "▁did", "▁you"]);
        let rows = vec![vec![0.95, 0.03, 0.02], vec![0.03, 0.95, 0.02], vec![0.02, 0.03, 0.95]];
        let got = align_attention(&toks, &rows, 0.08).unwrap();
        assert!(got.windows(2).all(|w| w[0].end <= w[1].start));
        assert!(got[0].start < got[1].start);
    }
}

/// Add `seconds` to every boundary of one chunk's words, timed from the chunk's first frame,
/// keeping them inside its `duration`: past it lies the next chunk's audio, or none. A word
/// that begins on the first frame keeps its start: the alignment starts each chunk's first
/// word there, which is where the chunk's audio begins whatever the head, so shifting it would
/// only move it into the word. The same amount on every other boundary, and the same limits,
/// keep the words in order.
fn shift_words(words: &mut [WordTimestamp], seconds: f64, duration: f64) {
    for word in words {
        if word.start > 1e-9 {
            word.start = (word.start + seconds).clamp(0.0, duration);
        }
        word.end = (word.end + seconds).min(duration).max(word.start);
    }
}

/// Loudness of the audio a stream has delivered so far, in 5 ms windows, for moving word
/// boundaries the attention put in a pause onto the speech either side of it.
///
/// Attention moves on to the next word during a pause, so an aligned start can fall up to
/// half a second before the word is heard, and an end some way into the silence after it.
/// [`Self::snap`] decides only from audio already made, so it works on a stream, and it does
/// not depend on the model. Its rules, all of them:
///
/// - Sound is a 5 ms window at or above the threshold: the highest of -50 dBFS, the
///   background (the 10th percentile of what has been heard) plus 10 dB but no closer than
///   25 dB to the loudest window, and the loudest window less 35 dB. A pause is a run of silent windows of at least 100 ms, or any
///   silence the stream opens with; anything shorter (the closure before a stop) is speech.
/// - A word wholly inside a pause moves to where the sound after it begins. If the next word
///   starts there too, it has taken this word's place, and the two share the next word's
///   interval by their graphemes; otherwise the word keeps its length.
/// - A start inside a pause moves forward to where sound begins.
/// - An end inside a pause moves back to where sound stops, plus 30 ms for a quiet release.
/// - Boundaries past the audio heard so far stay, and words are kept in order.
///
/// Moving each of the four level thresholds by 5 dB either way moved the 90th-percentile
/// error by under 10 ms on six languages; without the rule for a word wholly in a pause, it
/// grew by 150 to 250 ms on Finnish and Polish.
#[derive(Clone, Debug)]
pub struct SpeechEnvelope {
    hop: usize,
    sample_rate: f64,
    /// Sum of squares and count of the window being filled.
    partial: (f64, usize),
    /// dBFS of each full window.
    db: Vec<f32>,
}

impl SpeechEnvelope {
    /// Window length, in seconds.
    pub const HOP: f64 = 0.005;
    /// Below this a window is silence whatever else the audio does, in dBFS.
    const FLOOR_DB: f32 = -50.0;
    /// A window is sound when it is this far above the background noise...
    const NOISE_MARGIN_DB: f32 = 10.0;
    /// ...and no more than this far below the loudest window so far.
    const RANGE_DB: f32 = 35.0;
    /// The noise term stays at least this far below the loudest window.
    const NOISE_CAP_DB: f32 = 25.0;
    /// Silence shorter than this is a closure inside speech (the stop before a `t`), not a
    /// pause, and is left alone.
    const MIN_PAUSE: f64 = 0.1;
    /// Kept after the last loud window of a word, for the quiet release of a `t` or `h`.
    const HANGOVER: f64 = 0.03;
    /// How close to the end of a pause the next word must start for a word moved out of the
    /// pause to share its interval.
    const REACH: f64 = 0.2;

    pub fn new(sample_rate: u32) -> Self {
        let hop = ((sample_rate as f64 * Self::HOP).round() as usize).max(1);
        Self { hop, sample_rate: sample_rate as f64, partial: (0.0, 0), db: Vec::new() }
    }

    /// Add the next delivered samples.
    pub fn push(&mut self, pcm: &[f32]) {
        for &x in pcm {
            self.partial.0 += (x as f64) * (x as f64);
            self.partial.1 += 1;
            if self.partial.1 == self.hop {
                let rms = (self.partial.0 / self.hop as f64).sqrt();
                self.db.push((20.0 * (rms + 1e-10).log10()) as f32);
                self.partial = (0.0, 0);
            }
        }
    }

    fn hop_seconds(&self) -> f64 {
        self.hop as f64 / self.sample_rate
    }

    /// The level a window must reach to be sound: the absolute floor, the background noise
    /// (the 10th percentile of what has been heard) plus a margin, and the loudest window less
    /// the range, whichever is highest. Early in a stream the floor decides.
    fn threshold(levels: &[f32]) -> f32 {
        if levels.is_empty() {
            return Self::FLOOR_DB;
        }
        let mut db = levels.to_vec();
        let tenth = db.len() / 10;
        let (_, &mut noise, _) = db.select_nth_unstable_by(tenth, f32::total_cmp);
        let loudest = levels.iter().copied().fold(f32::MIN, f32::max);
        // With less than a tenth of the audio silent, that percentile is speech; the noise
        // term never reaches within NOISE_CAP_DB of the loudest window, so speech stays sound.
        let noise = (noise + Self::NOISE_MARGIN_DB).min(loudest - Self::NOISE_CAP_DB);
        Self::FLOOR_DB.max(noise).max(loudest - Self::RANGE_DB)
    }

    /// Put word boundaries that lie in a pause onto the edges of the sound around it, by the
    /// rules listed on [`SpeechEnvelope`].
    pub fn snap(&self, words: &mut [WordTimestamp]) {
        self.snap_from(words, 0);
    }

    /// Snap one recent estimate using at most eight seconds of delivered audio.
    /// Keep absolute window indices so the left edge is never mistaken for
    /// the start of the utterance. Final timestamps still use the full history.
    pub fn snap_preview(&self, word: &mut WordTimestamp) {
        let windows = (8.0 / self.hop_seconds()).ceil() as usize;
        let first = self.db.len().saturating_sub(windows);
        self.snap_from(std::slice::from_mut(word), first);
    }

    fn snap_from(&self, words: &mut [WordTimestamp], first_window: usize) {
        let threshold = Self::threshold(&self.db[first_window..]);
        let loud = |i: usize| self.db[i] >= threshold;
        let hop = self.hop_seconds();
        let min_pause = (Self::MIN_PAUSE / hop).ceil() as usize;
        // The silent run around window `i`, as `first..end`, if `i` is silent and it is long
        // enough to be a pause.
        let pause = |i: usize| -> Option<std::ops::Range<usize>> {
            if i < first_window || i >= self.db.len() || loud(i) {
                return None;
            }
            let first = (first_window..i).rev().find(|&j| loud(j)).map_or(first_window, |j| j + 1);
            let end = (i..self.db.len()).find(|&j| loud(j)).unwrap_or(self.db.len());
            // Silence from the start of the stream is a pause however short: no word came
            // before it, so it cannot be the closure inside one.
            (first == 0 || end - first >= min_pause).then_some(first..end)
        };
        let eps = hop / 2.0;
        for n in 0..words.len() {
            let (start, end) = (words[n].start, words[n].end);
            let next_start = words.get(n + 1).map(|w| w.start);
            let i = (start / hop).floor() as usize;
            // A word wholly inside a pause: the attention went on to it during the silence,
            // and it is said after. It moves to where sound begins. The next word, if it
            // starts there too, has taken this one's place, so the two share the next word's
            // interval by their letters; otherwise the word keeps its length.
            if let Some(run) = pause(i)
                && run.end as f64 * hop >= end - eps
                && run.end < self.db.len()
            {
                let onset = run.end as f64 * hop;
                let follows = next_start.filter(|&s| (s - onset).abs() <= Self::REACH);
                match (follows, words.get(n + 1)) {
                    (Some(_), Some(next)) if next.end > onset => {
                        // Graphemes, not chars: a Hangul syllable is one, a Devanagari letter
                        // with its vowel sign is one. Unwritten Arabic short vowels still go
                        // uncounted; this only splits one stretch of audio between two words.
                        let letters = |w: &WordTimestamp| {
                            use unicode_segmentation::UnicodeSegmentation as _;
                            w.word
                                .graphemes(true)
                                .filter(|g| g.chars().any(char::is_alphanumeric))
                                .count()
                                .max(1) as f64
                        };
                        let (mine, theirs) = (letters(&words[n]), letters(next));
                        let split = onset + (next.end - onset) * mine / (mine + theirs);
                        words[n].start = onset;
                        words[n].end = split;
                        words[n + 1].start = split;
                    }
                    _ => {
                        let length = end - start;
                        let limit = next_start.map_or(f64::INFINITY, |s| s.max(onset));
                        words[n].start = onset;
                        words[n].end = (onset + length).min(limit).max(onset);
                    }
                }
                continue;
            }
            if let Some(run) = pause(i)
                && run.end < self.db.len()
                && (run.end as f64 * hop) < end
            {
                words[n].start = run.end as f64 * hop;
            }
            let k = ((end / hop).ceil() as usize).saturating_sub(1);
            if let Some(run) = pause(k)
                && run.start > first_window
            {
                let last = (run.start as f64 * hop + Self::HANGOVER).min(end);
                if last > words[n].start {
                    words[n].end = last;
                }
            }
        }
        // A word moved out of a pause can meet the next; keep them in order.
        for n in 1..words.len() {
            if words[n - 1].end > words[n].start {
                words[n - 1].end = words[n].start.max(words[n - 1].start);
            }
        }
    }
}

use crate::plan::{self, Chunk};
use crate::preprocess::{Normalize, NormalizedText};
use crate::tts_model::prepare_text_prompt;

/// Source mappings for a sequence of chunks, in audio order.
#[derive(Clone)]
pub struct TimestampPlan {
    search: Option<Search>,
    text: String,
    pub(crate) frame_seconds: f64,
    chunks: std::collections::VecDeque<(Vec<String>, Sources)>,
    pending: Option<SourceInterval>,
    /// The source of a word begun in a chunk that ended without EOS and continued in the
    /// next: its start is unknown, so what is left of it gets no interval.
    cut_off: Option<std::ops::Range<usize>>,
    /// Seconds added to every boundary. See [`Self::with_shift`].
    shift: f64,
}

impl TimestampPlan {
    /// Before synthesis, snapshot resumable UTF-8 offsets after each fitted chunk.
    /// A split or expanded source word must finish before it can be consumed.
    pub fn group_ends(&self) -> Vec<Option<usize>> {
        let mut consumed = 0;
        self.chunks
            .iter()
            .enumerate()
            .map(|(i, (_, sources))| {
                for span in sources {
                    consumed = consumed.max(span.end);
                }
                match self.chunks.get(i + 1) {
                    None => Some(self.text.len()),
                    Some((_, next)) => {
                        next.first().filter(|s| s.start >= consumed).map(|s| s.start)
                    }
                }
            })
            .collect()
    }

    /// Normalize and fit text once, validating tokenizer boundaries before generation.
    pub fn new(
        tokenizer: &dyn crate::Tokenizer,
        text: &str,
        normalize: Normalize,
        group: usize,
        max: usize,
        frame_rate: f64,
    ) -> Result<(Vec<Chunk>, Self), String> {
        if normalize.words_span_runs() {
            tracing::warn!(
                "Japanese word timestamps are one interval per run of text without spaces"
            );
        }
        let mut planned = Vec::new();
        for (offset, paragraph) in plan::paragraphs(text) {
            let normalized = normalize.apply_with_spans(paragraph);
            // The chunks `plan::chunks` would make of the normalized text, keeping where each
            // sentence lies in it.
            let (prepared, groups) =
                crate::tts_model::sentence_groups(tokenizer, &normalized.text, group)
                    .map_err(|e| e.to_string())?;
            let mut local = groups
                .iter()
                .map(|g| Chunk::new(prepared[g.clone()].to_owned(), tokenizer, frame_rate))
                .collect::<crate::Result<Vec<_>>>()
                .map_err(|e| e.to_string())?;
            if local.is_empty() {
                continue;
            }
            let mapping = group_sources(&normalized, &prepared, &groups)?;
            for (chunk, sources) in local.iter_mut().zip(mapping) {
                chunk.word_sources =
                    sources.into_iter().map(|r| offset + r.start..offset + r.end).collect();
            }
            planned.extend(local);
        }
        if planned.is_empty() {
            return Err("nothing to synthesize: the text is empty".into());
        }
        let mut chunks = plan::fit_with_word_limit(
            planned,
            max.min(plan::MAX_FIT_TOKENS),
            max,
            tokenizer,
            frame_rate,
        )
        .map_err(|e| e.to_string())?;
        let mut mapping = std::collections::VecDeque::new();
        for chunk in &mut chunks {
            if chunk.tokens.is_empty() || chunk.tokens.len() > max {
                return Err("timestamp chunk has an invalid token count".into());
            }
            let (prompt, _) = prepare_text_prompt(&chunk.text);
            include_prompt_stop(&prompt, &mut chunk.word_sources)?;
            let pieces =
                tokenizer.alignment_pieces(&prompt, &chunk.tokens).map_err(|e| e.to_string())?;
            mapping.push_back((pieces, std::mem::take(&mut chunk.word_sources)));
        }
        Ok((
            chunks,
            Self {
                text: text.to_owned(),
                frame_seconds: 1.0 / frame_rate,
                chunks: mapping,
                pending: None,
                cut_off: None,
                shift: 0.0,
                search: None,
            },
        ))
    }

    /// Add `seconds` to every word's start and end, within the audio of its chunk: the head's
    /// attention runs ahead of, or behind, the audio by a steady amount.
    #[must_use]
    pub fn with_shift(mut self, seconds: f64) -> Self {
        self.shift = seconds;
        self
    }

    /// Feed consecutive attention rows for this chunk. Returns new provisional
    /// UTF-8 ranges with absolute times. Finish with the same rows, even on missing EOS.
    pub fn preview(
        &mut self,
        row: &[f32],
        offset: f64,
    ) -> Vec<(std::ops::Range<usize>, WordTimestamp)> {
        let Some((pieces, sources)) = self.chunks.front() else { return vec![] };
        if row.is_empty() || row.len() != pieces.len() {
            return vec![];
        }
        let search = self.search.get_or_insert_with(|| Search::new(pieces));
        search.push(row);
        let frames = search.back.len() + 1;
        if frames < 6 || !frames.is_multiple_of(2) {
            return vec![];
        }
        let path = search.path();
        // Require a later word to have been reached four frames ago.
        let reached = path[frames - 5];
        let complete = pieces
            .iter()
            .enumerate()
            .skip(1)
            .take(reached)
            .filter(|(_, p)| p.starts_with('▁'))
            .count();
        if complete <= search.completed || complete >= sources.len() {
            return vec![];
        }
        search.completed = complete;
        let mut aligned = intervals(pieces, &path, self.frame_seconds);
        if aligned.len() != sources.len() {
            return vec![];
        }
        shift_words(&mut aligned, self.shift, frames as f64 * self.frame_seconds);
        let mut pending = None;
        let mut cut = self.cut_off.clone().or_else(|| self.pending.as_ref().map(|p| p.0.clone()));
        let mut result = vec![];
        let spans = aligned.into_iter().zip(sources).take(complete).filter_map(|(w, source)| {
            if let Some(c) = cut.as_mut().filter(|c| overlap(c, source)) {
                c.start = c.start.min(source.start);
                c.end = c.end.max(source.end);
                return None;
            }
            Some((source.clone(), offset + w.start, offset + w.end))
        });
        emit_words(&mut pending, spans, sources.get(complete), |span, start, end| {
            if span.start >= search.sent {
                search.sent = span.end;
                result.push((
                    span.clone(),
                    WordTimestamp { word: self.text[span].to_owned(), start, end },
                ));
            }
        });
        result
    }

    /// Consume one chunk. Without EOS the model may never have spoken its suffix.
    pub fn finish_chunk(
        &mut self,
        rows: &[Vec<f32>],
        offset: f64,
        saw_eos: bool,
    ) -> Result<Vec<WordTimestamp>, String> {
        let search = self.search.take();
        let (pieces, sources) = self.chunks.pop_front().ok_or("no timestamp chunk remaining")?;
        let next = self.chunks.front().and_then(|(_, spans)| spans.first());
        if !saw_eos {
            let held = self.pending.take().map(|(span, ..)| span);
            let cut = self.cut_off.take();
            self.cut_off =
                sources.last().filter(|last| next.is_some_and(|s| overlap(s, last))).map(|last| {
                    let mut span = last.clone();
                    for earlier in [held, cut].into_iter().flatten() {
                        if overlap(&earlier, &span) {
                            span = span.start.min(earlier.start)..span.end.max(earlier.end);
                        }
                    }
                    span
                });
            return Ok(Vec::new());
        }
        let mut aligned = match search {
            Some(search) if search.back.len() + 1 == rows.len() => {
                intervals(&pieces, &search.path(), self.frame_seconds)
            }
            _ => align_attention(&pieces, rows, self.frame_seconds).map_err(|e| e.to_string())?,
        };
        if aligned.len() != sources.len() {
            return Err("alignment and source word counts differ".into());
        }
        // Here, while the words are still timed from their own chunk: a word held for the
        // next one has already had its shift and its limits.
        shift_words(&mut aligned, self.shift, rows.len() as f64 * self.frame_seconds);
        let mut cut = self.cut_off.take();
        let intervals: Vec<SourceInterval> = aligned
            .into_iter()
            .zip(sources)
            .filter_map(|(w, source)| {
                if let Some(cut) = cut.as_mut().filter(|cut| overlap(cut, &source)) {
                    *cut = cut.start.min(source.start)..cut.end.max(source.end);
                    return None;
                }
                Some((source, offset + w.start, offset + w.end))
            })
            .collect();
        self.cut_off = cut.filter(|cut| next.is_some_and(|s| overlap(s, cut)));
        let mut result = Vec::new();
        emit_words(&mut self.pending, intervals.into_iter(), next, |span, start, end| {
            result.push(WordTimestamp { word: self.text[span].to_owned(), start, end })
        });
        Ok(result)
    }
}
type Sources = Vec<std::ops::Range<usize>>;

fn include_prompt_stop(prompt: &str, sources: &mut Sources) -> Result<(), String> {
    let count = prompt.split_whitespace().count();
    if count == sources.len() + 1
        && prompt.ends_with(" 。")
        && let Some(last) = sources.last()
    {
        sources.push(last.clone());
    }
    if sources.len() != count {
        return Err("prompt and source word counts differ".into());
    }
    Ok(())
}

/// Map each chunk directly into the prepared text. When a sentence boundary splits
/// a word ("Hello!World"), both parts retain the same source range.
fn group_sources(
    normalized: &NormalizedText,
    prepared: &str,
    groups: &[crate::tts_model::SentenceGroup],
) -> Result<Vec<Sources>, String> {
    let mut sources: Sources = normalized.words.iter().map(|w| w.source.clone()).collect();
    include_prompt_stop(prepared, &mut sources)?;
    let starts: Vec<usize> = word_ranges(prepared).map(|r| r.start).collect();
    let mut result = Vec::with_capacity(groups.len());
    for range in groups {
        let mut spans = Vec::new();

        for word in word_ranges(&prepared[range.clone()]) {
            let at = range.start + word.start;
            // The word of `prepared` this one starts in: the last to start at or before it.
            let index = starts.partition_point(|&s| s <= at).saturating_sub(1);
            spans.push(sources[index].clone());
        }
        result.push(spans);
    }
    Ok(result)
}

/// The byte range of each whitespace-separated word of `text`, as `split_whitespace` finds them.
fn word_ranges(text: &str) -> impl Iterator<Item = std::ops::Range<usize>> + '_ {
    text.split_whitespace().map(move |word| {
        let start = word.as_ptr() as usize - text.as_ptr() as usize;
        start..start + word.len()
    })
}

type SourceInterval = (std::ops::Range<usize>, f64, f64);

/// Whether two source ranges share a byte: two spoken words from one source word do.
fn overlap(a: &std::ops::Range<usize>, b: &std::ops::Range<usize>) -> bool {
    a.start < b.end && b.start < a.end
}

/// Hold back only the interval whose source continues in the next chunk.
fn emit_words(
    pending: &mut Option<SourceInterval>,
    intervals: impl Iterator<Item = SourceInterval>,
    next: Option<&std::ops::Range<usize>>,
    mut emit: impl FnMut(std::ops::Range<usize>, f64, f64),
) {
    for (source, start, end) in intervals {
        if let Some(last) = pending.as_mut().filter(|last| overlap(&last.0, &source)) {
            last.0.start = last.0.start.min(source.start);
            last.0.end = last.0.end.max(source.end);
            last.1 = last.1.min(start);
            last.2 = last.2.max(end);
        } else if let Some((span, a, b)) = pending.replace((source, start, end)) {
            emit(span, a, b);
        }
    }
    if let Some((span, a, b)) = pending.take_if(|last| !next.is_some_and(|s| overlap(s, &last.0))) {
        emit(span, a, b);
    }
}

#[cfg(test)]
mod mapping_tests {
    use super::*;

    /// One token per character, a space being a `▁` of its own, as SentencePiece's can be.
    struct Chars;

    impl crate::Tokenizer for Chars {
        fn alignment_pieces(&self, prompt: &str, _ids: &[u32]) -> crate::Result<Vec<String>> {
            Ok(prompt
                .chars()
                .enumerate()
                .map(|(i, c)| match (i, c) {
                    (_, ' ') => "▁".to_string(),
                    (0, c) => format!("▁{c}"),
                    (_, c) => c.to_string(),
                })
                .collect())
        }

        fn encode(&self, text: &str) -> xn::Result<Vec<u32>> {
            Ok(text.chars().map(|c| c as u32).collect())
        }

        fn decode(&self, tokens: &[u32]) -> xn::Result<String> {
            Ok(tokens.iter().filter_map(|&t| char::from_u32(t)).collect())
        }
    }

    #[test]
    fn previews_wait_for_the_next_word_and_leave_final_alignment_intact() {
        let pieces: Vec<String> = ["▁é", "▁two", "▁three"].map(String::from).into();
        let mut plan = TimestampPlan {
            text: "é two three".into(),
            frame_seconds: 0.08,
            shift: 0.15,
            search: None,
            pending: None,
            cut_off: None,
            chunks: [(pieces.clone(), vec![0..2, 3..6, 7..12])].into(),
        };
        let mut baseline = plan.clone();
        let mut rows = vec![];
        let mut early = vec![];
        let expected = [0, 0, 0, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2];
        for (i, token) in expected.into_iter().enumerate() {
            let mut row = vec![0.001; 3];
            row[token] = 1.;
            early.extend(plan.preview(&row, 1.));
            rows.push(row);
            if i < 7 {
                assert!(early.is_empty())
            }
            if i < 13 {
                assert!(early.len() <= 1)
            }
        }
        assert_eq!(plan.search.as_ref().unwrap().path(), expected);
        assert_eq!(early.iter().map(|p| p.0.clone()).collect::<Vec<_>>(), [0..2, 3..6]);
        for cut in [false, true] {
            let mut shared = baseline.clone();
            if cut {
                shared.cut_off = Some(0..2)
            } else {
                shared.pending = Some((0..2, 0., 0.5))
            }
            let spans = rows.iter().flat_map(|r| shared.preview(r, 1.)).collect::<Vec<_>>();
            assert_eq!(spans.len(), 1);
            assert_eq!(spans[0].0, 3..6);
            assert!(shared.finish_chunk(&rows, 1., false).unwrap().is_empty());
        }
        assert_eq!(plan.finish_chunk(&rows, 1., true), baseline.finish_chunk(&rows, 1., true));
    }

    #[test]
    fn paragraphs_preserve_utf8_resume_offsets_in_both_plans() {
        let text = "\nCafé noir\r\n  \nNext line\rEnd\n";
        let en = Normalize::for_lang(crate::preprocess::Lang::En);
        let (chunks, plan) = TimestampPlan::new(&Chars, text, en, 200, 200, 12.5).unwrap();
        let plain = plan::chunks(&Chars, text, en, 200, 12.5).unwrap();
        for parts in [&chunks, &plain] {
            assert_eq!(
                parts.iter().map(|c| c.text.as_str()).collect::<Vec<_>>(),
                ["Café noir.", "Next line.", "End."]
            );
        }
        assert_eq!(plan.group_ends(), [text.find("Next"), text.find("End"), Some(text.len())]);
    }

    #[test]
    fn timestamp_chunks_split_with_the_languages_abbreviations() {
        let text = "Thank Mrs. Patterson at 6 a.m. tomorrow. Then leave.";
        let en = Normalize::for_lang(crate::preprocess::Lang::En);
        // With a one-token budget, every detected sentence gets its own chunk.
        let (chunks, _) = TimestampPlan::new(&Chars, text, en, 1, 200, 12.5).unwrap();
        let texts: Vec<_> = chunks.iter().map(|c| c.text.as_str()).collect();
        assert_eq!(texts, ["Thank Mrs. Patterson at 6 a.m. tomorrow.", "Then leave."]);
        let plain = plan::chunks(&Chars, text, en, 1, 12.5).unwrap();
        assert_eq!(plain.iter().map(|c| c.text.as_str()).collect::<Vec<_>>(), texts);
    }

    /// One token per non-space character. Decoding drops `▁`, as a SentencePiece
    /// decoder turns a literal one into a space, so sentences cut by decoding lose it.
    struct Letters;

    impl crate::Tokenizer for Letters {
        fn alignment_pieces(&self, prompt: &str, ids: &[u32]) -> crate::Result<Vec<String>> {
            let pieces: Vec<String> = prompt
                .split_whitespace()
                .flat_map(|w| w.chars().enumerate())
                .map(|(i, c)| if i == 0 { format!("▁{c}") } else { c.to_string() })
                .collect();
            assert_eq!(pieces.len(), ids.len());
            Ok(pieces)
        }
        fn encode(&self, text: &str) -> xn::Result<Vec<u32>> {
            Ok(text.chars().filter(|c| !c.is_whitespace()).map(u32::from).collect())
        }
        fn decode(&self, ids: &[u32]) -> xn::Result<String> {
            Ok(ids.iter().filter_map(|&id| char::from_u32(id)).filter(|&c| c != '▁').collect())
        }
    }

    /// The words a plan times when every chunk ends with EOS.
    fn timed_words(text: &str, group: usize, max: usize) -> Vec<String> {
        let (chunks, mut plan) =
            TimestampPlan::new(&Letters, text, Normalize::OFF, group, max, 12.5).unwrap();
        let mut words = Vec::new();
        for chunk in &chunks {
            let n = chunk.tokens.len();
            let rows = vec![vec![1.0 / n as f32; n]; 2 * n];
            words.extend(plan.finish_chunk(&rows, 0.0, true).unwrap().into_iter().map(|w| w.word));
        }
        words
    }

    #[test]
    fn sentences_cut_from_the_text_keep_what_decoding_loses() {
        // Each sentence a chunk of its own: decoding would drop the `▁`, and with it the match
        // between the chunks and the source words.
        assert_eq!(timed_words("Hi ▁there! Go on.", 4, 1200), ["Hi", "▁there!", "Go", "on."]);
        // A sentence end inside a word leaves its halves in two chunks; it is timed once.
        assert_eq!(timed_words("Hello!World again", 4, 1200), ["Hello!World", "again"]);
        // Cut again to fit: still every word, once.
        let text = "one two three four five six seven eight nine ten.";
        assert_eq!(timed_words(text, 50, 12), text.split_whitespace().collect::<Vec<_>>());
    }

    #[test]
    fn contextual_rewrite_merges_overlapping_sources_across_chunks() {
        let input = "cost—$2 million";
        let normalized = Normalize::for_lang(crate::preprocess::Lang::En).apply_with_spans(input);
        let mut pending = None;
        let mut got = Vec::new();
        for (i, word) in normalized.words.iter().enumerate() {
            emit_words(
                &mut pending,
                std::iter::once((word.source.clone(), i as f64, (i + 1) as f64)),
                normalized.words.get(i + 1).map(|w| &w.source),
                |span, start, end| got.push((&input[span], start, end)),
            );
        }
        assert_eq!(got, [(input, 0.0, 4.0)]);
    }

    #[test]
    // One word per chunk: each source list holds a single span, not a range of values.
    #[allow(clippy::single_range_in_vec_init)]
    fn exhausted_budget_discards_partial_intervals_and_advances_to_next_chunk() {
        let mut plan = TimestampPlan {
            text: "unfinished next".into(),
            frame_seconds: 0.08,
            shift: 0.0,
            search: None,
            pending: Some((0..10, 0.0, 0.3)),
            cut_off: None,
            chunks: [
                (vec!["▁unfinished".into()], vec![0..10]),
                (vec!["▁next".into()], vec![11..15]),
            ]
            .into(),
        };
        assert!(plan.finish_chunk(&[vec![1.0]], 0.3, false).unwrap().is_empty());
        let words = plan.finish_chunk(&[vec![1.0]; 1], 0.4, true).unwrap();
        assert_eq!(words.len(), 1);
        assert_eq!(words[0].word, "next");
    }

    /// One word per chunk, the second chunk starting where the first one's audio ends.
    #[allow(clippy::single_range_in_vec_init)]
    fn two_chunks(first: std::ops::Range<usize>, second: std::ops::Range<usize>) -> TimestampPlan {
        TimestampPlan {
            text: "unfinished next".into(),
            frame_seconds: 0.08,
            shift: 0.0,
            search: None,
            pending: None,
            cut_off: None,
            chunks: [(vec!["▁a".into()], vec![first]), (vec!["▁b".into()], vec![second])].into(),
        }
    }

    #[test]
    fn group_ends_cover_utf8_and_wait_for_shared_words_without_timestamps() {
        let mut plan = two_chunks(2..7, 9..13);
        plan.text = "  café  next  ".into();
        let ends = plan.group_ends();
        assert_eq!(ends, [Some(9), Some(plan.text.len())]);
        assert_eq!(&plan.text[ends[0].unwrap()..], "next  ");
        assert!(plan.finish_chunk(&[], 0.0, false).unwrap().is_empty());
        assert_eq!(two_chunks(0..10, 0..10).group_ends(), [None, Some(15)]);
    }

    #[test]
    fn a_shifted_word_never_leaves_its_chunks_audio() {
        let rows = vec![vec![1.0]; 10];
        for shift in [0.41, -0.41, 2.0] {
            let mut plan = two_chunks(0..10, 11..15).with_shift(shift);
            let first = plan.finish_chunk(&rows, 0.0, true).unwrap();
            let second = plan.finish_chunk(&rows, 0.8, true).unwrap();
            for (words, from) in [(&first, 0.0), (&second, 0.8)] {
                assert!(words[0].start >= from - 1e-9, "{shift}: {words:?}");
                assert!(words[0].end <= from + 0.8 + 1e-9, "{shift}: {words:?}");
                assert!(words[0].start <= words[0].end, "{shift}: {words:?}");
            }
        }
    }

    #[test]
    fn a_word_cut_off_by_a_chunk_without_eos_is_not_timed_from_its_rest() {
        let rows = vec![vec![1.0]; 10];
        let mut plan = two_chunks(0..10, 0..10);
        assert!(plan.finish_chunk(&rows, 0.0, false).unwrap().is_empty());
        assert!(plan.finish_chunk(&rows, 0.8, true).unwrap().is_empty());
    }

    #[test]
    #[allow(clippy::single_range_in_vec_init)]
    fn a_cut_off_word_stays_dropped_to_its_end_and_the_next_one_is_timed() {
        let rows = vec![vec![1.0]; 10];
        let mut plan = two_chunks(0..10, 0..10);
        plan.chunks.push_back((vec!["▁c".into(), "▁d".into()], vec![0..10, 11..15]));
        assert!(plan.finish_chunk(&rows, 0.0, false).unwrap().is_empty());
        assert!(plan.finish_chunk(&rows, 0.8, true).unwrap().is_empty());
        let both = vec![vec![1.0, 0.0], vec![0.0, 1.0]];
        let words = plan.finish_chunk(&both, 1.6, true).unwrap();
        assert_eq!(words.iter().map(|w| w.word.as_str()).collect::<Vec<_>>(), ["next"]);
    }

    #[test]
    fn a_word_held_across_chunks_keeps_its_first_frame_as_its_start() {
        let rows = vec![vec![1.0]; 10];
        let mut plan = two_chunks(0..10, 0..10).with_shift(0.2);
        assert!(plan.finish_chunk(&rows, 0.0, true).unwrap().is_empty());
        let words = plan.finish_chunk(&rows, 0.8, true).unwrap();
        assert_eq!(words.len(), 1);
        assert_eq!(words[0].start, 0.0);
        assert!((words[0].end - 1.6).abs() < 1e-9, "{words:?}");
    }

    #[test]
    fn sentence_spaces_keep_the_original_word_source() {
        let normalized = Normalize::OFF.apply_with_spans("Hello!World again");
        let sources = group_sources(&normalized, "Hello!World again.", &[0..6, 6..18]).unwrap();
        assert_eq!(sources, [vec![0..11], vec![0..11, 12..17]]);
    }

    #[test]
    fn fragments_emit_one_interval_and_preserve_the_following_word() {
        let mut pending = None;
        let mut got = Vec::new();
        for (source, start, next) in [
            (0..12, 0.0, Some(0..12)),
            (0..12, 1.0, Some(0..12)),
            (0..12, 2.0, Some(13..16)),
            (13..16, 3.0, None),
        ] {
            emit_words(
                &mut pending,
                std::iter::once((source, start, start + 0.8)),
                next.as_ref(),
                |span, a, b| got.push((span, a, b)),
            );
        }
        assert_eq!(got, [(0..12, 0.0, 2.8), (13..16, 3.0, 3.8)]);
    }

    fn tone(seconds: f64, db: f32) -> Vec<f32> {
        let amplitude = 10f32.powf(db / 20.0) * std::f32::consts::SQRT_2;
        (0..(24000.0 * seconds) as usize).map(|i| amplitude * (i as f32 * 0.07).sin()).collect()
    }

    fn envelope(parts: &[(f64, f32)]) -> SpeechEnvelope {
        let mut env = SpeechEnvelope::new(24000);
        for &(seconds, db) in parts {
            env.push(&tone(seconds, db));
        }
        env
    }

    fn word(start: f64, end: f64) -> WordTimestamp {
        WordTimestamp { word: "w".into(), start, end }
    }

    #[test]
    fn preview_uses_recent_levels_and_absolute_pause_edges_after_a_long_chapter() {
        let mut env = SpeechEnvelope::new(24000);
        // Thirty loud minutes would drown out the quieter passage in a global threshold.
        env.db.resize(30 * 60 * 200, -3.0);
        env.db.extend(std::iter::repeat_n(-42.0, 1500));
        env.db.extend(std::iter::repeat_n(-80.0, 50));
        env.db.extend(std::iter::repeat_n(-42.0, 50));
        let mut estimate = word(1807.6, 1807.95);
        let mut final_word = estimate.clone();
        env.snap_preview(&mut estimate);
        assert_eq!(estimate, word(1807.75, 1807.95));
        env.snap(std::slice::from_mut(&mut final_word));
        assert_eq!(final_word, word(1807.6, 1807.95));
    }

    #[test]
    fn preview_window_does_not_create_leading_silence() {
        let env = envelope(&[(1.0, -15.0), (0.05, -90.0), (7.95, -15.0)]);
        let mut estimate = word(1.01, 1.4);
        env.snap_preview(&mut estimate);
        assert_eq!(estimate, word(1.01, 1.4));
    }

    #[test]
    fn a_shift_moves_every_boundary_and_stops_at_zero() {
        let mut words = vec![word(0.02, 0.3), word(0.3, 0.5)];
        shift_words(&mut words, -0.05, 1.0);
        assert_eq!(words, vec![word(0.0, 0.25), word(0.25, 0.45)]);
        // A chunk's first word keeps its start; its end moves.
        let mut chunk = vec![word(0.0, 0.1), word(0.1, 0.4)];
        shift_words(&mut chunk, 0.15, 0.5);
        assert!(chunk[0].start == 0.0 && (chunk[0].end - 0.25).abs() < 1e-12);
        assert!((chunk[1].start - 0.25).abs() < 1e-12 && chunk[1].end == 0.5);
    }

    #[test]
    fn a_start_in_a_pause_moves_to_where_sound_begins() {
        // Silence, a loud vowel, a pause, a quiet fricative onset then a loud vowel.
        let env = envelope(&[(0.3, -90.0), (0.4, -12.0), (0.5, -90.0), (0.1, -40.0), (0.3, -12.0)]);
        let mut words = vec![word(0.1, 0.9), word(0.9, 1.6)];
        env.snap(&mut words);
        assert!((words[0].start - 0.3).abs() < 0.006, "{:?}", words[0]);
        // The first word's end is pulled back to its sound plus the hangover.
        assert!((words[0].end - 0.73).abs() < 0.006, "{:?}", words[0]);
        // The quiet onset at 1.2 s counts as sound: it is well above the noise.
        assert!((words[1].start - 1.2).abs() < 0.006, "{:?}", words[1]);
        assert_eq!(words[1].end, 1.6);
    }

    #[test]
    fn a_word_wholly_in_a_pause_moves_after_it() {
        // Speech, a pause from 0.4 s to 0.8 s, speech to 1.2 s.
        let env = envelope(&[(0.4, -12.0), (0.4, -90.0), (0.4, -12.0)]);
        // "and" put in the pause, "everyone" starting where "and" is heard.
        let mut words = vec![
            WordTimestamp { word: "again".into(), start: 0.0, end: 0.45 },
            WordTimestamp { word: "and".into(), start: 0.45, end: 0.75 },
            WordTimestamp { word: "everyone".into(), start: 0.8, end: 1.2 },
        ];
        env.snap(&mut words);
        assert!((words[1].start - 0.8).abs() < 0.006, "{:?}", words[1]);
        // 3 letters of 11 of the 0.4 s "everyone" had.
        assert!((words[1].end - (0.8 + 0.4 * 3.0 / 11.0)).abs() < 0.006, "{:?}", words[1]);
        assert_eq!(words[2].start, words[1].end);
        assert!(words[0].end <= words[1].start);
        // Alone, it keeps its length.
        let mut alone = vec![WordTimestamp { word: "and".into(), start: 0.45, end: 0.75 }];
        env.snap(&mut alone);
        assert!((alone[0].start - 0.8).abs() < 0.006 && (alone[0].end - 1.1).abs() < 0.006);
    }

    #[test]
    fn a_start_in_sound_far_from_any_pause_stays() {
        let env = envelope(&[(0.3, -90.0), (1.0, -12.0)]);
        let mut words = vec![word(0.3, 0.8), word(0.8, 1.2)];
        let before = words.clone();
        env.snap(&mut words);
        assert_eq!(words, before);
    }

    #[test]
    fn a_first_word_on_the_chunk_start_moves_past_leading_silence() {
        // The chunk's first word starts on its first frame; the model opened with 150 ms of
        // silence, which is a pause though no word came before it.
        let env = envelope(&[(0.15, -90.0), (0.5, -12.0)]);
        let mut words = vec![word(0.0, 0.4), word(0.4, 0.65)];
        env.snap(&mut words);
        assert!((words[0].start - 0.15).abs() < 0.006, "{:?}", words[0]);
        assert_eq!(words[1], word(0.4, 0.65));
    }

    #[test]
    fn a_short_silence_opening_the_stream_is_a_pause() {
        // 40 ms of silence before the first word: too short to be a pause anywhere else.
        let env = envelope(&[(0.04, -90.0), (0.5, -12.0)]);
        let mut words = vec![word(0.0, 0.3)];
        env.snap(&mut words);
        assert!((words[0].start - 0.04).abs() < 0.006, "{:?}", words[0]);
    }

    #[test]
    fn a_closure_inside_speech_is_not_a_pause() {
        // 60 ms of silence between two loud stretches, as before a stop consonant.
        let env = envelope(&[(0.3, -12.0), (0.06, -90.0), (0.3, -12.0)]);
        let mut words = vec![word(0.0, 0.32), word(0.32, 0.66)];
        let before = words.clone();
        env.snap(&mut words);
        assert_eq!(words, before);
    }

    #[test]
    fn leading_noise_is_silence_and_a_quiet_onset_is_sound() {
        // Background noise at -60 dBFS before the first word is below the floor; a -40 dBFS
        // fricative is above both the floor and the loudest window less the range.
        let env = envelope(&[(0.2, -60.0), (0.2, -40.0), (0.2, -10.0)]);
        let mut words = vec![word(0.0, 0.6)];
        env.snap(&mut words);
        assert!((words[0].start - 0.2).abs() < 0.006, "{:?}", words[0]);
    }

    #[test]
    fn boundaries_past_the_audio_or_without_sound_stay() {
        // Silence with no sound after it heard yet: nowhere to move to.
        let quiet = envelope(&[(0.3, -60.0)]);
        let mut silent = vec![word(0.0, 0.25)];
        quiet.snap(&mut silent);
        assert_eq!(silent, vec![word(0.0, 0.25)]);
        let env = envelope(&[(0.3, -90.0), (0.2, -12.0)]);
        // Past what has been heard.
        let mut late = vec![word(0.6, 0.9)];
        env.snap(&mut late);
        assert_eq!(late, vec![word(0.6, 0.9)]);
    }
}
