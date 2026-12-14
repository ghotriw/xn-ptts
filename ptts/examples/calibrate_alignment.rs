//! Which flow-LM attention heads word timestamps should read for a checkpoint.
//!
//! Speaks each text with each seed once, reading the timestamps every head (or every set of
//! heads given) would give from the same generation, and writes the audio and those
//! timestamps for `scripts/calibrate-alignment.py` to score against a reference:
//!
//! ```text
//! cargo run --release --example calibrate_alignment --features hf,hub,metal -- \
//!   --model hf://gradium/phonon-40m-fr --lang fr --device metal \
//!   --texts texts.json --seeds 1,2,3 --out calib/fr
//! ```
//!
//! `--texts` is a JSON array of strings. `--heads L4H4+L4H1,L4H4@0.17` reads those sets
//! instead of every head alone, each set's attention averaged and its times shifted by the
//! seconds after `@` (none by default) before boundaries are moved out of pauses. Each run writes `NN-sSEED.wav` and
//! `NN-sSEED.json`, `{"text", "seed", "heads": {"L4H4": [{word, start, end}, ...], ...}}`.

use anyhow::{Context as _, bail};
use ptts::alignment::AlignmentHead;
use ptts::checkpoint::{Checkpoint, ResolveOptions};
use ptts::preprocess::Normalize;
use ptts::synth::{DeviceKind, Quant, SpeechOptions};

struct Args {
    model: String,
    lang: Normalize,
    device: DeviceKind,
    quant: Quant,
    texts: std::path::PathBuf,
    seeds: Vec<u64>,
    heads: Option<Vec<(Vec<AlignmentHead>, f64)>>,
    out: std::path::PathBuf,
}

fn parse() -> anyhow::Result<Args> {
    let mut args = std::env::args().skip(1);
    let (mut model, mut lang, mut device, mut texts, mut seeds, mut heads, mut out) =
        (None, None, DeviceKind::Auto, None, vec![42], None, None);
    let mut quant = Quant::F32;
    while let Some(flag) = args.next() {
        let mut value = || args.next().with_context(|| format!("{flag} needs a value"));
        match flag.as_str() {
            "--model" => model = Some(value()?),
            "--lang" => lang = Some(value()?.parse::<Normalize>()?),
            "--device" => device = value()?.parse()?,
            "--quant" => quant = value()?.parse()?,
            "--texts" => texts = Some(value()?.into()),
            "--seeds" => {
                seeds = value()?.split(',').map(str::parse).collect::<Result<_, _>>()?;
            }
            "--heads" => {
                let mut sets = Vec::new();
                for set in value()?.split(',') {
                    let (set, shift) = set.split_once('@').unwrap_or((set, "0"));
                    let set = set
                        .split('+')
                        .map(str::parse)
                        .collect::<Result<Vec<_>, _>>()
                        .map_err(anyhow::Error::msg)?;
                    sets.push((set, shift.parse::<f64>()?));
                }
                heads = Some(sets);
            }
            "--out" => out = Some(value()?.into()),
            _ => bail!("unknown argument {flag}"),
        }
    }
    let usage = "usage: calibrate_alignment --model M --lang L --texts FILE --out DIR \
                 [--device D] [--quant f32|q8] [--seeds 1,2] [--heads L4H4+L4H1,...]";
    Ok(Args {
        model: model.context(usage)?,
        lang: lang.context(usage)?,
        device,
        quant,
        texts: texts.context(usage)?,
        seeds,
        heads,
        out: out.context(usage)?,
    })
}

fn main() -> anyhow::Result<()> {
    let args = parse()?;
    let texts: Vec<String> = serde_json::from_slice(&std::fs::read(&args.texts)?)?;
    let checkpoint =
        Checkpoint::locate(&args.model, ResolveOptions { quant: args.quant, weights: None })?;
    let (layers, per_layer) =
        (checkpoint.config.flow_lm.num_layers, checkpoint.config.flow_lm.num_heads);
    let sets = args.heads.clone().unwrap_or_else(|| {
        (0..layers)
            .flat_map(|layer| {
                (0..per_layer).map(move |head| (vec![AlignmentHead { layer, head }], 0.0))
            })
            .collect()
    });
    let mut tts = checkpoint.builder(args.lang).device(args.device).build()?;
    checkpoint.register_voices(&mut tts);
    std::fs::create_dir_all(&args.out)?;
    for (i, text) in texts.iter().enumerate() {
        for &seed in &args.seeds {
            let opts = SpeechOptions {
                seed: Some(seed),
                alignment_probes: sets.clone(),
                ..Default::default()
            };
            let mut stream = tts.stream_with(text, &opts)?;
            let mut pcm = Vec::new();
            for block in &mut stream {
                pcm.extend(block?);
            }
            let mut by_heads = serde_json::Map::new();
            for (k, (set, shift)) in sets.iter().enumerate() {
                let words = serde_json::to_value(stream.take_probe_timestamps(k))?;
                by_heads.insert(probe_key(set, *shift), words);
            }
            let stem = args.out.join(format!("{i:02}-s{seed}"));
            ptts::wav::write_wav_file(stem.with_extension("wav"), &pcm, tts.sample_rate())?;
            let record = serde_json::json!({"text": text, "seed": seed, "heads": by_heads});
            std::fs::write(stem.with_extension("json"), serde_json::to_vec(&record)?)?;
            eprintln!("{} ({:.1}s)", stem.display(), pcm.len() as f32 / tts.sample_rate() as f32);
        }
    }
    Ok(())
}

/// The name a probe's words go under: its heads, and its shift when it has one, since the same
/// heads can be read at several.
fn probe_key(set: &[AlignmentHead], shift: f64) -> String {
    let heads = set.iter().map(|h| h.to_string()).collect::<Vec<_>>().join("+");
    if shift == 0.0 { heads } else { format!("{heads}@{shift}") }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_same_heads_at_two_shifts_have_two_keys() {
        let heads: Vec<AlignmentHead> = ["L4H4", "L1H3"].map(|h| h.parse().unwrap()).to_vec();
        assert_eq!(probe_key(&heads, 0.0), "L4H4+L1H3");
        assert_eq!(probe_key(&heads, 0.17), "L4H4+L1H3@0.17");
    }
}
