# ptts

Phonon is Gradium's on-device text-to-speech runtime. The `ptts` crate provides its Rust API and an optional `ptts` command. The code is licensed under MIT OR Apache-2.0. The models have their own licenses: Phonon 31m is under Apache 2.0, and Phonon 4.5m, 6.8m, 13m, Phonon 40m and Phonon 40m multilingual are under CC BY-NC 4.0. Voices have their own terms.

Each checkpoint supplies its own `config.json`, `tokenizer.json`, weights, and voice assets. The command and `Checkpoint::locate` with `ptts::checkpoint::DEFAULT_MODEL` use the default model, Phonon 31m, downloaded from Hugging Face on first use. The library downloads only with the `hub` feature, when given an `hf://` source.

See the [CLI guide](https://github.com/gradium-ai/xn-ptts/blob/main/docs/cli.md) for desktop downloads and platform requirements.

## Command line

Installing the command requires `--features cli`; without it, this crate builds only the library.

Install the command from crates.io:

```sh
cargo install ptts --locked --features cli
ptts --lang en "Hello world" -o out.wav
```

Or install the prebuilt CPU command with `cargo binstall ptts`. It uses the desktop download for your platform, with the same requirements.

Without `--model` the command uses the default model. `--model /path/to/model` loads a local checkpoint, `--model hf://<owner>/<model>` another one from Hugging Face, such as `hf://gradium/phonon-40m-fr`, and `--model hf://<owner>/<model>@<commit>` pins all its files to that revision. The Phonon 40m models are gated: accept the terms on the model's Hugging Face page first, and approval is automatic. For gated and private models, set `HF_TOKEN` or log in with `hf auth login`. `ptts --help` lists all options.

`--lang` is required: `en`, `fr`, `de`, `es`, `pt`, `ar`, `hi`, `ko`, `pl`, `sv`, `fi`, `no`, `it`, `nl`, `ja`, or `none` to disable normalization. Choose it for the language of your input; the checkpoint determines which spoken languages it supports. Phonon 31m speaks English. Phonon 40m comes as one model per language, in all 15, and Phonon 40m multilingual speaks English, French, German, Spanish and Portuguese. `--quant q8` keeps q8 GGUF weights quantized on CPU; omit it for f32 weights.

The Python package also installs a command named `ptts`, with the same `--model`. When both are installed, `PATH` order selects the command. Use `python -m ptts` with your Python environment's interpreter to invoke Python explicitly.

`examples/say.rs` is a short library example. From a checkout, run `cargo run --release -p ptts --example say --features hf,hub -- "Hello world"`.

## Rust API

Add the library to your project:

```sh
cargo add ptts --features hf
```

Enable `hf` for the Hugging Face JSON tokenizer. Add `hub` to load `hf://` models, including `DEFAULT_MODEL`, with `Checkpoint::locate`. The library does not need the `cli` feature.

```rust,no_run
use ptts::checkpoint::{Checkpoint, ResolveOptions};
use ptts::preprocess::Lang;
use ptts::synth::{DeviceKind, Quant};

fn main() -> ptts::Result<()> {
    let checkpoint = Checkpoint::resolve(
        "/path/to/model",
        ResolveOptions { quant: Quant::Q80, weights: None },
    )?;
    let mut tts = checkpoint.builder(Lang::En).device(DeviceKind::Cpu).build()?;
    checkpoint.register_voices(&mut tts);
    let pcm = tts.say("Hello world")?;
    ptts::wav::write_wav_file("out.wav", &pcm, tts.sample_rate())
}
```

Reuse the loaded model for later requests. `tts.stream(text)?` yields bounded PCM chunks for streaming playback. Build consumers with `--release` for synthesis. See the [repository README](https://github.com/gradium-ai/xn-ptts#choose-an-integration) for other integrations.

## Voices and generation

`tts.voices()` lists registered voices, and `tts.languages()` the languages the checkpoint's config says it was trained for. When a request selects none, the builder's configured voice is used, then `default`, then the first registered voice by name. With no registered voice, synthesis is unconditioned.

Choose a registered voice per request with `SpeechOptions::voice`:

```rust,no_run
use ptts::synth::SpeechOptions;

// Reuse the model loaded above and choose one of tts.voices().
let options = SpeechOptions::default().voice("VOICE_NAME");
let pcm = tts.say_with("Hello world", &options)?;
```

The same options let you set `temperature`, `seed`, and `max_tokens_per_chunk`. Options left unset use the builder's settings.

Long text is grouped at sentence boundaries, usually aiming for 50 text tokens per chunk. A sentence may exceed that target. Sentences over 200 tokens are split at a sentence or clause mark when possible, otherwise at a word boundary. A single word over 200 tokens, such as a long hash or digit run, is cut between its characters. Each piece starts from the selected voice prompt.

## Word timestamps

Use the one-shot streaming API to collect estimated intervals in seconds:

```rust,no_run
use ptts::synth::SpeechOptions;

let opts = SpeechOptions { word_timestamps: true, ..Default::default() };
let mut stream = tts.stream_with("Hello world.", &opts)?;
let mut pcm = Vec::new();
for block in &mut stream {
    pcm.extend(block?);
}
let words = stream.take_word_timestamps();
```

The drain returns completed intervals in audio order. If you drain during playback, drain again after the last audio block. A normalized phrase can share one original-text interval. Chunks that exhaust their frame budget without EOS have no timestamps. Custom tokenizers must implement `Tokenizer::alignment_pieces`.

### Early word estimates

For highlighting during long sentences, use `ptts_speak_progressive` in C or
`speakProgressive` in Swift and Kotlin. The preview callback receives a half-open
UTF-8 byte range in the original input and start and end times in seconds from
the beginning of the request. Audio through that end has already been delivered.
Previews may skip words, including the last word of a chunk.

Keep the final word callback separate. At each group end replace the estimates
in that byte range with the final words received for the group. Remove estimates
even if there are no final words. Clear outstanding estimates on cancellation or error.

In Rust, enable both `word_timestamps` and `provisional_words`. The lower-level
`take_provisional_words()` drain returns shifted estimates directly from the model.
Buffer them until their audio is available and apply `SpeechEnvelope::snap_preview` as
in `ptts-ffi/src/cpu.rs`.

To measure timing accuracy and throughput with English models containing Teddy,
set `PTTS_TEST_CHECKPOINT` and (on macOS) `PTTS_TEST_BUNDLE`, then run
`cargo test --release -p ptts-ffi --lib progressive_tests -- --ignored --test-threads=1 --nocapture`.

### Which attention head

Timestamps come from one flow-LM attention head, which differs between checkpoints, and a shift in seconds added to every word, since a head's attention runs ahead of the audio by a steady amount. A checkpoint names them in its `config.json`:

```json
"alignment": {"layer": 4, "head": 4, "shift_s": 0.21}
```

`layer` and `head` count from zero; `shift_s` is added to every start and end before boundaries that fall in a pause are moved onto the audio around it. For the published checkpoints, whose configs do not carry it yet, the values below are used when the model is loaded from the Hub. A local copy of one of them needs the line added to its `config.json` (or `--alignment-head` and `--alignment-shift`):

| Checkpoint | `alignment` |
|---|---|
| `gradium/phonon-31m-en` | `{"layer": 3, "head": 0, "shift_s": 0.235}` |
| `gradium/phonon-40m-en` | `{"layer": 6, "head": 0, "shift_s": 0.225}` |
| `gradium/phonon-40m-fr` | `{"layer": 4, "head": 4, "shift_s": 0.235}` |
| `gradium/phonon-40m-de` | `{"layer": 5, "head": 5, "shift_s": 0.205}` |
| `gradium/phonon-40m-es` | `{"layer": 4, "head": 6, "shift_s": 0.26}` |
| `gradium/phonon-40m-pt` | `{"layer": 4, "head": 2, "shift_s": 0.305}` |
| `gradium/phonon-40m-it` | `{"layer": 1, "head": 3, "shift_s": 0.115}` |
| `gradium/phonon-40m-nl` | `{"layer": 1, "head": 3, "shift_s": 0.04}` |
| `gradium/phonon-40m-sv` | `{"layer": 1, "head": 3, "shift_s": 0.04}` |
| `gradium/phonon-40m-no` | `{"layer": 1, "head": 3, "shift_s": 0.05}` |
| `gradium/phonon-40m-ar` | `{"layer": 1, "head": 3, "shift_s": 0.08}` |
| `gradium/phonon-40m-fi` | `{"layer": 3, "head": 1, "shift_s": 0.41}` |
| `gradium/phonon-40m-pl` | `{"layer": 3, "head": 1, "shift_s": 0.39}` |
| `gradium/phonon-40m-hi` | `{"layer": 3, "head": 6, "shift_s": 0.225}` |
| `gradium/phonon-40m-ko` | `{"layer": 7, "head": 1, "shift_s": 0.195}` |
| `gradium/phonon-40m-multilingual` | `{"layer": 4, "head": 4, "shift_s": 0.21}` |

Phonon 40m Japanese has none yet. Japanese is written without spaces, so there, even with a head named, an interval covers a whole run of text up to the next space, often several sentences. Against forced alignment (MMS) the start of a word is off by 30 to 70 ms at the median and about 100 to 150 ms at the 90th percentile, on read text and on text with pauses alike; Finnish and Polish do worse, and words repeated back to back ("run, run, run") can land half a second early. `scripts/calibrate-alignment.py` and the `calibrate_alignment` example measure a new checkpoint the same way. On CUDA, a generation with timestamps runs without CUDA graphs, since a recorded step cannot read the attention, so each frame takes longer. A model with no known alignment head (no `alignment` in its `config.json` and not a published checkpoint) fails the request unless `SpeechOptions::alignment_head` names one; text that cannot be mapped back to its words is still spoken, without timestamps, and a warning is logged.

## Repeated requests

For repeated requests in one voice, `tts.session_default(&options)?` keeps a primed session with a budget calculated from the selected voice and configured chunk target. Use `tts.session(&options, max_seq_len)?` to set the KV budget yourself. Longer sentences are split to fit that session's budget.

```rust,no_run
let session = tts.session_default(&options)?;
let pcm = session.say("Hello again")?;
```
