#!/usr/bin/env python3
"""Score the word timestamps `calibrate_alignment` wrote against a reference, per head.

    # 1. Reference word times for every WAV in DIR, by one of:
    python3 scripts/calibrate-alignment.py ref --whisper --lang fr DIR   # needs mlx_whisper
    python3 scripts/calibrate-alignment.py ref --mms --lang fr DIR       # needs torchaudio 2.8, uroman
    # 2. Rank every head (or set of heads) the run read, over every text and seed:
    python3 scripts/calibrate-alignment.py score DIR [DIR...] --ref mms

MMS forced alignment aligns the known text, so a misheard word cannot move the reference, and
ties each reference word to its place in the text. Whisper transcribes, and its words are
matched to ours character by character. A word's error is the distance between the starts.
"""

import argparse
import difflib
import glob
import json
import os
import statistics
import sys
import unicodedata


def source_words(text):
    """Whitespace-separated words with their character spans."""
    out, i = [], 0
    for word in text.split():
        i = text.index(word, i)
        out.append((word, i, i + len(word)))
        i += len(word)
    return out


def spans_of(words, text):
    """The character span of each of our words, which are pieces of the text in order."""
    out, i = [], 0
    for w in words:
        j = text.find(w["word"], i)
        if j < 0:
            out.append(None)
            continue
        out.append((j, j + len(w["word"])))
        i = j + len(w["word"])
    return out


def whisper_ref(wav, lang):
    import mlx_whisper

    result = mlx_whisper.transcribe(
        wav,
        path_or_hf_repo="mlx-community/whisper-large-v3-turbo",
        language=lang,
        word_timestamps=True,
    )
    words = [w for s in result["segments"] for w in s["words"]]
    return [{"word": w["word"].strip(), "start": w["start"], "end": w["end"]} for w in words]


class Mms:
    def __init__(self):
        import torch
        import torchaudio
        import uroman

        self.torch, self.torchaudio = torch, torchaudio
        bundle = torchaudio.pipelines.MMS_FA
        self.rate = bundle.sample_rate
        self.model = bundle.get_model(with_star=False).eval()
        self.tokenizer, self.aligner = bundle.get_tokenizer(), bundle.get_aligner()
        self.chars = set(bundle.get_dict()) - {"-", "*"}
        self.uroman = uroman.Uroman()

    def romanize(self, word):
        roman = self.uroman.romanize_string(word).lower().replace("’", "'")
        return "".join(c for c in roman if c in self.chars)

    def __call__(self, wav, text):
        import soundfile

        audio, rate = soundfile.read(wav, dtype="float32")
        wave = self.torch.from_numpy(audio).unsqueeze(0)
        wave = self.torchaudio.functional.resample(wave, rate, self.rate)
        words = [(self.romanize(w), a, b) for w, a, b in source_words(text)]
        words = [w for w in words if w[0]]
        with self.torch.inference_mode():
            emission, _ = self.model(wave)
        spans = self.aligner(emission[0], self.tokenizer([w for w, _, _ in words]))
        seconds = wave.size(1) / emission.size(1) / self.rate
        return [
            {"word": text[a:b], "span": [a, b], "start": s[0].start * seconds,
             "end": s[-1].end * seconds}
            for (_, a, b), s in zip(words, spans)
        ]


def ref(args):
    mms = Mms() if args.mms else None
    kind = "mms" if args.mms else "whisper"
    for directory in args.dirs:
        for record in sorted(glob.glob(os.path.join(directory, "*-s*.json"))):
            if ".ref-" in record:
                continue
            out = record[:-5] + f".ref-{kind}.json"
            if os.path.exists(out):
                continue
            text = json.load(open(record))["text"]
            wav = record[:-5] + ".wav"
            words = mms(wav, text) if mms else whisper_ref(wav, args.lang)
            json.dump(words, open(out, "w"), ensure_ascii=False)
            print(out, file=sys.stderr)


def chars(s):
    out = []
    for i, c in enumerate(s):
        for ch in unicodedata.normalize("NFKC", c).casefold():
            if ch.isalnum():
                out.append((ch, i))
    return out


def errors(ours, text, reference):
    """Start errors of our words that the reference has a word starting in."""
    spans = spans_of(ours, text)
    if reference and "span" in reference[0]:
        starts = {r["span"][0]: r for r in reference}
        found = [(w, starts.get(s[0])) for w, s in zip(ours, spans) if s]
    else:
        # Our words, character by character, against Whisper's.
        oc = [(c, k) for k, w in enumerate(ours) for c, _ in chars(w["word"])]
        rc = [(c, k) for k, w in enumerate(reference) for c, _ in chars(w["word"])]
        match = difflib.SequenceMatcher(a=[c for c, _ in oc], b=[c for c, _ in rc], autojunk=False)
        first = {}
        for block in match.get_matching_blocks():
            for j in range(block.size):
                first.setdefault(oc[block.a + j][1], rc[block.b + j][1])
        found = [(w, reference[first[k]]) if k in first else (w, None) for k, w in enumerate(ours)]
    return [w["start"] - r["start"] for w, r in found if r]


def score(args):
    per_set = {}
    files = 0
    for directory in args.dirs:
        for record in sorted(glob.glob(os.path.join(directory, "*-s*.json"))):
            if ".ref-" in record:
                continue
            reference = record[:-5] + f".ref-{args.ref}.json"
            if not os.path.exists(reference):
                continue
            files += 1
            data, reference = json.load(open(record)), json.load(open(reference))
            for name, words in data["heads"].items():
                errs = errors(words, data["text"], reference)
                entry = per_set.setdefault(name, {"errors": [], "medians": [], "biases": []})
                entry["errors"] += errs
                if errs:
                    entry["medians"].append(statistics.median(abs(e) for e in errs))
                    entry["biases"].append(statistics.median(errs))
    if not files:
        sys.exit(f"no records with a {args.ref} reference")
    rows = []
    for name, e in per_set.items():
        if not e["errors"]:
            continue
        bias = statistics.median(e["errors"])
        errs = sorted(abs(x) for x in e["errors"])
        shifted = sorted(abs(x - bias) for x in e["errors"])
        q = lambda v, p: v[min(len(v) - 1, int(len(v) * p))]
        jitter = statistics.pstdev(e["biases"]) if len(e["biases"]) > 1 else 0.0
        key = {
            "error": statistics.median(errs),
            "spread": statistics.median(shifted),
            "tail": q(shifted, 0.9),
        }[args.by]
        rows.append((key, name, statistics.median(errs), q(errs, 0.9), max(e["medians"]), bias,
                     jitter, statistics.median(shifted), q(shifted, 0.9), len(errs)))
    rows.sort()
    print(f"{files} recordings, reference {args.ref}, ranked by {args.by}. error = |ours - reference|")
    print("start; bias = median of (ours - reference), ±rec = its spread across recordings;")
    print("spread = the error once the bias is taken off, what a per-head shift would leave")
    print(f"{'heads':<14}{'median':>7}{'p90':>7}{'worst':>7}{'bias':>8}{'±rec':>6}"
          f"{'spread':>8}{'p90':>7}{'words':>7}")
    for _, name, med, p90, worst, bias, jitter, smed, sp90, n in rows[: args.top]:
        print(f"{name:<14}{med:7.3f}{p90:7.3f}{worst:7.3f}{bias:+8.3f}{jitter:6.3f}"
              f"{smed:8.3f}{sp90:7.3f}{n:7d}")


def speech_onsets(wav, min_silence=0.25, hop=0.005, window=0.02, floor_db=35.0):
    """Times where speech resumes after at least `min_silence` seconds of silence, by energy:
    the first 5 ms hop louder than the loud speech level minus `floor_db`."""
    import numpy as np
    import soundfile

    audio, rate = soundfile.read(wav, dtype="float32")
    h, w = int(hop * rate), int(window * rate)
    n = max(0, (len(audio) - w) // h)
    rms = np.array([np.sqrt(np.mean(audio[i * h : i * h + w] ** 2)) for i in range(n)])
    db = 20 * np.log10(rms + 1e-9)
    loud = db > np.percentile(db, 95) - floor_db
    out, quiet = [], 0
    for i, on in enumerate(loud):
        if not on:
            quiet += 1
            continue
        # Speech after enough silence, and lasting at least 50 ms.
        if quiet * hop >= min_silence and loud[i : i + int(0.05 / hop)].all():
            out.append(i * hop + window / 2)
        quiet = 0
    return out


def onsets(args):
    """Errors against the energy onsets of words that follow a pause, for every head set and
    for both references: a check on the references that no model takes part in."""
    per = {}
    count = 0
    for directory in args.dirs:
        for record in sorted(glob.glob(os.path.join(directory, "*-s*.json"))):
            if ".ref-" in record:
                continue
            mms_path, wh_path = record[:-5] + ".ref-mms.json", record[:-5] + ".ref-whisper.json"
            if not os.path.exists(mms_path):
                continue
            data, mms = json.load(open(record)), json.load(open(mms_path))
            whisper = json.load(open(wh_path)) if os.path.exists(wh_path) else []
            text = data["text"]
            for onset in speech_onsets(record[:-5] + ".wav", args.min_silence):
                # The word that starts there, by the forced alignment's spans.
                near = min(mms, key=lambda r: abs(r["start"] - onset), default=None)
                if near is None or abs(near["start"] - onset) > args.window:
                    continue
                count += 1
                char = near["span"][0]
                per.setdefault("[mms]", []).append(near["start"] - onset)
                wh = min(whisper, key=lambda r: abs(r["start"] - onset), default=None)
                if wh is not None and abs(wh["start"] - onset) <= args.window:
                    per.setdefault("[whisper]", []).append(wh["start"] - onset)
                for name, words in data["heads"].items():
                    for w, span in zip(words, spans_of(words, text)):
                        if span and span[0] <= char < span[1]:
                            per.setdefault(name, []).append(w["start"] - onset)
                            break
    rows = []
    for name, errs in per.items():
        a = sorted(abs(e) for e in errs)
        q = lambda p: a[min(len(a) - 1, int(len(a) * p))]
        rows.append((statistics.median(a), name, statistics.median(errs), q(0.9), len(errs)))
    rows.sort()
    print(f"{count} words after a pause of {args.min_silence}s or more; error = start - onset")
    print(f"{'':<14}{'|median|':>9}{'p90':>7}{'bias':>8}{'n':>5}")
    shown = [r for r in rows if r[1].startswith("[")] + [r for r in rows if not r[1].startswith("[")][: args.top]
    for med, name, bias, p90, n in shown:
        print(f"{name:<14}{med:9.3f}{p90:7.3f}{bias:+8.3f}{n:5d}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    r = sub.add_parser("ref", help="write reference word times beside each WAV")
    kind = r.add_mutually_exclusive_group(required=True)
    kind.add_argument("--whisper", action="store_true")
    kind.add_argument("--mms", action="store_true")
    r.add_argument("--lang", help="Whisper's language code")
    r.add_argument("dirs", nargs="+")
    s = sub.add_parser("score", help="rank the heads against a reference")
    s.add_argument("--ref", choices=["whisper", "mms"], default="mms")
    s.add_argument("--top", type=int, default=8)
    s.add_argument("--by", choices=["error", "spread", "tail"], default="tail",
                   help="rank by the raw error, or by the median (spread) or 90th percentile "
                   "(tail) of the error left after each head's bias; a head is chosen by its "
                   "tail, its bias becomes the checkpoint's shift")
    s.add_argument("dirs", nargs="+")
    o = sub.add_parser("onsets", help="check heads and references against energy onsets")
    o.add_argument("--min-silence", type=float, default=0.25)
    o.add_argument("--window", type=float, default=0.3, help="how far a word's start may be")
    o.add_argument("--top", type=int, default=6)
    o.add_argument("dirs", nargs="+")
    args = parser.parse_args()
    {"ref": ref, "score": score, "onsets": onsets}[args.command](args)


if __name__ == "__main__":
    main()
