#!/usr/bin/env python3
"""Regenerate ptts/src/preprocess/rewrite/common_words.txt, the word list of the `uppercase` rule.

    python scripts/build-common-words.py GPT2_VOCAB_JSON WORDS_FILE [--size N]

GPT2_VOCAB_JSON is a GPT-2 byte-pair vocabulary (`vocab.json`, MIT licensed, shipped with
openai/gpt-2 and openai/whisper). Its ids follow the merge order, which follows how often the
pieces occur in the corpus it was learnt on, so the first whole words ("Ġthe", "Ġof", ...) are
the commonest. WORDS_FILE is a list of English words one per line (Webster's Second, in the
public domain, as `/usr/share/dict/web2`): a candidate must be in it in lowercase, which drops
names, fragments, and web debris. The first N survivors are kept, plus the words below the
vocabulary does not carry. Output: sorted, one word per line, ending in a newline.
"""
import argparse, json, re

# Closed-class words, numbers and contractions that must be known whatever the vocabulary says.
EXTRA = """
a about above after again against all am an and any are as at be because been before being below
between both but by can could did do does doing down during each few for from further had has have
having he her here hers herself him himself his how i if in into is it its itself just let me more
most my myself no nor not of off on once only or other our ours ourselves out over own same she
should so some such than that the their theirs them themselves then there these they this those
through to too under until up very was we were what when where which while who whom why will with
would you your yours yourself yourselves
zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen
sixteen seventeen eighteen nineteen twenty thirty forty fifty sixty seventy eighty ninety hundred
thousand million billion first second third fourth fifth sixth seventh eighth ninth tenth
monday tuesday wednesday thursday friday saturday sunday january february april june july august
september october november december
go oh us email emails online internet website yes please thanks thank sorry hello hey goodbye bye welcome okay
don't doesn't didn't isn't aren't wasn't weren't won't can't couldn't shouldn't wouldn't haven't
hasn't hadn't i'm i've i'll i'd you're you've you'll you'd he's she's it's we're we've we'll we'd
they're they've they'll they'd that's what's there's here's let's who's
""".split()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("vocab")
    ap.add_argument("words")
    ap.add_argument("--size", type=int, default=10000)
    ap.add_argument("--out", default="ptts/src/preprocess/rewrite/common_words.txt")
    a = ap.parse_args()
    english = {w.strip() for w in open(a.words, encoding="utf-8") if w.strip().islower()}
    vocab = json.load(open(a.vocab, encoding="utf-8"))
    pieces = sorted(vocab.items(), key=lambda kv: kv[1])
    kept = []
    for piece, _ in pieces:
        word = piece[1:]
        if piece.startswith("\u0120") and re.fullmatch(r"[a-z]{3,}", word) and word in english:
            kept.append(word)
            if len(kept) == a.size:
                break
    words = sorted(set(kept) | set(EXTRA))
    with open(a.out, "w", encoding="utf-8") as f:
        f.write("\n".join(words) + "\n")
    print(len(words), "words")

main()
