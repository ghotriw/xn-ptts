//! Ordinary English words written in capitals, read as words.
//!
//! The tokenizer has pieces for "one" and none for "ONE": it hands the model the letters, which it
//! then spells out like an abbreviation. So "CHAPTER ONE" and "I LOVE YOU" are lowercased before
//! tokenizing, and "USA", "NASA" and "CPU" are not.
//!
//! What tells a word from an abbreviation is three things, none of which is enough alone:
//!
//! * **Is it a common word?** `common_words.txt` (about 10 000 words, 80 KB, built by
//!   `scripts/build-common-words.py`, searched in place with no allocation) holds the commonest
//!   English words. "NASA", "NATO", "UNESCO", "CPU" are not in it, so they are kept, and so is
//!   any word it does not know: the rule fails safe.
//! * **Does the context say it was shouted?** A word on its own among lowercase ones is emphasis
//!   ("This is VERY important"). A run of capitalized words inside one sentence is a heading or a
//!   sentence in capitals ("THE END"); a sentence mark ends the run, so one sentence never
//!   decides about the next. Short words that are also abbreviations ("CAT", "RAM", "PET") are
//!   lowercased only in a run that makes a sentence, or holds a function word or a number.
//! * **Is the word one that is also an abbreviation?** Some common words are abbreviations as
//!   often (`IT`, `WHO`, `US`, `ARM`, `BASIC`, `REST`), so being in the list proves nothing for
//!   them. A function word of that kind ([`FUNCTION_ABBREVIATIONS`]) is an abbreviation after a
//!   determiner, where the function word cannot stand ("THE IT TEAM", "THE WHO AND THE UN"); a
//!   content word ([`CONTENT_ABBREVIATIONS`]) is one beside a word the list does not know ("THE
//!   ARM CPU"). `US` is the pronoun when it is an object and the country when it is not: after a
//!   determiner, at the start of a sentence (a subject is "we"), beside an abbreviation or
//!   coordinated with one ("US AND UK"), or before a noun it modifies ([`US_MODIFIES`]: "US
//!   DOLLARS"). That noun list is the one list left, and short: no list of verbs is needed
//!   ("THEY LOVE US", "PLEASE SEND US AN EMAIL"). Determiners exclude "that", "this" and "her",
//!   which are also conjunctions and pronouns ("THINK THAT IT IS TRUE"). `AM` after a digit and
//!   `NO` before one are
//!   kept, and so is a state code closing a place name ("PORTLAND, OR").
//!
//! Only English: another language needs a word list of its own, and its words are not in this
//! one. Words are replaced one for one, so the source spans word timestamps rely on are intact.

use crate::preprocess::Lang;
use std::borrow::Cow;

/// The common words, one per line, sorted.
const WORDS: &str = include_str!("common_words.txt");

/// Words that are lowercased even when short, on their own or in a run of two: function words,
/// numbers, and a few that nobody abbreviates.
const SAFE: &[&str] = &[
    "a", "about", "above", "after", "again", "ago", "all", "also", "an", "and", "any", "are", "as",
    "at", "back", "be", "been", "but", "by", "can", "day", "did", "do", "does", "down", "each",
    "eight", "end", "even", "ever", "five", "for", "four", "from", "get", "go", "had", "has",
    "have", "he", "her", "here", "him", "his", "how", "i", "if", "in", "into", "is", "just", "let",
    "like", "long", "love", "may", "me", "more", "most", "much", "must", "my", "never", "new",
    "nine", "no", "not", "now", "of", "off", "oh", "old", "on", "once", "one", "only", "or",
    "other", "our", "out", "over", "own", "say", "see", "seven", "she", "six", "so", "some", "ten",
    "than", "that", "the", "them", "then", "there", "they", "this", "three", "time", "to", "too",
    "two", "up", "very", "was", "way", "we", "were", "what", "when", "where", "which", "who",
    "why", "will", "with", "yes", "yet", "you", "your", "zero",
];

/// Function words that are also abbreviations: on their own they stay, in a sentence they are
/// words unless a determiner stands before them.
const FUNCTION_ABBREVIATIONS: &[&str] =
    &["us", "it", "who", "am", "or", "as", "in", "me", "oh", "be"];

/// Content words that are also abbreviations or names of technologies: lowercased in a sentence
/// unless a word the list does not know stands beside them.
const CONTENT_ABBREVIATIONS: &[&str] = &[
    "arm", "basic", "rest", "rust", "swift", "ruby", "spark", "flask", "react", "node", "orange",
    "apple", "access", "excel", "shell", "dart", "scratch", "word", "office", "windows", "mars",
    "star", "sun", "net", "web", "gap", "map", "set", "cat", "pet", "ram", "rom", "bus", "lan",
];

/// Words a function word cannot follow as itself: "THE IT TEAM" has no pronoun in it. Words that
/// are also pronouns or conjunctions ("that", "this", "her", "those", "some") are left out:
/// "THINK THAT IT IS TRUE", "TOLD HER IT WAS", "THOSE WHO KNOW".
const DETERMINERS: &[&str] = &["the", "a", "an", "my", "our", "your", "his", "their", "its"];

/// Nouns "US" modifies as the country: "US DOLLARS", "THE ... US ARMY". A pronoun is never
/// followed by one of them.
const US_MODIFIES: &[&str] = &[
    "dollar",
    "dollars",
    "army",
    "navy",
    "military",
    "economy",
    "government",
    "president",
    "congress",
    "senate",
    "citizens",
    "citizen",
    "market",
    "embassy",
    "troops",
    "forces",
    "policy",
    "election",
    "elections",
    "census",
];

/// Two-letter state or region codes that are also words, as in "PORTLAND, OR".
const REGION_CODES: &[&str] =
    &["or", "in", "me", "oh", "hi", "as", "ma", "pa", "la", "de", "co", "mi", "ne"];

fn is_common(word: &str) -> bool {
    // A binary search over the lines in place: `WORDS` is sorted and ends on a newline.
    let (mut lo, mut hi) = (0, WORDS.len());
    while lo < hi {
        let mid = (lo + hi) / 2;
        let start = WORDS[..mid].rfind('\n').map_or(0, |i| i + 1);
        let end = mid + WORDS[mid..].find('\n').unwrap_or(WORDS.len() - mid);
        match WORDS[start..end].cmp(word) {
            std::cmp::Ordering::Equal => return true,
            std::cmp::Ordering::Less => lo = end + 1,
            std::cmp::Ordering::Greater => hi = start,
        }
    }
    false
}

/// Whether the lowercase `word`, or the word it inflects, is a common one.
fn known(word: &str) -> bool {
    if is_common(word) {
        return true;
    }
    // Contractions: "don't" is listed, "DIDN'T" is found by its stem.
    if let Some((stem, tail)) = word.split_once('\'') {
        return matches!(tail, "t" | "s" | "re" | "ll" | "ve" | "d" | "m")
            && (is_common(stem)
                || (stem.len() > 2 && stem.ends_with('n') && is_common(&stem[..stem.len() - 1])));
    }
    // Plurals and verb forms, for words long enough that the stem is not an abbreviation.
    if word.len() < 5 {
        return false;
    }
    [("s", ""), ("es", ""), ("ed", ""), ("ed", "e"), ("ing", ""), ("ing", "e")].iter().any(
        |(end, add)| {
            word.strip_suffix(end).is_some_and(|stem| {
                stem.len() >= 3
                    && (is_common(stem) || (!add.is_empty() && is_common(&format!("{stem}{add}"))))
            })
        },
    )
}

/// A word made of capitals: its leading marks, its letters (and apostrophes), and its trailing
/// punctuation; or `None` when the word is anything else.
fn split(word: &str) -> Option<(&str, &str, &str)> {
    let lead = word.len() - word.trim_start_matches(['"', '\'', '“', '‘', '(', '[']).len();
    let rest = &word[lead..];
    let body = rest.trim_end_matches(|c: char| !c.is_ascii_alphabetic());
    let tail = &rest[body.len()..];
    let letters = body.bytes().filter(u8::is_ascii_alphabetic).count();
    let capitals = body.bytes().all(|b| b.is_ascii_uppercase() || b == b'\'');
    // Marks may close the word but not run on into other characters: "AB-4471" is a code.
    let closes = tail.chars().all(|c| ".,!?;:\"”’)]…".contains(c));
    (closes && capitals && !body.starts_with('\'') && (letters >= 2 || matches!(body, "A" | "I")))
        .then_some((&word[..lead], body, tail))
}

/// Whether the lowercase `word`, which the list does not know, looks like an abbreviation: three
/// letters or fewer, or no vowel to say it by.
fn abbreviation_like(word: &str) -> bool {
    !known(word) && (word.len() <= 3 || !word.bytes().any(|b| b"aeiouy".contains(&b)))
}

/// Whether a word's trailing punctuation ends a sentence.
fn ends_sentence(tail: &str) -> bool {
    tail.contains(['.', '!', '?', '…'])
}

/// `words` with the ordinary ones written in capitals lowercased, and the first word of each
/// sentence they begin capitalized as a sentence begins; or `None` when nothing changes, which
/// is nearly always and costs no allocation. The result has one entry per word.
pub(super) fn lowercase<'a>(words: &[&'a str], lang: Lang) -> Option<Vec<Cow<'a, str>>> {
    if lang != Lang::En
        || !words.iter().any(|w| w.bytes().filter(u8::is_ascii_uppercase).count() >= 2)
    {
        return None;
    }
    let shapes: Vec<_> = words.iter().map(|w| split(w)).collect();
    let safe = |w: &str| SAFE.contains(&w);
    let mut out: Option<Vec<Cow<str>>> = None;
    let mut i = 0;
    while i < words.len() {
        if shapes[i].is_none() {
            i += 1;
            continue;
        }
        // A run of capitalized words, ended by the end of a sentence as well as by any other
        // word: what is said in one sentence does not decide the next.
        let mut end = i;
        while end < words.len() && shapes[end].is_some() {
            end += 1;
            if shapes[end - 1].is_some_and(|(_, _, tail)| ends_sentence(tail)) {
                break;
            }
        }
        let run = &shapes[i..end];
        let lower = |s: &Option<(&str, &str, &str)>| s.map(|(_, b, _)| b.to_ascii_lowercase());
        // A run is a sentence or heading in capitals when it is three words or more, or two
        // with a function word or a number. One word is emphasis.
        let sentence =
            run.len() >= 3 || (run.len() == 2 && run.iter().filter_map(lower).any(|w| safe(&w)));
        for (k, shape) in run.iter().enumerate() {
            let Some((lead, body, tail)) = *shape else { continue };
            let w = body.to_ascii_lowercase();
            let j = i + k;
            let before = j.checked_sub(1).map(|p| words[p]);
            let prev = (k > 0).then(|| lower(&run[k - 1])).flatten();
            let next = run.get(k + 1).and_then(lower);
            let after_determiner = prev.as_deref().is_some_and(|p| DETERMINERS.contains(&p));
            // A neighbour that is short or has no vowel, and is not in the list, is an abbreviation;
            // a longer one is as likely a word the list lacks.
            let beside_unknown = prev.as_deref().is_some_and(abbreviation_like)
                || next.as_deref().is_some_and(abbreviation_like);
            let digit_before = before.is_some_and(|b| b.ends_with(|c: char| c.is_ascii_digit()));
            let digit_after =
                words.get(j + 1).is_some_and(|n| n.starts_with(|c: char| c.is_ascii_digit()));
            let closes_place = REGION_CODES.contains(&w.as_str())
                && before.is_some_and(|b| b.ends_with(','))
                && (j + 1 == words.len() || !tail.is_empty());
            let function = FUNCTION_ABBREVIATIONS.contains(&w.as_str());
            // "IT AND AI", "US AND UK": a word coordinated with an abbreviation is one too.
            let conjunction = |c: Option<&String>| c.is_some_and(|c| c == "and" || c == "or");
            let coordinated = (conjunction(next.as_ref())
                && run.get(k + 2).and_then(lower).as_deref().is_some_and(abbreviation_like))
                || (conjunction(prev.as_ref())
                    && k >= 2
                    && lower(&run[k - 2]).as_deref().is_some_and(abbreviation_like));
            // A pronoun "us" is an object: it follows a verb or a preposition. At the start of a
            // sentence, before a noun it modifies, or beside an abbreviation it is the country.
            let country = after_determiner
                || coordinated
                || (k == 0 && before.is_none_or(|b| b.ends_with(['.', '!', '?', '…'])))
                || next
                    .as_deref()
                    .is_some_and(|n| abbreviation_like(n) || US_MODIFIES.contains(&n));
            let keep = !known(&w)
                || closes_place
                || (function && (!sentence || coordinated || (w != "us" && after_determiner)))
                || (w == "us" && country)
                || (w == "am" && digit_before)
                || (w == "no" && digit_after)
                || (CONTENT_ABBREVIATIONS.contains(&w.as_str()) && beside_unknown)
                || (w.len() <= 3 && !safe(&w) && !sentence);
            if keep {
                continue;
            }
            // The sentence-initial word keeps its capital, and "I" is always one.
            let starts = before.is_none_or(|b| b.ends_with(['.', '!', '?', '…']));
            let w = match starts || w == "i" || w.starts_with("i'") {
                true => w[..1].to_ascii_uppercase() + &w[1..],
                false => w,
            };
            let out = out.get_or_insert_with(|| words.iter().map(|&w| Cow::Borrowed(w)).collect());
            out[j] = Cow::Owned(format!("{lead}{w}{tail}"));
        }
        i = end;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn read(text: &str) -> String {
        let words: Vec<&str> = text.split(' ').collect();
        match lowercase(&words, Lang::En) {
            Some(out) => out.join(" "),
            None => text.to_string(),
        }
    }

    #[test]
    fn the_word_list_is_sorted_and_searchable() {
        let words: Vec<&str> = WORDS.lines().collect();
        assert!(words.windows(2).all(|w| w[0] < w[1]));
        assert!(words.iter().all(|w| is_common(w)), "every listed word is found");
        for absent in ["", "zzz", "nasa", "usa", "aaa"] {
            assert!(!is_common(absent), "{absent:?}");
        }
        assert!(SAFE.iter().all(|w| is_common(w)), "every safe word is a common one");
    }

    #[test]
    fn headings_and_sentences_in_capitals_are_read_as_words() {
        let cases = [
            ("ONE, TWO THREE", "One, two three"),
            ("CHAPTER ONE", "Chapter one"),
            ("THE END", "The end"),
            ("A LONG TIME AGO", "A long time ago"),
            ("I LOVE YOU", "I love you"),
            ("I'M HERE", "I'm here"),
            ("CHAPTER ONE. THE END.", "Chapter one. The end."),
            ("DON'T STOP NOW!", "Don't stop now!"),
            ("\"STOP,\" HE SAID", "\"Stop,\" he said"),
        ];
        for (input, expected) in cases {
            assert_eq!(read(input), expected, "{input:?}");
        }
    }

    #[test]
    fn a_shouted_word_among_lowercase_ones_is_read_as_a_word() {
        assert_eq!(read("This is VERY important"), "This is very important");
        assert_eq!(read("I said NO!"), "I said no!");
        assert_eq!(read("It was ALWAYS there."), "It was always there.");
        assert_eq!(read("Wait. NOW."), "Wait. Now.");
        assert_eq!(read("PLAN B"), "Plan B");
    }

    #[test]
    fn abbreviations_are_kept() {
        for input in [
            "USA, UK, BBC, FBI",
            "NASA, NATO, UNESCO",
            "CPU, GPU, HTML, USB",
            "COVID-19, GPT-4, B2B",
            "AB-4471-Z",
            "U.S.A.",
        ] {
            assert_eq!(read(input), input, "{input:?}");
        }
    }

    #[test]
    fn mixed_readings() {
        assert_eq!(read("THE USA AND THE UK"), "The USA and the UK");
        assert_eq!(read("THE US AND THE UK"), "The US and the UK");
        assert_eq!(read("LET US PRAY"), "Let us pray");
        assert_eq!(read("THE NASA TEAM"), "The NASA team");
        assert_eq!(read("Made in the US."), "Made in the US.");
        assert_eq!(read("Ask the IT department"), "Ask the IT department");
        assert_eq!(read("WHO WAS THERE"), "Who was there");
        assert_eq!(read("the WHO said"), "the WHO said");
    }

    #[test]
    fn ambiguous_short_words_need_context() {
        // Alone, or with another word that is not a function word, a short word may be an
        // abbreviation: the memory, a scan.
        assert_eq!(read("the RAM is full"), "the RAM is full");
        assert_eq!(read("PET CPU"), "PET CPU");
        assert_eq!(read("at 9 AM"), "at 9 AM");
        assert_eq!(read("NO 5"), "NO 5");
        assert_eq!(read("Portland, OR"), "Portland, OR");
        // In a sentence they are words.
        assert_eq!(read("IT AM NO"), "It am no");
        assert_eq!(read("THE CAT SAT ON THE MAT"), "The cat sat on the mat");
    }

    #[test]
    fn a_sentence_does_not_decide_about_the_next() {
        assert_eq!(read("THE END. IT support"), "The end. IT support");
        assert_eq!(read("THE END. IT WAS LATE."), "The end. It was late.");
        assert_eq!(read("STOP! THE US ARMY"), "Stop! The US army");
    }

    #[test]
    fn words_that_are_also_abbreviations_follow_their_neighbours() {
        let cases = [
            ("THE IT TEAM", "The IT team"),
            ("THE WHO AND THE UN", "The WHO and the UN"),
            ("THE ARM CPU", "The ARM CPU"),
            ("THE ARM IS BROKEN", "The arm is broken"),
            ("PORTLAND, OR", "PORTLAND, OR"),
            ("THEY LOVE US", "They love us"),
            ("PLEASE HELP US", "Please help us"),
            ("CONTACT US TODAY", "Contact us today"),
            ("I AM IN THE US", "I am in the US"),
            ("TELL US OR THEM", "Tell us or them"),
            ("YES, OR NO", "Yes, or no"),
            ("PRIDE AND PREJUDICE", "Pride and prejudice"),
            ("THE LORD OF THE RINGS", "The lord of the rings"),
            ("WAR AND PEACE", "War and peace"),
            ("THE BASIC IDEA", "The basic idea"),
            ("THE BASIC GPU", "The BASIC GPU"),
            ("I THINK THAT IT IS TRUE", "I think that it is true"),
            ("I KNOW THAT IT WORKS", "I know that it works"),
            ("THEY TOLD US THAT IT WAS TRUE", "They told us that it was true"),
            ("THOSE WHO KNOW", "Those who know"),
            ("SHE TOLD HER IT WAS LATE", "She told her it was late"),
            ("US AND UK", "US and UK"),
            ("IN US DOLLARS", "In US dollars"),
            ("LET US OPEN THE BOOK", "Let us open the book"),
            ("HELP US STATE THE CASE", "Help us state the case"),
            ("US ECONOMY IS GROWING", "US economy is growing"),
            ("IT AND AI", "IT and AI"),
            ("PLEASE SEND US AN EMAIL", "Please send us an email"),
        ];
        for (input, expected) in cases {
            assert_eq!(read(input), expected, "{input:?}");
        }
    }

    #[test]
    fn nothing_but_english_is_touched() {
        let words = ["CHAPTER", "ONE"];
        assert!(lowercase(&words, Lang::De).is_none());
    }
}
