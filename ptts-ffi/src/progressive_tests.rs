use super::*;
use std::cell::Cell;

const TEXT: &str = "CABBAGES AND KINGS\n\nTHE PROEM BY THE CARPENTER\n\nThey will tell you in Anchuria, that President Miraflores, of that volatile republic, died by his own hand in the coast town of Coralio; that he had reached thus far in flight from the inconveniences of an imminent revolution; and that one hundred thousand dollars, government funds, which he carried with him in an American leather valise as a souvenir of his tempestuous administration, was never afterward recovered.";

macro_rules! benchmark {
    ($engine:path,$var:literal) => {{
        let dir = std::env::var_os($var).unwrap();
        let mut engine = <$engine>::open(Path::new(&dir), PTTS_UNIT_CPU, "en").unwrap();
        engine.set_voice("Teddy").unwrap();
        // Repeat the passage to exercise preview costs late in a long request.
        let repeats = std::env::var("PTTS_TEST_REPEATS").map_or(1, |n| n.parse::<usize>().unwrap());
        let text = vec![TEXT; repeats].join("\n\n");
        let mut baseline = None;
        for enabled in [false, true] {
            engine.set_seed(42);
            let samples = Cell::new(0);
            let mut words = vec![];
            let mut groups = vec![];
            let mut early = vec![];
            let mut last = 0;
            let mut preview = |a: usize, b: usize, x: f64, y: f64| {
                let heard = samples.get() as f64 / 24000.;
                assert!(a >= last && a < b && x <= y && y <= heard + 1e-9);
                last = b;
                early.push((&text[a..b], x, y, heard));
            };
            let start = std::time::Instant::now();
            engine
                .speak_progressive(
                    &text,
                    &mut |pcm| {
                        samples.set(samples.get() + pcm.len());
                        true
                    },
                    &mut |w, a, b| words.push((w.to_owned(), a, b)),
                    &mut |a, b| {
                        groups.push((a, b, samples.get()));
                        true
                    },
                    if enabled { Some(&mut preview) } else { None },
                )
                .unwrap();
            let duration = samples.get() as f64 / 24000.;
            eprintln!(
                "{} enabled={enabled} {duration:.2}s {:.2}x {} previews {} final {groups:?}",
                $var,
                duration / start.elapsed().as_secs_f64(),
                early.len(),
                words.len()
            );
            if enabled {
                assert!(early.iter().any(|w| w.0 == "They"));
                let mut errors = vec![];
                let mut remaining = words.iter();
                for (word, a, b, heard) in early {
                    let (_, x, y) = remaining.find(|(w, ..)| w == word).unwrap();
                    if word == "They" {
                        eprintln!("They lag {:.3}s", heard - x);
                        assert!(heard - x < 1.1);
                    }
                    errors.extend([(x - a).abs(), (y - b).abs()]);
                }
                errors.sort_by(f64::total_cmp);
                assert!(errors.len() > 100);
                assert!(errors[errors.len() * 9 / 10] < 0.08);
                eprintln!(
                    "boundary errors p50 {:.1}ms p90 {:.1}ms",
                    errors[errors.len() / 2] * 1000.,
                    errors[errors.len() * 9 / 10] * 1000.
                );
                assert_eq!(baseline.as_ref(), Some(&(words, groups)));
            } else {
                baseline = Some((words, groups));
            }
        }
        let stopped = Cell::new(false);
        engine
            .speak_progressive(
                TEXT,
                &mut |_| {
                    assert!(!stopped.replace(true));
                    false
                },
                &mut |_, _, _| panic!("word after cancel"),
                &mut |_, _| panic!("group after cancel"),
                Some(&mut |_, _, _, _| panic!("preview after cancel")),
            )
            .unwrap();
        assert!(stopped.get());
    }};
}
#[test]
#[ignore = "requires an aligned English checkpoint with Teddy"]
fn progressive_cpu() {
    benchmark!(cpu::Engine, "PTTS_TEST_CHECKPOINT");
}
#[cfg(target_vendor = "apple")]
#[test]
#[ignore = "requires an aligned English bundle with Teddy"]
fn progressive_coreml() {
    benchmark!(coreml::Engine, "PTTS_TEST_BUNDLE");
}
