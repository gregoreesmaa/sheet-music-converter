//! `notation-vary`: augment sheet-music ground-truth JSON for training.
//!
//! For every input sample this tool writes `N` augmented copies that vary
//! the engraving font, the horizontal spacing, and the transposition, and
//! — with probability `--rare-boost` — oversample the rare classes
//! (augmentation dots and staccato articulations) by copy-pasting rare-marked
//! notes. A `pairs.jsonl` manifest records the original id, the augmented
//! file, and the exact ops applied, so every augmented pair stays traceable
//! to its ground truth.
//!
//! See `README.md` for the input schema and examples.

use clap::Parser;
use rand::Rng;
use rand::SeedableRng;
use rand::rngs::StdRng;
use serde::{Deserialize, Serialize};
use std::fs;
use std::path::PathBuf;
use std::process::ExitCode;

/// Vary fonts / spacing / transposition and copy-paste rare dots + staccato.
#[derive(Parser, Debug)]
#[command(name = "notation-vary", version, about = "Augment ground-truth notation JSON into varied training pairs")]
struct Args {
    /// Ground-truth JSON file: `{ "samples": [...] }` or a bare `[...]` array.
    #[arg(long)]
    input: PathBuf,

    /// Directory receiving `<id>.aug<k>.json` files plus `pairs.jsonl`.
    #[arg(long, default_value = "aug")]
    out_dir: PathBuf,

    /// Augmented variants written per input sample.
    #[arg(long, default_value_t = 4)]
    num_variants: usize,

    /// RNG seed; same seed + same input = identical output.
    #[arg(long, default_value_t = 42)]
    seed: u64,

    /// Minimum transposition in semitones (inclusive).
    #[arg(long, default_value_t = -2)]
    transpose_min: i32,

    /// Maximum transposition in semitones (inclusive).
    #[arg(long, default_value_t = 2)]
    transpose_max: i32,

    /// Minimum spacing scale factor.
    #[arg(long, default_value_t = 0.85)]
    spacing_min: f64,

    /// Maximum spacing scale factor.
    #[arg(long, default_value_t = 1.15)]
    spacing_max: f64,

    /// Comma-separated engraving fonts to sample from.
    #[arg(long, default_value = "Bravura,Emmentaler,Gonville,Petaluma,Leland")]
    fonts: String,

    /// Fraction of variants that get rare dot/staccato copy-paste oversampling.
    #[arg(long, default_value_t = 0.5)]
    rare_boost: f64,
}

/// One note in a ground-truth sample. `pitch` is a MIDI number (0–127).
#[derive(Debug, Clone, Serialize, Deserialize)]
struct Note {
    pitch: u8,
    #[serde(default = "default_duration")]
    duration: String,
    /// Augmentation dots (0, 1, or 2). Rare when > 0.
    #[serde(default)]
    dots: u8,
    /// Articulations, e.g. `["staccato"]`. Rare when it contains staccato.
    #[serde(default)]
    articulations: Vec<String>,
    /// Optional horizontal position; scaled by the spacing augmentation.
    #[serde(default)]
    x: Option<f64>,
}

fn default_duration() -> String {
    "quarter".to_string()
}

/// One ground-truth item: a short passage plus its engraving parameters.
#[derive(Debug, Clone, Serialize, Deserialize)]
struct Sample {
    id: String,
    #[serde(default)]
    font: Option<String>,
    #[serde(default = "default_spacing")]
    spacing: f64,
    #[serde(default)]
    notes: Vec<Note>,
}

fn default_spacing() -> f64 {
    1.0
}

#[derive(Debug, Deserialize)]
struct Root {
    samples: Vec<Sample>,
}

/// Ops applied to produce one augmented variant; stored in `pairs.jsonl`.
#[derive(Debug, Clone, Serialize)]
struct AppliedOps {
    font: String,
    spacing_factor: f64,
    transpose_semitones: i32,
    added_dots: usize,
    added_staccato: usize,
    pasted_copies: usize,
}

/// One manifest row linking an augmented file back to its ground truth.
#[derive(Debug, Serialize)]
struct PairRecord {
    original_id: String,
    augmented_file: String,
    ops: AppliedOps,
}

fn is_rare(note: &Note) -> bool {
    note.dots > 0 || note.articulations.iter().any(|a| a == "staccato")
}

/// Pick a random engraving font for the sample.
fn apply_font(sample: &mut Sample, fonts: &[String], rng: &mut impl Rng) -> String {
    let pick = fonts[rng.random_range(0..fonts.len())].clone();
    sample.font = Some(pick.clone());
    pick
}

/// Scale the sample spacing (and per-note `x` positions) by a random factor.
fn apply_spacing(sample: &mut Sample, min: f64, max: f64, rng: &mut impl Rng) -> f64 {
    let factor = rng.random_range(min..=max);
    sample.spacing *= factor;
    for note in &mut sample.notes {
        if let Some(x) = note.x {
            note.x = Some(x * factor);
        }
    }
    factor
}

/// Transpose every note by a random whole-semitone shift, clamped to 0–127.
fn apply_transpose(sample: &mut Sample, min: i32, max: i32, rng: &mut impl Rng) -> i32 {
    let shift = rng.random_range(min..=max);
    for note in &mut sample.notes {
        let t = note.pitch as i32 + shift;
        note.pitch = t.clamp(0, 127) as u8;
    }
    shift
}

/// Rare-class oversampling: if the sample has no dotted/staccato note,
/// synthesize rarity on one random note, then copy-paste rare-marked notes
/// to random positions so rare classes appear more often in training.
fn apply_rare_boost(sample: &mut Sample, rng: &mut impl Rng) -> (usize, usize, usize) {
    if sample.notes.is_empty() {
        return (0, 0, 0);
    }
    let mut added_dots = 0;
    let mut added_staccato = 0;

    if !sample.notes.iter().any(is_rare) {
        let idx = rng.random_range(0..sample.notes.len());
        if rng.random_bool(0.5) {
            sample.notes[idx].dots = (sample.notes[idx].dots + 1).min(2);
            added_dots += 1;
        } else {
            sample.notes[idx].articulations.push("staccato".to_string());
            added_staccato += 1;
        }
    }

    let rare: Vec<Note> = sample.notes.iter().filter(|n| is_rare(n)).cloned().collect();
    let copies = rare.len().min(2).max(1);
    let mut pasted = 0;
    for _ in 0..copies {
        let note = rare[rng.random_range(0..rare.len())].clone();
        let pos = rng.random_range(0..=sample.notes.len());
        sample.notes.insert(pos, note);
        pasted += 1;
    }
    (added_dots, added_staccato, pasted)
}

/// Build one augmented variant of `sample`, consuming RNG in a fixed order
/// (font, spacing, transpose, rare roll) so output is seed-reproducible.
fn augment(
    sample: &Sample,
    fonts: &[String],
    args: &Args,
    rng: &mut StdRng,
) -> (Sample, AppliedOps) {
    let mut out = sample.clone();
    let font = apply_font(&mut out, fonts, rng);
    let spacing_factor = apply_spacing(&mut out, args.spacing_min, args.spacing_max, rng);
    let transpose = apply_transpose(&mut out, args.transpose_min, args.transpose_max, rng);
    let (added_dots, added_staccato, pasted_copies) = if rng.random::<f64>() < args.rare_boost {
        apply_rare_boost(&mut out, rng)
    } else {
        (0, 0, 0)
    };
    (
        out,
        AppliedOps {
            font,
            spacing_factor,
            transpose_semitones: transpose,
            added_dots,
            added_staccato,
            pasted_copies,
        },
    )
}

fn load_samples(path: &PathBuf) -> Result<Vec<Sample>, String> {
    let raw = fs::read_to_string(path).map_err(|e| format!("cannot read {}: {e}", path.display()))?;
    // Tolerate a UTF-8 BOM, which Windows editors and PowerShell redirection emit.
    let text = raw.strip_prefix('\u{FEFF}').unwrap_or(&raw);
    if let Ok(samples) = serde_json::from_str::<Vec<Sample>>(&text) {
        return Ok(samples);
    }
    serde_json::from_str::<Root>(&text)
        .map(|r| r.samples)
        .map_err(|e| {
            format!(
                "cannot parse {} as `[samples]` or `{{\"samples\": [...]}}`: {e}",
                path.display()
            )
        })
}

fn run(args: &Args) -> Result<(), String> {
    if args.transpose_min > args.transpose_max {
        return Err("--transpose-min is greater than --transpose-max".to_string());
    }
    if args.spacing_min <= 0.0 || args.spacing_max <= 0.0 || args.spacing_min > args.spacing_max {
        return Err("spacing range must be positive with min <= max".to_string());
    }
    if !(0.0..=1.0).contains(&args.rare_boost) {
        return Err("--rare-boost must be between 0 and 1".to_string());
    }
    let fonts: Vec<String> = args
        .fonts
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .collect();
    if fonts.is_empty() {
        return Err("--fonts must list at least one font".to_string());
    }

    let samples = load_samples(&args.input)?;
    if samples.is_empty() {
        return Err("input contains no samples".to_string());
    }
    fs::create_dir_all(&args.out_dir)
        .map_err(|e| format!("cannot create {}: {e}", args.out_dir.display()))?;

    let mut rng = StdRng::seed_from_u64(args.seed);
    let mut manifest: Vec<PairRecord> = Vec::new();
    for sample in &samples {
        for k in 0..args.num_variants {
            let (augmented, ops) = augment(sample, &fonts, args, &mut rng);
            let file_name = format!("{}.aug{}.json", sample.id, k);
            let dest = args.out_dir.join(&file_name);
            let text = serde_json::to_string_pretty(&augmented)
                .map_err(|e| format!("cannot serialize {}: {e}", sample.id))?;
            fs::write(&dest, text).map_err(|e| format!("cannot write {}: {e}", dest.display()))?;
            manifest.push(PairRecord {
                original_id: sample.id.clone(),
                augmented_file: file_name,
                ops,
            });
        }
    }

    let mut pairs = String::new();
    for record in &manifest {
        pairs.push_str(
            &serde_json::to_string(record).map_err(|e| format!("cannot serialize manifest: {e}"))?,
        );
        pairs.push('\n');
    }
    fs::write(args.out_dir.join("pairs.jsonl"), pairs)
        .map_err(|e| format!("cannot write pairs.jsonl: {e}"))?;

    println!(
        "notation-vary: {} samples x {} variants = {} pairs -> {}",
        samples.len(),
        args.num_variants,
        manifest.len(),
        args.out_dir.display()
    );
    Ok(())
}

fn main() -> ExitCode {
    let args = Args::parse();
    match run(&args) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("notation-vary: error: {e}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample(id: &str, pitches: &[u8]) -> Sample {
        Sample {
            id: id.to_string(),
            font: None,
            spacing: 1.0,
            notes: pitches
                .iter()
                .map(|&p| Note {
                    pitch: p,
                    duration: "quarter".to_string(),
                    dots: 0,
                    articulations: vec![],
                    x: Some(10.0),
                })
                .collect(),
        }
    }

    fn test_args() -> Args {
        Args {
            input: PathBuf::from("in.json"),
            out_dir: PathBuf::from("aug"),
            num_variants: 2,
            seed: 7,
            transpose_min: -2,
            transpose_max: 2,
            spacing_min: 0.85,
            spacing_max: 1.15,
            fonts: "Bravura,Emmentaler".to_string(),
            rare_boost: 1.0,
        }
    }

    #[test]
    fn load_samples_accepts_bom_and_bare_array() {
        let dir = std::env::temp_dir().join("notation-vary-test");
        fs::create_dir_all(&dir).unwrap();
        let path = dir.join("bom.json");
        fs::write(&path, "\u{FEFF}[{\"id\":\"b\",\"notes\":[{\"pitch\":60}]}]").unwrap();
        let samples = load_samples(&path).unwrap();
        assert_eq!(samples.len(), 1);
        assert_eq!(samples[0].id, "b");
        assert_eq!(samples[0].notes[0].pitch, 60);
        fs::remove_file(&path).unwrap();
    }

    #[test]
    fn transpose_clamps_to_midi_range() {
        let mut s = sample("t", &[0, 127]);
        let mut rng = StdRng::seed_from_u64(1);
        apply_transpose(&mut s, -5, -5, &mut rng);
        assert_eq!(s.pitches(), vec![0, 122]);
        let mut s = sample("t", &[0, 127]);
        apply_transpose(&mut s, 5, 5, &mut rng);
        assert_eq!(s.pitches(), vec![5, 127]);
    }

    #[test]
    fn spacing_scales_sample_and_note_positions() {
        let mut s = sample("s", &[60]);
        let mut rng = StdRng::seed_from_u64(2);
        let f = apply_spacing(&mut s, 2.0, 2.0, &mut rng);
        assert_eq!(f, 2.0);
        assert_eq!(s.spacing, 2.0);
        assert_eq!(s.notes[0].x, Some(20.0));
    }

    #[test]
    fn rare_boost_synthesizes_and_pastes_when_absent() {
        let mut s = sample("r", &[60, 62, 64]);
        let mut rng = StdRng::seed_from_u64(3);
        let (dots, stac, pasted) = apply_rare_boost(&mut s, &mut rng);
        assert_eq!(dots + stac, 1);
        assert!(pasted >= 1);
        assert!(s.notes.iter().any(is_rare));
        assert!(s.notes.len() > 3);
    }

    #[test]
    fn same_seed_gives_same_variants() {
        let args = test_args();
        let fonts = vec!["Bravura".to_string(), "Emmentaler".to_string()];
        let s = sample("d", &[60, 64]);
        let mut r1 = StdRng::seed_from_u64(7);
        let mut r2 = StdRng::seed_from_u64(7);
        let (a1, o1) = augment(&s, &fonts, &args, &mut r1);
        let (a2, o2) = augment(&s, &fonts, &args, &mut r2);
        assert_eq!(serde_json::to_string(&a1).unwrap(), serde_json::to_string(&a2).unwrap());
        assert_eq!(o1.font, o2.font);
        assert_eq!(o1.transpose_semitones, o2.transpose_semitones);
    }

    impl Sample {
        fn pitches(&self) -> Vec<u8> {
            self.notes.iter().map(|n| n.pitch).collect()
        }
    }
}
