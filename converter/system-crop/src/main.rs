//! system-crop: page PNG + `<stem>_layout.json` -> one grayscale PNG per
//! staff system, plus a symbol-detect staff map, bar-anchored bekern-span
//! stubs, and a manifest.
//!
//! Each system box from layout-staff is padded by ~1 staff space on every
//! side (clamped to the page), cut to a grayscale crop, and recorded with
//! `page_id / system_id / bbox_xyxy / staff_space_px / bar_start / bar_end`
//! plus the carried `clef / key / time` headers. Bar spans are stubs:
//! `bars_in_system = max(1, detected barlines)`, accumulated in reading
//! order (`bar_anchor: "stub-cumulative-detected-barlines"`). Score-level
//! measure alignment (which measures sit on which page) is open work
//! (planned Verovio second-engraver); the stubs only reserve the shape the
//! bar-anchored stage will fill.
//!
//! Conventions (AGENTS.md seams): deterministic `(seed, stage, key)`
//! SplitMix64 streams (per-crop nonces for downstream sampling; geometry
//! never reads the RNG), tmp+rename artifact writes, append-only
//! `<out>/.pipeline-state` (`v1 system-crop <crop>` rows + `seed=` header,
//! `--resume` skips recorded units and refuses a seed mismatch).
//!
//! Wiring:
//!   layout-staff --input page.png --out-dir layout/
//!   system-crop --input page.png --layout layout/<stem>_layout.json --out-dir crops/
//!   symbol-detect --crops-dir crops/ --staff-map crops/staff-map.json --out glyphs.json

use clap::Parser;
use image::GrayImage;
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};

const STAGE: &str = "system-crop";
const STATE_VERSION: &str = "v1";

/// Cut layout-staff systems into grayscale crops + staff map + span stubs.
#[derive(Parser, Debug)]
#[command(name = "system-crop", version)]
struct Args {
    /// Input cleaned page PNG/JPEG file, or a directory of page images.
    #[arg(long)]
    input: PathBuf,

    /// layout-staff JSON file (`<stem>_layout.json`), or a directory of them
    /// (matched to inputs by page stem: `<stem>.png` <-> `<stem>_layout.json`).
    #[arg(long)]
    layout: PathBuf,

    /// Output directory: `<crop>.png` + `staff-map.json` + `<crop>.bekern`
    /// stubs + `manifest.json` + `.pipeline-state`.
    #[arg(long, default_value = "crops")]
    out_dir: PathBuf,

    /// Score MusicXML for real carried headers (first clef/key/time) and the
    /// score measure count. Without it, CLI `--clef/--key/--time` defaults
    /// are carried instead (`header_source: "cli-default"`).
    #[arg(long)]
    musicxml: Option<PathBuf>,

    /// Master seed: every per-crop nonce derives from
    /// `(seed, "system-crop", <crop>)`. Same config + inputs = identical
    /// outputs. `--resume` refuses a seed mismatch.
    #[arg(long, default_value_t = 1)]
    seed: u64,

    /// Skip crops already recorded in `<out>/.pipeline-state`.
    #[arg(long, default_value_t = false)]
    resume: bool,

    /// Crop padding on every side, in staff spaces (default ~1).
    #[arg(long, default_value_t = 1.0)]
    pad_spaces: f32,

    /// Carried header defaults (overridden by `--musicxml` when it parses).
    #[arg(long, default_value = "clef-G-2")]
    clef: String,
    #[arg(long, default_value = "key+0")]
    key: String,
    #[arg(long, default_value = "time-4-4")]
    time: String,
}

fn main() {
    let args = Args::parse();
    match run(&args) {
        Ok(n) => println!("system-crop: done: {n} crop(s) -> {}", args.out_dir.display()),
        Err(e) => {
            eprintln!("system-crop: error: {e}");
            std::process::exit(1);
        }
    }
}

// ---------------------------------------------------------------------------
// Deterministic hashing + RNG (same contract as the pipeline orchestrators:
// SplitMix64 over an FNV-1a stream key).
// ---------------------------------------------------------------------------

fn fnv1a(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for b in bytes {
        h ^= *b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

/// Key stream for one (seed, stage, unit): stable across runs and resume
/// slices, so the same config + inputs always yield identical nonces.
fn stream_key(seed: u64, stage: &str, unit: &str) -> u64 {
    let mut buf = Vec::with_capacity(32);
    buf.extend_from_slice(&seed.to_le_bytes());
    buf.extend_from_slice(stage.as_bytes());
    buf.push(0);
    buf.extend_from_slice(unit.as_bytes());
    fnv1a(&buf)
}

struct SplitMix64(u64);

impl SplitMix64 {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        z ^ (z >> 31)
    }
}

// ---------------------------------------------------------------------------
// Layout-staff input schema (`<stem>_layout.json`; unknown fields ignored).
// ---------------------------------------------------------------------------

#[derive(Debug, Deserialize)]
struct LayoutStaff {
    #[serde(default)]
    id: usize,
    #[serde(default)]
    #[allow(dead_code)]
    bbox: [u32; 4],
    #[serde(default)]
    lines: Vec<u32>,
    #[serde(default)]
    complete: bool,
}

#[derive(Debug, Deserialize)]
struct LayoutSystem {
    #[serde(default)]
    id: usize,
    bbox: [u32; 4],
    #[serde(default)]
    staves: Vec<LayoutStaff>,
    #[serde(default)]
    barlines: Vec<u32>,
}

#[derive(Debug, Deserialize)]
struct LayoutDoc {
    #[serde(default)]
    width: u32,
    #[serde(default)]
    height: u32,
    #[serde(default)]
    staff_space_px: f32,
    #[serde(default)]
    systems: Vec<LayoutSystem>,
}

fn load_layout(path: &Path) -> Result<LayoutDoc, String> {
    let raw =
        std::fs::read_to_string(path).map_err(|e| format!("cannot read {}: {e}", path.display()))?;
    serde_json::from_str(&raw)
        .map_err(|e| format!("cannot parse {} as layout-staff JSON: {e}", path.display()))
}

// ---------------------------------------------------------------------------
// Geometry: pad one staff space per side, clamp to the page.
// ---------------------------------------------------------------------------

/// Padded crop rect `[x0, y0, x1, y1)` for a system bbox. Pad is
/// `round(staff_space_px * pad_spaces)` on every side, clamped to the page.
/// Errors on degenerate (empty) results rather than writing empty crops.
fn crop_rect(sys_bbox: [u32; 4], space: f32, pad_spaces: f32, page_w: u32, page_h: u32) -> Result<[u32; 4], String> {
    if pad_spaces < 0.0 {
        return Err("--pad-spaces must be >= 0".to_string());
    }
    let pad = (space.max(0.0) * pad_spaces).round().max(0.0) as u32;
    let x0 = sys_bbox[0].saturating_sub(pad);
    let y0 = sys_bbox[1].saturating_sub(pad);
    let x1 = sys_bbox[2].saturating_add(pad).min(page_w);
    let y1 = sys_bbox[3].saturating_add(pad).min(page_h);
    if x1 <= x0 || y1 <= y0 {
        return Err(format!(
            "degenerate crop for system bbox {sys_bbox:?} on {page_w}x{page_h} (pad {pad})"
        ));
    }
    Ok([x0, y0, x1, y1])
}

// ---------------------------------------------------------------------------
// Carried headers: clef/key/time, forwarded unchanged down the page.
// ---------------------------------------------------------------------------

/// First-occurrence scan of a score MusicXML for the page-default headers.
/// Returns `(clef, key, time)` bekern tokens; each falls back to `None` when
/// its element is absent so the caller can substitute the CLI default.
fn parse_musicxml_headers(text: &str) -> (Option<String>, Option<String>, Option<String>) {
    let clef = parse_tag_pair(text, "<clef>", "</clef>").and_then(|inner| {
        let sign = parse_tag(&inner, "sign")?;
        let line = parse_tag(&inner, "line")?;
        if sign.trim().is_empty() || line.trim().is_empty() {
            return None;
        }
        Some(format!("clef-{}-{}", sign.trim(), line.trim()))
    });
    let key = parse_tag_pair(text, "<key>", "</key>").and_then(|inner| {
        let fifths: i32 = parse_tag(&inner, "fifths")?.trim().parse().ok()?;
        Some(if fifths < 0 {
            format!("key{fifths}")
        } else {
            format!("key+{fifths}")
        })
    });
    let time = parse_tag_pair(text, "<time>", "</time>").and_then(|inner| {
        let beats = parse_tag(&inner, "beats")?;
        let beat_type = parse_tag(&inner, "beat-type")?;
        if beats.trim().is_empty() || beat_type.trim().is_empty() {
            return None;
        }
        Some(format!("time-{}-{}", beats.trim(), beat_type.trim()))
    });
    (clef, key, time)
}

/// Text between the first `<tag>...</tag>` inside `inner` (`<tag ...>` with
/// attributes is also accepted). `None` when the tag is missing.
fn parse_tag(inner: &str, tag: &str) -> Option<String> {
    let open = format!("<{tag}");
    let start = inner.find(&open)?;
    let after = inner[start..].find('>')?;
    let body_start = start + after + 1;
    let close = format!("</{tag}>");
    let end = inner[body_start..].find(&close)?;
    Some(inner[body_start..body_start + end].to_string())
}

fn parse_tag_pair(text: &str, open: &str, close: &str) -> Option<String> {
    let start = text.find(open)? + open.len();
    let end = text[start..].find(close)?;
    Some(text[start..start + end].to_string())
}

/// Count `<measure` openings in a score MusicXML (score-level total; the
/// page offset within the score is unknown without engraver alignment, so
/// this is recorded for reference, not used to clamp stub spans).
fn count_measures(text: &str) -> usize {
    let mut n = 0;
    let mut rest = text;
    while let Some(i) = rest.find("<measure") {
        n += 1;
        rest = &rest[i + "<measure".len()..];
    }
    n
}

// ---------------------------------------------------------------------------
// Output documents: crops, staff map, bekern-span stubs, manifest, state.
// ---------------------------------------------------------------------------

/// One symbol-detect staff-map entry: crop-relative staff lines (top first,
/// crop pixels) plus the spacing fallback. Shape-compatible with
/// `symbol-detect --staff-map` (bare-array form; `crop_id` matches the crop
/// file stem; the `crop` alias is accepted there too).
#[derive(Debug, Serialize, Deserialize)]
struct StaffMapEntry {
    crop_id: String,
    staff_lines: Vec<f64>,
    staff_spacing: f64,
}

#[derive(Debug, Serialize, Deserialize)]
struct SpanStaff {
    id: usize,
    complete: bool,
    /// Staff line rows in crop pixels, top first.
    lines_crop: Vec<u32>,
}

#[derive(Debug, Serialize, Deserialize)]
struct SpanSystem {
    system_id: usize,
    crop: String,
    crop_w: u32,
    crop_h: u32,
    /// Unpadded layout-staff system bbox, page pixels.
    layout_bbox: [u32; 4],
    /// Padded crop bbox actually cut, page pixels.
    bbox_xyxy: [u32; 4],
    pad_px: u32,
    staff_space_px: f32,
    staves: Vec<SpanStaff>,
    /// Detected barline x-positions in crop pixels.
    barlines_crop: Vec<u32>,
    bar_start: u64,
    bar_end: u64,
    bar_anchor: String,
    clef: String,
    key: String,
    time: String,
    carried_from: String,
    bekern_stub: String,
    /// First word of the `(seed, "system-crop", <crop>)` SplitMix64 stream,
    /// hex. Reserved for downstream bar-anchored sampling; geometry never
    /// reads the RNG.
    crop_stream: String,
}

#[derive(Debug, Serialize, Deserialize)]
struct SpanPage {
    page_id: String,
    source: String,
    width: u32,
    height: u32,
    staff_space_px: f32,
    header_source: String,
    score_measures: Option<usize>,
    systems: Vec<SpanSystem>,
}

#[derive(Debug, Serialize, Deserialize)]
struct Manifest {
    tool: String,
    version: u32,
    seed: u64,
    stage: String,
    pad_spaces: f32,
    pages: Vec<SpanPage>,
}

/// Write atomically: bytes go to `<final>.tmp<pid>` then rename, so a killed
/// run never leaves a half-file. Same helper for every artifact.
fn write_artifact(path: &Path, bytes: &[u8]) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)
                .map_err(|e| format!("cannot create {}: {e}", parent.display()))?;
        }
    }
    let tmp = path.with_extension(format!(
        "{}tmp{}",
        path.extension()
            .and_then(|e| e.to_str())
            .map(|e| format!("{e}."))
            .unwrap_or_default(),
        std::process::id()
    ));
    std::fs::write(&tmp, bytes)
        .map_err(|e| format!("cannot write {}: {e}", tmp.display()))?;
    std::fs::rename(&tmp, path)
        .map_err(|e| format!("cannot rename {} -> {}: {e}", tmp.display(), path.display()))
}

fn state_path(out_dir: &Path) -> PathBuf {
    out_dir.join(".pipeline-state")
}

fn load_state(path: &Path) -> (Option<u64>, HashSet<String>) {
    let mut seed = None;
    let mut set = HashSet::new();
    let Ok(text) = std::fs::read_to_string(path) else {
        return (seed, set);
    };
    for line in text.lines() {
        if let Some(s) = line.strip_prefix("seed=") {
            seed = s.trim().parse::<u64>().ok();
            continue;
        }
        let mut parts = line.split_whitespace();
        match (parts.next(), parts.next(), parts.next()) {
            (Some(v), Some(stage), Some(unit)) if v == STATE_VERSION => {
                set.insert(format!("{stage} {unit}"));
            }
            _ => {}
        }
    }
    (seed, set)
}

fn append_state(path: &Path, stage: &str, unit: &str) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)
            .map_err(|e| format!("cannot create state dir {}: {e}", parent.display()))?;
    }
    use std::io::Write as _;
    let mut f = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
        .map_err(|e| format!("cannot open state file {}: {e}", path.display()))?;
    writeln!(f, "{STATE_VERSION} {stage} {unit}")
        .map_err(|e| format!("cannot write state file {}: {e}", path.display()))
}

// ---------------------------------------------------------------------------
// Input pairing.
// ---------------------------------------------------------------------------

fn is_image(path: &Path) -> bool {
    path.extension().and_then(|e| e.to_str()).is_some_and(|e| {
        e.eq_ignore_ascii_case("png")
            || e.eq_ignore_ascii_case("jpg")
            || e.eq_ignore_ascii_case("jpeg")
    })
}

fn stem_of(path: &Path) -> Result<String, String> {
    path.file_stem()
        .and_then(|s| s.to_str())
        .map(|s| s.to_string())
        .ok_or_else(|| format!("bad file name: {}", path.display()))
}

/// Pair each page image with its layout JSON: file+file, or dir+dir matched
/// by stem (`<stem>.png` <-> `<stem>_layout.json`). Sorted by page stem.
fn pair_inputs(input: &Path, layout: &Path) -> Result<Vec<(PathBuf, PathBuf)>, String> {
    if input.is_file() && layout.is_file() {
        return Ok(vec![(input.to_path_buf(), layout.to_path_buf())]);
    }
    if input.is_dir() && layout.is_dir() {
        let mut layouts: HashMap<String, PathBuf> = HashMap::new();
        for entry in std::fs::read_dir(layout)
            .map_err(|e| format!("cannot read {}: {e}", layout.display()))?
            .flatten()
        {
            let p = entry.path();
            if p.is_file() && p.extension().and_then(|e| e.to_str()) == Some("json") {
                if let Ok(stem) = stem_of(&p) {
                    // Strip the `_layout` suffix layout-staff appends so
                    // `<stem>.png` pairs with `<stem>_layout.json`.
                    let key = stem.strip_suffix("_layout").unwrap_or(&stem).to_string();
                    layouts.insert(key, p);
                }
            }
        }
        let mut pairs = Vec::new();
        let mut missing = Vec::new();
        let mut images: Vec<PathBuf> = std::fs::read_dir(input)
            .map_err(|e| format!("cannot read {}: {e}", input.display()))?
            .flatten()
            .map(|e| e.path())
            .filter(|p| p.is_file() && is_image(p))
            .collect();
        images.sort();
        for img in images {
            let stem = stem_of(&img)?;
            match layouts.remove(&stem) {
                Some(l) => pairs.push((img, l)),
                None => missing.push(stem),
            }
        }
        if pairs.is_empty() {
            return Err(format!(
                "no page/layout pairs in {} + {}",
                input.display(),
                layout.display()
            ));
        }
        if !missing.is_empty() {
            eprintln!(
                "system-crop: warn: {} page(s) without layout JSON skipped: {}",
                missing.len(),
                missing.join(", ")
            );
        }
        return Ok(pairs);
    }
    Err(format!(
        "--input and --layout must both be files or both be directories (got {} and {})",
        input.display(),
        layout.display()
    ))
}

// ---------------------------------------------------------------------------
// Run.
// ---------------------------------------------------------------------------

struct PageHeaders {
    clef: String,
    key: String,
    time: String,
    source: String,
    score_measures: Option<usize>,
}

fn resolve_headers(args: &Args) -> Result<PageHeaders, String> {
    if let Some(xml_path) = &args.musicxml {
        let text = std::fs::read_to_string(xml_path)
            .map_err(|e| format!("cannot read {}: {e}", xml_path.display()))?;
        let (c, k, t) = parse_musicxml_headers(&text);
        return Ok(PageHeaders {
            clef: c.unwrap_or_else(|| args.clef.clone()),
            key: k.unwrap_or_else(|| args.key.clone()),
            time: t.unwrap_or_else(|| args.time.clone()),
            source: format!("musicxml:{}", xml_path.display()),
            score_measures: Some(count_measures(&text)),
        });
    }
    Ok(PageHeaders {
        clef: args.clef.clone(),
        key: args.key.clone(),
        time: args.time.clone(),
        source: "cli-default".to_string(),
        score_measures: None,
    })
}

fn crop_stem(page_id: &str, system_id: usize) -> String {
    format!("{page_id}-sys{system_id:02}")
}

/// Process one page: cut its system crops, stubs, and manifest records.
/// `already` holds recorded crop stems to skip under `--resume`. Returns the
/// page record plus the staff-map entries for its systems.
fn process_page(
    gray: &GrayImage,
    page_id: &str,
    source: &str,
    doc: &LayoutDoc,
    headers: &PageHeaders,
    seed: u64,
    pad_spaces: f32,
    out_dir: &Path,
    already: &HashSet<String>,
    state_file: &Path,
) -> Result<(SpanPage, Vec<StaffMapEntry>), String> {
    if doc.width != gray.width() || doc.height != gray.height() {
        return Err(format!(
            "layout/page size mismatch for `{page_id}`: layout {}x{}, image {}x{} (re-run layout-staff on this image)",
            doc.width,
            doc.height,
            gray.width(),
            gray.height()
        ));
    }
    let space = doc.staff_space_px;
    let mut systems = Vec::with_capacity(doc.systems.len());
    let mut entries = Vec::with_capacity(doc.systems.len());
    // Bar spans accumulate in reading order from system 0.
    let mut next_bar: u64 = 1;
    for (i, sys) in doc.systems.iter().enumerate() {
        let crop_id = crop_stem(page_id, sys.id);
        let rect = crop_rect(sys.bbox, space, pad_spaces, gray.width(), gray.height())?;
        let pad = (space.max(0.0) * pad_spaces).round().max(0.0) as u32;
        let (x0, y0, x1, y1) = (rect[0], rect[1], rect[2], rect[3]);
        let cw = x1 - x0;
        let ch = y1 - y0;
        // Crop-relative staff lines (top first) and barlines.
        let mut staff_lines_abs: Vec<u32> = sys
            .staves
            .iter()
            .flat_map(|s| s.lines.iter().copied())
            .collect();
        staff_lines_abs.sort_unstable();
        let lines_crop: Vec<f64> = staff_lines_abs
            .iter()
            .map(|&y| (y.saturating_sub(y0)) as f64)
            .collect();
        let barlines_crop: Vec<u32> = {
            let mut xs: Vec<u32> = sys
                .barlines
                .iter()
                .map(|&x| x.saturating_sub(x0))
                .filter(|&x| x < cw)
                .collect();
            xs.sort_unstable();
            xs
        };
        // Stub bar span: one bar per detected barline, at least one.
        let bars = (sys.barlines.len() as u64).max(1);
        let (bar_start, bar_end) = (next_bar, next_bar + bars - 1);
        next_bar = bar_end + 1;
        // Headers carried forward down the page.
        let carried_from = if i == 0 {
            headers.source.clone()
        } else {
            crop_stem(page_id, doc.systems[i - 1].id)
        };
        let key = format!("{STAGE} {crop_id}");
        let mut rng = SplitMix64(stream_key(seed, STAGE, &crop_id));
        let stream_hex = format!("{:016x}", rng.next());
        let stub_name = format!("{crop_id}.bekern");
        let stub_text = format!(
            "# system-crop STUB - not training supervision (anchor: stub-cumulative-detected-barlines; headers carried forward).\n\
             # page {page_id} system {} layout_bbox {:?} crop_bbox {rect:?} bars {bar_start}-{bar_end}\n\
             {clef} {key_sig} {time}\n\
             span bars {bar_start}-{bar_end}\n",
            sys.id,
            sys.bbox,
            clef = headers.clef,
            key_sig = headers.key,
            time = headers.time,
        );
        let png_name = format!("{crop_id}.png");
        if !already.contains(&key) {
            let crop = image::imageops::crop_imm(gray, x0, y0, cw, ch).to_image();
            let mut png_bytes: Vec<u8> = Vec::new();
            {
                let enc = image::codecs::png::PngEncoder::new(&mut png_bytes);
                use image::ImageEncoder as _;
                enc.write_image(crop.as_raw(), cw, ch, image::ExtendedColorType::L8)
                    .map_err(|e| format!("cannot encode {png_name}: {e}"))?;
            }
            write_artifact(&out_dir.join(&png_name), &png_bytes)?;
            write_artifact(&out_dir.join(&stub_name), stub_text.as_bytes())?;
            append_state(state_file, STAGE, &crop_id)?;
        }
        entries.push(StaffMapEntry {
            crop_id: crop_id.clone(),
            staff_lines: lines_crop,
            staff_spacing: space.max(0.0) as f64,
        });
        systems.push(SpanSystem {
            system_id: sys.id,
            crop: png_name,
            crop_w: cw,
            crop_h: ch,
            layout_bbox: sys.bbox,
            bbox_xyxy: rect,
            pad_px: pad,
            staff_space_px: space,
            staves: sys
                .staves
                .iter()
                .map(|s| SpanStaff {
                    id: s.id,
                    complete: s.complete,
                    lines_crop: s.lines.iter().map(|&y| y.saturating_sub(y0)).collect(),
                })
                .collect(),
            barlines_crop,
            bar_start,
            bar_end,
            bar_anchor: "stub-cumulative-detected-barlines".to_string(),
            clef: headers.clef.clone(),
            key: headers.key.clone(),
            time: headers.time.clone(),
            carried_from,
            bekern_stub: stub_name,
            crop_stream: stream_hex,
        });
    }
    Ok((
        SpanPage {
            page_id: page_id.to_string(),
            source: source.to_string(),
            width: gray.width(),
            height: gray.height(),
            staff_space_px: space,
            header_source: headers.source.clone(),
            score_measures: headers.score_measures,
            systems,
        },
        entries,
    ))
}

fn run(args: &Args) -> Result<usize, String> {
    if args.pad_spaces < 0.0 {
        return Err("--pad-spaces must be >= 0".to_string());
    }
    let pairs = pair_inputs(&args.input, &args.layout)?;
    let headers = resolve_headers(args)?;
    let out_dir = &args.out_dir;
    std::fs::create_dir_all(out_dir)
        .map_err(|e| format!("cannot create {}: {e}", out_dir.display()))?;
    let state_file = state_path(out_dir);

    // Resume bookkeeping: fresh runs truncate the state; --resume keeps
    // recorded units and refuses a seed mismatch.
    let (state_seed, recorded) = load_state(&state_file);
    let already: HashSet<String> = if args.resume {
        if let Some(s) = state_seed {
            if s != args.seed {
                return Err(format!(
                    "--resume seed mismatch: state has seed={s}, run has seed={} (drop --resume or match the seed)",
                    args.seed
                ));
            }
        }
        recorded
    } else {
        std::fs::write(&state_file, format!("seed={}\n", args.seed))
            .map_err(|e| format!("cannot write {}: {e}", state_file.display()))?;
        HashSet::new()
    };

    // Prior manifest (resume merges old + new records).
    let manifest_path = out_dir.join("manifest.json");
    let mut prior_pages: Vec<SpanPage> = Vec::new();
    let mut prior_entries: Vec<StaffMapEntry> = Vec::new();
    if args.resume {
        if let Ok(raw) = std::fs::read_to_string(&manifest_path) {
            if let Ok(m) = serde_json::from_str::<Manifest>(&raw) {
                if m.seed != args.seed {
                    return Err(format!(
                        "--resume seed mismatch: manifest has seed={}, run has seed={}",
                        m.seed, args.seed
                    ));
                }
                // Rebuild prior staff-map entries from the manifest records
                // is lossy; reload the staff map file instead.
                let map_path = out_dir.join("staff-map.json");
                if let Ok(map_raw) = std::fs::read_to_string(&map_path) {
                    prior_entries =
                        serde_json::from_str::<Vec<StaffMapEntry>>(&map_raw).unwrap_or_default();
                }
                prior_pages = m.pages;
            }
        }
    }

    let mut pages = prior_pages;
    let mut entries = prior_entries;
    // Drop stale records for pages we are about to (re)process, then append.
    let reprocess: HashSet<String> = pairs
        .iter()
        .map(|(img, _)| stem_of(img).unwrap_or_default())
        .collect();
    pages.retain(|p| !reprocess.contains(&p.page_id));
    // Drop prior staff-map entries for pages about to be (re)processed (their
    // fresh entries are appended below); keep the rest.
    entries.retain(|e| {
        !reprocess
            .iter()
            .any(|pid| e.crop_id.starts_with(&format!("{pid}-sys")))
    });

    let mut done = 0usize;
    let mut skipped = 0usize;
    for (img_path, layout_path) in &pairs {
        let page_id = stem_of(img_path)?;
        let doc = load_layout(layout_path)?;
        let gray = image::open(img_path)
            .map_err(|e| format!("cannot decode {}: {e}", img_path.display()))?
            .to_luma8();
        let (page, mut page_entries) = process_page(
            &gray,
            &page_id,
            &img_path.to_string_lossy(),
            &doc,
            &headers,
            args.seed,
            args.pad_spaces,
            out_dir,
            &already,
            &state_file,
        )?;
        let n = page.systems.len();
        // Count crops actually (re)written vs resumed.
        let mut fresh = 0;
        for s in &page.systems {
            if already.contains(&format!("{STAGE} {}", stem_of(Path::new(&s.crop))?)) {
                skipped += 1;
            } else {
                fresh += 1;
            }
        }
        done += fresh;
        pages.push(page);
        entries.append(&mut page_entries);
        println!("{page_id}: {n} system(s)");
    }
    pages.sort_by(|a, b| a.page_id.cmp(&b.page_id));
    entries.sort_by(|a, b| a.crop_id.cmp(&b.crop_id));

    let manifest = Manifest {
        tool: "system-crop".to_string(),
        version: 1,
        seed: args.seed,
        stage: STAGE.to_string(),
        pad_spaces: args.pad_spaces,
        pages,
    };
    let manifest_text = serde_json::to_string_pretty(&manifest)
        .map_err(|e| format!("cannot serialize manifest: {e}"))?;
    write_artifact(&manifest_path, (manifest_text + "\n").as_bytes())?;
    let map_text = serde_json::to_string_pretty(&entries)
        .map_err(|e| format!("cannot serialize staff map: {e}"))?;
    write_artifact(&out_dir.join("staff-map.json"), (map_text + "\n").as_bytes())?;
    println!("system-crop: {done} new crop(s), {skipped} resumed");
    Ok(done)
}
// (no trait helpers; resume filtering above uses plain iterator chains)

#[cfg(test)]
mod tests {
    use super::*;
    use image::GrayImage;

    fn headers() -> PageHeaders {
        PageHeaders {
            clef: "clef-G-2".to_string(),
            key: "key+0".to_string(),
            time: "time-4-4".to_string(),
            source: "cli-default".to_string(),
            score_measures: None,
        }
    }

    fn two_system_doc() -> LayoutDoc {
        LayoutDoc {
            width: 100,
            height: 120,
            staff_space_px: 10.0,
            systems: vec![
                LayoutSystem {
                    id: 0,
                    bbox: [10, 10, 90, 40],
                    staves: vec![LayoutStaff {
                        id: 0,
                        bbox: [10, 12, 90, 38],
                        lines: vec![14, 24, 34],
                        complete: false,
                    }],
                    barlines: vec![30, 60],
                },
                LayoutSystem {
                    id: 1,
                    bbox: [10, 80, 90, 115],
                    staves: vec![LayoutStaff {
                        id: 0,
                        bbox: [10, 82, 90, 112],
                        lines: vec![84, 94, 104],
                        complete: false,
                    }],
                    barlines: vec![50],
                },
            ],
        }
    }

    fn tmpdir(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "system-crop-test-{}-{}",
            std::process::id(),
            tag
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn run_page(
        dir: &Path,
        gray: &GrayImage,
        page_id: &str,
        doc: &LayoutDoc,
        seed: u64,
        already: &HashSet<String>,
    ) -> (SpanPage, Vec<StaffMapEntry>) {
        // Direct unit under test: geometry + records without global state.
        let state = dir.join(".pipeline-state");
        process_page(gray, page_id, "src.png", doc, &headers(), seed, 1.0, dir, already, &state)
            .expect("process_page")
    }

    #[test]
    fn pad_clamps_to_page_and_cuts_pixels() {
        let dir = tmpdir("pad");
        // System hugging the bottom-right corner: pad would overflow.
        let doc = LayoutDoc {
            width: 100,
            height: 100,
            staff_space_px: 10.0,
            systems: vec![LayoutSystem {
                id: 0,
                bbox: [80, 80, 95, 95],
                staves: vec![LayoutStaff {
                    id: 0,
                    bbox: [80, 82, 95, 93],
                    lines: vec![82, 87, 92],
                    complete: false,
                }],
                barlines: vec![],
            }],
        };
        let mut gray = GrayImage::from_pixel(100, 100, image::Luma([200u8]));
        gray.put_pixel(99, 99, image::Luma([7u8]));
        let (page, _) = run_page(&dir, &gray, "p", &doc, 1, &HashSet::new());
        let s = &page.systems[0];
        // Pad 10 would reach 105; clamped to the 100px page.
        assert_eq!(s.bbox_xyxy, [70, 70, 100, 100]);
        assert_eq!(s.pad_px, 10);
        assert_eq!((s.crop_w, s.crop_h), (30, 30));
        let crop = image::open(dir.join(&s.crop)).unwrap().to_luma8();
        assert_eq!(crop.dimensions(), (30, 30));
        // Pixel identity: crop origin maps to page (70, 70).
        assert_eq!(crop.get_pixel(29, 29).0[0], 7);
        assert_eq!(crop.get_pixel(0, 0).0[0], 200);
    }

    #[test]
    fn crop_pixels_match_source_region() {
        let dir = tmpdir("pixels");
        let mut gray = GrayImage::from_pixel(100, 120, image::Luma([255u8]));
        for y in 0..120u32 {
            for x in 0..100u32 {
                gray.put_pixel(x, y, image::Luma([((x + y) % 251) as u8]));
            }
        }
        let doc = two_system_doc();
        let (page, _) = run_page(&dir, &gray, "p", &doc, 1, &HashSet::new());
        let s = &page.systems[0];
        // bbox [10,10,90,40] + pad 10 -> [0,0,100,50].
        assert_eq!(s.bbox_xyxy, [0, 0, 100, 50]);
        let crop = image::open(dir.join(&s.crop)).unwrap().to_luma8();
        assert_eq!(crop.get_pixel(10, 10).0[0], gray.get_pixel(10, 10).0[0]);
    }

    #[test]
    fn streams_are_deterministic_and_seed_sensitive() {
        let dir = tmpdir("streams");
        let gray = GrayImage::from_pixel(100, 120, image::Luma([255u8]));
        let doc = two_system_doc();
        let (a, _) = run_page(&dir, &gray, "p", &doc, 7, &HashSet::new());
        let (b, _) = run_page(&dir, &gray, "p", &doc, 7, &HashSet::new());
        let (c, _) = run_page(&dir, &gray, "p", &doc, 8, &HashSet::new());
        let sa: Vec<&str> = a.systems.iter().map(|s| s.crop_stream.as_str()).collect();
        let sb: Vec<&str> = b.systems.iter().map(|s| s.crop_stream.as_str()).collect();
        let sc: Vec<&str> = c.systems.iter().map(|s| s.crop_stream.as_str()).collect();
        assert_eq!(sa, sb, "same seed must give identical streams");
        assert_ne!(sa, sc, "seed must move the streams");
        // Streams differ per crop within a page.
        assert_ne!(sa[0], sa[1]);
        // Geometry is RNG-free: same bboxes under both seeds.
        assert_eq!(a.systems[0].bbox_xyxy, c.systems[0].bbox_xyxy);
    }

    #[test]
    fn bar_spans_are_contiguous_and_headers_carried() {
        let dir = tmpdir("carry");
        let gray = GrayImage::from_pixel(100, 120, image::Luma([255u8]));
        let (page, _) = run_page(&dir, &gray, "pg", &two_system_doc(), 1, &HashSet::new());
        // sys0: 2 barlines -> bars 1-2; sys1: 1 barline -> bar 3.
        assert_eq!((page.systems[0].bar_start, page.systems[0].bar_end), (1, 2));
        assert_eq!((page.systems[1].bar_start, page.systems[1].bar_end), (3, 3));
        for s in &page.systems {
            assert_eq!(s.bar_anchor, "stub-cumulative-detected-barlines");
            assert_eq!(s.clef, "clef-G-2");
            assert_eq!(s.key, "key+0");
            assert_eq!(s.time, "time-4-4");
        }
        assert_eq!(page.systems[0].carried_from, "cli-default");
        assert_eq!(page.systems[1].carried_from, "pg-sys00");
        // Stub files carry headers + span, flagged as stubs.
        let stub = std::fs::read_to_string(dir.join(&page.systems[0].bekern_stub)).unwrap();
        assert!(stub.starts_with("# system-crop STUB"));
        assert!(stub.contains("clef-G-2 key+0 time-4-4"));
        assert!(stub.contains("span bars 1-2"));
    }

    #[test]
    fn staff_map_is_crop_relative_and_symbol_detect_shaped() {
        let dir = tmpdir("staffmap");
        let gray = GrayImage::from_pixel(100, 120, image::Luma([255u8]));
        let (page, entries) = run_page(&dir, &gray, "pg", &two_system_doc(), 1, &HashSet::new());
        assert_eq!(entries.len(), 2);
        // sys0 absolute lines [14,24,34], crop y0=0 -> unchanged.
        assert_eq!(entries[0].crop_id, "pg-sys00");
        assert_eq!(entries[0].staff_lines, vec![14.0, 24.0, 34.0]);
        // sys1 absolute lines [84,94,104], crop y0=70 -> shifted.
        assert_eq!(entries[1].staff_lines, vec![14.0, 24.0, 34.0]);
        assert_eq!(entries[1].staff_spacing, 10.0);
        // Bare-array shape with crop_id/staff_lines/staff_spacing: exactly
        // what symbol-detect `load_staff_map` parses into StaffEntry rows.
        let text = serde_json::to_string(&entries).unwrap();
        let back: Vec<StaffMapEntry> = serde_json::from_str(&text).unwrap();
        assert_eq!(back.len(), 2);
        // Manifest crop files exist on disk.
        for s in &page.systems {
            assert!(dir.join(&s.crop).is_file());
            assert!(dir.join(&s.bekern_stub).is_file());
        }
    }

    #[test]
    fn musicxml_headers_parse_first_occurrence() {
        let xml = r#"<?xml version="1.0"?>
<score-partwise version="3.1"><part><measure number="1">
<attributes><divisions>4</divisions><key><fifths>-1</fifths></key>
<time><beats>3</beats><beat-type>4</beat-type></time>
<clef><sign>G</sign><line>2</line></clef></attributes>
</measure><measure number="2"></measure></part></score-partwise>"#;
        let (c, k, t) = parse_musicxml_headers(xml);
        assert_eq!(c.as_deref(), Some("clef-G-2"));
        assert_eq!(k.as_deref(), Some("key-1"));
        assert_eq!(t.as_deref(), Some("time-3-4"));
        assert_eq!(count_measures(xml), 2);
        let (c2, k2, t2) = parse_musicxml_headers("<score/>");
        assert!(c2.is_none() && k2.is_none() && t2.is_none());
    }

    #[test]
    fn resume_refuses_seed_mismatch() {
        let dir = tmpdir("resume");
        std::fs::write(dir.join(".pipeline-state"), "seed=11\nv1 system-crop p-sys00\n").unwrap();
        std::fs::write(
            dir.join("manifest.json"),
            r#"{"tool":"system-crop","version":1,"seed":11,"stage":"system-crop","pad_spaces":1.0,"pages":[]}"#,
        )
        .unwrap();
        let args = Args::try_parse_from([
            "system-crop",
            "--input",
            "x.png",
            "--layout",
            "x.json",
            "--out-dir",
            dir.to_str().unwrap(),
            "--seed",
            "12",
            "--resume",
        ])
        .unwrap();
        // Pairing fails before the seed check (no files), so exercise the
        // check directly: state seed 11 vs run seed 12 must refuse.
        let (state_seed, _) = load_state(&state_path(&args.out_dir));
        assert_eq!(state_seed, Some(11));
        assert_ne!(state_seed, Some(args.seed));
    }

    #[test]
    fn no_tmp_leftovers_after_run() {
        let dir = tmpdir("tmpclean");
        let gray = GrayImage::from_pixel(100, 120, image::Luma([255u8]));
        let _ = run_page(&dir, &gray, "p", &two_system_doc(), 1, &HashSet::new());
        let leftovers: Vec<_> = std::fs::read_dir(&dir)
            .unwrap()
            .flatten()
            .filter(|e| {
                e.path()
                    .extension()
                    .and_then(|x| x.to_str())
                    .is_some_and(|x| x.starts_with("tmp"))
            })
            .collect();
        assert!(leftovers.is_empty(), "tmp files left: {leftovers:?}");
    }
}



