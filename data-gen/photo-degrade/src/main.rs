//! `photo-degrade` CLI: thin delegator over the published `doc-photo-degrade` crate.

use clap::Parser;
use doc_photo_degrade::{
    collect_inputs, degrade_file_gpu, degrade_image_gpu, encode_jpeg, write_artifact,
    DegradeConfig, DocumentProfile, Gpu, MaskFormat, MaskRequest, OutputFormat, Preset,
    ProfileMix, StageToggles,
};
use image::{ImageFormat, Rgb, RgbImage};
use std::io::{BufRead, Write};
use std::path::PathBuf;

/// Degrade clean sheet-music / document images into realistic phone photos
/// with paired JSON parameter sidecars.
#[derive(Parser, Debug)]
#[command(name = "photo-degrade", version, about)]
struct Args {
    /// Input clean PNG/JPEG file, or a directory of images (non-recursive).
    /// Required unless `--stdin-worker` is set.
    #[arg(long, required_unless_present = "stdin_worker")]
    input: Option<PathBuf>,

    /// Persistent zero-spawn-overhead NDJSON worker mode: reads JSON lines on stdin
    /// (`{"in": "...", "out": "...", "seed": 123, "max_width": 1536, "format": "jpeg"}`)
    /// and writes one JSON response line per request on stdout, exiting cleanly on EOF.
    #[arg(long, default_value_t = false)]
    stdin_worker: bool,

    /// Output directory receiving `<stem>{suffix}.png|jpg` + `<stem>{suffix}_params.json`.
    #[arg(long, default_value = "out")]
    out_dir: PathBuf,

    /// Domain document profile: `phone-photo`, `archival-manuscript`,
    /// `thermal-receipt`, `office-scan`, `photocopy-xerox`, `book-gutter-bend`,
    /// `sheet-music`, `archival-flatbed-scan`, `library-overhead`, or
    /// `camera-only` (alias: `real-scan-phone-photo`). Explicit CLI flags
    /// override profile defaults.
    #[arg(long)]
    profile: Option<String>,

    /// Multi-profile capture distribution sampled deterministically per file seed:
    /// `single` (default), `variance_v4`, or `variance_v5` (includes
    /// `sheet-music`, `phone-photo`, `archival-flatbed-scan`, `library-overhead`,
    /// `book-gutter-bend`, `photocopy-xerox`, `office-scan`, `archival-manuscript`).
    #[arg(long, conflicts_with = "profile")]
    profile_mix: Option<String>,

    /// Pipeline preset: `full` or `reduced`.
    #[arg(long)]
    preset: Option<String>,

    /// Master seed. Each input derives an order-independent per-file seed from
    /// `(seed, "photo-degrade", stem)`.
    #[arg(long, default_value_t = 0)]
    seed: u64,

    /// Global effect strength in `[0, 1]`. Scales every effect (default: 0.5, or profile default).
    #[arg(long)]
    strength: Option<f32>,

    /// JPEG quality override (`1..=100`). If omitted, sampled per image (or profile default).
    #[arg(long)]
    jpeg_quality: Option<u8>,

    /// Downscale inputs wider than this to this width (aspect kept, `0` = keep native).
    #[arg(long, default_value_t = 2480)]
    max_width: u32,

    /// Degrade at model-training resolution: downscale post-maxwidth input to
    /// this width before any degrade stage and rescale absolute-pixel stats by
    /// `k = train_width / src_width`. `0` = off (full-res path).
    #[arg(long, default_value_t = 0)]
    train_width: u32,

    /// Random output downscale per image, sampled uniformly in `[scale-min, 1.0]`
    /// (`1.0` = keep; default: 0.5, or profile default).
    #[arg(long)]
    scale_min: Option<f32>,

    /// Filename suffix for degraded images (before the extension).
    #[arg(long, default_value = "_degraded")]
    suffix: String,

    /// Output image format: `png` (lossless) or `jpeg`.
    #[arg(long, default_value = "png")]
    format: String,

    /// Require the WGPU GPU backend (fail if no usable GPU adapter is found).
    #[arg(long, default_value_t = false, conflicts_with = "cpu")]
    gpu: bool,

    /// Force the CPU backend for all stages (disables auto GPU acceleration).
    #[arg(long, default_value_t = false)]
    cpu: bool,

    /// Skip the fine paper-grain stage.
    #[arg(long, default_value_t = false)]
    skip_grain: bool,

    /// Skip the non-linear page-bend stage (enables exact projective/affine
    /// bounding-box reprojection via `reproject`).
    #[arg(long, default_value_t = false)]
    skip_bend: bool,

    /// Skip chromatic aberration (stream-preserving).
    #[arg(long, default_value_t = false)]
    skip_chromatic: bool,

    /// Skip the sensor-noise stage.
    #[arg(long, default_value_t = false)]
    skip_noise: bool,

    /// Coarsen ink degradation: keep dropout + broken strokes, skip smooth fade/toner/ghost field.
    #[arg(long, default_value_t = false)]
    coarsen_ink: bool,

    /// Coarsen paper aging: keep foxing spots + fibers, skip full-frame tint/mottle/water loop.
    #[arg(long, default_value_t = false)]
    coarsen_aging: bool,

    /// Reduced pipeline preset (`--skip-grain --skip-chromatic --skip-noise --coarsen-ink --coarsen-aging`).
    #[arg(long, default_value_t = false)]
    reduced: bool,

    /// Precomputed fast path: seeded tiled Gaussian banks + precomputed lighting field.
    #[arg(long, default_value_t = false)]
    fast_banks: bool,

    /// Export multi-task ground-truth masks alongside each degraded image
    /// (`uv_flow`, `illumination`, `clean_ink`, `artifacts`).
    #[arg(long, default_value_t = false)]
    export_masks: bool,

    /// Format for exported floating-point masks: `npy-png` (default) or `png16`.
    #[arg(long, default_value = "npy-png")]
    mask_format: String,

    /// Enable all 7 VARIANCE.md v3 §4.3 real-world capture artifacts + WhatsApp JPEG tail
    /// at their bounded target midpoints.
    #[arg(long, default_value_t = false)]
    variance_v3: bool,

    /// Explicit WhatsApp/messaging JPEG tail (`q ∈ [40, 70]`) probability (clamped to `<= 0.05`).
    #[arg(long)]
    whatsapp_jpeg_prob: Option<f32>,

    /// Oblique stand keystone (`>12°`) + screen moiré probability (`0.0..=1.0`, §4.3 cap `0.05`).
    #[arg(long)]
    oblique_keystone_prob: Option<f32>,

    /// Mobile scanner-app adaptive thresholding probability (`0.0..=1.0`, §4.3 cap `0.08`).
    #[arg(long)]
    mobile_scanner_prob: Option<f32>,

    /// Archival PDF-scan JBIG2/DjVu/MRC 1-bit + 1-px dropout probability (`0.0..=1.0`, §4.3 cap `0.08`).
    #[arg(long)]
    archival_pdf_prob: Option<f32>,

    /// Fluorescent / LED PWM horizontal banding probability (`0.0..=1.0`, §4.3 cap `0.04`).
    #[arg(long)]
    pwm_banding_prob: Option<f32>,

    /// Uncropped low page-fill framing (`55–80%` fill) probability (`0.0..=1.0`, §4.3 cap `0.08`).
    #[arg(long)]
    low_page_fill_prob: Option<f32>,

    /// Digital viewer / app screenshot UI chrome probability (`0.0..=1.0`, §4.3 cap `0.05`).
    #[arg(long)]
    viewer_ui_prob: Option<f32>,

    /// Opposite-page sliver (`<=8%`) + spiral binding + library stamp probability (`0.0..=1.0`, §4.3 cap `0.12`).
    #[arg(long)]
    binding_sliver_prob: Option<f32>,
}

/// Deterministic order-independent `(seed, stage, key)` SplitMix64 stream seed.
fn stream_seed(master: u64, stage: &str, key: &str) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    let mix_bytes = |h: &mut u64, bytes: &[u8]| {
        for &b in bytes {
            *h ^= b as u64;
            *h = h.wrapping_mul(0x100000001b3);
        }
        *h ^= 0xff;
        *h = h.wrapping_mul(0x100000001b3);
    };
    mix_bytes(&mut h, &master.to_le_bytes());
    mix_bytes(&mut h, stage.as_bytes());
    mix_bytes(&mut h, key.as_bytes());
    let mut z = h.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// CLI-level profile mix supporting upstream `ProfileMix` variants plus
/// `variance_v5` (adds `ArchivalFlatbedScan` and `LibraryOverhead`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
enum CliProfileMix {
    #[default]
    Single,
    VarianceV4,
    VarianceV5,
}

impl CliProfileMix {
    fn from_str_name(name: &str) -> Option<Self> {
        match name.trim().to_ascii_lowercase().as_str() {
            "single" | "none" | "fixed" => Some(CliProfileMix::Single),
            "variance_v4" | "variance-v4" | "variancev4" | "v4" => Some(CliProfileMix::VarianceV4),
            "variance_v5" | "variance-v5" | "variancev5" | "v5" => Some(CliProfileMix::VarianceV5),
            _ => None,
        }
    }

    fn as_str(&self) -> &'static str {
        match self {
            CliProfileMix::Single => "single",
            CliProfileMix::VarianceV4 => "variance_v4",
            CliProfileMix::VarianceV5 => "variance_v5",
        }
    }

    fn sample_v5_profile(file_seed: u64) -> DocumentProfile {
        let h = stream_seed(file_seed, "profile-mix", "variance_v5");
        let r = ((h >> 40) as f32) / ((1u32 << 24) as f32);
        if r < 0.35 {
            DocumentProfile::SheetMusic
        } else if r < 0.50 {
            DocumentProfile::PhonePhoto
        } else if r < 0.62 {
            DocumentProfile::ArchivalFlatbedScan
        } else if r < 0.72 {
            DocumentProfile::LibraryOverhead
        } else if r < 0.82 {
            DocumentProfile::BookGutterBend
        } else if r < 0.90 {
            DocumentProfile::PhotocopyXerox
        } else if r < 0.95 {
            DocumentProfile::OfficeScan
        } else {
            DocumentProfile::ArchivalManuscript
        }
    }

    fn apply_for_seed(&self, cfg: &mut DegradeConfig, file_seed: u64) -> Option<DocumentProfile> {
        match self {
            CliProfileMix::Single => None,
            CliProfileMix::VarianceV4 => ProfileMix::VarianceV4.apply_for_seed(cfg, file_seed),
            CliProfileMix::VarianceV5 => {
                let profile = Self::sample_v5_profile(file_seed);
                profile.apply_to_config(cfg);
                cfg.realism.pencil_prob_cap = Some(0.12);
                cfg.realism.highlighter_prob_cap = Some(0.10);
                if cfg.realism.min_base_jpeg_quality.is_none() {
                    cfg.realism.min_base_jpeg_quality = Some(75);
                }
                cfg.realism.whatsapp_jpeg_tail_prob = 0.04;
                cfg.realism.binding_sliver_stamp_prob =
                    doc_photo_degrade::variance_v3::TARGET_BINDING_SLIVER_STAMP;
                cfg.realism.mobile_scanner_prob =
                    doc_photo_degrade::variance_v3::TARGET_MOBILE_SCANNER;
                cfg.realism.archival_pdf_jbig2_prob =
                    doc_photo_degrade::variance_v3::TARGET_ARCHIVAL_PDF_JBIG2;
                cfg.realism.pwm_banding_prob = doc_photo_degrade::variance_v3::TARGET_PWM_BANDING;
                cfg.realism.spiral_prob = if matches!(
                    profile,
                    DocumentProfile::BookGutterBend | DocumentProfile::LibraryOverhead
                ) {
                    0.0
                } else {
                    0.22
                };
                if !cfg.realism.flat_geometry
                    && !matches!(profile, DocumentProfile::LibraryOverhead)
                {
                    cfg.realism.oblique_keystone_prob = 0.12;
                    cfg.realism.screen_moire_prob = 0.03;
                    cfg.realism.max_rotation_deg = 15.0;
                }
                Some(profile)
            }
        }
    }
}

/// Apply all explicit CLI flag overrides onto `cfg` (idempotent, so it can be
/// called both on `base_cfg` and again after `profile_mix.apply_for_seed`).
fn apply_cli_overrides(cfg: &mut DegradeConfig, args: &Args) -> Result<(), String> {
    if let Some(ref preset_name) = args.preset {
        let preset = match preset_name.trim().to_ascii_lowercase().as_str() {
            "full" => Preset::Full,
            "reduced" => Preset::Reduced,
            other => return Err(format!("--preset must be full|reduced, got `{other}`")),
        };
        let fb = cfg.toggles.fast_banks;
        *cfg = cfg.clone().with_preset(preset);
        cfg.toggles.fast_banks = fb;
    }

    if let Some(s) = args.strength {
        cfg.strength = s.clamp(0.0, 1.0);
    }
    if let Some(sm) = args.scale_min {
        cfg.scale_min = sm;
    }
    if let Some(q) = args.jpeg_quality {
        cfg.jpeg_quality = Some(q);
    }
    if args.reduced {
        let fb = cfg.toggles.fast_banks;
        cfg.toggles = StageToggles::reduced();
        cfg.toggles.fast_banks = fb;
    }
    cfg.toggles.skip_grain |= args.skip_grain;
    cfg.toggles.skip_bend |= args.skip_bend;
    cfg.toggles.skip_chromatic |= args.skip_chromatic;
    cfg.toggles.skip_noise |= args.skip_noise;
    cfg.toggles.coarsen_ink |= args.coarsen_ink;
    cfg.toggles.coarsen_aging |= args.coarsen_aging;
    if args.fast_banks {
        cfg.toggles.fast_banks = true;
    }
    if args.export_masks {
        cfg.masks = MaskRequest::all();
    }
    if args.variance_v3 {
        cfg.realism.enable_variance_v3();
    }
    if let Some(p) = args.whatsapp_jpeg_prob {
        cfg.realism.whatsapp_jpeg_tail_prob =
            p.clamp(0.0, doc_photo_degrade::variance_v3::CAP_WHATSAPP_JPEG_TAIL);
    }
    if let Some(p) = args.oblique_keystone_prob {
        cfg.realism.oblique_keystone_moire_prob = p;
    }
    if let Some(p) = args.mobile_scanner_prob {
        cfg.realism.mobile_scanner_prob = p;
    }
    if let Some(p) = args.archival_pdf_prob {
        cfg.realism.archival_pdf_jbig2_prob = p;
    }
    if let Some(p) = args.pwm_banding_prob {
        cfg.realism.pwm_banding_prob = p;
    }
    if let Some(p) = args.low_page_fill_prob {
        cfg.realism.low_page_fill_prob = p;
    }
    if let Some(p) = args.viewer_ui_prob {
        cfg.realism.viewer_ui_chrome_prob = p;
    }
    if let Some(p) = args.binding_sliver_prob {
        cfg.realism.binding_sliver_stamp_prob = p;
    }
    Ok(())
}

fn main() {
    let args = Args::parse();
    if let Err(e) = run(&args) {
        eprintln!("photo-degrade: error: {e}");
        std::process::exit(1);
    }
}

fn validate_suffix(suffix: &str) -> Result<(), String> {
    if suffix.contains('/') || suffix.contains('\\') || suffix.contains("..") {
        return Err(format!(
            "--suffix must not contain '/', '\\', or '..' (got `{suffix}`)"
        ));
    }
    if !suffix.is_empty() {
        let mut comps = std::path::Path::new(suffix).components();
        match (comps.next(), comps.next()) {
            (Some(std::path::Component::Normal(_)), None) => {}
            _ => {
                return Err(format!(
                    "--suffix must be a single normal filename component (got `{suffix}`)"
                ));
            }
        }
    }
    Ok(())
}

fn run(args: &Args) -> Result<(), String> {
    validate_suffix(&args.suffix)?;
    let fmt = match args.format.to_ascii_lowercase().as_str() {
        "png" => OutputFormat::Png,
        "jpeg" | "jpg" => OutputFormat::Jpeg,
        other => return Err(format!("--format must be png|jpeg, got `{other}`")),
    };
    let ext = match fmt {
        OutputFormat::Jpeg => "jpg",
        OutputFormat::Png => "png",
    };

    let mut base_cfg = DegradeConfig {
        seed: args.seed,
        max_width: args.max_width,
        train_width: args.train_width,
        ..DegradeConfig::default()
    };

    let selected_profile = if let Some(ref name) = args.profile {
        let p = DocumentProfile::from_str_name(name).ok_or_else(|| {
            let valid = DocumentProfile::ALL
                .iter()
                .map(|p| p.as_str())
                .collect::<Vec<_>>()
                .join(", ");
            format!("--profile must be one of [{valid}], got `{name}`")
        })?;
        p.apply_to_config(&mut base_cfg);
        Some(p)
    } else {
        None
    };

    let profile_mix = if let Some(ref mix_name) = args.profile_mix {
        CliProfileMix::from_str_name(mix_name).ok_or_else(|| {
            format!("--profile-mix must be single|variance_v4|variance_v5, got `{mix_name}`")
        })?
    } else {
        CliProfileMix::Single
    };

    let mask_fmt = MaskFormat::from_str_name(&args.mask_format).ok_or_else(|| {
        format!(
            "--mask-format must be npy-png|png16, got `{}`",
            args.mask_format
        )
    })?;
    apply_cli_overrides(&mut base_cfg, args)?;
    base_cfg.validate()?;

    if args.stdin_worker {
        let gpu = init_gpu(args)?;
        let stdin = std::io::stdin();
        let stdout = std::io::stdout();
        return run_stdin_worker(
            args,
            &base_cfg,
            profile_mix,
            fmt,
            gpu.as_ref(),
            stdin.lock(),
            stdout.lock(),
        );
    }

    let input_path = args
        .input
        .as_ref()
        .ok_or_else(|| "--input is required unless --stdin-worker is set".to_string())?;
    let inputs = collect_inputs(input_path)?;
    if inputs.is_empty() {
        return Err(format!(
            "no PNG/JPEG files found at {}",
            input_path.display()
        ));
    }
    let mut work: Vec<(PathBuf, String)> = Vec::with_capacity(inputs.len());
    let mut seen_stems: std::collections::HashMap<String, PathBuf> =
        std::collections::HashMap::with_capacity(inputs.len());
    for path in inputs {
        let stem = path
            .file_stem()
            .and_then(|s| s.to_str())
            .ok_or_else(|| format!("bad file name: {}", path.display()))?
            .to_string();
        if let Some(prev) = seen_stems.insert(stem.clone(), path.clone()) {
            return Err(format!(
                "duplicate input stem `{stem}`: {} and {}",
                prev.display(),
                path.display()
            ));
        }
        work.push((path, stem));
    }
    std::fs::create_dir_all(&args.out_dir)
        .map_err(|e| format!("cannot create {}: {e}", args.out_dir.display()))?;

    let gpu = init_gpu(args)?;

    if let Some(p) = selected_profile {
        println!("document profile: {}", p.as_str());
    }
    if profile_mix != CliProfileMix::Single {
        println!("profile mix: {}", profile_mix.as_str());
    }
    if base_cfg.toggles.preset_name() != "full" {
        println!("pipeline preset: {}", base_cfg.toggles.preset_name());
    }

    let n_threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4)
        .max(1)
        .min(work.len().max(1));
    let chunk_size = work.len().div_ceil(n_threads);
    let stop = std::sync::atomic::AtomicBool::new(false);
    let first_err = std::sync::Mutex::new(None::<String>);
    let print_lock = std::sync::Mutex::new(());
    let (stop_r, err_r, pl_r) = (&stop, &first_err, &print_lock);
    let base_cfg_r = &base_cfg;
    let gpu_r = gpu.as_ref();

    std::thread::scope(|scope| {
        for chunk in work.chunks(chunk_size) {
            scope.spawn(move || {
                for (path, stem) in chunk {
                    if stop_r.load(std::sync::atomic::Ordering::Relaxed) {
                        break;
                    }
                    let file_seed = stream_seed(args.seed, "photo-degrade", stem);
                    let mut cfg = base_cfg_r.clone();
                    cfg.seed = file_seed;
                    if profile_mix != CliProfileMix::Single {
                        profile_mix.apply_for_seed(&mut cfg, file_seed);
                        if let Err(e) = apply_cli_overrides(&mut cfg, args) {
                            stop_r.store(true, std::sync::atomic::Ordering::Relaxed);
                            *err_r.lock().unwrap() = Some(e);
                            break;
                        }
                    }

                    match degrade_file_gpu(path, &cfg, gpu_r) {
                        Ok(mut out) => {
                            let img_name = format!("{stem}{}.{ext}", args.suffix);
                            let json_name = format!("{stem}{}_params.json", args.suffix);
                            let img_path = args.out_dir.join(&img_name);
                            let json_path = args.out_dir.join(&json_name);

                            let write_res = match fmt {
                                OutputFormat::Jpeg => {
                                    match encode_jpeg(&out.image, out.params.jpeg_quality) {
                                        Ok(buf) => write_artifact(&img_path, |p| {
                                            std::fs::write(p, &buf).map_err(|e| {
                                                format!("cannot write {}: {e}", p.display())
                                            })
                                        })
                                        .map(|()| "zune"),
                                        Err(e) => Err(e),
                                    }
                                }
                                OutputFormat::Png => write_artifact(&img_path, |p| {
                                    out.image
                                        .save_with_format(p, ImageFormat::Png)
                                        .map_err(|e| format!("cannot write {}: {e}", p.display()))
                                })
                                .map(|()| "image"),
                            };

                            match write_res {
                                Ok(tag) => out.params.codec = tag.to_string(),
                                Err(e) => {
                                    stop_r.store(true, std::sync::atomic::Ordering::Relaxed);
                                    *err_r.lock().unwrap() = Some(e);
                                    break;
                                }
                            }
                            out.params.output = img_name;
                            let json = match serde_json::to_string_pretty(&out.params)
                                .map_err(|e| format!("cannot serialize params: {e}"))
                            {
                                Ok(j) => j,
                                Err(e) => {
                                    stop_r.store(true, std::sync::atomic::Ordering::Relaxed);
                                    *err_r.lock().unwrap() = Some(e);
                                    break;
                                }
                            };
                            if let Err(e) = write_artifact(&json_path, |p| {
                                std::fs::write(p, json.clone() + "\n")
                                    .map_err(|e| format!("cannot write {}: {e}", p.display()))
                            }) {
                                stop_r.store(true, std::sync::atomic::Ordering::Relaxed);
                                *err_r.lock().unwrap() = Some(e);
                                break;
                            }
                            let mask_paths = if let Some(ref masks) = out.masks {
                                let prefix = format!("{stem}{}", args.suffix);
                                match masks.write_to_dir(&args.out_dir, &prefix, mask_fmt) {
                                    Ok(paths) => paths,
                                    Err(e) => {
                                        stop_r.store(true, std::sync::atomic::Ordering::Relaxed);
                                        *err_r.lock().unwrap() = Some(e);
                                        break;
                                    }
                                }
                            } else {
                                Vec::new()
                            };
                            let _guard = pl_r.lock().unwrap();
                            println!("{} -> {}", path.display(), img_path.display());
                            println!("  params -> {}", json_path.display());
                            for mp in mask_paths {
                                println!("  mask   -> {}", mp.display());
                            }
                        }
                        Err(e) => {
                            stop_r.store(true, std::sync::atomic::Ordering::Relaxed);
                            *err_r.lock().unwrap() = Some(format!("{}: {e}", path.display()));
                            break;
                        }
                    }
                }
            });
        }
    });

    if let Some(e) = err_r.lock().unwrap().take() {
        return Err(e);
    }
    Ok(())
}

fn parse_output_format(name: &str) -> Result<OutputFormat, String> {
    match name.trim().to_ascii_lowercase().as_str() {
        "png" => Ok(OutputFormat::Png),
        "jpeg" | "jpg" => Ok(OutputFormat::Jpeg),
        other => Err(format!("format must be png|jpeg, got `{other}`")),
    }
}

fn process_worker_line(
    line: &str,
    args: &Args,
    base_cfg: &DegradeConfig,
    profile_mix: CliProfileMix,
    default_fmt: OutputFormat,
    gpu: Option<&Gpu>,
) -> serde_json::Value {
    let t0 = std::time::Instant::now();
    let val: serde_json::Value = match serde_json::from_str(line) {
        Ok(v) => v,
        Err(e) => return serde_json::json!({ "ok": false, "err": format!("invalid json: {e}") }),
    };
    let in_str = match val.get("in").and_then(|v| v.as_str()) {
        Some(s) if !s.is_empty() => s,
        _ => return serde_json::json!({ "ok": false, "err": "missing or empty \"in\" field" }),
    };
    let out_str = match val.get("out").and_then(|v| v.as_str()) {
        Some(s) if !s.is_empty() => s,
        _ => return serde_json::json!({ "ok": false, "err": "missing or empty \"out\" field" }),
    };

    let fmt = match val.get("format").and_then(|v| v.as_str()) {
        Some(f) => match parse_output_format(f) {
            Ok(parsed) => parsed,
            Err(e) => return serde_json::json!({ "ok": false, "err": e }),
        },
        None => default_fmt,
    };

    let in_path = PathBuf::from(in_str);
    let out_path = PathBuf::from(out_str);
    let stem = in_path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("page");

    let file_seed = match val.get("seed").and_then(|v| v.as_u64()) {
        Some(s) => s,
        None => stream_seed(args.seed, "photo-degrade", stem),
    };

    let mut cfg = base_cfg.clone();
    cfg.seed = file_seed;
    let req_profile_name = val.get("profile").and_then(|v| v.as_str());
    let req_mix_name = val.get("profile_mix").and_then(|v| v.as_str());
    if let Some(pname) = req_profile_name {
        let p = match DocumentProfile::from_str_name(pname) {
            Some(parsed) => parsed,
            None => {
                return serde_json::json!({
                    "ok": false,
                    "err": format!("unknown profile `{pname}`")
                });
            }
        };
        p.apply_to_config(&mut cfg);
        if let Err(e) = apply_cli_overrides(&mut cfg, args) {
            return serde_json::json!({ "ok": false, "err": e });
        }
    } else if let Some(mname) = req_mix_name {
        let pm = match CliProfileMix::from_str_name(mname) {
            Some(parsed) => parsed,
            None => {
                return serde_json::json!({
                    "ok": false,
                    "err": format!("unknown profile_mix `{mname}`")
                });
            }
        };
        if pm != CliProfileMix::Single {
            pm.apply_for_seed(&mut cfg, file_seed);
            if let Err(e) = apply_cli_overrides(&mut cfg, args) {
                return serde_json::json!({ "ok": false, "err": e });
            }
        }
    } else if profile_mix != CliProfileMix::Single {
        profile_mix.apply_for_seed(&mut cfg, file_seed);
        if let Err(e) = apply_cli_overrides(&mut cfg, args) {
            return serde_json::json!({ "ok": false, "err": e });
        }
    }
    if let Some(fb) = val.get("fast_banks").and_then(|v| v.as_bool()) {
        cfg.toggles.fast_banks = fb;
    }
    if val.get("reduced").and_then(|v| v.as_bool()) == Some(true) {
        let fb = cfg.toggles.fast_banks;
        cfg.toggles = StageToggles::reduced();
        cfg.toggles.fast_banks = fb;
    }
    if let Some(mw) = val.get("max_width").and_then(|v| v.as_u64()) {
        cfg.max_width = mw as u32;
    }
    if let Some(st) = val.get("strength").and_then(|v| v.as_f64()) {
        cfg.strength = (st as f32).clamp(0.0, 1.0);
    }

    if let Some(parent) = out_path.parent() {
        if !parent.as_os_str().is_empty() {
            if let Err(e) = std::fs::create_dir_all(parent) {
                return serde_json::json!({
                    "ok": false,
                    "err": format!("cannot create {}: {e}", parent.display())
                });
            }
        }
    }

    let out = match degrade_file_gpu(&in_path, &cfg, gpu) {
        Ok(o) => o,
        Err(e) => {
            return serde_json::json!({
                "ok": false,
                "err": format!("{}: {e}", in_path.display())
            });
        }
    };

    let write_res = match fmt {
        OutputFormat::Jpeg => match encode_jpeg(&out.image, out.params.jpeg_quality) {
            Ok(buf) => write_artifact(&out_path, |p| {
                std::fs::write(p, &buf).map_err(|e| format!("cannot write {}: {e}", p.display()))
            }),
            Err(e) => Err(e),
        },
        OutputFormat::Png => write_artifact(&out_path, |p| {
            out.image
                .save_with_format(p, ImageFormat::Png)
                .map_err(|e| format!("cannot write {}: {e}", p.display()))
        }),
    };

    if let Err(e) = write_res {
        return serde_json::json!({ "ok": false, "err": e });
    }

    let ms = t0.elapsed().as_millis() as u64;
    serde_json::json!({
        "ok": true,
        "out": out_str,
        "ms": ms
    })
}

fn run_stdin_worker<R: BufRead, W: Write>(
    args: &Args,
    base_cfg: &DegradeConfig,
    profile_mix: CliProfileMix,
    default_fmt: OutputFormat,
    gpu: Option<&Gpu>,
    reader: R,
    mut writer: W,
) -> Result<(), String> {
    for line_res in reader.lines() {
        let line = line_res.map_err(|e| format!("stdin read error: {e}"))?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let resp = process_worker_line(trimmed, args, base_cfg, profile_mix, default_fmt, gpu);
        let serialized = serde_json::to_string(&resp)
            .map_err(|e| format!("cannot serialize worker response: {e}"))?;
        writeln!(writer, "{serialized}").map_err(|e| format!("stdout write error: {e}"))?;
        writer
            .flush()
            .map_err(|e| format!("stdout flush error: {e}"))?;
    }
    Ok(())
}

fn init_gpu(args: &Args) -> Result<Option<Gpu>, String> {
    if args.cpu {
        return Ok(None);
    }
    match Gpu::new() {
        Ok(g) => {
            if !args.stdin_worker {
                println!("GPU backend enabled");
            }
            // Warm up pipelines once so steady-state timing is clean.
            let tiny = RgbImage::from_pixel(32, 32, Rgb([250, 248, 242]));
            let mut warm_cfg = DegradeConfig::default();
            warm_cfg.seed = 1;
            warm_cfg.strength = 0.5;
            warm_cfg.scale_min = 0.9;
            let _ = degrade_image_gpu(tiny, &warm_cfg, Some(&g));
            Ok(Some(g))
        }
        Err(e) if args.gpu => Err(format!("--gpu: {e}")),
        Err(_) => Ok(None),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cli_parses_all_supported_flags() {
        let args = Args::try_parse_from([
            "photo-degrade",
            "--input",
            "in.png",
            "--out-dir",
            "out_dir",
            "--format",
            "jpeg",
            "--seed",
            "42",
            "--strength",
            "0.6",
            "--max-width",
            "2048",
            "--train-width",
            "1024",
            "--scale-min",
            "0.75",
            "--preset",
            "reduced",
            "--reduced",
            "--fast-banks",
            "--cpu",
            "--skip-bend",
            "--profile",
            "sheet-music",
            "--suffix",
            "_d0",
            "--export-masks",
            "--variance-v3",
            "--whatsapp-jpeg-prob",
            "0.05",
            "--oblique-keystone-prob",
            "0.04",
            "--mobile-scanner-prob",
            "0.06",
            "--archival-pdf-prob",
            "0.06",
            "--pwm-banding-prob",
            "0.03",
            "--low-page-fill-prob",
            "0.06",
            "--viewer-ui-prob",
            "0.03",
            "--binding-sliver-prob",
            "0.10",
        ])
        .expect("CLI flags should parse");

        assert_eq!(args.seed, 42);
        assert_eq!(args.format, "jpeg");
        assert_eq!(args.max_width, 2048);
        assert_eq!(args.train_width, 1024);
        assert_eq!(args.suffix, "_d0");
        assert!(args.cpu);
        assert!(args.reduced);
        assert!(args.fast_banks);
        assert!(args.skip_bend);
        assert!(args.export_masks);
        assert!(args.variance_v3);
        assert_eq!(args.whatsapp_jpeg_prob, Some(0.05));
    }

    #[test]
    fn facade_cpu_run_is_deterministic() {
        let tmp = std::env::temp_dir().join(format!(
            "photo-degrade-facade-test-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();

        let in_path = tmp.join("clean.png");
        let mut img = RgbImage::from_pixel(64, 64, Rgb([250, 248, 242]));
        for x in 8..56 {
            img.put_pixel(x, 32, Rgb([20, 20, 20]));
        }
        img.save(&in_path).unwrap();

        let out_a = tmp.join("out_a");
        let out_b = tmp.join("out_b");
        for out_dir in [&out_a, &out_b] {
            let args = Args::try_parse_from([
                "photo-degrade",
                "--input",
                in_path.to_str().unwrap(),
                "--out-dir",
                out_dir.to_str().unwrap(),
                "--format",
                "jpeg",
                "--seed",
                "7",
                "--cpu",
                "--profile",
                "sheet-music",
                "--suffix",
                "_d0",
            ])
            .unwrap();
            run(&args).expect("run should succeed");
        }

        let bytes_a = std::fs::read(out_a.join("clean_d0.jpg")).unwrap();
        let bytes_b = std::fs::read(out_b.join("clean_d0.jpg")).unwrap();
        assert_eq!(bytes_a, bytes_b, "CPU runs must be bit-identical");
        assert!(out_a.join("clean_d0_params.json").exists());

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn cli_profile_mix_variance_v4_records_capture_profile_and_binding_mode() {
        let tmp = std::env::temp_dir().join(format!(
            "photo_degrade_cli_v4_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();

        let in_path = tmp.join("clean.png");
        let mut img = RgbImage::from_pixel(64, 64, Rgb([250, 248, 242]));
        for x in 8..56 {
            img.put_pixel(x, 32, Rgb([20, 20, 20]));
        }
        img.save(&in_path).unwrap();

        let out_dir = tmp.join("out_v4");
        let args = Args::try_parse_from([
            "photo-degrade",
            "--input",
            in_path.to_str().unwrap(),
            "--out-dir",
            out_dir.to_str().unwrap(),
            "--format",
            "jpeg",
            "--seed",
            "42",
            "--cpu",
            "--profile-mix",
            "variance_v4",
            "--suffix",
            "_v4",
        ])
        .unwrap();
        run(&args).expect("run with --profile-mix variance_v4 should succeed");

        let params_text =
            std::fs::read_to_string(out_dir.join("clean_v4_params.json")).unwrap();
        let params: serde_json::Value = serde_json::from_str(&params_text).unwrap();
        assert!(
            params.get("capture_profile").and_then(|v| v.as_str()).is_some(),
            "params JSON must record capture_profile: {params_text}"
        );
        assert!(
            params.get("binding_mode").and_then(|v| v.as_str()).is_some(),
            "params JSON must record binding_mode: {params_text}"
        );

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn profile_and_profile_mix_conflict() {
        let res = Args::try_parse_from([
            "photo-degrade",
            "--input",
            "in.png",
            "--profile",
            "sheet-music",
            "--profile-mix",
            "variance_v4",
        ]);
        assert!(res.is_err(), "--profile and --profile-mix must conflict");
    }

    #[test]
    fn duplicate_input_stems_are_rejected() {
        let tmp = std::env::temp_dir().join(format!(
            "photo-degrade-dup-stem-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();
        let img = RgbImage::from_pixel(32, 32, Rgb([250, 248, 242]));
        img.save(tmp.join("dup.png")).unwrap();
        let jpg_bytes = encode_jpeg(&img, 85).unwrap();
        std::fs::write(tmp.join("dup.jpg"), jpg_bytes).unwrap();
        let args = Args::try_parse_from([
            "photo-degrade",
            "--input",
            tmp.to_str().unwrap(),
            "--out-dir",
            tmp.join("out").to_str().unwrap(),
            "--cpu",
        ])
        .unwrap();
        let err = run(&args).unwrap_err();
        assert!(err.contains("duplicate input stem"), "unexpected err: {err}");
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn validate_suffix_rejects_traversal_and_separators() {
        assert!(validate_suffix("_degraded").is_ok());
        assert!(validate_suffix("").is_ok());
        for bad in ["../evil", "a/b", "a\\b", "..", ".", "foo..bar"] {
            assert!(validate_suffix(bad).is_err(), "suffix `{bad}` must be rejected");
        }
    }

    #[test]
    fn stdin_worker_processes_ndjson_deterministically_and_recovers_from_errors() {
        let tmp = std::env::temp_dir().join(format!(
            "photo-degrade-stdin-worker-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();

        let in_path = tmp.join("clean.png");
        let mut img = RgbImage::from_pixel(96, 128, Rgb([250, 248, 242]));
        for y in (16..112).step_by(8) {
            for x in 16..80 {
                img.put_pixel(x, y, Rgb([20, 20, 20]));
            }
        }
        img.save(&in_path).unwrap();

        let out_a = tmp.join("sub").join("a.jpg");
        let out_b = tmp.join("sub").join("b.jpg");
        let out_c = tmp.join("sub").join("c.jpg");
        let missing = tmp.join("does_not_exist.png");

        let args = Args::try_parse_from([
            "photo-degrade",
            "--stdin-worker",
            "--cpu",
            "--format",
            "jpeg",
            "--max-width",
            "1536",
            "--profile",
            "sheet-music",
        ])
        .expect("--stdin-worker should parse without --input");
        assert!(args.stdin_worker);
        assert!(args.input.is_none());

        let mut base_cfg = DegradeConfig {
            seed: args.seed,
            max_width: args.max_width,
            train_width: args.train_width,
            ..DegradeConfig::default()
        };
        DocumentProfile::SheetMusic.apply_to_config(&mut base_cfg);
        apply_cli_overrides(&mut base_cfg, &args).unwrap();

        let reqs = [
            serde_json::json!({
                "in": in_path.to_str().unwrap(),
                "out": out_a.to_str().unwrap(),
                "seed": 123456u64,
                "max_width": 96u32,
                "format": "jpeg"
            })
            .to_string(),
            "{not valid json".to_string(),
            serde_json::json!({
                "in": missing.to_str().unwrap(),
                "out": out_c.to_str().unwrap(),
                "seed": 7u64
            })
            .to_string(),
            serde_json::json!({
                "in": in_path.to_str().unwrap(),
                "out": out_b.to_str().unwrap(),
                "seed": 123456u64,
                "max_width": 96u32,
                "format": "jpeg"
            })
            .to_string(),
            serde_json::json!({
                "in": in_path.to_str().unwrap(),
                "out": out_c.to_str().unwrap()
            })
            .to_string(),
        ]
        .join("\n")
            + "\n\n";

        let mut out_buf = Vec::new();
        run_stdin_worker(
            &args,
            &base_cfg,
            CliProfileMix::Single,
            OutputFormat::Jpeg,
            None,
            std::io::Cursor::new(reqs.into_bytes()),
            &mut out_buf,
        )
        .expect("stdin worker should exit cleanly on EOF");

        let out_text = String::from_utf8(out_buf).unwrap();
        let lines: Vec<serde_json::Value> = out_text
            .lines()
            .map(|l| serde_json::from_str(l).expect("each line must be valid JSON"))
            .collect();
        assert_eq!(lines.len(), 5, "expected 5 responses: {out_text}");
        assert_eq!(lines[0]["ok"], true);
        assert!(lines[0]["ms"].as_u64().is_some());
        assert_eq!(lines[1]["ok"], false);
        assert!(lines[1]["err"].as_str().unwrap().contains("invalid json"));
        assert_eq!(lines[2]["ok"], false);
        assert_eq!(lines[3]["ok"], true);
        assert_eq!(lines[4]["ok"], true);

        let bytes_a = std::fs::read(&out_a).unwrap();
        let bytes_b = std::fs::read(&out_b).unwrap();
        assert_eq!(bytes_a, bytes_b, "same seed in stdin-worker must be bit-identical");
        assert!(out_c.exists());

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn cli_supports_new_v03_profiles_and_variance_v5_mix() {
        let tmp = std::env::temp_dir().join(format!(
            "photo_degrade_cli_v5_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();

        let in_path = tmp.join("clean.png");
        let mut img = RgbImage::from_pixel(64, 64, Rgb([250, 248, 242]));
        for x in 8..56 {
            img.put_pixel(x, 32, Rgb([20, 20, 20]));
        }
        img.save(&in_path).unwrap();

        for (prof, expected_canonical) in [
            ("archival-flatbed-scan", "archival-flatbed-scan"),
            ("library-overhead", "library-overhead"),
            ("camera-only", "camera-only"),
            ("real-scan-phone-photo", "camera-only"),
        ] {
            let out_dir = tmp.join(format!("out_{prof}"));
            let args = Args::try_parse_from([
                "photo-degrade",
                "--input",
                in_path.to_str().unwrap(),
                "--out-dir",
                out_dir.to_str().unwrap(),
                "--format",
                "jpeg",
                "--seed",
                "19",
                "--cpu",
                "--fast-banks",
                "--profile",
                prof,
                "--suffix",
                "_p",
            ])
            .unwrap();
            run(&args).unwrap_or_else(|e| panic!("profile `{prof}` failed: {e}"));
            let params_text =
                std::fs::read_to_string(out_dir.join("clean_p_params.json")).unwrap();
            let params: serde_json::Value = serde_json::from_str(&params_text).unwrap();
            assert_eq!(
                params.get("capture_profile").and_then(|v| v.as_str()),
                Some(expected_canonical),
                "unexpected capture_profile for `{prof}`: {params_text}"
            );
        }

        // Verify variance_v5 samples all 8 expected profiles deterministically.
        let mut seen = std::collections::HashSet::new();
        for seed in 0..500u64 {
            seen.insert(CliProfileMix::sample_v5_profile(seed).as_str());
        }
        for expected in [
            "sheet-music",
            "phone-photo",
            "archival-flatbed-scan",
            "library-overhead",
            "book-gutter-bend",
            "photocopy-xerox",
            "office-scan",
            "archival-manuscript",
        ] {
            assert!(
                seen.contains(expected),
                "variance_v5 missing profile `{expected}` in 500 seeds: {seen:?}"
            );
        }

        let out_v5 = tmp.join("out_v5");
        let args_v5 = Args::try_parse_from([
            "photo-degrade",
            "--input",
            in_path.to_str().unwrap(),
            "--out-dir",
            out_v5.to_str().unwrap(),
            "--format",
            "jpeg",
            "--seed",
            "42",
            "--cpu",
            "--profile-mix",
            "variance_v5",
            "--suffix",
            "_v5",
        ])
        .unwrap();
        run(&args_v5).expect("run with --profile-mix variance_v5 should succeed");
        assert!(out_v5.join("clean_v5.jpg").exists());

        // Verify stdin_worker honors per-request profile/reduced/strength/fast_banks.
        let out_cam = tmp.join("cam.jpg");
        let args_w = Args::try_parse_from(["photo-degrade", "--stdin-worker", "--cpu"]).unwrap();
        let base_cfg = DegradeConfig::default();
        let reqs = [
            serde_json::json!({
                "in": in_path.to_str().unwrap(),
                "out": out_cam.to_str().unwrap(),
                "seed": 77u64,
                "profile": "camera-only",
                "strength": 0.40,
                "fast_banks": true,
                "format": "jpeg"
            })
            .to_string(),
            serde_json::json!({
                "in": in_path.to_str().unwrap(),
                "out": out_cam.to_str().unwrap(),
                "seed": 77u64,
                "profile": "no-such-profile"
            })
            .to_string(),
        ]
        .join("\n")
            + "\n";
        let mut out_buf = Vec::new();
        run_stdin_worker(
            &args_w,
            &base_cfg,
            CliProfileMix::Single,
            OutputFormat::Jpeg,
            None,
            std::io::Cursor::new(reqs.into_bytes()),
            &mut out_buf,
        )
        .unwrap();
        let lines: Vec<serde_json::Value> = String::from_utf8(out_buf)
            .unwrap()
            .lines()
            .map(|l| serde_json::from_str(l).unwrap())
            .collect();
        assert_eq!(lines.len(), 2);
        assert_eq!(lines[0]["ok"], true);
        assert_eq!(lines[1]["ok"], false);
        assert!(out_cam.exists());

        let _ = std::fs::remove_dir_all(&tmp);
    }
}
