//! Dual-mode CLI for LPGZ:
//!   Mode A: `lpgz compress ...` / `lpgz decompress ...`
//!   Mode B: `zstd`-compatible drop-in flags (`-d`, `-o`, `-f`, `-c`, `-k`, `-q`, `-T#`, `-1..-19`, `--cpu-only`, `--gpu=...`, `-V`)

use std::env;
use std::fs::{self, File};
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::process;

use lpgz::container;
use lpgz::engine::{self, CompressOptions};
use lpgz::gpu::{backend_name, detect_backend, Backend};
use lpgz::model::Model;
use lpgz::DEFAULT_COMPRESSION_LEVEL;

const CLI_VERSION: &str = "1.5.6-lpgz";

fn print_usage() {
    eprintln!(
        "\
lpgz {CLI_VERSION} — AI-only lossless compressor (LPGZ + zstd-compatible CLI)

USAGE (Mode A — LPGZ subcommands):
  lpgz compress <input|dir> [-o <out.lp.gz>] [-m <model>] [-T#] [-1..-19] [--cpu-only] [--gpu=auto|metal|cuda|rocm|none] [-f] [-q]
  lpgz decompress <in.lp.gz> [-d <outdir>] [-m <model>] [-T#] [--cpu-only] [--gpu=auto|metal|cuda|rocm|none] [-q]

USAGE (Mode B — zstd drop-in flags):
  lpgz [-d|--decompress] [-o <out>] [-f|--force] [-c|--stdout] [-k|--keep]
       [-q|--quiet] [-T#|--threads=#] [-1..-19] [-m <model>]
       [--cpu-only] [--gpu=auto|metal|cuda|rocm|none] [-V|--version] [input]

  Reads from stdin and writes to stdout when [input] is omitted or '-'.
  Decompression auto-detects LPGZ containers vs LPZF raw frames."
    );
}

fn parse_backend(s: &str) -> Result<Backend, String> {
    match s.to_ascii_lowercase().as_str() {
        "auto" => Ok(Backend::Auto),
        "none" | "cpu" | "cpu-only" | "cpuonly" | "off" => Ok(Backend::CpuOnly),
        "metal" => Ok(Backend::Metal),
        "cuda" => Ok(Backend::Cuda),
        "rocm" | "hip" => Ok(Backend::Rocm),
        other => Err(format!(
            "unknown backend '{other}' (expected: auto, metal, cuda, rocm, none)"
        )),
    }
}

fn load_model(path: Option<&Path>) -> Result<ModelChoice, String> {
    if let Some(p) = path {
        return Ok(ModelChoice::Owned(Model::load_file(p)?));
    }
    if let Ok(env_path) = env::var("LPGZ_MODEL") {
        let trimmed = env_path.trim();
        if !trimmed.is_empty() {
            return Ok(ModelChoice::Owned(Model::load_file(Path::new(trimmed))?));
        }
    }
    Ok(ModelChoice::Embedded(Model::default_embedded()))
}

enum ModelChoice {
    Embedded(&'static Model),
    Owned(Model),
}

impl ModelChoice {
    fn as_ref(&self) -> &Model {
        match self {
            ModelChoice::Embedded(m) => m,
            ModelChoice::Owned(m) => m,
        }
    }
}

fn strip_compressed_ext(path: &Path) -> Option<PathBuf> {
    let s = path.to_string_lossy();
    for ext in &[".lp.gz", ".lpgz", ".zst", ".zstd"] {
        if let Some(stripped) = s.strip_suffix(ext) {
            if !stripped.is_empty() {
                return Some(PathBuf::from(stripped));
            }
        }
    }
    None
}

fn check_overwrite(path: &Path, force: bool) -> Result<(), String> {
    if !force && path.exists() {
        return Err(format!(
            "output '{}' already exists (use -f/--force to overwrite)",
            path.display()
        ));
    }
    Ok(())
}

fn read_prefix(path: &Path, n: usize) -> io::Result<Vec<u8>> {
    let mut f = File::open(path)?;
    let mut buf = vec![0u8; n];
    let read = f.read(&mut buf)?;
    buf.truncate(read);
    Ok(buf)
}

fn run_subcommand_compress(args: &[String]) -> Result<(), String> {
    let mut input: Option<PathBuf> = None;
    let mut output: Option<PathBuf> = None;
    let mut model_path: Option<PathBuf> = None;
    let mut opts = CompressOptions {
        level: DEFAULT_COMPRESSION_LEVEL,
        ..CompressOptions::default()
    };
    let mut force = false;
    let mut quiet = false;

    let mut i = 0;
    while i < args.len() {
        let a = &args[i];
        match a.as_str() {
            "-h" | "--help" => {
                print_usage();
                return Ok(());
            }
            "-o" | "--output" => {
                i += 1;
                let v = args.get(i).ok_or("missing argument for -o")?;
                output = Some(PathBuf::from(v));
            }
            "-m" | "--model" => {
                i += 1;
                let v = args.get(i).ok_or("missing argument for -m")?;
                model_path = Some(PathBuf::from(v));
            }
            "-f" | "--force" => force = true,
            "-q" | "--quiet" => quiet = true,
            "--neural-only" | "--no-hybrid" => opts.hybrid = false,
            "--cpu-only" => opts.backend = Backend::CpuOnly,
            "--gpu" => {
                i += 1;
                let v = args.get(i).ok_or("missing argument for --gpu")?;
                opts.backend = parse_backend(v)?;
            }
            "-T" | "--threads" => {
                i += 1;
                let v = args.get(i).ok_or("missing argument for -T")?;
                opts.threads = v
                    .parse::<usize>()
                    .map_err(|_| format!("invalid thread count '{v}'"))?;
            }
            _ if a.starts_with("--gpu=") => {
                opts.backend = parse_backend(&a[6..])?;
            }
            _ if a.starts_with("--threads=") => {
                opts.threads = a[10..]
                    .parse::<usize>()
                    .map_err(|_| format!("invalid thread count '{}'", &a[10..]))?;
            }
            _ if a.starts_with("-T") && a.len() > 2 => {
                opts.threads = a[2..]
                    .parse::<usize>()
                    .map_err(|_| format!("invalid thread count '{}'", &a[2..]))?;
            }
            _ if a.starts_with('-') && a.len() >= 2 && a[1..].chars().all(|c| c.is_ascii_digit()) => {
                opts.level = a[1..]
                    .parse::<i32>()
                    .map_err(|_| format!("invalid compression level '{a}'"))?;
            }
            _ if a.starts_with('-') && a.len() > 1 => {
                return Err(format!("unknown option '{a}'"));
            }
            _ => {
                if input.is_some() {
                    return Err(format!("unexpected extra positional argument '{a}'"));
                }
                input = Some(PathBuf::from(a));
            }
        }
        i += 1;
    }

    let input_path = input.ok_or("missing <input|dir> argument for compress")?;
    let output_path = output.unwrap_or_else(|| PathBuf::from(format!("{}.lp.gz", input_path.display())));
    check_overwrite(&output_path, force)?;

    let model = load_model(model_path.as_deref())?;
    let active_backend = detect_backend(opts.backend);
    opts.backend = active_backend;

    let (items, orig_bytes, comp_bytes) =
        container::compress_path(model.as_ref(), &input_path, &output_path, &opts)
            .map_err(|e| format!("compress failed: {e}"))?;

    if !quiet {
        let ratio = if orig_bytes > 0 {
            (comp_bytes as f64 / orig_bytes as f64) * 100.0
        } else {
            100.0
        };
        eprintln!(
            "lpgz: {} item(s), {} -> {} bytes ({:.2}%) [backend={}] -> {}",
            items,
            orig_bytes,
            comp_bytes,
            ratio,
            backend_name(active_backend),
            output_path.display()
        );
    }
    Ok(())
}

fn run_subcommand_decompress(args: &[String]) -> Result<(), String> {
    let mut input: Option<PathBuf> = None;
    let mut outdir: PathBuf = PathBuf::from(".");
    let mut model_path: Option<PathBuf> = None;
    let mut opts = CompressOptions {
        level: DEFAULT_COMPRESSION_LEVEL,
        ..CompressOptions::default()
    };
    let mut quiet = false;

    let mut i = 0;
    while i < args.len() {
        let a = &args[i];
        match a.as_str() {
            "-h" | "--help" => {
                print_usage();
                return Ok(());
            }
            "-d" | "--outdir" | "-o" | "--output" => {
                i += 1;
                let v = args.get(i).ok_or("missing argument for -d")?;
                outdir = PathBuf::from(v);
            }
            "-m" | "--model" => {
                i += 1;
                let v = args.get(i).ok_or("missing argument for -m")?;
                model_path = Some(PathBuf::from(v));
            }
            "-q" | "--quiet" => quiet = true,
            "--cpu-only" => opts.backend = Backend::CpuOnly,
            "--gpu" => {
                i += 1;
                let v = args.get(i).ok_or("missing argument for --gpu")?;
                opts.backend = parse_backend(v)?;
            }
            "-T" | "--threads" => {
                i += 1;
                let v = args.get(i).ok_or("missing argument for -T")?;
                opts.threads = v
                    .parse::<usize>()
                    .map_err(|_| format!("invalid thread count '{v}'"))?;
            }
            _ if a.starts_with("--gpu=") => {
                opts.backend = parse_backend(&a[6..])?;
            }
            _ if a.starts_with("--threads=") => {
                opts.threads = a[10..]
                    .parse::<usize>()
                    .map_err(|_| format!("invalid thread count '{}'", &a[10..]))?;
            }
            _ if a.starts_with("-T") && a.len() > 2 => {
                opts.threads = a[2..]
                    .parse::<usize>()
                    .map_err(|_| format!("invalid thread count '{}'", &a[2..]))?;
            }
            _ if a.starts_with('-') && a.len() > 1 => {
                return Err(format!("unknown option '{a}'"));
            }
            _ => {
                if input.is_some() {
                    return Err(format!("unexpected extra positional argument '{a}'"));
                }
                input = Some(PathBuf::from(a));
            }
        }
        i += 1;
    }

    let input_path = input.ok_or("missing <in.lp.gz> argument for decompress")?;
    let model = load_model(model_path.as_deref())?;
    let active_backend = detect_backend(opts.backend);
    opts.backend = active_backend;

    let head = read_prefix(&input_path, 8)
        .map_err(|e| format!("failed to read '{}': {e}", input_path.display()))?;

    if container::is_lpgz_container(&head) {
        let count = container::decompress_path(model.as_ref(), &input_path, &outdir, &opts)
            .map_err(|e| format!("decompress failed: {e}"))?;
        if !quiet {
            eprintln!(
                "lpgz: extracted {} item(s) [backend={}] -> {}",
                count,
                backend_name(active_backend),
                outdir.display()
            );
        }
    } else {
        // Raw LPZF frame fallback
        let data = fs::read(&input_path)
            .map_err(|e| format!("failed to read '{}': {e}", input_path.display()))?;
        let decoded = engine::decompress_frame(model.as_ref(), &data)
            .map_err(|e| format!("decompress failed: {e}"))?;
        fs::create_dir_all(&outdir)
            .map_err(|e| format!("failed to create '{}': {e}", outdir.display()))?;
        let base_name = strip_compressed_ext(&input_path)
            .and_then(|p| p.file_name().map(|n| n.to_os_string()))
            .unwrap_or_else(|| {
                let mut n = input_path
                    .file_name()
                    .map(|s| s.to_os_string())
                    .unwrap_or_else(|| "output".into());
                n.push(".out");
                n
            });
        let dest = outdir.join(base_name);
        fs::write(&dest, &decoded)
            .map_err(|e| format!("failed to write '{}': {e}", dest.display()))?;
        if !quiet {
            eprintln!(
                "lpgz: decoded {} bytes [backend={}] -> {}",
                decoded.len(),
                backend_name(active_backend),
                dest.display()
            );
        }
    }
    Ok(())
}

fn run_zstd_mode(args: &[String]) -> Result<(), String> {
    let mut decompress = false;
    let mut output: Option<PathBuf> = None;
    let mut input: Option<String> = None;
    let mut model_path: Option<PathBuf> = None;
    let mut force = false;
    let mut to_stdout = false;
    let mut _keep = true;
    let mut quiet = false;
    let mut show_version = false;
    let mut opts = CompressOptions {
        level: DEFAULT_COMPRESSION_LEVEL,
        ..CompressOptions::default()
    };

    let mut i = 0;
    let mut end_of_flags = false;
    while i < args.len() {
        let a = &args[i];
        if end_of_flags || a == "-" || !a.starts_with('-') {
            if input.is_some() {
                return Err(format!("unexpected extra positional argument '{a}'"));
            }
            input = Some(a.clone());
            i += 1;
            continue;
        }
        if a == "--" {
            end_of_flags = true;
            i += 1;
            continue;
        }

        // Long options
        if a.starts_with("--") {
            match a.as_str() {
                "--help" => {
                    print_usage();
                    return Ok(());
                }
                "--version" => show_version = true,
                "--decompress" | "--uncompress" => decompress = true,
                "--force" => force = true,
                "--stdout" => to_stdout = true,
                "--keep" => _keep = true,
                "--quiet" => quiet = true,
                "--neural-only" | "--no-hybrid" => opts.hybrid = false,
                "--cpu-only" => opts.backend = Backend::CpuOnly,
                "--fast" => opts.level = 1,
                "--ultra" => {}
                "--gpu" => {
                    i += 1;
                    let v = args.get(i).ok_or("missing argument for --gpu")?;
                    opts.backend = parse_backend(v)?;
                }
                "--threads" => {
                    i += 1;
                    let v = args.get(i).ok_or("missing argument for --threads")?;
                    opts.threads = v
                        .parse::<usize>()
                        .map_err(|_| format!("invalid thread count '{v}'"))?;
                }
                "--output" => {
                    i += 1;
                    let v = args.get(i).ok_or("missing argument for --output")?;
                    output = Some(PathBuf::from(v));
                }
                "--model" => {
                    i += 1;
                    let v = args.get(i).ok_or("missing argument for --model")?;
                    model_path = Some(PathBuf::from(v));
                }
                _ if a.starts_with("--gpu=") => {
                    opts.backend = parse_backend(&a[6..])?;
                }
                _ if a.starts_with("--threads=") => {
                    opts.threads = a[10..]
                        .parse::<usize>()
                        .map_err(|_| format!("invalid thread count '{}'", &a[10..]))?;
                }
                _ if a.starts_with("--fast=") => {
                    opts.level = 1;
                }
                _ => return Err(format!("unknown option '{a}'")),
            }
            i += 1;
            continue;
        }

        // Short options (including `-1..-19`, `-T#`, and grouped flags like `-dc`, `-fk`)
        let rest = &a[1..];
        if !rest.is_empty() && rest.chars().all(|c| c.is_ascii_digit()) {
            opts.level = rest
                .parse::<i32>()
                .map_err(|_| format!("invalid compression level '{a}'"))?;
            i += 1;
            continue;
        }

        let chars: Vec<char> = rest.chars().collect();
        let mut j = 0;
        while j < chars.len() {
            match chars[j] {
                'h' => {
                    print_usage();
                    return Ok(());
                }
                'V' => show_version = true,
                'd' => decompress = true,
                'f' => force = true,
                'c' => to_stdout = true,
                'k' => _keep = true,
                'q' => quiet = true,
                'o' => {
                    let tail: String = chars[j + 1..].iter().collect();
                    if !tail.is_empty() {
                        output = Some(PathBuf::from(tail));
                    } else {
                        i += 1;
                        let v = args.get(i).ok_or("missing argument for -o")?;
                        output = Some(PathBuf::from(v));
                    }
                    break;
                }
                'm' => {
                    let tail: String = chars[j + 1..].iter().collect();
                    if !tail.is_empty() {
                        model_path = Some(PathBuf::from(tail));
                    } else {
                        i += 1;
                        let v = args.get(i).ok_or("missing argument for -m")?;
                        model_path = Some(PathBuf::from(v));
                    }
                    break;
                }
                'T' => {
                    let tail: String = chars[j + 1..].iter().collect();
                    let val = if !tail.is_empty() {
                        tail
                    } else {
                        i += 1;
                        args.get(i)
                            .ok_or("missing argument for -T")?
                            .clone()
                    };
                    opts.threads = val
                        .parse::<usize>()
                        .map_err(|_| format!("invalid thread count '{val}'"))?;
                    break;
                }
                c if c.is_ascii_digit() => {
                    let digits: String = chars[j..].iter().take_while(|ch| ch.is_ascii_digit()).collect();
                    opts.level = digits
                        .parse::<i32>()
                        .map_err(|_| format!("invalid compression level '-{digits}'"))?;
                    j += digits.len();
                    continue;
                }
                other => return Err(format!("unknown option '-{other}'")),
            }
            j += 1;
        }
        i += 1;
    }

    let active_backend = detect_backend(opts.backend);
    opts.backend = active_backend;

    if show_version {
        println!(
            "lpgz {} (zstd-compatible CLI, backend={})",
            CLI_VERSION,
            backend_name(active_backend)
        );
        return Ok(());
    }

    let model = load_model(model_path.as_deref())?;
    let from_stdin = input.is_none() || input.as_deref() == Some("-");
    let use_stdout = to_stdout || (from_stdin && output.is_none());

    if decompress {
        if !from_stdin {
            let in_path = PathBuf::from(input.as_deref().unwrap());
            let head = read_prefix(&in_path, 8)
                .map_err(|e| format!("failed to read '{}': {e}", in_path.display()))?;
            if container::is_lpgz_container(&head) {
                let outdir = output.unwrap_or_else(|| PathBuf::from("."));
                let count = container::decompress_path(model.as_ref(), &in_path, &outdir, &opts)
                    .map_err(|e| format!("decompress failed: {e}"))?;
                if !quiet {
                    eprintln!(
                        "lpgz: extracted {} item(s) [backend={}] -> {}",
                        count,
                        backend_name(active_backend),
                        outdir.display()
                    );
                }
                return Ok(());
            }
        }

        // Read LPZF frame from file or stdin
        let src_bytes = if from_stdin {
            let mut buf = Vec::new();
            io::stdin()
                .read_to_end(&mut buf)
                .map_err(|e| format!("failed to read stdin: {e}"))?;
            buf
        } else {
            let p = Path::new(input.as_deref().unwrap());
            fs::read(p).map_err(|e| format!("failed to read '{}': {e}", p.display()))?
        };

        if container::is_lpgz_container(&src_bytes) {
            return Err(
                "LPGZ multi-file container cannot be streamed on stdin; pass a file path instead"
                    .to_string(),
            );
        }

        let decoded = engine::decompress_frame(model.as_ref(), &src_bytes)
            .map_err(|e| format!("decompress failed: {e}"))?;

        if use_stdout {
            let mut stdout = io::stdout().lock();
            stdout
                .write_all(&decoded)
                .map_err(|e| format!("failed to write stdout: {e}"))?;
            stdout
                .flush()
                .map_err(|e| format!("failed to flush stdout: {e}"))?;
        } else {
            let out_path = match output {
                Some(p) => p,
                None => {
                    let in_p = Path::new(input.as_deref().unwrap());
                    strip_compressed_ext(in_p).ok_or_else(|| {
                        format!(
                            "cannot determine output filename for '{}'; specify -o <out>",
                            in_p.display()
                        )
                    })?
                }
            };
            check_overwrite(&out_path, force)?;
            fs::write(&out_path, &decoded)
                .map_err(|e| format!("failed to write '{}': {e}", out_path.display()))?;
            if !quiet {
                eprintln!(
                    "lpgz: {} -> {} bytes [backend={}] -> {}",
                    src_bytes.len(),
                    decoded.len(),
                    backend_name(active_backend),
                    out_path.display()
                );
            }
        }
        return Ok(());
    }

    // Compress mode (Mode B)
    if !from_stdin {
        let in_path = PathBuf::from(input.as_deref().unwrap());
        if in_path.is_dir() {
            let out_path =
                output.unwrap_or_else(|| PathBuf::from(format!("{}.lp.gz", in_path.display())));
            check_overwrite(&out_path, force)?;
            let (items, orig_bytes, comp_bytes) =
                container::compress_path(model.as_ref(), &in_path, &out_path, &opts)
                    .map_err(|e| format!("compress failed: {e}"))?;
            if !quiet {
                let ratio = if orig_bytes > 0 {
                    (comp_bytes as f64 / orig_bytes as f64) * 100.0
                } else {
                    100.0
                };
                eprintln!(
                    "lpgz: {} item(s), {} -> {} bytes ({:.2}%) [backend={}] -> {}",
                    items,
                    orig_bytes,
                    comp_bytes,
                    ratio,
                    backend_name(active_backend),
                    out_path.display()
                );
            }
            return Ok(());
        }
    }

    let src_bytes = if from_stdin {
        let mut buf = Vec::new();
        io::stdin()
            .read_to_end(&mut buf)
            .map_err(|e| format!("failed to read stdin: {e}"))?;
        buf
    } else {
        let p = Path::new(input.as_deref().unwrap());
        fs::read(p).map_err(|e| format!("failed to read '{}': {e}", p.display()))?
    };

    let compressed = engine::compress_frame(model.as_ref(), &src_bytes, &opts)
        .map_err(|e| format!("compress failed: {e}"))?;

    if use_stdout {
        let mut stdout = io::stdout().lock();
        stdout
            .write_all(&compressed)
            .map_err(|e| format!("failed to write stdout: {e}"))?;
        stdout
            .flush()
            .map_err(|e| format!("failed to flush stdout: {e}"))?;
    } else {
        let out_path = match output {
            Some(p) => p,
            None => PathBuf::from(format!("{}.zst", input.as_deref().unwrap())),
        };
        check_overwrite(&out_path, force)?;
        fs::write(&out_path, &compressed)
            .map_err(|e| format!("failed to write '{}': {e}", out_path.display()))?;
        if !quiet {
            let ratio = if !src_bytes.is_empty() {
                (compressed.len() as f64 / src_bytes.len() as f64) * 100.0
            } else {
                100.0
            };
            eprintln!(
                "lpgz: {} -> {} bytes ({:.2}%) [backend={}] -> {}",
                src_bytes.len(),
                compressed.len(),
                ratio,
                backend_name(active_backend),
                out_path.display()
            );
        }
    }

    Ok(())
}

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    let result = match args.first().map(|s| s.as_str()) {
        Some("compress") => run_subcommand_compress(&args[1..]),
        Some("decompress") => run_subcommand_decompress(&args[1..]),
        _ => run_zstd_mode(&args),
    };

    if let Err(err) = result {
        eprintln!("lpgz: error: {err}");
        process::exit(1);
    }
}
