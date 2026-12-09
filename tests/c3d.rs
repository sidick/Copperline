// SPDX-License-Identifier: GPL-3.0-or-later

//! C3D virtual 3D accelerator board: M2 integration and headless
//! verification.
//!
//! `c3d_m2_board_probe_clear_and_readback` needs no local assets: it
//! boots the bundled AROS ROM with `[c3d] enabled = true` and a
//! `[[filesys]]` mount built from the committed
//! `guest/c3d/test/c3dtest` protocol test binary (see
//! `guest/c3d/test/c3dtest.c` -- a committed artifact, referenced
//! directly by path, exactly like `tests/mhi.rs` does for
//! `guest/mhi/test/mhitest`), and asserts every `C3DTEST: ...` line the
//! guest probe writes back to the host (via a Shell output redirect on
//! the mounted host directory, the same mechanism `tests/mhi.rs`'s own
//! M1 test uses) is a PASS -- proving `FindConfigDev`, the register
//! file, the doorbell, and a real `CLEAR` + `SURFACE_READBACK` landing
//! the right pixel bytes in the aperture, all against the real board
//! through a real 68k CPU rather than through Rust calling
//! `src/c3d/board.rs`'s `ZorroDevice` methods directly (which
//! `board.rs`'s own unit tests already cover).
//!
//! This is the M2 milestone's guest-visible proof: the proposal's
//! section 11.1 protocol test program, run headless, with no MiniGL and
//! no assets.

use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Mutex;

static EMULATOR_TEST_LOCK: Mutex<()> = Mutex::new(());

fn lock_emulator_tests() -> std::sync::MutexGuard<'static, ()> {
    EMULATOR_TEST_LOCK
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

fn run_copperline(args: &[&str]) -> std::process::Output {
    Command::new(env!("CARGO_BIN_EXE_copperline"))
        .current_dir(repo_root())
        .env("RUST_LOG", "copperline=warn,copperline::emulator=info")
        .env("COPPERLINE_AROS_DIR", repo_root().join("assets/aros"))
        .args(args)
        .output()
        .expect("run emulator")
}

fn scratch_dir(name: &str) -> PathBuf {
    std::env::temp_dir().join(format!("copperline-c3d-test-{name}-{}", std::process::id()))
}

/// Every `C3DTEST: ...` check line as `(kind, rest)`, mirroring
/// `tests/mhi.rs`'s `parse_probe_lines`.
fn parse_probe_lines(output: &str, prefix: &str) -> Vec<(String, String)> {
    output
        .lines()
        .filter_map(|line| line.strip_prefix(prefix))
        .filter_map(|rest| {
            let mut parts = rest.splitn(2, ' ');
            let kind = parts.next()?.to_string();
            let tail = parts.next().unwrap_or("").to_string();
            Some((kind, tail))
        })
        .collect()
}

/// Stage a boot volume: `S/Startup-Sequence` runs `c3dtest` redirected to
/// `c3dtest.out`, then drops a `done` marker.
fn stage_m2_mount(mount: &Path, probe_src: &Path) {
    let _ = std::fs::remove_dir_all(mount);
    std::fs::create_dir_all(mount.join("S")).expect("create S/");
    std::fs::copy(probe_src, mount.join("c3dtest")).expect("stage probe binary");
    std::fs::write(
        mount.join("S").join("Startup-Sequence"),
        "FailAt 21\nSYS:c3dtest >SYS:c3dtest.out\nEcho >\"SYS:done\" \"done\"\n",
    )
    .expect("write Startup-Sequence");
}

fn write_m2_config(cfg_path: &Path, mount: &Path) {
    // The C3D board is Zorro III (docs/zorro.md's product 9), which needs
    // a 32-bit-bus CPU -- the default no-[machine] profile is an A500
    // (68000), which cannot address it at all (confirmed the hard way:
    // without this, register reads come back as whatever garbage sits at
    // the aliased 24-bit address rather than a clean rejection). A4000
    // is the same profile tests/graffity.rs and tests/picasso2.rs already
    // use for their own Zorro III boards.
    std::fs::write(
        cfg_path,
        format!(
            "rom = \"<bundled-aros>\"\n\n\
             [machine]\n\
             profile = \"A4000\"\n\n\
             [c3d]\n\
             enabled = true\n\n\
             [[filesys]]\n\
             path = '{}'\n\
             volume = \"C3DBOOT\"\n\
             bootpri = 6\n",
            mount.display()
        ),
    )
    .expect("write test config");
}

/// As [`write_m2_config`], plus `[c3d] trace_enabled = true` and
/// `trace = trace_path` -- the primary live-capture interface
/// (`docs/internals/c3d.md`'s "Trace capture"): boot with it set, run
/// normally, quit, and the whole session's command stream lands at
/// `trace_path` with no CCP interaction at all.
fn write_m2_config_with_trace(cfg_path: &Path, mount: &Path, trace_path: &Path) {
    std::fs::write(
        cfg_path,
        format!(
            "rom = \"<bundled-aros>\"\n\n\
             [machine]\n\
             profile = \"A4000\"\n\n\
             [c3d]\n\
             enabled = true\n\
             trace_enabled = true\n\
             trace = '{}'\n\n\
             [[filesys]]\n\
             path = '{}'\n\
             volume = \"C3DBOOT\"\n\
             bootpri = 6\n",
            trace_path.display(),
            mount.display()
        ),
    )
    .expect("write test config");
}

/// The M2 protocol test (`c3dtest`), boot-captured end to end via
/// `[c3d] trace_enabled`/`trace` rather than driven live over the
/// control protocol -- proving the primary interface
/// `docs/internals/c3d.md`'s "Trace capture" describes: boot with it
/// set, play normally, quit, and the resulting file is a real,
/// independently loadable and replayable trace of the whole session.
/// `write_m2_config`'s own `c3d_m2_board_probe_clear_and_readback`
/// already proves `c3dtest` itself passes; this test's job is only the
/// capture, not re-proving the protocol test.
#[test]
#[ignore = "runs the emulator and copperline-c3d-trace"]
fn c3d_trace_enabled_captures_the_m2_session_to_a_replayable_file() {
    let _guard = lock_emulator_tests();
    let mount = scratch_dir("trace-mount");
    stage_m2_mount(&mount, &repo_root().join("guest/c3d/test/c3dtest"));

    let cfg_path = scratch_dir("trace-cfg").with_extension("toml");
    let trace_path = scratch_dir("trace-capture").with_extension("c3dtrace");
    let _ = std::fs::remove_file(&trace_path);
    write_m2_config_with_trace(&cfg_path, &mount, &trace_path);

    let shot = scratch_dir("trace-shot").with_extension("png");
    let out = run_copperline(&[
        "--config",
        cfg_path.to_str().unwrap(),
        "--noaudio",
        "--screenshot-after",
        "40",
        shot.to_str().unwrap(),
    ]);
    assert!(
        out.status.success(),
        "emulator run failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(
        mount.join("done").is_file(),
        "Startup-Sequence never reached its completion marker under {}",
        mount.display()
    );
    assert!(
        trace_path.is_file(),
        "[c3d] trace_enabled did not produce a capture file at {}",
        trace_path.display()
    );
    assert!(
        std::fs::metadata(&trace_path).unwrap().len() > 12,
        "capture file is no bigger than a bare C3DT header -- nothing was recorded"
    );

    // Independently loadable: `copperline-c3d-trace info` parses every
    // section without this test reaching into `TraceReader` itself.
    let info_bin = env!("CARGO_BIN_EXE_copperline-c3d-trace");
    let info_out = Command::new(info_bin)
        .args(["info", trace_path.to_str().unwrap()])
        .output()
        .expect("run copperline-c3d-trace info");
    assert!(
        info_out.status.success(),
        "copperline-c3d-trace info failed: {}",
        String::from_utf8_lossy(&info_out.stderr)
    );
    let info_text = String::from_utf8_lossy(&info_out.stdout);
    assert!(
        info_text.contains("RING:"),
        "expected at least one RING section reported; info output:\n{info_text}"
    );

    // Independently replayable: `copperline-c3d-trace run` decodes and
    // actually renders the captured session (not just parses the
    // container), skipping cleanly rather than failing if this host has
    // no GPU adapter at all -- the same "not an error" stance
    // `Renderer::new`'s own tests take.
    let run_out_dir = scratch_dir("trace-replay-out");
    let _ = std::fs::remove_dir_all(&run_out_dir);
    std::fs::create_dir_all(&run_out_dir).expect("create replay output dir");
    let run_out = Command::new(info_bin)
        .args([
            "run",
            trace_path.to_str().unwrap(),
            "--out",
            run_out_dir.to_str().unwrap(),
        ])
        .output()
        .expect("run copperline-c3d-trace run");
    let run_stderr = String::from_utf8_lossy(&run_out.stderr);
    if run_stderr.contains("no wgpu adapter") {
        eprintln!("skipping replay-produces-a-frame check: no wgpu adapter available");
        return;
    }
    assert!(
        run_out.status.success(),
        "copperline-c3d-trace run failed: {run_stderr}"
    );
    let frames: Vec<_> = std::fs::read_dir(&run_out_dir)
        .expect("read replay output dir")
        .filter_map(|e| e.ok())
        .collect();
    assert!(
        !frames.is_empty(),
        "replaying the captured session produced no frames at all"
    );
}

/// See this file's own doc comment.
#[test]
#[ignore = "runs the emulator"]
fn c3d_m2_board_probe_clear_and_readback() {
    let _guard = lock_emulator_tests();
    let mount = scratch_dir("m2-mount");
    stage_m2_mount(&mount, &repo_root().join("guest/c3d/test/c3dtest"));

    let cfg_path = scratch_dir("m2-cfg").with_extension("toml");
    write_m2_config(&cfg_path, &mount);

    let shot = scratch_dir("m2-shot").with_extension("png");
    let out = run_copperline(&[
        "--config",
        cfg_path.to_str().unwrap(),
        "--noaudio",
        "--screenshot-after",
        "40",
        shot.to_str().unwrap(),
    ]);
    assert!(
        out.status.success(),
        "emulator run failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(
        String::from_utf8_lossy(&out.stderr).contains("c3d: 3D accelerator board"),
        "expected the C3D board-attach log line; stderr:\n{}",
        String::from_utf8_lossy(&out.stderr)
    );

    assert!(
        mount.join("done").is_file(),
        "Startup-Sequence never reached its completion marker under {}",
        mount.display()
    );

    let raw = std::fs::read_to_string(mount.join("c3dtest.out")).unwrap_or_else(|e| {
        panic!(
            "reading c3dtest.out under {}: {e} (mount contents: {:?})",
            mount.display(),
            std::fs::read_dir(&mount).map(|d| d
                .filter_map(|e| e.ok().map(|e| e.file_name()))
                .collect::<Vec<_>>())
        )
    });
    let lines = parse_probe_lines(&raw, "C3DTEST: ");
    assert!(
        !lines.is_empty(),
        "no C3DTEST: lines captured; raw output:\n{raw}"
    );

    let fails: Vec<&(String, String)> = lines.iter().filter(|(k, _)| k == "FAIL").collect();
    assert!(
        fails.is_empty(),
        "c3dtest reported failing checks: {fails:?}\nfull output:\n{raw}"
    );
    let (last_kind, last_rest) = lines.last().unwrap();
    assert_eq!(
        (last_kind.as_str(), last_rest.as_str()),
        ("SUMMARY", "PASS"),
        "c3dtest did not end with a PASS summary; full output:\n{raw}"
    );
}
