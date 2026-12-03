"""Local controller orchestrating Colab T4 sessions for Stage 4C.2 (E04s, E04m, conditional E04r)."""

from __future__ import annotations

import argparse
import base64
import shutil
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
from pathlib import Path

COLAB_EXE = r"C:\Users\18137\.local\bin\colab.exe"
COLAB_PYTHON = r"C:\Users\18137\AppData\Roaming\uv\tools\google-colab-cli\Scripts\python.exe"
REPO_ROOT = Path(__file__).resolve().parent.parent

PHASES = [
    "e04s_smoke",
    "e04s_train",
    "e04s_eval",
    "e04m_train",
    "e04m_eval",
    "e04r_train",
    "e04r_eval",
]

RUN_SUBDIRS = {
    "e04s_train": "experiments/stage4c2_e04s_d2_seed42",
    "e04s_eval": "experiments/stage4c2_e04s_d2_seed42",
    "e04m_train": "experiments/stage4c2_e04m_d2_seed42",
    "e04m_eval": "experiments/stage4c2_e04m_d2_seed42",
    "e04r_train": "experiments/stage4c2_e04r_d2_seed42",
    "e04r_eval": "experiments/stage4c2_e04r_d2_seed42",
}


def _run_colab(
    args: list[str],
    stream: bool = True,
    check: bool = True,
    timeout: int | None = None,
) -> subprocess.CompletedProcess[str]:
    cmd = [COLAB_EXE, "--auth", "oauth2", *args]
    print(f"\n[colab] $ {' '.join(cmd)}", flush=True)
    if stream:
        proc = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        timed_out = False

        def _kill_on_timeout() -> None:
            nonlocal timed_out
            timed_out = True
            print(f"\n[warn] Command exceeded {timeout}s timeout; terminating subprocess...", flush=True)
            proc.kill()

        timer = threading.Timer(float(timeout), _kill_on_timeout) if timeout is not None else None
        if timer is not None:
            timer.start()
        out_lines: list[str] = []
        assert proc.stdout is not None
        try:
            for line in proc.stdout:
                print(line, end="", flush=True)
                out_lines.append(line)
            rc = proc.wait()
        finally:
            if timer is not None:
                timer.cancel()
        if timed_out and rc == 0:
            rc = 124
        if check and rc != 0:
            raise subprocess.CalledProcessError(rc, cmd, output="".join(out_lines))
        return subprocess.CompletedProcess(cmd, rc, stdout="".join(out_lines), stderr="")
    res = subprocess.run(cmd, stdin=subprocess.DEVNULL, capture_output=True, text=True, check=check, timeout=timeout)
    if res.stdout:
        print(res.stdout, end="", flush=True)
    if res.stderr:
        print(res.stderr, file=sys.stderr, end="", flush=True)
    return res


def _build_payload_tar(tar_path: Path, phase: str) -> None:
    include_dirs = [
        REPO_ROOT / "src",
        REPO_ROOT / "configs",
        REPO_ROOT / "scripts",
        REPO_ROOT / "data" / "manifests",
    ]
    include_files = [REPO_ROOT / "pyproject.toml"]

    if phase in ("e04s_eval", "e04m_eval", "e04r_eval"):
        run_dir = REPO_ROOT / RUN_SUBDIRS[phase]
        include_files.append(run_dir / "run_metadata.json")
        include_dirs.append(run_dir / "checkpoint_step_250")
        if (run_dir / "evals").exists():
            include_dirs.append(run_dir / "evals")

    with tarfile.open(tar_path, "w:gz") as tf:
        for d in include_dirs:
            if not d.exists():
                continue
            for p in sorted(d.rglob("*")):
                if "__pycache__" in p.parts or p.name == "trainer_state.pt":
                    continue
                if p.is_file():
                    tf.add(p, arcname=str(p.relative_to(REPO_ROOT)).replace("\\", "/"))
        for f in include_files:
            if f.exists():
                tf.add(f, arcname=str(f.relative_to(REPO_ROOT)).replace("\\", "/"))
    size_mb = tar_path.stat().st_size / (1024 * 1024)
    print(f"[pack] Created {tar_path} ({size_mb:.2f} MB) for phase={phase}", flush=True)


def _write_remote_driver(driver_path: Path, phase: str, eval_subset: str = "all", setup_env: bool = True) -> None:
    run_sub = RUN_SUBDIRS.get(phase, "experiments/stage4c2_e04s_d2_seed42")
    setup_block = ""
    if setup_env:
        setup_block = '''
part0 = Path("/content/payload.tar.gz.part0")
if part0.exists():
    parts = sorted(Path("/content").glob("payload.tar.gz.part*"), key=lambda p: int(p.name.split("part")[-1]))
    with Path("/content/payload.tar.gz").open("wb") as out_f:
        for pf in parts:
            out_f.write(pf.read_bytes())
            pf.unlink()
    print(f"[remote] Reassembled {len(parts)} payload chunks cleanly.", flush=True)

workdir = Path("/content/FinReason-Lab")
workdir.mkdir(parents=True, exist_ok=True)
with tarfile.open("/content/payload.tar.gz", "r:gz") as tf:
    tf.extractall(workdir)

os.chdir(workdir)
print("[remote] Uninstalling incompatible torchao & installing dependencies...", flush=True)
subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "-q", "torchao"], check=False)
subprocess.run(
    [
        sys.executable, "-m", "pip", "install", "-q",
        "transformers>=4.49", "peft>=0.14", "datasets>=3.0", "accelerate>=1.0",
        "safetensors", "scipy", "pyyaml",
    ],
    check=True,
)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "-e", "."], check=True)
'''
    else:
        setup_block = '''
workdir = Path("/content/FinReason-Lab")
os.chdir(workdir)
'''

    extra_cli = f', "--eval-subset", "{eval_subset}"' if phase.endswith("_eval") else ""
    code = f'''
import os, subprocess, sys, tarfile
from pathlib import Path
{setup_block}
env = dict(os.environ)
env["PYTHONUNBUFFERED"] = "1"
rc = -1
try:
    proc = subprocess.Popen(
        [sys.executable, "-u", "scripts/run_stage4c2_colab.py", "--phase", "{phase}"{extra_cli}],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        env=env,
    )
    assert proc.stdout is not None
    for line in proc.stdout:
        print(line, end="", flush=True)
    rc = proc.wait()
finally:
    rep_tar = Path("/content/stage4c2_{phase}_reports.tar.gz")
    with tarfile.open(rep_tar, "w:gz") as tf:
        for root_name in ("reports/stage4c2", "{run_sub}"):
            rp = workdir / root_name
            if not rp.exists():
                continue
            for p in sorted(rp.rglob("*")):
                if p.is_file() and (p.suffix in (".json", ".jsonl", ".md", ".csv") or p.name.endswith(".partial.jsonl")):
                    tf.add(p, arcname=str(p.relative_to(workdir)))
    print(f"[remote] Packed reports archive: {{rep_tar.stat().st_size / 1024:.1f}} KB", flush=True)

if rc != 0:
    raise RuntimeError(f"run_stage4c2_colab.py failed with exit code {{rc}}")

if "{phase}" in ("e04s_train", "e04m_train", "e04r_train"):
    rp = workdir / "{run_sub}"
    for ck_name in ("adapter", "checkpoint_step_125"):
        ck_dir = rp / ck_name
        if not ck_dir.exists():
            continue
        ad_tar = Path(f"/content/stage4c2_{phase}_{{ck_name}}.tar.gz")
        with tarfile.open(ad_tar, "w:gz") as tf:
            for p in sorted(ck_dir.iterdir()):
                if p.is_file() and p.name in ("adapter_config.json", "adapter_model.safetensors", "README.md"):
                    tf.add(p, arcname=str(p.relative_to(workdir)))
        print(f"[remote] Packed {{ck_name}}: {{ad_tar.stat().st_size / (1024*1024):.2f}} MB", flush=True)

print("[remote] Phase {phase} ({eval_subset}) completed cleanly.", flush=True)
'''
    driver_path.write_text(code.strip() + "\n", encoding="utf-8")


def _upload_with_retry(session_name: str, local_path: Path, remote_path: str, chunk_mb: int = 40) -> None:
    size_bytes = local_path.stat().st_size
    chunk_size = chunk_mb * 1024 * 1024
    if size_bytes <= chunk_size:
        for attempt in range(1, 4):
            try:
                _run_colab(["upload", "-s", session_name, str(local_path), remote_path])
                return
            except subprocess.CalledProcessError as exc:
                if attempt == 3:
                    raise
                print(f"[warn] Upload attempt {attempt}/3 failed for {remote_path}: {exc}; retrying...", flush=True)
                time.sleep(8)
        return

    data = local_path.read_bytes()
    parts = [data[i : i + chunk_size] for i in range(0, len(data), chunk_size)]
    print(f"[upload] Splitting {local_path.name} ({size_bytes / (1024*1024):.2f} MB) into {len(parts)} chunks...", flush=True)
    with tempfile.TemporaryDirectory() as pdir:
        for idx, chunk in enumerate(parts):
            pfile = Path(pdir) / f"{local_path.name}.part{idx}"
            pfile.write_bytes(chunk)
            rem_part = f"{remote_path}.part{idx}"
            for attempt in range(1, 4):
                try:
                    _run_colab(["upload", "-s", session_name, str(pfile), rem_part])
                    break
                except subprocess.CalledProcessError as exc:
                    if attempt == 3:
                        raise
                    print(f"[warn] Chunk {idx} upload attempt {attempt}/3 failed: {exc}; retrying...", flush=True)
                    time.sleep(8)
    time.sleep(2)


def _download_with_retry_or_b64(
    session_name: str,
    remote_path: str,
    local_path: Path,
    tmp_path: Path,
    allow_b64_fallback: bool,
) -> None:
    for attempt in range(1, 4):
        try:
            _run_colab(["download", "-s", session_name, remote_path, str(local_path)])
            if local_path.exists() and local_path.stat().st_size > 0:
                return
        except subprocess.CalledProcessError as exc:
            print(f"[warn] Download attempt {attempt}/3 failed for {remote_path}: {exc}", flush=True)
            time.sleep(5)

    if not allow_b64_fallback:
        raise RuntimeError(f"Failed to download {remote_path} after 3 attempts.")

    dump_py = tmp_path / "b64_dump.py"
    dump_py.write_text(
        f"""
import base64, pathlib
data = pathlib.Path("{remote_path}").read_bytes()
b64 = base64.b64encode(data).decode("ascii")
print("__B64_START__", flush=True)
for i in range(0, len(b64), 4000):
    print(b64[i:i+4000], flush=True)
print("__B64_END__", flush=True)
""".strip()
        + "\n",
        encoding="utf-8",
    )
    res = _run_colab(["exec", "-s", session_name, "--timeout", "120", "-f", str(dump_py)], stream=False)
    lines = res.stdout.splitlines()
    start_idx = lines.index("__B64_START__") + 1
    end_idx = lines.index("__B64_END__")
    raw = base64.b64decode("".join(lines[start_idx:end_idx]))
    local_path.write_bytes(raw)


def _cleanup_orphaned_assignments() -> None:
    if not Path(COLAB_PYTHON).exists():
        return
    code = (
        "from colab_cli.common import state\n"
        "sessions, assignments = state.sync_sessions()\n"
        "known = {s.endpoint for s in sessions.values()}\n"
        "for a in assignments:\n"
        "    if a.endpoint not in known:\n"
        "        print('[colab] Unassigning orphaned endpoint:', a.endpoint, flush=True)\n"
        "        state.client.unassign(a.endpoint)\n"
    )
    subprocess.run([COLAB_PYTHON, "-c", code], check=False)


def main() -> None:
    parser = argparse.ArgumentParser(description="Orchestrate Stage 4C.2 phase on Colab T4")
    parser.add_argument("--phase", choices=PHASES, required=True)
    parser.add_argument("--session-name", default=None)
    args = parser.parse_args()

    session_name = args.session_name or f"finreason-s4c2-{args.phase.replace('_', '-')}-{int(time.time()) % 10000}"
    with tempfile.TemporaryDirectory() as tmpd:
        tmp_path = Path(tmpd)
        payload_tar = tmp_path / "payload.tar.gz"
        driver_py = tmp_path / f"driver_{args.phase}.py"
        _build_payload_tar(payload_tar, args.phase)
        _write_remote_driver(driver_py, args.phase)

        t0 = time.perf_counter()
        backoffs = [30]
        try:
            for new_attempt in range(1, 3):
                _cleanup_orphaned_assignments()
                try:
                    _run_colab(["new", "--gpu", "T4", "-s", session_name], timeout=240)
                    break
                except (subprocess.CalledProcessError, subprocess.TimeoutExpired):
                    if new_attempt == 2:
                        raise
                    wait_s = backoffs[new_attempt - 1]
                    print(f"[warn] colab new attempt {new_attempt}/2 failed/timed out, retrying in {wait_s}s...", flush=True)
                    _run_colab(["stop", "-s", session_name], check=False, timeout=60)
                    time.sleep(wait_s)
            _upload_with_retry(session_name, payload_tar, "/content/payload.tar.gz")
            if args.phase.endswith("_eval"):
                import json as _json
                ev_dir = REPO_ROOT / RUN_SUBDIRS[args.phase] / "evals" / "ep2p0_step250"
                core_done = all(
                    (ev_dir / fn).exists()
                    and _json.loads((ev_dir / fn).read_text(encoding="utf-8")).get("status") == "completed"
                    for fn in ("finqa_dev_200.json", "gsm8k_dev_150.json")
                )
                exec_steps = [("think_cond", True)] if core_done else [("core", True), ("think_cond", False)]
            else:
                exec_steps = [("all", True)]
            for sub_name, do_setup in exec_steps:
                drv = tmp_path / f"driver_{args.phase}_{sub_name}.py"
                _write_remote_driver(drv, args.phase, eval_subset=sub_name, setup_env=do_setup)
                try:
                    exec_res = _run_colab(["exec", "-s", session_name, "--timeout", "0", "-f", str(drv)])
                except subprocess.CalledProcessError as exec_exc:
                    print(f"[warn] Exec failed on {sub_name} ({exec_exc}); attempting partial output rescue...", flush=True)
                    rescue_py = tmp_path / f"rescue_{args.phase}_{sub_name}.py"
                    run_sub = RUN_SUBDIRS.get(args.phase, "experiments/stage4c2_e04s_d2_seed42")
                    rescue_tar_rem = f"/content/stage4c2_{args.phase}_rescue.tar.gz"
                    rescue_py.write_text(
                        f'''
import tarfile
from pathlib import Path
workdir = Path("/content/FinReason-Lab")
out_tar = Path("{rescue_tar_rem}")
with tarfile.open(out_tar, "w:gz") as tf:
    for root_name in ("reports/stage4c2", "{run_sub}"):
        rp = workdir / root_name
        if not rp.exists():
            continue
        for p in sorted(rp.rglob("*")):
            if p.is_file() and (p.suffix in (".json", ".jsonl", ".md", ".csv") or p.name.endswith(".partial.jsonl")):
                tf.add(p, arcname=str(p.relative_to(workdir)))
print("RESCUE_PACKED", out_tar.stat().st_size, flush=True)
'''.strip()
                        + "\n",
                        encoding="utf-8",
                    )
                    try:
                        _run_colab(["exec", "-s", session_name, "--timeout", "120", "-f", str(rescue_py)])
                        rescue_local = tmp_path / f"stage4c2_{args.phase}_{sub_name}_rescue.tar.gz"
                        _download_with_retry_or_b64(session_name, rescue_tar_rem, rescue_local, tmp_path, allow_b64_fallback=True)
                        with tarfile.open(rescue_local, "r:gz") as tf:
                            tf.extractall(REPO_ROOT)
                        print(f"[rescue] Extracted partial results into {REPO_ROOT}", flush=True)
                    except Exception as r_err:
                        print(f"[warn] Partial rescue unavailable: {r_err}", flush=True)
                    raise exec_exc

                rep_local = tmp_path / f"stage4c2_{args.phase}_{sub_name}_reports.tar.gz"
                _download_with_retry_or_b64(
                    session_name,
                    f"/content/stage4c2_{args.phase}_reports.tar.gz",
                    rep_local,
                    tmp_path,
                    allow_b64_fallback=True,
                )
                with tarfile.open(rep_local, "r:gz") as tf:
                    tf.extractall(REPO_ROOT)
                print(f"[local] Extracted Stage 4C.2 reports ({sub_name}) into {REPO_ROOT}", flush=True)

                if "run_stage4c2_colab.py failed with exit code" in exec_res.stdout:
                    raise RuntimeError(f"Remote execution failed for phase={args.phase} ({sub_name}); partial reports extracted.")

            if args.phase in ("e04s_train", "e04m_train", "e04r_train"):
                run_sub = RUN_SUBDIRS[args.phase]
                ad_local = tmp_path / f"stage4c2_{args.phase}_adapter.tar.gz"
                _download_with_retry_or_b64(
                    session_name,
                    f"/content/stage4c2_{args.phase}_adapter.tar.gz",
                    ad_local,
                    tmp_path,
                    allow_b64_fallback=False,
                )
                with tarfile.open(ad_local, "r:gz") as tf:
                    tf.extractall(REPO_ROOT)
                dst_dir = REPO_ROOT / run_sub / "checkpoint_step_250"
                dst_dir.mkdir(parents=True, exist_ok=True)
                for fn in ("adapter_model.safetensors", "adapter_config.json", "README.md"):
                    sp = REPO_ROOT / run_sub / "adapter" / fn
                    if sp.exists() and not (dst_dir / fn).exists():
                        shutil.copy2(sp, dst_dir / fn)
                print(f"[local] Extracted final adapter & mirrored checkpoint_step_250 into {REPO_ROOT}", flush=True)

                try:
                    ck_local = tmp_path / f"stage4c2_{args.phase}_checkpoint_step_125.tar.gz"
                    _download_with_retry_or_b64(
                        session_name,
                        f"/content/stage4c2_{args.phase}_checkpoint_step_125.tar.gz",
                        ck_local,
                        tmp_path,
                        allow_b64_fallback=False,
                    )
                    with tarfile.open(ck_local, "r:gz") as tf:
                        tf.extractall(REPO_ROOT)
                    print("[local] Extracted checkpoint_step_125 cleanly.", flush=True)
                except Exception as exc:
                    print(f"[warn] Non-fatal timeout downloading checkpoint_step_125: {exc}", flush=True)
        finally:
            elapsed = time.perf_counter() - t0
            print(f"\n[cleanup] Stopping Colab session '{session_name}' after {elapsed/60:.2f} min...", flush=True)
            _run_colab(["stop", "-s", session_name], check=False, timeout=60)
            _run_colab(["sessions"], check=False, timeout=60)


if __name__ == "__main__":
    main()
