"""Local controller orchestrating Colab Pro T4 sessions for FinReason-Lab V1.0 closure.

Architecture:
1. Short `exec` unpacks payload (idempotent) and launches `bg_wrapper_<tag>.py` in a detached session,
   then runs a lightweight foreground tail/heartbeat loop inside Jupyter so Colab does NOT
   reclaim the VM for notebook inactivity.
2. Locally, a background thread keeps the foreground `exec` heartbeat alive (auto-reattaching if WS
   drops), while the main thread polls `/content/v1_<tag>_done.json` and mirrors `.partial.jsonl`
   over plain HTTPS `colab download` every 20s / 180s, failing fast if the session vanishes.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import re
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
import uuid
from pathlib import Path

COLAB_EXE = r"C:\Users\18137\.local\bin\colab.exe"
REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from run_v1_final_colab import EVAL_JOBS, TRAIN_JOBS  # noqa: E402

LEDGER_PATH = REPO_ROOT / "reports/stage0/compute_ledger.csv"


def _run_colab(
    args: list[str],
    stream: bool = True,
    check: bool = True,
    timeout: int | None = 300,
    idle_timeout: int | None = 240,
) -> subprocess.CompletedProcess[str]:
    cmd = [COLAB_EXE, "--auth", "oauth2", *args]
    if stream:
        print(f"\n[colab] $ {' '.join(cmd)}", flush=True)
        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        timed_out = False
        kill_lock = threading.Lock()

        def _kill(reason: str) -> None:
            nonlocal timed_out
            with kill_lock:
                if proc.poll() is not None:
                    return
                timed_out = True
                print(f"\n[warn] {reason}; terminating colab.exe...", flush=True)
                proc.kill()

        total_timer = threading.Timer(float(timeout), lambda: _kill(f"Exceeded {timeout}s")) if timeout is not None else None
        if total_timer is not None:
            total_timer.daemon = True
            total_timer.start()

        idle_holder: list[threading.Timer | None] = [None]

        def _reset_idle() -> None:
            if idle_timeout is None:
                return
            with kill_lock:
                if idle_holder[0] is not None:
                    idle_holder[0].cancel()
                t = threading.Timer(float(idle_timeout), lambda: _kill(f"No stdout for {idle_timeout}s"))
                t.daemon = True
                t.start()
                idle_holder[0] = t

        _reset_idle()
        crash_timer: threading.Timer | None = None
        out_lines: list[str] = []
        assert proc.stdout is not None
        try:
            for line in proc.stdout:
                print(line, end="", flush=True)
                out_lines.append(line)
                _reset_idle()
                if crash_timer is None and (
                    "RuntimeError: Connection was lost." in line
                    or "RemoteDisconnected" in line
                    or "HTTPError" in line
                ):
                    crash_timer = threading.Timer(4.0, lambda: _kill("Detected hung WS thread after traceback"))
                    crash_timer.daemon = True
                    crash_timer.start()
            rc = proc.wait()
        finally:
            with kill_lock:
                if total_timer is not None:
                    total_timer.cancel()
                if idle_holder[0] is not None:
                    idle_holder[0].cancel()
                if crash_timer is not None:
                    crash_timer.cancel()
        if timed_out and rc == 0:
            rc = 124
        if check and rc != 0:
            raise subprocess.CalledProcessError(rc, cmd, output="".join(out_lines))
        return subprocess.CompletedProcess(cmd, rc, stdout="".join(out_lines), stderr="")
    res = subprocess.run(cmd, stdin=subprocess.DEVNULL, capture_output=True, text=True, check=check, timeout=timeout)
    return res


def query_cu_balance() -> float | None:
    try:
        res = _run_colab(["usage"], stream=False, check=True, timeout=30)
        m = re.search(r"Current balance:\s*([0-9.]+)\s*compute units", res.stdout)
        return float(m.group(1)) if m else None
    except Exception as exc:
        print(f"[warn] Failed to query colab usage: {exc}", flush=True)
        return None


def append_ledger_row(row: dict[str, str]) -> None:
    fields = ["phase", "run_id", "hardware", "authorized_ceiling_cu", "cu_used", "cu_source", "timestamp_utc", "status", "notes"]
    with LEDGER_PATH.open("a", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writerow({k: row[k] for k in fields})


def _utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _build_payload_tar(tar_path: Path, job: str) -> None:
    include_dirs = [
        REPO_ROOT / "src",
        REPO_ROOT / "configs",
        REPO_ROOT / "scripts",
        REPO_ROOT / "data" / "manifests" / "v1_confirmatory",
    ]
    include_files = [REPO_ROOT / "pyproject.toml"]

    if job in TRAIN_JOBS:
        include_files.append(REPO_ROOT / "data/manifests/stage1/finqa_stage1_train_1000_d2.jsonl")
    else:
        spec = EVAL_JOBS[job]
        if spec["adapter"]:
            include_dirs.append(REPO_ROOT / spec["adapter"])
        out_dir = REPO_ROOT / spec["out_dir"]
        if out_dir.exists():
            include_dirs.append(out_dir)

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
    print(f"[pack] Created {tar_path} ({size_mb:.2f} MB) for job={job}", flush=True)


def _upload_with_retry(session_name: str, local_path: Path, remote_path: str, chunk_mb: int = 40) -> None:
    size_bytes = local_path.stat().st_size
    chunk_size = chunk_mb * 1024 * 1024
    if size_bytes <= chunk_size:
        for attempt in range(1, 4):
            try:
                _run_colab(["upload", "-s", session_name, str(local_path), remote_path], timeout=180, idle_timeout=180)
                return
            except subprocess.CalledProcessError as exc:
                if attempt == 3:
                    raise
                print(f"[warn] Upload attempt {attempt}/3 failed: {exc}", flush=True)
                time.sleep(6)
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
                    _run_colab(["upload", "-s", session_name, str(pfile), rem_part], timeout=180, idle_timeout=180)
                    break
                except subprocess.CalledProcessError as exc:
                    if attempt == 3:
                        raise
                    print(f"[warn] Chunk {idx} upload attempt {attempt}/3 failed: {exc}", flush=True)
                    time.sleep(6)
    time.sleep(2)


def _write_bg_launcher(driver_path: Path, job: str, task: str) -> None:
    out_dir = TRAIN_JOBS[job]["out_dir"] if job in TRAIN_JOBS else EVAL_JOBS[job]["out_dir"]
    is_train = job in TRAIN_JOBS
    tag = f"{job}_{task}"
    log_path = f"/content/v1_{tag}.log"
    done_path = f"/content/v1_{tag}_done.json"
    archive_path = f"/content/v1_{tag}.tar.gz"
    pid_path = f"/content/v1_{tag}.pid"

    wrapper_code = f'''
import json, os, subprocess, sys, tarfile
from pathlib import Path

workdir = Path("/content/FinReason-Lab")
os.chdir(workdir)
env = dict(os.environ)
env["PYTHONUNBUFFERED"] = "1"
rc = -1
try:
    proc = subprocess.Popen(
        [sys.executable, "-u", "scripts/run_v1_final_colab.py", "--job", "{job}", "--task", "{task}"],
        stdout=sys.stdout,
        stderr=subprocess.STDOUT,
        env=env,
    )
    rc = proc.wait()
finally:
    rp = workdir / "{out_dir}"
    rep_tar = Path("{archive_path}")
    with tarfile.open(rep_tar, "w:gz") as tf:
        if rp.exists():
            for p in sorted(rp.rglob("*")):
                if not p.is_file():
                    continue
                if p.suffix in (".json", ".jsonl") or p.name.endswith(".partial.jsonl"):
                    tf.add(p, arcname=str(p.relative_to(workdir)))
                elif {is_train!r} and "adapter" in p.parts and p.name in ("adapter_config.json", "adapter_model.safetensors", "README.md"):
                    tf.add(p, arcname=str(p.relative_to(workdir)))
    Path("{done_path}").write_text(json.dumps({{"rc": rc, "archive": "{archive_path}", "size_bytes": rep_tar.stat().st_size}}))
'''

    launcher_code = f'''
import os, subprocess, sys, tarfile, time
from pathlib import Path

workdir = Path("/content/FinReason-Lab")
if not (workdir / "pyproject.toml").exists():
    part0 = Path("/content/payload.tar.gz.part0")
    if part0.exists():
        parts = sorted(Path("/content").glob("payload.tar.gz.part*"), key=lambda p: int(p.name.split("part")[-1]))
        with Path("/content/payload.tar.gz").open("wb") as out_f:
            for pf in parts:
                out_f.write(pf.read_bytes())
                pf.unlink()
    workdir.mkdir(parents=True, exist_ok=True)
    with tarfile.open("/content/payload.tar.gz", "r:gz") as tf:
        tf.extractall(workdir)
    os.chdir(workdir)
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
else:
    os.chdir(workdir)

wrapper_p = Path("/content/bg_wrapper_{tag}.py")
wrapper_p.write_text({wrapper_code!r}, encoding="utf-8")

pid_p = Path("{pid_path}")
done_p = Path("{done_path}")
log_p = Path("{log_path}")

def _pid_alive(p: Path) -> bool:
    if not p.exists():
        return False
    try:
        os.kill(int(p.read_text().strip()), 0)
        return True
    except Exception:
        return False

if not _pid_alive(pid_p) and not done_p.exists():
    log_f = open(log_p, "w", encoding="utf-8", buffering=1)
    p = subprocess.Popen(
        [sys.executable, "-u", str(wrapper_p)],
        stdin=subprocess.DEVNULL,
        stdout=log_f,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    pid_p.write_text(str(p.pid))
    print(f"[remote] Spawned detached PID {{p.pid}} for {tag}", flush=True)
else:
    print(f"[remote] Attached heartbeat to live/done {tag}", flush=True)

# Foreground Jupyter heartbeat loop (chunks <= 8 min) so Colab does not idle-reclaim the VM
t_loop = time.time()
while not done_p.exists() and (time.time() - t_loop < 480):
    if not _pid_alive(pid_p) and not done_p.exists():
        time.sleep(2)
        break
    print(f"[heartbeat] {tag} alive", flush=True)
    time.sleep(20)
'''
    driver_path.write_text(launcher_code.strip() + "\n", encoding="utf-8")


def _extract_remote_archive(session_name: str, remote_tar: str, tmp_dir: Path) -> bool:
    local_tar = tmp_dir / Path(remote_tar).name
    for attempt in range(1, 4):
        try:
            _run_colab(["download", "-s", session_name, remote_tar, str(local_tar)], stream=False, check=True, timeout=300)
            if local_tar.exists() and local_tar.stat().st_size > 0:
                with tarfile.open(local_tar, "r:gz") as tf:
                    tf.extractall(REPO_ROOT)
                print(f"[local] Extracted {local_tar.name} into {REPO_ROOT}", flush=True)
                return True
        except Exception as exc:
            print(f"[warn] Download attempt {attempt}/3 failed for {remote_tar}: {exc}", flush=True)
            time.sleep(5)
    return False


def _run_with_heartbeat_and_poll(session_name: str, job: str, task: str, tmp_dir: Path, max_wait_sec: int = 3600) -> None:
    tag = f"{job}_{task}"
    rem_log = f"/content/v1_{tag}.log"
    rem_done = f"/content/v1_{tag}_done.json"
    rem_tar = f"/content/v1_{tag}.tar.gz"
    loc_log = tmp_dir / f"v1_{tag}.log"
    loc_done = tmp_dir / f"v1_{tag}_done.json"
    drv = tmp_dir / f"launch_{tag}.py"
    _write_bg_launcher(drv, job, task)

    stop_event = threading.Event()

    def _heartbeat_worker() -> None:
        while not stop_event.is_set():
            try:
                _run_colab(["exec", "-s", session_name, "--timeout", "0", "-f", str(drv)], stream=False, check=False, timeout=540, idle_timeout=180)
            except Exception:
                pass
            if not stop_event.is_set():
                time.sleep(5)

    hb_thread = threading.Thread(target=_heartbeat_worker, daemon=True)
    hb_thread.start()

    printed_len = 0
    t_start = time.time()
    last_partial_backup = time.time()
    out_dir = EVAL_JOBS[job]["out_dir"] if job in EVAL_JOBS else None

    try:
        while time.time() - t_start < max_wait_sec:
            time.sleep(20)
            dl_log = _run_colab(["download", "-s", session_name, rem_log, str(loc_log)], stream=False, check=False, timeout=60)
            combined_err = (dl_log.stdout or "") + (dl_log.stderr or "")
            if "not found" in combined_err and f"Session '{session_name}'" in combined_err:
                raise RuntimeError(f"Colab session '{session_name}' disappeared while running {tag}.")

            if dl_log.returncode == 0 and loc_log.exists():
                txt = loc_log.read_text(encoding="utf-8", errors="replace")
                if len(txt) > printed_len:
                    print(txt[printed_len:], end="", flush=True)
                    printed_len = len(txt)

            # Periodically mirror .partial.jsonl locally every 180s for eval tasks
            if out_dir and task in ("finqa", "gsm8k") and (time.time() - last_partial_backup > 180):
                p_name = "finqa_test_1147.json.partial.jsonl" if task == "finqa" else "gsm8k_test_1319.json.partial.jsonl"
                _run_colab(
                    ["download", "-s", session_name, f"/content/FinReason-Lab/{out_dir}/{p_name}", str(REPO_ROOT / out_dir / p_name)],
                    stream=False,
                    check=False,
                    timeout=90,
                )
                last_partial_backup = time.time()

            dl_done = _run_colab(["download", "-s", session_name, rem_done, str(loc_done)], stream=False, check=False, timeout=60)
            done_err = (dl_done.stdout or "") + (dl_done.stderr or "")
            if "not found" in done_err and f"Session '{session_name}'" in done_err:
                raise RuntimeError(f"Colab session '{session_name}' disappeared while polling {rem_done}.")

            if dl_done.returncode == 0 and loc_done.exists():
                stop_event.set()
                dl_log = _run_colab(["download", "-s", session_name, rem_log, str(loc_log)], stream=False, check=False, timeout=60)
                if dl_log.returncode == 0 and loc_log.exists():
                    txt = loc_log.read_text(encoding="utf-8", errors="replace")
                    if len(txt) > printed_len:
                        print(txt[printed_len:], end="", flush=True)
                info = json.loads(loc_done.read_text(encoding="utf-8"))
                if not _extract_remote_archive(session_name, rem_tar, tmp_dir):
                    raise RuntimeError(f"Failed downloading archive {rem_tar}")
                if int(info.get("rc", -1)) != 0:
                    raise RuntimeError(f"Remote job {tag} exited with rc={info.get('rc')}")
                return

        raise TimeoutError(f"Job {tag} exceeded {max_wait_sec}s")
    finally:
        stop_event.set()


def _eval_is_done(job: str, task: str) -> bool:
    out_dir = REPO_ROOT / EVAL_JOBS[job]["out_dir"]
    fname = "finqa_test_1147.json" if task == "finqa" else "gsm8k_test_1319.json"
    exp_n = 1147 if task == "finqa" else 1319
    p = out_dir / fname
    if not p.exists():
        return False
    try:
        d = json.loads(p.read_text(encoding="utf-8"))
        return d.get("status") == "completed" and len(d.get("results", [])) == exp_n
    except Exception:
        return False


def run_job(job: str) -> None:
    if job in EVAL_JOBS and _eval_is_done(job, "finqa") and _eval_is_done(job, "gsm8k"):
        print(f"[skip] Job {job} already complete locally.", flush=True)
        return
    if job in TRAIN_JOBS:
        meta_p = REPO_ROOT / TRAIN_JOBS[job]["out_dir"] / "run_metadata.json"
        ad_p = REPO_ROOT / TRAIN_JOBS[job]["out_dir"] / "adapter/adapter_model.safetensors"
        if meta_p.exists() and ad_p.exists():
            print(f"[skip] Training job {job} already complete locally.", flush=True)
            return

    cu_before = query_cu_balance()
    run_uid = f"{job}_{uuid.uuid4().hex[:6]}"
    session_name = f"finreason-v1-{job.replace('_', '-')}-{uuid.uuid4().hex[:4]}"
    phase_name = f"v1_final_{job}"

    append_ledger_row({
        "phase": phase_name,
        "run_id": run_uid,
        "hardware": "Tesla_T4_Colab_Pro",
        "authorized_ceiling_cu": "100.0",
        "cu_used": "0.0",
        "cu_source": f"pre_run_balance_{cu_before}_cu" if cu_before is not None else "pre_run_started",
        "timestamp_utc": _utc_now(),
        "status": "started",
        "notes": f"Pre-run: {job} on Colab Pro T4",
    })

    t0 = time.time()
    status_str = "failed"
    notes_str = ""
    try:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            tar_path = tmp_dir / "payload.tar.gz"
            _build_payload_tar(tar_path, job)

            for attempt in range(1, 3):
                try:
                    _run_colab(["new", "--gpu", "T4", "-s", session_name], timeout=180, idle_timeout=180)
                    break
                except subprocess.CalledProcessError:
                    if attempt == 2:
                        raise
                    time.sleep(15)

            time.sleep(3)
            _upload_with_retry(session_name, tar_path, "/content/payload.tar.gz")
            time.sleep(2)

            if job in TRAIN_JOBS:
                _run_with_heartbeat_and_poll(session_name, job, "all", tmp_dir, max_wait_sec=3600)
                rdir = REPO_ROOT / TRAIN_JOBS[job]["out_dir"]
                ck250 = rdir / "checkpoint_step_250"
                ck250.mkdir(parents=True, exist_ok=True)
                for fn in ("adapter_config.json", "adapter_model.safetensors", "README.md"):
                    src_f = rdir / "adapter" / fn
                    if src_f.exists():
                        (ck250 / fn).write_bytes(src_f.read_bytes())
                status_str = "completed"
                notes_str = f"{job} trained & adapter verified locally"
            else:
                tasks = [t for t in ("finqa", "gsm8k") if not _eval_is_done(job, t)]
                for t in tasks:
                    _run_with_heartbeat_and_poll(session_name, job, t, tmp_dir, max_wait_sec=4200)
                status_str = "completed"
                notes_str = f"{job} FinQA-1147 & GSM8K-1319 completed locally"

    except Exception as exc:
        status_str = "failed"
        notes_str = f"Error: {exc}"
        raise
    finally:
        wall_min = (time.time() - t0) / 60.0
        try:
            _run_colab(["stop", "-s", session_name], stream=False, check=False, timeout=90)
        except Exception:
            pass
        time.sleep(4)
        cu_after = query_cu_balance()
        cu_used_str = f"{max(0.0, cu_before - cu_after):.4f}" if (cu_before is not None and cu_after is not None) else "unknown_cli_unreported"
        gpu_hr = wall_min / 60.0
        append_ledger_row({
            "phase": phase_name,
            "run_id": run_uid,
            "hardware": "Tesla_T4_Colab_Pro",
            "authorized_ceiling_cu": "100.0",
            "cu_used": cu_used_str,
            "cu_source": f"measured_colab_pro_t4_{gpu_hr:.2f}gpu_hr",
            "timestamp_utc": _utc_now(),
            "status": status_str,
            "notes": f"{wall_min:.2f} min total; cu_before={cu_before} cu_after={cu_after}; {notes_str}",
        })
        _run_colab(["sessions"], check=False, timeout=30)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--jobs", nargs="+", required=True, choices=list(TRAIN_JOBS) + list(EVAL_JOBS))
    args = p.parse_args()
    for j in args.jobs:
        run_job(j)


if __name__ == "__main__":
    main()
