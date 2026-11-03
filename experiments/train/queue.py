"""Sequential training queue for the SPECTRUM journal revision.

Reads ``experiments/configs/train_queue.yaml`` (YAML ``<<:`` merge keys are
resolved by pyyaml) and runs each job in its own subprocess so MPS memory is
released between jobs. Per-job stdout/stderr goes to
``experiments/work/logs/train_<name>.log``; state transitions are recorded in
``experiments/work/logs/queue_status.json``.

Usage:
    python -m experiments.train.queue [--dry-run] [--wait-pid PID] [--config PATH]
    python -m experiments.train.queue --child JOB.json   # internal worker entry
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path

import yaml

from experiments.common import DATASETS, REPO, WORK

CONFIG = REPO / "experiments" / "configs" / "train_queue.yaml"
LOG_DIR = WORK / "logs"
STATUS_JSON = LOG_DIR / "queue_status.json"
SKIP_KEYS = {"name", "model", "env", "augmentations"}


def load_config(path: Path) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def resolved_jobs(cfg: dict) -> list[dict]:
    return [dict(j) for j in cfg["jobs"]]


RUNS = REPO / "runs_v2"
MIN_FREE_GB = 40      # free space on the system volume (swap lives there) required to start/resume a job
MAX_RETRIES = 3       # automatic resumes after a signal kill (e.g. macOS memory-pressure SIGKILL)


def job_args(job: dict) -> dict:
    """Keys passed through to YOLO.train(**args), plus name. ``project`` is made absolute because
    ultralytics nests a relative project under runs/<task>/."""
    a = {k: v for k, v in job.items() if k not in SKIP_KEYS} | {"name": job["name"]}
    a["project"] = str(RUNS)
    return a


def free_gb(path: str = "/") -> float:
    st = os.statvfs(path)
    return st.f_bavail * st.f_frsize / 2**30


def wait_for_disk(poll: float = 300.0) -> None:
    while (f := free_gb()) < MIN_FREE_GB:
        print(f"[queue] only {f:.1f} GB free on / (< {MIN_FREE_GB}); waiting ...", flush=True)
        time.sleep(poll)


def update_status(name: str, state: str, **kw) -> None:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    st = json.loads(STATUS_JSON.read_text()) if STATUS_JSON.exists() else {}
    st[name] = {"state": state, "time": time.strftime("%Y-%m-%d %H:%M:%S"), **kw}
    STATUS_JSON.write_text(json.dumps(st, indent=2) + "\n")


def wait_for_pid(pid: int, poll: float = 30.0) -> None:
    print(f"[queue] waiting for PID {pid} to exit ...", flush=True)
    while True:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            print(f"[queue] PID {pid} exited.", flush=True)
            return
        except PermissionError:
            pass  # exists but not ours
        time.sleep(poll)


def count_labels(root: Path) -> dict[str, int]:
    return {
        s: len([p for p in (root / s / "labels").iterdir() if p.is_file() and not p.name.startswith(".")])
        for s in ("train", "val", "test")
        if (root / s / "labels").is_dir()
    }


def verify_seg_complete() -> bool:
    src, out = count_labels(DATASETS / "DS2R"), count_labels(DATASETS / "DS2R_seg")
    ok = all(out.get(s, 0) == src.get(s, 0) for s in ("train", "val", "test"))
    print(f"[queue] DS2R_seg label check: src={src} seg={out} -> {'OK' if ok else 'INCOMPLETE'}", flush=True)
    return ok


def epochs_done(name: str) -> int:
    f = RUNS / name / "results.csv"
    if not f.exists():
        return 0
    with open(f) as fh:
        return sum(1 for _ in csv.reader(fh)) - 1


def run_job(job: dict) -> int:
    """Spawn the worker subprocess; return its exit code."""
    name = job["name"]
    spec = REPO / "experiments" / "work" / f".job_{name}.json"
    spec.write_text(json.dumps(job))
    log = LOG_DIR / f"train_{name}.log"
    env = os.environ.copy() | {k: str(v) for k, v in (job.get("env") or {}).items()}
    print(f"[queue] starting {name} (log: {log})", flush=True)
    with open(log, "a") as lf:
        rc = subprocess.call([sys.executable, "-m", "experiments.train.queue", "--child", str(spec)],
                             cwd=REPO, env=env, stdout=lf, stderr=subprocess.STDOUT)
    spec.unlink(missing_ok=True)
    return rc


def release_mps(_trainer=None) -> None:
    """Return cached MPS allocator blocks to the OS. Numerically inert: frees only unused cache."""
    import gc
    import torch
    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()


def with_mps_release(model):
    for event in ("on_train_epoch_end", "on_fit_epoch_end"):
        model.add_callback(event, release_mps)
    return model


def child_main(spec_path: str) -> int:
    """Worker: build model + transforms, run one training job."""
    job = json.loads(Path(spec_path).read_text())
    run_dir = RUNS / job["name"]
    last_pt = run_dir / "weights" / "last.pt"
    args = job_args(job)
    try:
        from ultralytics import YOLO
        if last_pt.exists() and 0 < epochs_done(job["name"]) < int(args.get("epochs", 100)):
            print(f"[child] resuming from {last_pt}", flush=True)
            # save_dir/workers are resume-overridable in ultralytics; everything else comes from the checkpoint
            with_mps_release(YOLO(str(last_pt))).train(resume=True, save_dir=str(run_dir), workers=args["workers"])
            return 0
        if run_dir.exists() and epochs_done(job["name"]) == 0:
            # leftover dir from a crash before the first epoch / a FAILED marker: restart in place,
            # otherwise ultralytics would silently write to runs_v2/<name>2
            args["exist_ok"] = True
            (run_dir / "FAILED.txt").unlink(missing_ok=True)
        augs = job.get("augmentations")
        if augs:
            cfg = load_config(CONFIG)
            specs = cfg["augmentation_sets"][augs]
            import albumentations as A
            transforms = [getattr(A, s.pop("type"))(**s) for s in (dict(x) for x in specs)]
            args["augmentations"] = transforms
            print(f"[child] custom augmentations applied: {[type(t).__name__ for t in transforms]}", flush=True)
        with_mps_release(YOLO(job["model"])).train(**args)
        return 0
    except Exception:
        (run_dir).mkdir(parents=True, exist_ok=True)
        (run_dir / "FAILED.txt").write_text(traceback.format_exc()[-4000:])
        raise


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, default=CONFIG)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--wait-pid", type=int, default=None)
    ap.add_argument("--child", default=None, help=argparse.SUPPRESS)
    args = ap.parse_args()

    if args.child:
        sys.exit(child_main(args.child))

    cfg = load_config(args.config)
    jobs = resolved_jobs(cfg)
    if args.dry_run:
        for j in jobs:
            print(json.dumps(j, default=str, sort_keys=True))
        print(f"[dry-run] {len(jobs)} jobs resolved")
        return

    if args.wait_pid:
        wait_for_pid(args.wait_pid)
        if not verify_seg_complete():
            print("[queue] ERROR: DS2R_seg labels incomplete; aborting queue.", flush=True)
            update_status("_queue", "aborted", reason="DS2R_seg incomplete")
            sys.exit(2)

    for job in jobs:
        name = job["name"]
        args_j = job_args(job)
        epochs = int(args_j.get("epochs", 100))
        done = epochs_done(name)
        if done >= epochs:
            print(f"[queue] SKIP {name}: results.csv has {done} >= {epochs} epochs", flush=True)
            update_status(name, "skipped", reason=f"already finished ({done} epochs)")
            continue
        model_path = Path(job["model"])
        if not model_path.is_absolute():
            model_path = REPO / model_path
        if not model_path.exists():
            print(f"[queue] FAIL {name}: model {model_path} missing (dependency not ready)", flush=True)
            update_status(name, "failed", reason=f"missing model {model_path}", rc=1)
            run_dir = RUNS / name
            run_dir.mkdir(parents=True, exist_ok=True)
            (run_dir / "FAILED.txt").write_text(f"missing model: {model_path}\n")
            continue
        t0 = time.time()
        for attempt in range(MAX_RETRIES + 1):
            wait_for_disk()
            update_status(name, "running", attempt=attempt, free_gb=round(free_gb(), 1))
            rc = run_job(job)
            # retry only after a signal kill: resumes from last.pt, or restarts in place if no epoch finished
            if rc >= 0 or attempt == MAX_RETRIES:
                break
            print(f"[queue] {name} killed by signal {-rc} after {epochs_done(name)} epochs; resuming "
                  f"(retry {attempt + 1}/{MAX_RETRIES})", flush=True)
        update_status(name, "finished" if rc == 0 else "failed", rc=rc, wall_s=round(time.time() - t0, 1),
                      attempts=attempt + 1)
        print(f"[queue] {name} {'OK' if rc == 0 else f'FAILED rc={rc}'}", flush=True)

    update_status("_queue", "done")
    print("[queue] all jobs processed", flush=True)


if __name__ == "__main__":
    main()
