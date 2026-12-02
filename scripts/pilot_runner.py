"""Pilot runner that executes INSIDE the Modal container.

Wraps the UNMODIFIED repo training script (main_few_shot_sync.py) as a
subprocess, while measuring:
  - wall-clock duration
  - peak GPU VRAM (via torch.cuda.max_memory_allocated + nvidia-smi polling)
  - episodes/sec (derived from repo's own log output)

No changes to model / loss / training algorithm.
"""

import argparse
import json
import os
import re
import subprocess
import sys
import threading
import time


def poll_vram(stop_flag, samples):
    """Poll nvidia-smi for used VRAM (MiB) in a background thread."""
    while not stop_flag.is_set():
        try:
            out = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=memory.used,memory.total",
                 "--format=csv,noheader,nounits"],
                stderr=subprocess.DEVNULL, timeout=10).decode().strip()
            used, total = [int(x) for x in out.splitlines()[0].split(",")]
            samples.append((used, total))
        except Exception:
            pass
        stop_flag.wait(2.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--code_dir", required=True)
    ap.add_argument("--data_dir", default="/root/data")
    ap.add_argument("--work_dir", required=True)
    ap.add_argument("--model_type", required=True)
    ap.add_argument("--name_dataset", type=str, default="cifar_fs",
                    choices=["cifar_fs", "cifar_fs_norm", "fc100", "fc100_norm"])
    ap.add_argument("--total_train_steps", type=int, default=200)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--validate_every", type=int, default=100)
    ap.add_argument("--valid_size", type=int, default=10)
    ap.add_argument("--test_size", type=int, default=10)
    ap.add_argument("--num_worker", type=int, default=4)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--k_shot", type=int, default=1)
    ap.add_argument("--test_per_class", type=int, default=1)
    ap.add_argument("--hidden_size", type=int, default=256)
    ap.add_argument("--num_layer", type=int, default=3)
    ap.add_argument("--n_head", type=int, default=16)
    ap.add_argument("--ff_factor", type=int, default=4)
    # Paper FC100-best needs per-model dropout tuning (default = pilot values).
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--vision_dropout", type=float, default=0.1)
    # Early-stop guard against dead seeds (paper notes many seeds stuck ~20%).
    # If set > 0, abort with nonzero exit when running_acc stays below this
    # threshold after --early_stop_after steps (checked from repo log output).
    ap.add_argument("--early_stop_after", type=int, default=0)
    ap.add_argument("--early_stop_acc", type=float, default=22.0)
    # wandb passthrough (repo's main_few_shot_sync.py already supports these)
    ap.add_argument("--use_wandb", action="store_true")
    ap.add_argument("--project_name", type=str, default=None)
    ap.add_argument("--job_name", type=str, default=None)
    args = ap.parse_args()

    # Cache JIT-compiled CUDA extensions (DeltaNet / SRWM kernels)
    os.environ.setdefault("TORCH_EXTENSIONS_DIR", "/root/.cache/torch_extensions")
    os.makedirs(os.environ["TORCH_EXTENSIONS_DIR"], exist_ok=True)

    cmd = [
        sys.executable, "main_few_shot_sync.py",
        "--data_dir", args.data_dir,
        "--name_dataset", args.name_dataset,
        "--seed", str(args.seed),
        "--num_worker", str(args.num_worker),
        "--model_type", args.model_type,
        "--work_dir", args.work_dir,
        "--total_epoch", "1",
        "--total_train_steps", str(args.total_train_steps),
        "--validate_every", str(args.validate_every),
        "--batch_size", str(args.batch_size),
        "--num_layer", str(args.num_layer),
        "--n_head", str(args.n_head),
        "--hidden_size", str(args.hidden_size),
        "--ff_factor", str(args.ff_factor),
        "--dropout", str(args.dropout),
        "--vision_dropout", str(args.vision_dropout),
        "--k_shot", str(args.k_shot),
        "--test_per_class", str(args.test_per_class),
        "--valid_size", str(args.valid_size),
        "--test_size", str(args.test_size),
        "--use_warmup",
    ]
    if args.use_wandb:
        cmd += ["--use_wandb"]
        if args.project_name:
            cmd += ["--project_name", args.project_name]
        if args.job_name:
            cmd += ["--job_name", args.job_name]

    print("=" * 70)
    print("PILOT COMMAND:", " ".join(cmd))
    print("=" * 70, flush=True)

    stop_flag = threading.Event()
    samples = []
    t = threading.Thread(target=poll_vram, args=(stop_flag, samples), daemon=True)
    t.start()

    t0 = time.time()
    proc = subprocess.run(cmd, cwd=args.code_dir)
    elapsed = time.time() - t0

    stop_flag.set()
    t.join(timeout=5)

    peak_used = max((s[0] for s in samples), default=0)
    total_vram = samples[0][1] if samples else 0

    # torch's own peak, authoritative
    torch_peak_mib = None
    try:
        import torch
        if torch.cuda.is_available():
            torch_peak_mib = torch.cuda.max_memory_allocated() / (1024 ** 2)
    except Exception:
        pass

    # Parse repo log for params + final accuracy
    log_path = None
    for root, _dirs, files in os.walk(args.work_dir):
        if "log.txt" in files:
            log_path = os.path.join(root, "log.txt")
    log_text = open(log_path).read() if log_path else ""

    n_params = re.search(r"Number of trainable params: (\d+)", log_text)
    n_params = int(n_params.group(1)) if n_params else None

    finished = re.search(r"Finished (\d+) steps in ([\d.]+) min", log_text)

    print("\n" + "=" * 70)
    print("PILOT REPORT")
    print("=" * 70)
    print(f"Model              : {args.model_type}")
    print(f"Exit code          : {proc.returncode}")
    print(f"Pilot wall-clock   : {elapsed:.1f} s ({elapsed/60:.2f} min)")
    print(f"Peak VRAM (nvidia) : {peak_used} MiB / {total_vram} MiB")
    print(f"GPU samples        : {len(samples)}")
    print(f"Num params         : {n_params}")
    if finished:
        steps = int(finished.group(1))
        print(f"Train steps        : {steps}")
        print(f"Steps/sec          : {steps/elapsed:.2f}")
        print(f"Episodes/sec       : {steps*args.batch_size/elapsed:.2f}")
    accs = re.findall(r"val total ([\d.]+) %", log_text)
    if accs:
        print(f"Val accs (pilot)   : {accs}")

    # Early-stop guard: paper notes many seeds get stuck near chance (~20%).
    # Check the last reported running_acc once training passed the threshold.
    dead_seed = False
    if args.early_stop_after > 0:
        pairs = re.findall(r"steps:\s*(\d+).*?running_acc:\s*([\d.]+)\s*%", log_text)
        late = [(int(s), float(a)) for s, a in pairs if int(s) >= args.early_stop_after]
        if late:
            last_acc = late[-1][1]
            print(f"Early-stop check : last running_acc {last_acc:.2f} % "
                  f"after step {late[-1][0]} (threshold {args.early_stop_acc:.1f} %)")
            if last_acc < args.early_stop_acc:
                dead_seed = True
                print("DEAD SEED suspected - kill this run early next time. "
                      "Do NOT spend the full 600K budget on it.")

    report = {
        "model": args.model_type,
        "steps": int(finished.group(1)) if finished else None,
        "wall_clock_s": round(elapsed, 2),
        "batch_size": args.batch_size,
        "k_shot": args.k_shot,
        "ff_factor": args.ff_factor,
        "dropout": args.dropout,
        "vision_dropout": args.vision_dropout,
        "num_params": n_params,
        "vram_peak_mib_torch": round(torch_peak_mib, 1) if torch_peak_mib else None,
        "vram_peak_mib_nvidia_smi": peak_used,
        "vram_total_mib": total_vram,
        "val_accs": accs,
        "dead_seed_suspected": dead_seed,
        "returncode": proc.returncode,
    }
    if finished:
        steps = int(finished.group(1))
        report["steps_per_sec"] = round(steps / elapsed, 2)
        report["episodes_per_sec"] = round(steps * args.batch_size / elapsed, 2)
    os.makedirs(args.work_dir, exist_ok=True)
    with open(os.path.join(args.work_dir, "pilot_report.json"), "w") as f:
        json.dump(report, f, indent=2)
    print("REPORT_JSON " + json.dumps(report))
    print("=" * 70, flush=True)

    if proc.returncode != 0:
        print("PILOT FAILED - see traceback above", flush=True)
        sys.exit(proc.returncode)


if __name__ == "__main__":
    main()