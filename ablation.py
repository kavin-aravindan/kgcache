#!/usr/bin/env python3
# Python 3.10
import os, sys, subprocess, json, datetime

PY = sys.executable
SCRIPT = "govreport.py"

# ---------------- Baseline (matches govreport.py defaults) --------------------
BASELINE = {
    "model": "togethercomputer/Llama-2-7B-32K-Instruct",
    "split": "test",
    "num_examples": 5,
    "max_source_tokens": 4096,
    "max_new_tokens": 256,
    "proj_dim": 64,
    "knn_k": 8,
    "tau": 0.85,
    "dump_clusters": "first",   # "none" | "first" | "all"
}

# ---------------- Ablation values (include baseline; runner skips duplicates) --
TAU_VALUES  = [0.60, 0.70, 0.80, 0.85, 0.90, 0.95]     # 5 vals
K_VALUES    = [4, 8, 16, 32]                         # 3 vals
PROJ_VALUES = [32, 64, 128]                      # given

ROOT_OUT = "ablation_runs"
os.makedirs(ROOT_OUT, exist_ok=True)

def ftag(x: float) -> str:
    """filesystem-friendly float tag: 0.80 -> 0p80"""
    s = f"{x:.4g}"  # compact but stable-ish
    return s.replace(".", "p").replace("-", "m")

def write_run_args(path, cfg: dict):
    with open(os.path.join(path, "run_args.txt"), "w") as f:
        for k in sorted(cfg):
            f.write(f"{k}={cfg[k]}\n")

def run_one(outdir: str, cfg: dict):
    os.makedirs(outdir, exist_ok=True)
    # resume-friendly: skip if summary already exists
    if os.path.exists(os.path.join(outdir, "summary.json")):
        print(f"[skip] {outdir} (summary.json exists)")
        return 0

    args = [
        PY, "-u", SCRIPT,
        "--model", cfg["model"],
        "--split", cfg["split"],
        "--num-examples", str(cfg["num_examples"]),
        "--max-source-tokens", str(cfg["max_source_tokens"]),
        "--max-new-tokens", str(cfg["max_new_tokens"]),
        "--proj-dim", str(cfg["proj_dim"]),
        "--knn-k", str(cfg["knn_k"]),
        "--tau", str(cfg["tau"]),
        "--dump-clusters", cfg["dump_clusters"],
        "--out-dir", outdir,
    ]
    write_run_args(outdir, cfg)
    print(f"[run] tau={cfg['tau']}  k={cfg['knn_k']}  dim={cfg['proj_dim']}  -> {outdir}")
    with open(os.path.join(outdir, "stdout.log"), "wb") as logf:
        proc = subprocess.run(args, stdout=logf, stderr=subprocess.STDOUT)
    if proc.returncode != 0:
        print(f"[error] failed: {outdir} (see stdout.log)")
    return proc.returncode

def main():
    ts = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    manifest_path = os.path.join(ROOT_OUT, f"runs_manifest_{ts}.jsonl")
    n_err = 0

    # 0) Baseline
    base_dir = os.path.join(ROOT_OUT, "baseline")
    n_err += run_one(base_dir, BASELINE.copy())
    with open(manifest_path, "a") as mf:
        mf.write(json.dumps({"kind": "baseline", "out_dir": base_dir, "cfg": BASELINE}) + "\n")

    # 1) τ ablation (vary tau, hold k and dim at baseline)
    tau_root = os.path.join(ROOT_OUT, "ablate_tau")
    os.makedirs(tau_root, exist_ok=True)
    for tau in TAU_VALUES:
        if abs(tau - BASELINE["tau"]) < 1e-12:
            # Keep a copy under ablate_tau for symmetry, but skip the extra run
            continue
        cfg = BASELINE.copy()
        cfg["tau"] = float(tau)
        outdir = os.path.join(tau_root, f"tau{ftag(tau)}")
        n_err += run_one(outdir, cfg)
        with open(manifest_path, "a") as mf:
            mf.write(json.dumps({"kind": "tau", "value": tau, "out_dir": outdir, "cfg": cfg}) + "\n")

    # 2) kNN-k ablation (vary k, hold tau and dim at baseline)
    k_root = os.path.join(ROOT_OUT, "ablate_knn_k")
    os.makedirs(k_root, exist_ok=True)
    for k in K_VALUES:
        if int(k) == int(BASELINE["knn_k"]):
            continue
        cfg = BASELINE.copy()
        cfg["knn_k"] = int(k)
        outdir = os.path.join(k_root, f"k{k}")
        n_err += run_one(outdir, cfg)
        with open(manifest_path, "a") as mf:
            mf.write(json.dumps({"kind": "knn_k", "value": k, "out_dir": outdir, "cfg": cfg}) + "\n")

    # 3) proj-dim ablation (vary dim, hold tau and k at baseline)
    dim_root = os.path.join(ROOT_OUT, "ablate_proj_dim")
    os.makedirs(dim_root, exist_ok=True)
    for d in PROJ_VALUES:
        if int(d) == int(BASELINE["proj_dim"]):
            continue
        cfg = BASELINE.copy()
        cfg["proj_dim"] = int(d)
        outdir = os.path.join(dim_root, f"dim{d}")
        n_err += run_one(outdir, cfg)
        with open(manifest_path, "a") as mf:
            mf.write(json.dumps({"kind": "proj_dim", "value": d, "out_dir": outdir, "cfg": cfg}) + "\n")

    print(f"\n[done] ablation complete. root={ROOT_OUT}")
    print(f"[info] manifest -> {manifest_path}")
    if n_err:
        print(f"[warn] {n_err} run(s) returned nonzero; check their stdout.log")

if __name__ == "__main__":
    main()
