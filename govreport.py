# govreport.py
# Python 3.10
import os, time, math, json, argparse, statistics as stats
from typing import Dict, Tuple, List

import torch
import torch.nn.functional as F
from datasets import load_dataset
import evaluate
from transformers import AutoTokenizer, AutoModelForCausalLM

from keygraph_cache import KeygraphCache, KeygraphCacheConfig

# ----------------------------- utils ------------------------------------------

def cuda_mem_mb(x: int) -> float: return x / (1024**2)

def reset_vram():
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()

def vram_peaks() -> Dict[str, float]:
    if not torch.cuda.is_available():
        return {"peak_alloc_MB": float("nan"), "peak_reserved_MB": float("nan")}
    torch.cuda.synchronize()
    return {
        "peak_alloc_MB": round(cuda_mem_mb(torch.cuda.max_memory_allocated()), 2),
        "peak_reserved_MB": round(cuda_mem_mb(torch.cuda.max_memory_reserved()), 2),
    }

def pick_text_fields(split):
    cols = split.column_names
    text_col = "document" if "document" in cols else (cols[0])
    summ_col = "summary"  if "summary"  in cols else (cols[-1] if cols[-1] != text_col else cols[-2])
    return text_col, summ_col

def make_prompt(tokenizer, document: str) -> str:
    if hasattr(tokenizer, "apply_chat_template"):
        messages = [
            {"role": "system", "content": "You are a precise scientific summarizer."},
            {"role": "user", "content": "Summarize this government report into 4–6 sentences focusing on the main findings, methods, and implications.\n\n" + document},
        ]
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    return f"Summarize the following government report into 4–6 sentences:\n\n{document}\n\nSummary:"

def truncate_to_tokens(tokenizer, text: str, max_tokens: int) -> str:
    if max_tokens <= 0:
        return text
    ids = tokenizer(text, truncation=True, max_length=max_tokens, add_special_tokens=False)["input_ids"]
    return tokenizer.decode(ids, skip_special_tokens=True)

def model_ctx_size(model) -> int:
    return int(getattr(model.config, "max_position_embeddings", 2048))

def prompt_overhead_tokens(tokenizer) -> int:
    empty_prompt = make_prompt(tokenizer, "")
    return len(tokenizer(empty_prompt, add_special_tokens=False)["input_ids"])

def decode_greedy(logits):  # greedy for stability
    return torch.argmax(logits, dim=-1, keepdim=True)

# ------------------------- generation paths -----------------------------------

@torch.inference_mode()
def baseline_generate(model, input_ids: torch.Tensor, max_new_tokens: int) -> Tuple[torch.Tensor, Dict]:
    device = input_ids.device

    # prefill
    reset_vram()
    t0 = time.time()
    out = model(input_ids=input_ids, use_cache=True, return_dict=True)
    pkv = out.past_key_values
    prefill_stats = {"time_s": round(time.time() - t0, 3), **vram_peaks()}

    # decode
    reset_vram()
    t0 = time.time()
    cur = input_ids
    pos = input_ids.shape[1]
    logits = out.logits[:, -1, :]
    next_id = decode_greedy(logits)
    cur = torch.cat([cur, next_id], dim=-1)
    pos += 1

    for _ in range(max_new_tokens - 1):
        last = cur[:, -1:]
        pos_ids = torch.arange(pos - 1, pos, device=device).unsqueeze(0)
        out = model(
            input_ids=last,
            position_ids=pos_ids,
            past_key_values=pkv,   # transformers==4.36.2
            use_cache=True,
            return_dict=True,
        )
        pkv = out.past_key_values
        logits = out.logits[:, -1, :]
        next_id = decode_greedy(logits)
        cur = torch.cat([cur, next_id], dim=-1)
        pos += 1

    decode_stats = {"time_s": round(time.time() - t0, 3), **vram_peaks()}
    return cur, {"prefill": prefill_stats, "decode": decode_stats}

@torch.inference_mode()
def keygraph_generate(model, tokenizer, prompt_str: str, kg_cfg: KeygraphCacheConfig,
                      max_new_tokens: int, dump_clusters_for_idx: int | None,
                      out_dir: str | None):
    kg = KeygraphCache(model, kg_cfg)

    # prefill + build
    reset_vram()
    t0 = time.time()
    tok = tokenizer(prompt_str, return_tensors="pt").to(model.device)
    out = model(**tok, use_cache=True, return_dict=True)
    pkv = out.past_key_values
    kg.build_from_past(pkv)
    prefill_stats = {"time_s": round(time.time() - t0, 3), **vram_peaks()}

    # optional: dump per-layer cluster report
    if dump_clusters_for_idx is not None and out_dir is not None:
        rep = kg.get_cluster_reports()
        os.makedirs(out_dir, exist_ok=True)
        with open(os.path.join(out_dir, f"clusters_ex{dump_clusters_for_idx}.json"), "w") as f:
            json.dump(rep, f, indent=2)

    # decode via reps-only attention
    reset_vram()
    t0 = time.time()
    kg.enable()
    input_ids = tok["input_ids"]
    device = input_ids.device
    pos = input_ids.shape[1]
    cur = input_ids
    for _ in range(max_new_tokens):
        last = cur[:, -1:]
        pos_ids = torch.arange(pos, pos + 1, device=device).unsqueeze(0)
        out = model(input_ids=last, position_ids=pos_ids, use_cache=False, return_dict=True)
        logits = out.logits[:, -1, :]
        next_id = decode_greedy(logits)
        cur = torch.cat([cur, next_id], dim=-1)
        pos += 1
    kg.disable()
    decode_stats = {"time_s": round(time.time() - t0, 3), **vram_peaks()}

    return cur, {"prefill": prefill_stats, "decode": decode_stats}

# ------------------------------ main ------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="GovReport eval: Base vs KeyGraph with VRAM + (optional) cluster dumps")
    parser.add_argument("--model", type=str, default="TinyLlama/TinyLlama-1.1B-Chat-v1.0")
    parser.add_argument("--split", type=str, default="test")
    parser.add_argument("--num-examples", type=int, default=25)
    parser.add_argument("--max-source-tokens", type=int, default=1536, help="0 => auto-fit to context")
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--out-dir", type=str, default="kg_eval_out")

    # KeyGraph knobs
    parser.add_argument("--proj-dim", type=int, default=64)
    parser.add_argument("--knn-k", type=int, default=8)
    parser.add_argument("--tau", type=float, default=0.85)

    # FAISS knobs
    parser.add_argument("--use-faiss", action="store_true", default=True)
    parser.add_argument("--no-faiss", dest="use_faiss", action="store_false")
    parser.add_argument("--faiss-use-ivf", action="store_true", default=True)
    parser.add_argument("--no-faiss-ivf", dest="faiss_use_ivf", action="store_false")
    parser.add_argument("--faiss-nlist", type=int, default=1024)
    parser.add_argument("--faiss-nprobe", type=int, default=32)
    parser.add_argument("--faiss-switch-threshold", type=int, default=4096)

    # Cluster dumps: none | first | all
    parser.add_argument("--dump-clusters", type=str, choices=["none", "first", "all"], default="first")

    args = parser.parse_args()

    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    DTYPE = torch.float16 if torch.cuda.is_available() else torch.float32

    tokenizer = AutoTokenizer.from_pretrained(args.model, use_fast=True)
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=DTYPE).to(DEVICE)
    model.eval()

    # auto-fit source tokens if requested
    if args.max_source_tokens == 0:
        ctx = model_ctx_size(model)
        overhead = prompt_overhead_tokens(tokenizer)
        safety = 8
        args.max_source_tokens = max(32, ctx - args.max_new_tokens - overhead - safety)
        print(f"[auto] max_source_tokens={args.max_source_tokens} (ctx={ctx}, overhead={overhead})")

    rouge = evaluate.load("rouge")
    ds = load_dataset("ccdv/govreport-summarization", split=args.split)
    text_col, summ_col = pick_text_fields(ds)

    base_preds, base_refs, kg_preds, kg_refs = [], [], [], []
    logs: List[Dict] = []

    os.makedirs(args.out_dir, exist_ok=True)

    # iterate with enumerate -> we have idx
    for idx, row in enumerate(ds):
        if idx >= args.num_examples:
            break

        doc = row[text_col]
        ref = row[summ_col]

        doc_trim = truncate_to_tokens(tokenizer, doc, args.max_source_tokens)
        prompt = make_prompt(tokenizer, doc_trim)

        tok = tokenizer(prompt, return_tensors="pt").to(DEVICE)

        # ---------------- base
        out_ids_base, mem_base = baseline_generate(model, tok["input_ids"], args.max_new_tokens)
        pred_base = tokenizer.decode(out_ids_base[0], skip_special_tokens=True)
        if pred_base.startswith(prompt):  # strip echoed prompt if any
            pred_base = pred_base[len(prompt):]
        base_preds.append(pred_base); base_refs.append(ref)

        # ---------------- keygraph
        kg_cfg = KeygraphCacheConfig(
            proj_dim=args.proj_dim, knn_k=args.knn_k, tau=args.tau,
            dtype=DTYPE, device=DEVICE, seed=0,
            use_faiss=args.use_faiss, faiss_use_ivf=args.faiss_use_ivf,
            faiss_nlist=args.faiss_nlist, faiss_nprobe=args.faiss_nprobe,
            faiss_switch_threshold=args.faiss_switch_threshold,
        )
        dump_idx = None
        if args.dump_clusters == "all" or (args.dump_clusters == "first" and idx == 0):
            dump_idx = idx

        out_ids_kg, mem_kg = keygraph_generate(
            model, tokenizer, prompt, kg_cfg, args.max_new_tokens, dump_idx, args.out_dir
        )
        pred_kg = tokenizer.decode(out_ids_kg[0], skip_special_tokens=True)
        if pred_kg.startswith(prompt):
            pred_kg = pred_kg[len(prompt):]
        kg_preds.append(pred_kg); kg_refs.append(ref)

        rec = {
            "idx": idx,
            "in_tokens": int(tok["input_ids"].shape[1]),
            "base_prefill_peak_alloc_MB": mem_base["prefill"]["peak_alloc_MB"],
            "base_prefill_peak_reserved_MB": mem_base["prefill"]["peak_reserved_MB"],
            "base_decode_peak_alloc_MB": mem_base["decode"]["peak_alloc_MB"],
            "base_decode_peak_reserved_MB": mem_base["decode"]["peak_reserved_MB"],
            "kg_prefill_peak_alloc_MB": mem_kg["prefill"]["peak_alloc_MB"],
            "kg_prefill_peak_reserved_MB": mem_kg["prefill"]["peak_reserved_MB"],
            "kg_decode_peak_alloc_MB": mem_kg["decode"]["peak_alloc_MB"],
            "kg_decode_peak_reserved_MB": mem_kg["decode"]["peak_reserved_MB"],
            "base_prefill_time_s": mem_base["prefill"]["time_s"],
            "base_decode_time_s": mem_base["decode"]["time_s"],
            "kg_prefill_time_s": mem_kg["prefill"]["time_s"],
            "kg_decode_time_s": mem_kg["decode"]["time_s"],
        }
        logs.append(rec)

        print(f"[{idx+1}/{args.num_examples}] tokens={rec['in_tokens']} "
              f"base(dec) {rec['base_decode_peak_alloc_MB']}MB vs "
              f"kg(dec) {rec['kg_decode_peak_alloc_MB']}MB")

        reset_vram()

    # ROUGE
    base_scores = rouge.compute(predictions=base_preds, references=base_refs, use_stemmer=True)
    kg_scores = rouge.compute(predictions=kg_preds, references=kg_refs, use_stemmer=True)

    def avg(key): return round(stats.mean([r[key] for r in logs]), 2) if logs else float("nan")

    summary = {
        "rouge_base": base_scores,
        "rouge_keygraph": kg_scores,
        "avg_base_prefill_peak_alloc_MB": avg("base_prefill_peak_alloc_MB"),
        "avg_base_decode_peak_alloc_MB": avg("base_decode_peak_alloc_MB"),
        "avg_kg_prefill_peak_alloc_MB": avg("kg_prefill_peak_alloc_MB"),
        "avg_kg_decode_peak_alloc_MB": avg("kg_decode_peak_alloc_MB"),
        "avg_base_prefill_time_s": avg("base_prefill_time_s"),
        "avg_base_decode_time_s": avg("base_decode_time_s"),
        "avg_kg_prefill_time_s": avg("kg_prefill_time_s"),
        "avg_kg_decode_time_s": avg("kg_decode_time_s"),
        "config": vars(args),
    }

    with open(os.path.join(args.out_dir, "per_example_vram.jsonl"), "w") as f:
        for r in logs:
            f.write(json.dumps(r) + "\n")
    with open(os.path.join(args.out_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    print("\n=== ROUGE (Base) ===")
    for k, v in base_scores.items(): print(f"{k}: {v:.4f}")
    print("\n=== ROUGE (KeyGraph) ===")
    for k, v in kg_scores.items(): print(f"{k}: {v:.4f}")
    print("\n=== VRAM (averages) ===")
    print(f"Base decode peak alloc (MB): {summary['avg_base_decode_peak_alloc_MB']}")
    print(f"KeyGraph decode peak alloc (MB): {summary['avg_kg_decode_peak_alloc_MB']}")
    print(f"Base prefill peak alloc (MB): {summary['avg_base_prefill_peak_alloc_MB']}")
    print(f"KeyGraph prefill peak alloc (MB): {summary['avg_kg_prefill_peak_alloc_MB']}")
    print(f"\nWrote results to: {args.out_dir}/")

if __name__ == "__main__":
    main()
