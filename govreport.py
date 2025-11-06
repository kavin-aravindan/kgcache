# eval_govreport.py
# Python 3.10
import os, time, math, json
from dataclasses import dataclass, asdict
from typing import Dict, List, Tuple, Optional

import torch
import torch.nn.functional as F
from datasets import load_dataset
import evaluate
from transformers import AutoTokenizer, AutoModelForCausalLM

from keygraph_cache import KeygraphCache, KeygraphCacheConfig

MODEL = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"  # same model for both arms
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE = torch.float16 if torch.cuda.is_available() else torch.float32

# ------------------------- helpers --------------------------------------------

def cuda_mem_mb(x: int) -> float:
    return x / (1024**2)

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

def current_vram() -> Dict[str, float]:
    if not torch.cuda.is_available():
        return {"alloc_MB": float("nan"), "reserved_MB": float("nan")}
    torch.cuda.synchronize()
    return {
        "alloc_MB": round(cuda_mem_mb(torch.cuda.memory_allocated()), 2),
        "reserved_MB": round(cuda_mem_mb(torch.cuda.memory_reserved()), 2),
    }

def model_ctx_size(model):
    # TinyLlama == 2048; works for others too
    return int(getattr(model.config, "max_position_embeddings", 2048))

def prompt_overhead_tokens(tokenizer):
    # how many tokens the chat wrapper consumes (system+user+assist roles, etc.)
    empty_prompt = make_prompt(tokenizer, "")
    return len(tokenizer(empty_prompt, add_special_tokens=False)["input_ids"])


def pick_text_fields(dataset_split):
    cols = dataset_split.column_names
    # GovReport usually: "document", "summary"
    text_col = "document" if "document" in cols else ("report" if "report" in cols else ("text" if "text" in cols else cols[0]))
    summ_col = "summary" if "summary" in cols else ("abstract" if "abstract" in cols else ("highlights" if "highlights" in cols else cols[-1]))
    if text_col == summ_col:
        # fallback: assume last is summary
        summ_col = cols[-1]
    return text_col, summ_col

def make_prompt(tokenizer, document: str) -> str:
    # chat template if available
    if hasattr(tokenizer, "apply_chat_template"):
        messages = [
            {"role": "system", "content": "You are a precise scientific summarizer."},
            {"role": "user", "content": "Summarize this government report into 4–6 sentences focusing on the main findings, methods, and implications.\n\n" + document},
        ]
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    return f"Summarize the following government report into 4–6 sentences:\n\n{document}\n\nSummary:"

def decode_greedy(logits):
    return torch.argmax(logits, dim=-1, keepdim=True)

# ------------------------- baseline (full KV) ---------------------------------

@torch.inference_mode()
def baseline_generate(model, input_ids: torch.Tensor, max_new_tokens: int):
    device = input_ids.device

    # prefill
    reset_vram()
    t0 = time.time()
    out = model(input_ids=input_ids, use_cache=True, return_dict=True)
    pkv = out.past_key_values
    prefill_stats = {"time_s": round(time.time() - t0, 3), **vram_peaks()}

    # decode (continue with the cache)
    reset_vram()
    t0 = time.time()
    cur = input_ids
    pos = input_ids.shape[1]

    # first token (we already have logits from prefill)
    logits = out.logits[:, -1, :]
    next_id = torch.argmax(logits, dim=-1, keepdim=True)
    cur = torch.cat([cur, next_id], dim=-1)
    pos += 1

    for _ in range(max_new_tokens - 1):
        last = cur[:, -1:]
        pos_ids = torch.arange(pos - 1, pos, device=device).unsqueeze(0)  # single step
        out = model(
            input_ids=last,
            position_ids=pos_ids,
            past_key_values=pkv,     # <-- plural
            use_cache=True,
            return_dict=True,
        )
        pkv = out.past_key_values
        logits = out.logits[:, -1, :]
        next_id = torch.argmax(logits, dim=-1, keepdim=True)
        cur = torch.cat([cur, next_id], dim=-1)
        pos += 1

    decode_stats = {"time_s": round(time.time() - t0, 3), **vram_peaks()}
    return cur, {"prefill": prefill_stats, "decode": decode_stats}


# ------------------------- keygraph (KV reduced) ------------------------------

@torch.inference_mode()
def keygraph_generate(model, tokenizer, prompt_str: str, kg_cfg: KeygraphCacheConfig, max_new_tokens: int):
    kg = KeygraphCache(model, kg_cfg)
    # prefill + build
    reset_vram()
    t0 = time.time()
    tok = tokenizer(prompt_str, return_tensors="pt").to(model.device)
    out = model(**tok, use_cache=True, return_dict=True)
    pkv = out.past_key_values
    kg.build_from_past(pkv)
    prefill_stats = {"time_s": round(time.time() - t0, 3), **vram_peaks()}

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

# ------------------------- main eval ------------------------------------------

@dataclass
class RunConfig:
    num_examples: int = 50
    split: str = "test"
    max_source_tokens: int = 1536
    max_new_tokens: int = 256
    temperature: float = 0.0  # greedy for stability
    proj_dim: int = 64
    knn_k: int = 8
    tau: float = 0.85
    out_dir: str = "kg_eval_out"

def truncate_to_tokens(tokenizer, text: str, max_tokens: int) -> str:
    ids = tokenizer(text, truncation=True, max_length=max_tokens, add_special_tokens=False)["input_ids"]
    return tokenizer.decode(ids, skip_special_tokens=True)

def run_eval(cfg: RunConfig):
    os.makedirs(cfg.out_dir, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, use_fast=True)
    model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=DTYPE).to(DEVICE)
    model.eval()

    # If cfg.max_source_tokens <= 0, auto size it to fit the window.
    if getattr(cfg, "max_source_tokens", 0) <= 0:
        ctx = model_ctx_size(model)              # e.g., 2048 for TinyLlama
        overhead = prompt_overhead_tokens(tokenizer)
        safety = 8                               # tiny slack for BOS/EOS/etc.
        cfg.max_source_tokens = max(32, ctx - cfg.max_new_tokens - overhead - safety)
        print(f"[auto] max_source_tokens={cfg.max_source_tokens} (ctx={ctx}, overhead={overhead})")


    rouge = evaluate.load("rouge")

    ds = load_dataset("ccdv/govreport-summarization", split=cfg.split)
    text_col, summ_col = pick_text_fields(ds)

    base_preds, base_refs = [], []
    kg_preds, kg_refs = [], []

    logs: List[Dict] = []
    for idx in range(min(cfg.num_examples, len(ds))):
        row = ds[idx]
        document = row[text_col]
        reference = row[summ_col]

        # truncate the source to stay within model context
        doc_trim = truncate_to_tokens(tokenizer, document, cfg.max_source_tokens)
        prompt = make_prompt(tokenizer, doc_trim)
        tok = tokenizer(prompt, return_tensors="pt").to(DEVICE)

        # ---------------- baseline
        out_ids_base, mem_base = baseline_generate(model, tok["input_ids"], cfg.max_new_tokens)
        pred_base = tokenizer.decode(out_ids_base[0], skip_special_tokens=True)
        # try to cut off the prompt if model replicated it (chat templates usually fine)
        if pred_base.startswith(prompt):
            pred_base = pred_base[len(prompt):]
        base_preds.append(pred_base)
        base_refs.append(reference)

        # ---------------- keygraph
        kg_cfg = KeygraphCacheConfig(
            proj_dim=cfg.proj_dim, knn_k=cfg.knn_k, tau=cfg.tau,
            dtype=DTYPE, device=DEVICE, seed=0
        )
        out_ids_kg, mem_kg = keygraph_generate(model, tokenizer, prompt, kg_cfg, cfg.max_new_tokens)
        pred_kg = tokenizer.decode(out_ids_kg[0], skip_special_tokens=True)
        if pred_kg.startswith(prompt):
            pred_kg = pred_kg[len(prompt):]
        kg_preds.append(pred_kg)
        kg_refs.append(reference)

        # record per-example VRAM & lengths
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
        print(f"[{idx+1}/{cfg.num_examples}] tokens={rec['in_tokens']} "
              f"base(dec) {rec['base_decode_peak_alloc_MB']}MB vs "
              f"kg(dec) {rec['kg_decode_peak_alloc_MB']}MB")

        # free any hanging references between items
        reset_vram()

    # compute ROUGE
    base_scores = rouge.compute(predictions=base_preds, references=base_refs, use_stemmer=True)
    kg_scores = rouge.compute(predictions=kg_preds, references=kg_refs, use_stemmer=True)

    # aggregate VRAM stats
    import statistics as stats
    def agg(key): return round(stats.mean([r[key] for r in logs]), 2)

    summary = {
        "rouge_base": base_scores,
        "rouge_keygraph": kg_scores,
        "avg_base_prefill_peak_alloc_MB": agg("base_prefill_peak_alloc_MB"),
        "avg_base_decode_peak_alloc_MB": agg("base_decode_peak_alloc_MB"),
        "avg_kg_prefill_peak_alloc_MB": agg("kg_prefill_peak_alloc_MB"),
        "avg_kg_decode_peak_alloc_MB": agg("kg_decode_peak_alloc_MB"),
        "avg_base_prefill_time_s": agg("base_prefill_time_s"),
        "avg_base_decode_time_s": agg("base_decode_time_s"),
        "avg_kg_prefill_time_s": agg("kg_prefill_time_s"),
        "avg_kg_decode_time_s": agg("kg_decode_time_s"),
        "config": asdict(cfg),
    }

    # save artifacts
    with open(os.path.join(cfg.out_dir, "per_example_vram.jsonl"), "w") as f:
        for r in logs:
            f.write(json.dumps(r) + "\n")
    with open(os.path.join(cfg.out_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    print("\n=== ROUGE (Base) ===")
    for k, v in base_scores.items(): print(f"{k}: {v:.4f}")
    print("\n=== ROUGE (KeyGraph) ===")
    for k, v in kg_scores.items(): print(f"{k}: {v:.4f}")

    print("\n=== VRAM (averages over set) ===")
    print(f"Base decode peak alloc (MB): {summary['avg_base_decode_peak_alloc_MB']}")
    print(f"KeyGraph decode peak alloc (MB): {summary['avg_kg_decode_peak_alloc_MB']}")
    print(f"Base prefill peak alloc (MB): {summary['avg_base_prefill_peak_alloc_MB']}")
    print(f"KeyGraph prefill peak alloc (MB): {summary['avg_kg_prefill_peak_alloc_MB']}")
    print(f"\nWrote results to: {cfg.out_dir}/")

if __name__ == "__main__":
    cfg = RunConfig(
        num_examples=int(os.environ.get("NUM_EXAMPLES", "25")),   # set via env if you like
        split=os.environ.get("SPLIT", "test"),
        max_source_tokens=int(os.environ.get("MAX_SRC", "1536")),
        max_new_tokens=int(os.environ.get("MAX_NEW", "256")),
        proj_dim=int(os.environ.get("KG_RP", "64")),
        knn_k=int(os.environ.get("KG_K", "8")),
        tau=float(os.environ.get("KG_TAU", "0.85")),
        out_dir=os.environ.get("OUTDIR", "kg_eval_out"),
    )
    run_eval(cfg)
