# qasper_eval.py
# Python 3.10
import os, time, math, json, argparse, statistics as stats, re, string, ast
from typing import Dict, Tuple, List, Any

import torch
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig

from keygraph_cache import KeygraphCache, KeygraphCacheConfig

# ----------------------------- LLaMA-2 chat template --------------------------

LLAMA2_CHAT_TEMPLATE = r"""{% set sys = '' %}
{% for m in messages %}
    {% if m['role'] == 'system' %}{% set sys = m['content'] %}{% endif %}
{% endfor %}
{{ bos_token }}
{% for m in messages %}
    {% if m['role'] == 'user' %}
        {% if loop.first and sys %}
[INST] <<SYS>>
{{ sys }}
<</SYS>>

{{ m['content'] }} [/INST]
        {% else %}
[INST] {{ m['content'] }} [/INST]
        {% endif %}
    {% elif m['role'] == 'assistant' %}
{{ m['content'] }}{{ eos_token }}
    {% endif %}
{% endfor %}
{% if add_generation_prompt %}[INST] {% endif %}"""

def choose_runtime_dtype():
    if not torch.cuda.is_available():
        return torch.float32
    return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16

def maybe_set_llama2_chat_template(tokenizer, model_id: str):
    tmpl = getattr(tokenizer, "chat_template", None)
    mid = (model_id or "").lower()
    if not tmpl and ("llama-2" in mid or "llama2" in mid) and ("instruct" in mid or "chat" in mid):
        tokenizer.chat_template = LLAMA2_CHAT_TEMPLATE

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

def model_ctx_size(model) -> int:
    return int(getattr(model.config, "max_position_embeddings", 2048))

# ----------------------------- QASPER helpers ---------------------------------

def get_para_matrix(row: Dict[str, Any]) -> List[List[str]]:
    ft = (row.get("full_text") or {})
    paras = ft.get("paragraphs", []) or []
    # normalize to list[list[str]]
    norm = []
    for sec in paras:
        if isinstance(sec, list):
            norm.append([p for p in sec if isinstance(p, str)])
        elif isinstance(sec, str):
            norm.append([sec])
        else:
            norm.append([])
    return norm

def flatten_paras(para_matrix: List[List[str]]) -> List[str]:
    out = []
    for sec in para_matrix:
        out.extend(sec)
    return out

def build_fulltext_from_row(row: Dict[str, Any]) -> str:
    title = row.get("title", "")
    abstract = row.get("abstract", "")
    ft = row.get("full_text", {}) or {}
    section_names = ft.get("section_name", []) or []
    paragraphs = ft.get("paragraphs", []) or []

    chunks = []
    if title: chunks.append(f"# {title}\n")
    if abstract: chunks.append("## Abstract\n" + abstract.strip() + "\n")

    n_sections = max(len(section_names), len(paragraphs))
    for i in range(n_sections):
        sname = section_names[i] if i < len(section_names) else f"Section {i+1}"
        chunks.append(f"## {sname}")
        paras = paragraphs[i] if i < len(paragraphs) else []
        if isinstance(paras, list):
            for p in paras:
                if isinstance(p, str) and p.strip():
                    chunks.append(p.strip())
        elif isinstance(paras, str) and paras.strip():
            chunks.append(paras.strip())
        chunks.append("")
    return "\n".join(chunks).strip()

def extract_reference_texts(answer_group: Dict[str, Any]) -> List[str]:
    refs = []
    answers = (answer_group or {}).get("answer", []) or []
    for a in answers:
        if a.get("unanswerable", False):
            refs.append("UNANSWERABLE")
            continue
        yes_no = a.get("yes_no", None)
        if isinstance(yes_no, bool):
            refs.append("yes" if yes_no else "no"); continue
        ffa = (a.get("free_form_answer") or "").strip()
        if ffa:
            refs.append(ffa); continue
        spans = a.get("extractive_spans", []) or []
        if spans:
            refs.append(" ".join(s.strip() for s in spans if isinstance(s, str) and s.strip()))
    # de-dup (case-insensitive)
    seen = set(); uniq = []
    for r in refs:
        k = r.strip().lower()
        if k and k not in seen:
            uniq.append(r.strip()); seen.add(k)
    return uniq

def _safe_pick_paragraph(para_matrix: List[List[str]], sec_idx: int, para_idx: int) -> str:
    if 0 <= sec_idx < len(para_matrix):
        sec = para_matrix[sec_idx]
        if 0 <= para_idx < len(sec):
            return sec[para_idx]
    return ""

def extract_gold_evidence_texts(answer_group: Dict[str, Any], para_matrix: List[List[str]]) -> List[str]:
    """
    Return list[str], each string is a concatenated evidence set for one reference.
    Tries multiple schema variants: indices, dicts with text, raw strings.
    Falls back to extractive_spans if explicit evidence is absent.
    """
    out_sets: List[str] = []
    flattened = flatten_paras(para_matrix)

    def handle_ev_set(ev_set) -> str:
        pieces = []
        for item in (ev_set or []):
            # direct text
            if isinstance(item, str):
                if item.strip(): pieces.append(item.strip()); continue
            # dict with text or indices
            if isinstance(item, dict):
                txt = item.get("text")
                if isinstance(txt, str) and txt.strip():
                    pieces.append(txt.strip()); continue
                # common index variants
                sec = item.get("section"); par = item.get("paragraph")
                if isinstance(sec, int) and isinstance(par, int):
                    t = _safe_pick_paragraph(para_matrix, sec, par)
                    if t: pieces.append(t); continue
                # single flattened index
                idx = item.get("index")
                if isinstance(idx, int) and 0 <= idx < len(flattened):
                    t = flattened[idx]; 
                    if t: pieces.append(t); continue
            # (sec, par) pair
            if isinstance(item, (list, tuple)) and len(item) == 2 and all(isinstance(x, int) for x in item):
                t = _safe_pick_paragraph(para_matrix, item[0], item[1])
                if t: pieces.append(t); continue
            # single flattened int
            if isinstance(item, int) and 0 <= item < len(flattened):
                t = flattened[item]
                if t: pieces.append(t); continue
        return " ".join(pieces).strip()

    answers = (answer_group or {}).get("answer", []) or []
    any_explicit = False
    for a in answers:
        ev = a.get("evidence", None)
        if not ev: continue
        any_explicit = True
        # ev could be list[list[...]] or list[...]
        if isinstance(ev, list) and ev and all(isinstance(x, list) for x in ev):
            for ev_set in ev:
                cat = handle_ev_set(ev_set)
                if cat: out_sets.append(cat)
        elif isinstance(ev, list):
            cat = handle_ev_set(ev)
            if cat: out_sets.append(cat)
    if not any_explicit:
        # fallback: use extractive_spans as evidence proxy
        for a in answers:
            spans = a.get("extractive_spans", []) or []
            if spans:
                cat = " ".join(s.strip() for s in spans if isinstance(s, str) and s.strip())
                if cat: out_sets.append(cat)

    # de-dup
    seen = set(); uniq = []
    for s in out_sets:
        k = s.strip().lower()
        if k and k not in seen:
            uniq.append(s.strip()); seen.add(k)
    return uniq

def flatten_qasper_split(ds) -> List[Dict[str, Any]]:
    out = []
    for row in ds:
        qas = row.get("qas", {}) or {}
        questions = qas.get("question", []) or []
        answers_list = qas.get("answers", []) or []
        qids = qas.get("question_id", []) or []

        para_matrix = get_para_matrix(row)
        fulltext = build_fulltext_from_row(row)
        for i, q in enumerate(questions):
            ans_group = answers_list[i] if i < len(answers_list) else {}
            refs = extract_reference_texts(ans_group)
            ev_refs = extract_gold_evidence_texts(ans_group, para_matrix)
            qid = qids[i] if i < len(qids) else f"{row.get('id','unknown')}_{i}"
            out.append({
                "doc_id": row.get("id", ""),
                "title": row.get("title", ""),
                "fulltext": fulltext,
                "question_id": qid,
                "question": q,
                "references": refs,          # gold answers (strings)
                "evidence_refs": ev_refs,    # gold evidence strings (each is one set)
            })
    return out

# ----------------------------- Prompting --------------------------------------

INSTRUCT_JSON = (
    "You are a precise scientific QA assistant. Use only the provided paper text. "
    "If the question is not answerable from the text, reply with answer 'UNANSWERABLE'.\n\n"
    "Return a STRICT JSON object with keys exactly:\n"
    '{ "answer": "<string>", "evidence": ["<verbatim span 1>", "<verbatim span 2>"] }\n'
    "- 'answer' must be 1-3 sentences or 'UNANSWERABLE'.\n"
    "- 'evidence' must be 0-5 verbatim snippets copied from the paper text (no paraphrases).\n"
    "No extra commentary."
)

def make_prompt(tokenizer, title: str, fulltext: str, question: str) -> str:
    content = (f"{INSTRUCT_JSON}\n\n"
               f"Paper title: {title}\n\nPaper text:\n{fulltext}\n\n"
               f"Question: {question}\nJSON:")
    if hasattr(tokenizer, "apply_chat_template"):
        messages = [{"role":"system","content":"You are a precise scientific QA assistant."},
                    {"role":"user","content":content}]
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    return content

def prompt_overhead_tokens(tokenizer) -> int:
    empty = make_prompt(tokenizer, title="", fulltext="", question="")
    return len(tokenizer(empty, add_special_tokens=False)["input_ids"])

def truncate_to_tokens(tokenizer, text: str, max_tokens: int) -> str:
    if max_tokens <= 0: return text
    ids = tokenizer(text, truncation=True, max_length=max_tokens, add_special_tokens=False)["input_ids"]
    return tokenizer.decode(ids, skip_special_tokens=True)

# ------------------------- Perplexity -----------------------------------------

@torch.inference_mode()
def continuation_perplexity(model, tokenizer, prompt_str: str, cont_str: str, device: str) -> Tuple[float, int, float]:
    if len(cont_str.strip()) == 0:
        return float("nan"), 0, float("nan")
    tok_full = tokenizer(prompt_str + cont_str, return_tensors="pt")
    tok_prompt = tokenizer(prompt_str, return_tensors="pt")
    input_ids = tok_full["input_ids"].to(device)
    attn = tok_full.get("attention_mask", None)
    if attn is not None: attn = attn.to(device)
    labels = input_ids.clone()
    prompt_len = tok_prompt["input_ids"].shape[1]
    labels[:, :prompt_len] = -100
    out = model(input_ids=input_ids, attention_mask=attn, labels=labels, use_cache=False, return_dict=True)
    mean_nll = float(out.loss.item())
    tgt_tokens = int((labels != -100).sum().item())
    ppl = math.exp(mean_nll) if tgt_tokens > 0 else float("nan")
    return ppl, tgt_tokens, mean_nll

# ------------------------- Generation -----------------------------------------

def decode_greedy(logits):
    return torch.argmax(logits, dim=-1, keepdim=True)

@torch.inference_mode()
def baseline_generate(model, input_ids: torch.Tensor, max_new_tokens: int) -> Tuple[torch.Tensor, Dict]:
    device = input_ids.device
    reset_vram(); t0 = time.time()
    out = model(input_ids=input_ids, use_cache=True, return_dict=True)
    pkv = out.past_key_values
    prefill_stats = {"time_s": round(time.time() - t0, 3), **vram_peaks()}

    reset_vram(); t0 = time.time()
    cur = input_ids
    pos = input_ids.shape[1]
    logits = out.logits[:, -1, :]
    next_id = decode_greedy(logits)
    cur = torch.cat([cur, next_id], dim=-1)
    pos += 1

    for _ in range(max_new_tokens - 1):
        last = cur[:, -1:]
        pos_ids = torch.arange(pos - 1, pos, device=device).unsqueeze(0)
        out = model(input_ids=last, position_ids=pos_ids, past_key_values=pkv, use_cache=True, return_dict=True)
        pkv = out.past_key_values
        logits = out.logits[:, -1, :]
        next_id = decode_greedy(logits)
        cur = torch.cat([cur, next_id], dim=-1)
        pos += 1

    decode_stats = {"time_s": round(time.time() - t0, 3), **vram_peaks()}
    return cur, {"prefill": prefill_stats, "decode": decode_stats}

@torch.inference_mode()
def keygraph_generate(model, tokenizer, prompt_str: str, kg_cfg: KeygraphCacheConfig,
                      max_new_tokens: int, dump_idx: int | None, out_dir: str | None):
    kg = KeygraphCache(model, kg_cfg)
    reset_vram(); t0 = time.time()
    tok = tokenizer(prompt_str, return_tensors="pt").to(model.device)
    out = model(**tok, use_cache=True, return_dict=True)
    pkv = out.past_key_values
    kg.build_from_past(pkv)
    prefill_stats = {"time_s": round(time.time() - t0, 3), **vram_peaks()}

    if dump_idx is not None and out_dir is not None:
        rep = kg.get_cluster_reports()
        os.makedirs(out_dir, exist_ok=True)
        with open(os.path.join(out_dir, f"clusters_ex{dump_idx}.json"), "w") as f:
            json.dump(rep, f, indent=2)

    reset_vram(); t0 = time.time()
    kg.enable()
    input_ids = tok["input_ids"]; device = input_ids.device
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

# ----------------------------- Metrics (F1/EM) --------------------------------

def normalize_answer(s: str) -> str:
    def lower(text): return text.lower()
    def remove_punc(text): return text.translate(str.maketrans("", "", string.punctuation))
    def remove_articles(text): return re.sub(r"\b(a|an|the)\b", " ", text)
    def white_space_fix(text): return " ".join(text.split())
    return white_space_fix(remove_articles(remove_punc(lower(s))))

def token_f1(pred: str, ref: str) -> float:
    p = normalize_answer(pred); r = normalize_answer(ref)
    p_tokens, r_tokens = p.split(), r.split()
    common = {}
    for t in set(p_tokens) & set(r_tokens):
        common[t] = min(p_tokens.count(t), r_tokens.count(t))
    num_same = sum(common.values())
    if len(p_tokens) == 0 and len(r_tokens) == 0: return 1.0
    if len(p_tokens) == 0 or len(r_tokens) == 0: return 0.0
    precision = num_same / len(p_tokens)
    recall = num_same / len(r_tokens)
    return 0.0 if precision + recall == 0 else (2 * precision * recall) / (precision + recall)

def best_over_refs_f1(pred: str, refs: List[str]) -> float:
    if not refs: return float("nan")
    return max(token_f1(pred, r) for r in refs) if refs else float("nan")

# ----------------------------- Parse model JSON --------------------------------

def _extract_json_like(text: str) -> str | None:
    # try strict JSON between first '{' and last '}'.
    try:
        start = text.index("{"); end = text.rindex("}") + 1
        return text[start:end]
    except ValueError:
        return None

def parse_model_output(text: str) -> Tuple[str, List[str]]:
    """
    Returns (answer, evidence_list). Evidence list may be empty if parsing fails.
    """
    raw = _extract_json_like(text)
    if raw:
        try:
            obj = json.loads(raw)
            ans = (obj.get("answer") or "").strip()
            ev = obj.get("evidence") or []
            ev = [e.strip() for e in ev if isinstance(e, str) and e.strip()]
            return ans, ev
        except Exception:
            # lenient: try Python-literal style
            try:
                obj = ast.literal_eval(raw)
                ans = (obj.get("answer") or "").strip()
                ev = obj.get("evidence") or []
                ev = [e.strip() for e in ev if isinstance(e, str) and e.strip()]
                return ans, ev
            except Exception:
                pass
    # Heuristic fallback
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    ans = lines[0][:512] if lines else ""
    # grab quoted snippets as evidence
    ev = re.findall(r'"([^"]{10,400})"', text)
    ev = [s.strip() for s in ev][:5]
    return ans, ev

# ------------------------------ main ------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="QASPER eval: Base vs KeyGraph with Answer-F1 & Evidence-F1")
    parser.add_argument("--model", type=str, default="togethercomputer/Llama-2-7B-32K-Instruct")
    parser.add_argument("--split", type=str, default="test")
    parser.add_argument("--num-examples", type=int, default=50)
    parser.add_argument("--max-source-tokens", type=int, default=0, help="0 => auto-fit to context")
    parser.add_argument("--max-new-tokens", type=int, default=192)
    parser.add_argument("--out-dir", type=str, default="kg_qasper_out")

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
    TORCH_DTYPE = choose_runtime_dtype()

    tokenizer = AutoTokenizer.from_pretrained(args.model, use_fast=True)
    maybe_set_llama2_chat_template(tokenizer, args.model)

    quant_cfg = None
    if DEVICE == "cuda":
        try:
            import bitsandbytes as bnb  # noqa: F401
            quant_cfg = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=TORCH_DTYPE,
            )
        except Exception:
            quant_cfg = None

    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        quantization_config=quant_cfg,
        torch_dtype=TORCH_DTYPE if DEVICE == "cuda" else torch.float32,
        device_map="auto" if DEVICE == "cuda" else None,
    )
    model.eval()

    # Auto-fit source tokens
    if args.max_source_tokens == 0:
        ctx = model_ctx_size(model)
        overhead = prompt_overhead_tokens(tokenizer)
        safety = 8
        args.max_source_tokens = max(64, ctx - args.max_new_tokens - overhead - safety)
        print(f"[auto] max_source_tokens={args.max_source_tokens} (ctx={ctx}, overhead={overhead})")

    # Load & flatten
    raw = load_dataset("allenai/qasper", split=args.split)
    examples = flatten_qasper_split(raw)

    os.makedirs(args.out_dir, exist_ok=True)

    # Aggregates
    ans_base_sum = 0.0; ans_kg_sum = 0.0; ans_n = 0
    ev_base_sum  = 0.0; ev_kg_sum  = 0.0; ev_n  = 0

    logs: List[Dict] = []
    metrics_logs: List[Dict] = []

    # PPL aggregators (token-weighted)
    agg = {"base_gen_loss_sum":0.0, "base_gen_tok_sum":0,
           "kg_gen_loss_sum":0.0,   "kg_gen_tok_sum":0,
           "ref_loss_sum":0.0,      "ref_tok_sum":0}

    for idx, ex in enumerate(examples):
        if idx >= args.num_examples: break

        title = ex["title"]
        fulltext_trim = truncate_to_tokens(tokenizer, ex["fulltext"], args.max_source_tokens)
        question = ex["question"]
        ans_refs = ex["references"]           # list[str]
        ev_refs  = ex["evidence_refs"]        # list[str] (each is a concatenated evidence set)

        prompt = make_prompt(tokenizer, title=title, fulltext=fulltext_trim, question=question)
        tok = tokenizer(prompt, return_tensors="pt").to(DEVICE)

        # -------- Base
        out_ids_base, mem_base = baseline_generate(model, tok["input_ids"], args.max_new_tokens)
        raw_base = tokenizer.decode(out_ids_base[0], skip_special_tokens=True)
        if raw_base.startswith(prompt): raw_base = raw_base[len(prompt):]
        pred_ans_base, pred_evs_base = parse_model_output(raw_base)
        pred_evs_base_concat = " ".join(dict.fromkeys(pred_evs_base))  # de-dupe preserve order

        # -------- KeyGraph
        kg_cfg = KeygraphCacheConfig(
            proj_dim=args.proj_dim, knn_k=args.knn_k, tau=args.tau,
            dtype=TORCH_DTYPE, device=DEVICE, seed=0,
            use_faiss=args.use_faiss, faiss_use_ivf=args.faiss_use_ivf,
            faiss_nlist=args.faiss_nlist, faiss_nprobe=args.faiss_nprobe,
            faiss_switch_threshold=args.faiss_switch_threshold,
        )
        dump_idx = idx if (args.dump_clusters == "all" or (args.dump_clusters == "first" and idx == 0)) else None
        out_ids_kg, mem_kg = keygraph_generate(model, tokenizer, prompt, kg_cfg, args.max_new_tokens, dump_idx, args.out_dir)
        raw_kg = tokenizer.decode(out_ids_kg[0], skip_special_tokens=True)
        if raw_kg.startswith(prompt): raw_kg = raw_kg[len(prompt):]
        pred_ans_kg, pred_evs_kg = parse_model_output(raw_kg)
        pred_evs_kg_concat = " ".join(dict.fromkeys(pred_evs_kg))

        # -------- PPL (teacher-forced on answers; skip if no refs)
        ref_for_ppl = ans_refs[0] if ans_refs else ""
        base_ppl_gen, base_gen_tok, base_gen_nll = continuation_perplexity(model, tokenizer, prompt, pred_ans_base, DEVICE)
        kg_ppl_gen,   kg_gen_tok,   kg_gen_nll   = continuation_perplexity(model, tokenizer, prompt, pred_ans_kg,   DEVICE)
        if ref_for_ppl:
            ref_ppl, ref_tok, ref_nll = continuation_perplexity(model, tokenizer, prompt, ref_for_ppl, DEVICE)
        else:
            ref_ppl, ref_tok, ref_nll = float("nan"), 0, float("nan")

        agg["base_gen_loss_sum"] += base_gen_nll * base_gen_tok
        agg["base_gen_tok_sum"]  += base_gen_tok
        agg["kg_gen_loss_sum"]   += kg_gen_nll   * kg_gen_tok
        agg["kg_gen_tok_sum"]    += kg_gen_tok
        if ref_tok > 0 and not math.isnan(ref_nll):
            agg["ref_loss_sum"]  += ref_nll * ref_tok
            agg["ref_tok_sum"]   += ref_tok

        # -------- Answer-F1
        ans_f1_base = best_over_refs_f1(pred_ans_base, ans_refs) if ans_refs else float("nan")
        ans_f1_kg   = best_over_refs_f1(pred_ans_kg,   ans_refs) if ans_refs else float("nan")
        if not math.isnan(ans_f1_base) and not math.isnan(ans_f1_kg):
            ans_base_sum += ans_f1_base; ans_kg_sum += ans_f1_kg; ans_n += 1

        # -------- Evidence-F1 (skip if no gold evidence)
        if ev_refs:
            ev_f1_base = best_over_refs_f1(pred_evs_base_concat, ev_refs) if pred_evs_base_concat else 0.0
            ev_f1_kg   = best_over_refs_f1(pred_evs_kg_concat,   ev_refs) if pred_evs_kg_concat   else 0.0
            ev_base_sum += ev_f1_base; ev_kg_sum += ev_f1_kg; ev_n += 1
        else:
            ev_f1_base = float("nan"); ev_f1_kg = float("nan")

        # -------- IO/Speeds
        in_tok_count = int(tok["input_ids"].shape[1])
        base_out_tokens = int(out_ids_base.shape[1] - in_tok_count)
        kg_out_tokens   = int(out_ids_kg.shape[1]  - in_tok_count)
        base_dec_s = float(mem_base["decode"]["time_s"]); kg_dec_s = float(mem_kg["decode"]["time_s"])
        base_tok_s = (base_out_tokens / base_dec_s) if base_dec_s > 0 else float("inf")
        kg_tok_s   = (kg_out_tokens   / kg_dec_s)   if kg_dec_s   > 0 else float("inf")
        base_total_latency = float(mem_base["prefill"]["time_s"] + mem_base["decode"]["time_s"])
        kg_total_latency   = float(mem_kg["prefill"]["time_s"]   + mem_kg["decode"]["time_s"])

        rec = {
            "idx": idx, "doc_id": ex["doc_id"], "question_id": ex["question_id"],
            "in_tokens": in_tok_count, "base_out_tokens": base_out_tokens, "kg_out_tokens": kg_out_tokens,
            "base_decode_tokens_per_s": round(base_tok_s, 3), "kg_decode_tokens_per_s": round(kg_tok_s, 3),
            "base_latency_total_s": round(base_total_latency, 3), "kg_latency_total_s": round(kg_total_latency, 3),
            "base_ppl_gen": base_ppl_gen, "kg_ppl_gen": kg_ppl_gen, "ppl_ref": ref_ppl,
            "base_prefill_peak_alloc_MB": mem_base["prefill"]["peak_alloc_MB"],
            "base_decode_peak_alloc_MB": mem_base["decode"]["peak_alloc_MB"],
            "kg_prefill_peak_alloc_MB": mem_kg["prefill"]["peak_alloc_MB"],
            "kg_decode_peak_alloc_MB": mem_kg["decode"]["peak_alloc_MB"],
            "answer_f1_base": ans_f1_base, "answer_f1_kg": ans_f1_kg,
            "evidence_f1_base": ev_f1_base, "evidence_f1_kg": ev_f1_kg,
            "pred_answer_base": pred_ans_base, "pred_answer_kg": pred_ans_kg,
            "pred_evidence_base": pred_evs_base, "pred_evidence_kg": pred_evs_kg,
            "gold_answers": ans_refs, "gold_evidence_sets": ev_refs,
            "question": question,
        }
        logs.append(rec); metrics_logs.append(rec)

        print(f"[{idx+1}/{args.num_examples}] QID={ex['question_id']} "
              f"AnsF1(base)={ans_f1_base:.3f} | AnsF1(KG)={ans_f1_kg:.3f} "
              f"EvF1(base)={0.0 if math.isnan(ev_f1_base) else ev_f1_base:.3f} | "
              f"EvF1(KG)={0.0 if math.isnan(ev_f1_kg) else ev_f1_kg:.3f} "
              f"base(dec_peak_MB)={mem_base['decode']['peak_alloc_MB']} kg(dec_peak_MB)={mem_kg['decode']['peak_alloc_MB']}")

        reset_vram()

    # Dataset-level PPL
    base_gen_ppl = math.exp(agg["base_gen_loss_sum"] / agg["base_gen_tok_sum"]) if agg["base_gen_tok_sum"] > 0 else float("nan")
    kg_gen_ppl   = math.exp(agg["kg_gen_loss_sum"]   / agg["kg_gen_tok_sum"])   if agg["kg_gen_tok_sum"]   > 0 else float("nan")
    ref_ppl_all  = math.exp(agg["ref_loss_sum"]      / agg["ref_tok_sum"])      if agg["ref_tok_sum"]      > 0 else float("nan")

    # Averages
    def avg(key): 
        vals = [r[key] for r in logs if not math.isnan(r[key])]
        return round(stats.mean(vals), 3) if vals else float("nan")

    summary = {
        "answer_f1_base": (ans_base_sum / ans_n) if ans_n else float("nan"),
        "answer_f1_kg":   (ans_kg_sum   / ans_n) if ans_n else float("nan"),
        "evidence_f1_base": (ev_base_sum / ev_n) if ev_n else float("nan"),
        "evidence_f1_kg":   (ev_kg_sum   / ev_n) if ev_n else float("nan"),
        "num_answer_scored": ans_n,
        "num_evidence_scored": ev_n,
        "ppl_base_generated": base_gen_ppl,
        "ppl_keygraph_generated": kg_gen_ppl,
        "ppl_reference": ref_ppl_all,
        "avg_base_decode_tokens_per_s": avg("base_decode_tokens_per_s"),
        "avg_kg_decode_tokens_per_s": avg("kg_decode_tokens_per_s"),
        "avg_base_out_tokens": avg("base_out_tokens"),
        "avg_kg_out_tokens": avg("kg_out_tokens"),
        "avg_base_latency_total_s": avg("base_latency_total_s"),
        "avg_kg_latency_total_s": avg("kg_latency_total_s"),
        "avg_base_decode_peak_alloc_MB": avg("base_decode_peak_alloc_MB"),
        "avg_kg_decode_peak_alloc_MB": avg("kg_decode_peak_alloc_MB"),
        "config": vars(args),
    }

    with open(os.path.join(args.out_dir, "per_example_metrics.jsonl"), "w") as f:
        for r in metrics_logs: f.write(json.dumps(r) + "\n")
    with open(os.path.join(args.out_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    print("\n=== Answer-F1 ===")
    print(f"Base: {summary['answer_f1_base']:.4f} | KG: {summary['answer_f1_kg']:.4f} (N={summary['num_answer_scored']})")
    print("\n=== Evidence-F1 ===")
    print(f"Base: {summary['evidence_f1_base']:.4f} | KG: {summary['evidence_f1_kg']:.4f} (N={summary['num_evidence_scored']})")
    print("\n=== VRAM / Speed ===")
    print(f"Base decode peak alloc (MB): {summary['avg_base_decode_peak_alloc_MB']}")
    print(f"KG   decode peak alloc (MB): {summary['avg_kg_decode_peak_alloc_MB']}")
    print(f"Base decode tok/s: {summary['avg_base_decode_tokens_per_s']}")
    print(f"KG   decode tok/s: {summary['avg_kg_decode_tokens_per_s']}")
    print("\n=== Perplexity ===")
    print(f"PPL (reference): {summary['ppl_reference']:.3f}")
    print(f"PPL (generated, base): {summary['ppl_base_generated']:.3f}")
    print(f"PPL (generated, KG):   {summary['ppl_keygraph_generated']:.3f}")
    print(f"\nWrote results to: {args.out_dir}/")

if __name__ == "__main__":
    main()
