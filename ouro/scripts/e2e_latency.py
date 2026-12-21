"""End-to-end per-request measurement (batch 1, one idle GPU): time to first token (includes the p-loop prefill and, for
the loop adapter, the decoder's pass over the last prompt token), per-step decode time, total answer time, generated tokens,
stop reason and correctness — for real greedy answers, not a fixed-token replay.

usage: e2e_latency.py MODEL_DIR COND [CKPT|-] TASK N OUT.jsonl   (env START=k: items k .. k+N-1, default 0)
  COND: native<d>st (static-cache native baseline) | D<d>st (LoRA-distilled native d/d, merged; with CKPT)
        | S<p><d>sb (fused single-bank loop adapter) | a<p><d>sb (aligned loop adapter, one prompt bank per decode loop)
  TASK: gsm8k_think | math500_think (chat template, zero-shot, \\boxed{} answer, math_verify; caps 4,096 / 8,192) | ruler16k (long prompt, short answer;
        timing only — accuracy comes from the full-set evaluations) | helmet (bench-mini HELMET, ~8K-token prompts, each
        row's own answer budget and stop strings, scored with evaluate_bench.helmet_score on the timed answer)
"""
import itertools
import json
import os
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch
from transformers import AutoTokenizer


from ouro.bench_throughput import make  # Ouro runners (transformers 4.x)

model_dir, cond, ckpt, task, n, out = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], int(sys.argv[5]), Path(sys.argv[6])
start = int(os.environ.get("START", 0))
runner = make(cond, model_dir, None if ckpt == "-" else ckpt, merge=ckpt != "-")
tok = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)


def chat_ids(msg):
    return tok.apply_chat_template(msg, add_generation_prompt=True, tokenize=True)
gen_cfg_p = Path(model_dir) / "generation_config.json"
if gen_cfg_p.exists():
    with open(gen_cfg_p) as fh:
        gen_cfg = json.load(fh)
else:
    gen_cfg = {}
eos = gen_cfg.get("eos_token_id", tok.eos_token_id)
stop = set(eos if isinstance(eos, list) else [eos]) | {tok.eos_token_id}


def items():
    if task == "gsm8k_think":
        import datasets
        rows = datasets.load_dataset("gsm8k", "main", split="test")
        for i in range(start, start + n):
            r = rows[i]
            msg = [{"role": "user", "content": r["question"] + "\nPlease reason step by step, and put your final answer within \\boxed{}."}]
            ids = chat_ids(msg)
            yield i, ids, r["answer"].split("####")[-1].strip().replace(",", ""), 4096
    elif task == "math500_think":
        import datasets
        rows = datasets.load_dataset("HuggingFaceH4/MATH-500", split="test")
        for i in range(start, start + n):
            r = rows[i]
            msg = [{"role": "user", "content": r["problem"] + "\nPlease reason step by step, and put your final answer within \\boxed{}."}]
            ids = chat_ids(msg)
            yield i, ids, r["answer"], 8192
    elif task == "helmet":
        data_root = os.environ.get("OURO_DATA_DIR") or os.environ.get("M", "/dev/shm/big-small-ouro")
        with open(f"{data_root}/bench-mini/helmet.jsonl") as fh:
            for line in itertools.islice(fh, start, start + n):
                r = json.loads(line)
                yield r["id"], r["prompt_ids"], r, r["max_new_tokens"]
    else:
        data_root = os.environ.get("OURO_DATA_DIR") or os.environ.get("M", "/dev/shm/big-small-ouro")
        with open(f"{data_root}/bench/{task}.jsonl") as fh:
            for line in itertools.islice(fh, start, start + n):
                r = json.loads(line)
                yield r["id"], r["prompt_ids"], None, 64


def score(gold, text):
    if gold is None:
        return None
    if isinstance(gold, dict):  # HELMET row
        from ouro.evaluate_bench import helmet_score
        return float(helmet_score(gold, text))
    from math_verify import parse, verify
    try:
        return float(verify(parse("$" + gold + "$"), parse(text)))
    except Exception:
        return 0.0


NO_EMPTY = os.environ.get("NO_EMPTY", "0") == "1"
stop_mask = None   # set below: True at the stop token ids (NO_EMPTY)


def timed(fn):
    torch.cuda.synchronize(); t = time.perf_counter(); r = fn(); torch.cuda.synchronize()
    return r, time.perf_counter() - t


with torch.inference_mode(), open(out, "w") as f:
    for idx, ids, gold, max_new in items():
        x = torch.tensor([ids], device="cuda")
        (logits, cache), ttft = timed(lambda: runner.prefill(x))
        out_ids, t0 = [], time.perf_counter()
        # HELMET rows follow evaluate_bench.greedy_batch: with NO_EMPTY=1 (as the evaluation) no stop before the first
        # non-whitespace token, and stop strings are searched only after the leading whitespace
        bench_row = isinstance(gold, dict)
        if stop_mask is None or stop_mask.shape[-1] != logits.shape[-1]:
            stop_mask = torch.zeros(logits.shape[-1], dtype=torch.bool, device=logits.device)
            stop_mask[[t for t in stop if t is not None and t < logits.shape[-1]]] = True
        started = False
        pick = lambda lg: int((lg.masked_fill(stop_mask, float("-inf")) if bench_row and NO_EMPTY and not started else lg).argmax(-1))
        nxt = pick(logits)
        reason = "length"
        for _ in range(max_new):
            out_ids.append(nxt)
            if nxt in stop:
                reason = "eos"
                break
            if bench_row:
                started = started or bool(tok.decode([nxt], skip_special_tokens=True).strip())
                if started:
                    cur_txt = tok.decode(out_ids, skip_special_tokens=True).lstrip()
                    if any(u in cur_txt for u in gold.get("until", [])):
                        reason = "stop"
                        break
            if len(out_ids) == max_new:  # cap reached: no further decode step
                break
            logits, cache = runner.decode(torch.tensor([[nxt]], device="cuda"), cache)
            nxt = pick(logits)
        torch.cuda.synchronize(); gen = time.perf_counter() - t0
        text = tok.decode(out_ids, skip_special_tokens=True)
        if isinstance(gold, dict):
            text = text.lstrip()
            hits = [text.index(u) for u in gold.get("until", []) if u in text]
            if hits:
                text = text[:min(hits)]
        # Note: out_ids[0] is emitted by prefill, so runner.decode() executes (len(out_ids) - 1) steps
        # (total_s = ttft + gen is unaffected; record 0 serves as CUDA warmup and is skipped in paper_numbers.py).
        decode_steps = max(1, len(out_ids) - 1)
        rec = dict(id=idx, cond=cond, prompt_tokens=len(ids), new_tokens=len(out_ids), stop=reason, ttft_s=round(ttft, 4),
                   gen_s=round(gen, 3), total_s=round(ttft + gen, 3), ms_per_token=round(1000 * gen / decode_steps, 2),
                   correct=score(gold, text))
        f.write(json.dumps(rec) + "\n"); f.flush()
        del cache
