"""Build 100% official-exact Thinking Machines evaluation splits (matching model card length regimes).

Exact official splits:
  1. `mrcr_8n_256k_512k.jsonl`  : Exact 100 items in OpenAI MRCR 8-needle `(262144, 524288]` o200k_base bin
                                  (Official Inkling-2-Mini: 46.4%; TML-varloop 1p..5p: 26.2/65.2/89.2/93.4/92.1%).
  2. `graphwalks_bfs_256k.jsonl`: Exact 100 BFS items at ~256K from `graphwalks_256k_to_1mil.parquet`
                                  (Official Inkling-2-Mini: 69.7%; TML-varloop 1p..5p: 21.1/54.5/63.2/64.3/64.9%).
  3. `longbench_v2_1m.jsonl`    : All 503 LongBench v2 items UNTRUNCATED up to 990,000 tokens
                                  (middle-truncating only the ~34 extreme items >990K to fit 1,048,576 context;
                                   Official Inkling-2-Mini: 66.9%).
  4. `gpqa_diamond_high.jsonl`  : Exact 198 GPQA Diamond items (`Idavidrein/gpqa`, `gpqa_diamond`).
  5. `livecodebench_v6_high.jsonl`: Exact 175 LiveCodeBench v6 problems (all 175 problems in `test6.jsonl`,
                                    Jan--Apr 2025, `livecodebench/code_generation_lite` @ `0fe84c39`).

Supports BOTH pre-staged local files (`--raw-dir`, `--eval-raw`, `--sec5-dir`) AND direct
self-sufficient HuggingFace downloads (`--from-hf`, automatically enabled if local dirs are absent).
Provenance note: archived paper evaluations symlinked pre-staged `eval_sec5_high/{gpqa_diamond_high,livecodebench_v6_high}.jsonl`
containing the identical 198 GPQA and 175 `test6.jsonl` question IDs; exact pre-staged prompt header phrasing and whether
private test cases used the early 25-test cap (`--lcb-max-private-tests 25`) or full list (`0`) were not logged in `provenance.json`.
"""

from __future__ import annotations

import argparse
import base64
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import pickle
import random
import zlib

import pyarrow.parquet as pq
import tiktoken
from transformers import AutoTokenizer

_TOK = None
_ENC = None
_EFFORT = "high"
_LB2_MAX = 990000
LCB_LITE_REVISION = "0fe84c3912ea0c4d4a78037083943e8f0c4dd505"


def _init_worker(model_path: str, effort: str, lb2_max: int) -> None:
    global _TOK, _ENC, _EFFORT, _LB2_MAX
    local_only = Path(model_path).exists()
    _TOK = AutoTokenizer.from_pretrained(model_path, local_files_only=local_only, trust_remote_code=True)
    _ENC = tiktoken.get_encoding("o200k_base")
    _EFFORT = effort
    _LB2_MAX = lb2_max


def _chat_ids(messages: list[dict]) -> list[int]:
    s = _TOK.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        reasoning_effort=_EFFORT,
    )
    return _TOK.encode(s, add_special_tokens=False)


def _proc_mrcr_item(arg: tuple[str, int, dict]) -> dict | None:
    stem, idx, r = arg
    msgs = json.loads(r["prompt"]) if isinstance(r["prompt"], str) else r["prompt"]
    nt = sum(len(_ENC.encode(m["content"], disallowed_special=())) for m in msgs) + len(
        _ENC.encode(r["answer"], disallowed_special=())
    )
    if not (262144 < nt <= 524288):
        return None
    norm_msgs = [{"role": m["role"], "content": m["content"]} for m in msgs]
    ids = _chat_ids(norm_msgs)
    return {
        "id": f"mrcr_8n_256k_512k/{stem}/{idx}",
        "task": "8needle_256k_512k",
        "o200k_tokens": nt,
        "prompt_ids": ids,
        "answer": r["answer"],
        "random_string_to_prepend": r["random_string_to_prepend"],
        "max_new_tokens": 16384,
        "until": [],
    }


def _proc_gw_item(arg: tuple[int, dict]) -> dict | None:
    idx, r = arg
    if r["problem_type"] != "bfs":
        return None
    nt = len(_ENC.encode(r["prompt"], disallowed_special=()))
    if not (131072 < nt <= 262144):
        return None
    ids = _chat_ids([{"role": "user", "content": r["prompt"]}])
    return {
        "id": f"graphwalks_bfs_256k/{idx}",
        "task": "bfs_256k",
        "o200k_tokens": nt,
        "prompt_ids": ids,
        "answer_nodes": list(r["answer_nodes"]),
        "max_new_tokens": 32768,
        "until": [],
    }


def _proc_lb2_item(r: dict) -> dict:
    body = (
        "Please read the following text and answer the question below.\n\n"
        f"<text>\n{r['context']}\n</text>\n\n"
        f"What is the correct answer to this question: {r['question']}\n"
        "Choices:\n"
        f"(A) {r['choice_A']}\n"
        f"(B) {r['choice_B']}\n"
        f"(C) {r['choice_C']}\n"
        f"(D) {r['choice_D']}\n\n"
        'Format your response as follows: "The correct answer is (insert answer here)".'
    )
    ids = _chat_ids([{"role": "user", "content": body}])
    orig_len = len(ids)
    if orig_len > _LB2_MAX:
        half = _LB2_MAX // 2
        ids = ids[:half] + ids[-(_LB2_MAX - half) :]
    return {
        "id": f"lb2/{r['_id']}",
        "task": f"{r['domain']}/{r['length']}/{r['difficulty']}",
        "length_bucket": r["length"],
        "difficulty": r["difficulty"],
        "orig_prompt_tokens": orig_len,
        "prompt_ids": ids,
        "answer": r["answer"].strip().upper(),
        "max_new_tokens": 32768,
        "until": [],
    }


def _build_gpqa_from_hf(tok, effort: str, out_path: Path, seed: int = 42) -> dict:
    from datasets import load_dataset

    try:
        ds = load_dataset("Idavidrein/gpqa", "gpqa_diamond", split="train")
    except Exception as exc:
        raise RuntimeError(
            "Failed to load gated dataset 'Idavidrein/gpqa' from HuggingFace. "
            "Accept the license at https://huggingface.co/datasets/Idavidrein/gpqa and export HF_TOKEN (or run `hf auth login`)."
        ) from exc
    rng = random.Random(seed)
    rows = []
    for idx, r in enumerate(ds):
        choices = [
            (r["Correct Answer"].strip(), True),
            (r["Incorrect Answer 1"].strip(), False),
            (r["Incorrect Answer 2"].strip(), False),
            (r["Incorrect Answer 3"].strip(), False),
        ]
        rng.shuffle(choices)
        letters = "ABCD"
        gold = next(letters[i] for i, (_, ok) in enumerate(choices) if ok)
        opts = "\n".join(f"({letters[i]}) {txt}" for i, (txt, _) in enumerate(choices))
        body = (
            "Solve the following graduate-level science multiple-choice question carefully. "
            "Conclude with your final choice letter inside \\boxed{} (for example, \\boxed{A}).\n\n"
            f"{r['Question'].strip()}\n\n\n{opts}\n\n"
            "Please write your final answer in the form of \\boxed{A}, \\boxed{B}, \\boxed{C}, or \\boxed{D}"
        )
        s = tok.apply_chat_template(
            [{"role": "user", "content": body}],
            tokenize=False,
            add_generation_prompt=True,
            reasoning_effort=effort,
        )
        ids = tok.encode(s, add_special_tokens=False)
        rows.append(
            {
                "id": f"gpqa_diamond/{idx}",
                "task": r.get("Subdomain", "gpqa_diamond"),
                "prompt_ids": ids,
                "answer": gold,
                "max_new_tokens": 16384,
                "until": [],
            }
        )
    out_path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return {"n": len(rows)}


def _decode_lcb_tests(raw_field: str | list) -> list[dict]:
    if isinstance(raw_field, list):
        return raw_field
    if not raw_field:
        return []
    try:
        return json.loads(raw_field)
    except Exception:
        return json.loads(pickle.loads(zlib.decompress(base64.b64decode(raw_field.encode("utf-8")))))


def _build_lcb_v6_from_hf(tok, effort: str, out_path: Path, max_private_tests: int = 0) -> dict:
    from huggingface_hub import hf_hub_download

    fp = Path(
        hf_hub_download(
            "livecodebench/code_generation_lite",
            "test6.jsonl",
            repo_type="dataset",
            revision=LCB_LITE_REVISION,
        )
    )
    ds = [json.loads(line) for line in fp.open(encoding="utf-8") if line.strip()]
    rows = []
    for idx, r in enumerate(ds):
        # Retain all 175 problems in test6.jsonl (Jan-Apr 2025, matching every archived evaluation arm).
        meta = r.get("metadata") or "{}"
        if isinstance(meta, str):
            try:
                meta = json.loads(meta)
            except Exception:
                meta = {}
        fn_name = str(meta.get("func_name", "") or "")
        starter = (r.get("starter_code") or "").strip()
        if fn_name and starter:
            instr = (
                "Solve the following competitive programming problem in Python 3. "
                "Complete the starter code below inside a single ```python ... ``` code block.\n\n"
                f"{r['question_content'].strip()}\n\nStarter Code:\n```python\n{starter}\n```"
            )
        else:
            instr = (
                "Solve the following competitive programming problem in Python 3. "
                "Read from standard input and write to standard output. "
                "Put your complete solution inside a single ```python ... ``` code block.\n\n"
                f"{r['question_content'].strip()}"
            )
        s = tok.apply_chat_template(
            [{"role": "user", "content": instr}],
            tokenize=False,
            add_generation_prompt=True,
            reasoning_effort=effort,
        )
        ids = tok.encode(s, add_special_tokens=False)
        pub_tests = _decode_lcb_tests(r.get("public_test_cases", []))
        priv_tests = _decode_lcb_tests(r.get("private_test_cases", []))
        if max_private_tests > 0:
            priv_tests = priv_tests[:max_private_tests]
        tests = pub_tests + priv_tests
        rows.append(
            {
                "id": f"lcb_v6/{r.get('question_id', idx)}",
                "task": r.get("platform", "livecodebench"),
                "difficulty": r.get("difficulty", ""),
                "fn_name": fn_name,
                "prompt_ids": ids,
                "test_cases": tests,
                "max_new_tokens": 65536,
                "until": [],
            }
        )
    assert len(rows) == 175, f"Expected 175 LiveCodeBench test6.jsonl problems, got {len(rows)}"
    out_path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return {"n": len(rows), "revision": LCB_LITE_REVISION, "max_private_tests": max_private_tests}


def _load_mrcr_tasks(raw_dir: Path, from_hf: bool) -> list[tuple[str, int, dict]]:
    parquets = sorted(raw_dir.glob("mrcr_8needle_*.parquet")) if raw_dir.exists() else []
    if parquets and not from_hf:
        tasks = []
        for fp in parquets:
            for idx, r in enumerate(pq.read_table(fp).to_pylist()):
                tasks.append((fp.stem, idx, r))
        return tasks
    from huggingface_hub import hf_hub_download, list_repo_files

    files = [f for f in list_repo_files("openai/mrcr", repo_type="dataset") if "8needle" in f and f.endswith(".parquet")]
    tasks = []
    for f in sorted(files):
        local = Path(hf_hub_download("openai/mrcr", f, repo_type="dataset"))
        stem = local.stem if local.stem.startswith("mrcr_") else f"mrcr_{local.stem}"
        for idx, r in enumerate(pq.read_table(local).to_pylist()):
            tasks.append((stem, idx, r))
    return tasks


def _load_gw_tasks(raw_dir: Path, from_hf: bool) -> list[tuple[int, dict]]:
    gw_fp = raw_dir / "graphwalks_256k_to_1mil.parquet"
    if gw_fp.exists() and not from_hf:
        return list(enumerate(pq.read_table(gw_fp).to_pylist()))
    from huggingface_hub import hf_hub_download

    local = Path(hf_hub_download("openai/graphwalks", "graphwalks_256k_to_1mil.parquet", repo_type="dataset"))
    return list(enumerate(pq.read_table(local).to_pylist()))


def _load_lb2_raw(eval_raw: Path, from_hf: bool) -> list[dict]:
    lb_fp = eval_raw / "longbench_v2.jsonl"
    if lb_fp.exists() and not from_hf:
        return [json.loads(l) for l in lb_fp.open() if l.strip()]
    from datasets import load_dataset

    return list(load_dataset("THUDM/LongBench-v2", split="train"))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", required=True, help="Local path or HuggingFace repo ID for Inkling-2 / VarLoop tokenizer")
    parser.add_argument("--raw-dir", type=Path, default=Path("./data/official_sec5"))
    parser.add_argument("--eval-raw", type=Path, default=Path("./data/eval_raw"))
    parser.add_argument("--sec5-dir", type=Path, default=Path("./data/eval_sec5_high"))
    parser.add_argument("--output", type=Path, default=Path("./eval_official_exact"))
    parser.add_argument("--from-hf", action="store_true", help="Download all 5 official benchmarks directly from HuggingFace Hub")
    parser.add_argument("--effort", default="high")
    parser.add_argument("--lb2-max-tokens", type=int, default=990000)
    parser.add_argument(
        "--lcb-max-private-tests",
        type=int,
        default=0,
        help="Optional cap on decoded private tests per LiveCodeBench problem (0 = keep all; 25 matches early prepare_frontier_eval.py).",
    )
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)
    summary = {}

    with ProcessPoolExecutor(
        max_workers=args.workers,
        initializer=_init_worker,
        initargs=(str(args.model_path), args.effort, args.lb2_max_tokens),
    ) as ex:
        # 1. MRCR v2 8-needle 256K-512K (exact 100 official items)
        mrcr_tasks = _load_mrcr_tasks(args.raw_dir, args.from_hf)
        mrcr_rows = [x for x in ex.map(_proc_mrcr_item, mrcr_tasks) if x is not None]
        (args.output / "mrcr_8n_256k_512k.jsonl").write_text(
            "".join(json.dumps(r) + "\n" for r in mrcr_rows)
        )
        m_lens = [len(r["prompt_ids"]) for r in mrcr_rows]
        summary["mrcr_8n_256k_512k"] = {
            "n": len(mrcr_rows),
            "min_tok": min(m_lens) if m_lens else 0,
            "med_tok": sorted(m_lens)[len(m_lens) // 2] if m_lens else 0,
            "max_tok": max(m_lens) if m_lens else 0,
        }
        print("Built mrcr_8n_256k_512k:", summary["mrcr_8n_256k_512k"], flush=True)

        # 2. GraphWalks BFS 256K (exact 100 official 256K items)
        gw_tasks = _load_gw_tasks(args.raw_dir, args.from_hf)
        gw_rows = [x for x in ex.map(_proc_gw_item, gw_tasks) if x is not None]
        (args.output / "graphwalks_bfs_256k.jsonl").write_text(
            "".join(json.dumps(r) + "\n" for r in gw_rows)
        )
        g_lens = [len(r["prompt_ids"]) for r in gw_rows]
        summary["graphwalks_bfs_256k"] = {
            "n": len(gw_rows),
            "min_tok": min(g_lens) if g_lens else 0,
            "med_tok": sorted(g_lens)[len(g_lens) // 2] if g_lens else 0,
            "max_tok": max(g_lens) if g_lens else 0,
        }
        print("Built graphwalks_bfs_256k:", summary["graphwalks_bfs_256k"], flush=True)

        # 3. LongBench v2 1M (all 503 items untruncated up to 990K tokens)
        lb_raw = _load_lb2_raw(args.eval_raw, args.from_hf)
        lb_rows = list(ex.map(_proc_lb2_item, lb_raw))
        (args.output / "longbench_v2_1m.jsonl").write_text(
            "".join(json.dumps(r) + "\n" for r in lb_rows)
        )
        l_lens = [len(r["prompt_ids"]) for r in lb_rows]
        n_trunc = sum(1 for r in lb_rows if r["orig_prompt_tokens"] > args.lb2_max_tokens)
        summary["longbench_v2_1m"] = {
            "n": len(lb_rows),
            "min_tok": min(l_lens) if l_lens else 0,
            "med_tok": sorted(l_lens)[len(l_lens) // 2] if l_lens else 0,
            "max_tok": max(l_lens) if l_lens else 0,
            "truncated_gt_990k": n_trunc,
        }
        print("Built longbench_v2_1m:", summary["longbench_v2_1m"], flush=True)

    # 4. GPQA Diamond (198) & LiveCodeBench v6 (175): copy/link local if present, else fetch from HF
    tok = None
    for fn, builder in (
        ("gpqa_diamond_high.jsonl", lambda t, e, p: _build_gpqa_from_hf(t, e, p)),
        ("livecodebench_v6_high.jsonl", lambda t, e, p: _build_lcb_v6_from_hf(t, e, p, args.lcb_max_private_tests)),
    ):
        src = args.sec5_dir / fn
        dst = args.output / fn
        if src.exists() and not args.from_hf:
            if dst.exists() or dst.is_symlink():
                dst.unlink()
            os.symlink(src.resolve(), dst)
            summary[fn.replace(".jsonl", "")] = {"source": str(src.resolve())}
        else:
            if tok is None:
                local_only = Path(args.model_path).exists()
                tok = AutoTokenizer.from_pretrained(args.model_path, local_files_only=local_only, trust_remote_code=True)
            summary[fn.replace(".jsonl", "")] = builder(tok, args.effort, dst)
            print(f"Built {fn} from HuggingFace:", summary[fn.replace(".jsonl", "")], flush=True)

    (args.output / "manifest.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("ALL_OFFICIAL_EXACT_DONE:", json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
