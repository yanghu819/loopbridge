"""Build multi-length OpenAI MRCR v2 8-needle evaluation splits for effective-capacity decay curves.

Extracts 98–100-item official o200k_base context-length bins from `openai/mrcr` 8-needle parquets
(identical chat template & SequenceMatcher scoring to `prepare_official_exact.py`):
  - `mrcr_8n_16k_32k.jsonl`  : (16,384,  32,768]
  - `mrcr_8n_32k_64k.jsonl`  : (32,768,  65,536]
  - `mrcr_8n_64k_128k.jsonl` : (65,536, 131,072]
  - `mrcr_8n_128k_256k.jsonl`: (131,072, 262,144]
(Paired with existing official `mrcr_8n_256k_512k.jsonl` in `eval_official_exact/`.)
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import pyarrow.parquet as pq
import tiktoken
from transformers import AutoTokenizer

BINS = [
    ("mrcr_8n_16k_32k", 16384, 32768),
    ("mrcr_8n_32k_64k", 32768, 65536),
    ("mrcr_8n_64k_128k", 65536, 131072),
    ("mrcr_8n_128k_256k", 131072, 262144),
]

_TOK = None
_ENC = None
_EFFORT = "high"


def _init_worker(model_path: str, effort: str) -> None:
    global _TOK, _ENC, _EFFORT
    local_only = Path(model_path).exists()
    _TOK = AutoTokenizer.from_pretrained(model_path, local_files_only=local_only, trust_remote_code=True)
    _ENC = tiktoken.get_encoding("o200k_base")
    _EFFORT = effort


def _proc_item(arg: tuple[str, int, dict]) -> tuple[str, dict] | None:
    stem, idx, r = arg
    msgs = json.loads(r["prompt"]) if isinstance(r["prompt"], str) else r["prompt"]
    nt = sum(len(_ENC.encode(m["content"], disallowed_special=())) for m in msgs) + len(
        _ENC.encode(r["answer"], disallowed_special=())
    )
    matched = None
    for bname, lo, hi in BINS:
        if lo < nt <= hi:
            matched = bname
            break
    if matched is None:
        return None
    norm_msgs = [{"role": m["role"], "content": m["content"]} for m in msgs]
    s = _TOK.apply_chat_template(
        norm_msgs, tokenize=False, add_generation_prompt=True, reasoning_effort=_EFFORT
    )
    ids = _TOK.encode(s, add_special_tokens=False)
    return (
        matched,
        {
            "id": f"{matched}/{stem}/{idx}",
            "task": matched,
            "o200k_tokens": nt,
            "prompt_ids": ids,
            "answer": r["answer"],
            "random_string_to_prepend": r["random_string_to_prepend"],
            "max_new_tokens": 16384,
            "until": [],
        },
    )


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


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", required=True)
    ap.add_argument("--raw-dir", type=Path, default=Path("/dev/shm/inkling/data/official_sec5"))
    ap.add_argument("--output", type=Path, default=Path("/dev/shm/inkling/eval_mrcr_decay"))
    ap.add_argument("--from-hf", action="store_true")
    ap.add_argument("--effort", default="high")
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)
    tasks = _load_mrcr_tasks(args.raw_dir, args.from_hf)
    buckets: dict[str, list[dict]] = {bname: [] for bname, _, _ in BINS}

    with ProcessPoolExecutor(
        max_workers=args.workers,
        initializer=_init_worker,
        initargs=(str(args.model_path), args.effort),
    ) as ex:
        for res in ex.map(_proc_item, tasks):
            if res is not None:
                bname, row = res
                buckets[bname].append(row)

    summary = {}
    for bname, _, _ in BINS:
        rows = buckets[bname]
        (args.output / f"{bname}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        lens = [len(r["prompt_ids"]) for r in rows]
        summary[bname] = {
            "n": len(rows),
            "min_tok": min(lens) if lens else 0,
            "med_tok": sorted(lens)[len(lens) // 2] if lens else 0,
            "max_tok": max(lens) if lens else 0,
        }
        print(f"Built {bname}: {summary[bname]}", flush=True)

    (args.output / "manifest.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("MRCR_DECAY_DATA_READY!", flush=True)


if __name__ == "__main__":
    main()
