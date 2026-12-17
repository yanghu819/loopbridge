"""Build local JSONL data files for `ouro/lmeval_tasks/evalplus_local/*.yaml` using `evalplus`
and rewrite each YAML's `data_files.test` path to point at `OUT_DIR`.

usage: python ouro/scripts/mk_evalplus_local.py MODEL_DIR [OUT_DIR]
  MODEL_DIR  Hugging Face model directory (provides tokenizer chat template for *-chat.jsonl)
  OUT_DIR    Destination directory (default: ${M:-/dev/shm/big-small-ouro}/evalplus-data)
"""
import json
import os
import re
import sys
from pathlib import Path

from evalplus.data import get_human_eval_plus, get_mbpp_plus
from evalplus.provider.utility import make_raw_chat_prompt
from transformers import AutoTokenizer

TASKS_DIR = Path(__file__).resolve().parents[1] / "lmeval_tasks" / "evalplus_local"

SPECS = [
    ("humaneval", get_human_eval_plus, "HumanEvalPlus-v0.1.10"),
    ("mbpp", get_mbpp_plus, "MbppPlus-v0.2.0"),
]


def main() -> None:
    if len(sys.argv) < 2:
        raise SystemExit("usage: python ouro/scripts/mk_evalplus_local.py MODEL_DIR [OUT_DIR]")
    model_dir = sys.argv[1]
    out_dir = Path(sys.argv[2]) if len(sys.argv) > 2 else Path(os.environ.get("M", "/dev/shm/big-small-ouro")) / "evalplus-data"
    out_dir.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)

    for dataset, loader, stem in SPECS:
        problems = loader()
        raw_path = out_dir / f"{stem}-prompts.jsonl"
        chat_path = out_dir / f"{stem}-chat.jsonl"
        with raw_path.open("w") as f_raw, chat_path.open("w") as f_chat:
            for task_id, prob in problems.items():
                row = {"task_id": task_id, "prompt": prob["prompt"], "entry_point": prob["entry_point"]}
                f_raw.write(json.dumps(row, ensure_ascii=False) + "\n")
                chat_prompt = make_raw_chat_prompt(
                    task_prompt=prob["prompt"],
                    instruction_prefix="Please provide a self-contained Python script that solves the following problem in a markdown code block:",
                    response_prefix="Below is a Python script with a self-contained function that solves the problem and passes corresponding tests:",
                    tokenizer=tok,
                )
                f_chat.write(json.dumps({**row, "chat_prompt": chat_prompt}, ensure_ascii=False) + "\n")
        for suffix, dest in (("local", raw_path), ("chat_local", chat_path)):
            yp = TASKS_DIR / f"{dataset}plus_{suffix}.yaml"
            if yp.exists():
                txt = re.sub(r"(^\s*test:\s*).*$", rf"\1{dest}", yp.read_text(), count=1, flags=re.M)
                yp.write_text(txt)
        print(f"wrote {raw_path} and {chat_path} ({len(problems)} problems)")


if __name__ == "__main__":
    main()
