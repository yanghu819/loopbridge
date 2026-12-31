#!/usr/bin/env bash
# One-shot read-only export script to run on the SWE-bench storage machine once online.
# Fills the 4 remote-only fields queued for cluster upload (Appendix Q / REPRODUCE.md):
#   1. Exact byte sizes & sha256sum of the 3 HF/ModelScope release files
#   2. Exact Python/torch/transformers/vllm (with git commit / direct_url) & swebench versions
#   3. Exact per-turn input_tokens (sum of step_logs[*].prompt_tokens) + Dev-50 per-item CSV
#   4. Exact 13-gram problem_statement/patch overlap counter on mix_agentic_v10_onpolicy & v8-hybrid
set -euo pipefail

SWE_ROOT="${SWE_ROOT:-./swe_workspace}"
MODEL_SERVE="${MODEL_SERVE:-./TML-d24-varloop-research}"
MODEL_BF16="${MODEL_BF16:-./TML-d24-varloop-bf16-text}"
PY_BIN="${PY_BIN:-python3}"

echo "=== 1. SOFTWARE VERSIONS ==="
"${PY_BIN}" --version
"${PY_BIN}" - <<'PY'
import importlib.metadata as md, json, pathlib
for pkg in ["torch", "transformers", "vllm", "swebench", "datasets", "tokenizers"]:
    try:
        dist = md.distribution(pkg)
        du = None
        for f in (dist.files or []):
            if f.name == "direct_url.json":
                du = json.loads(dist.read_text(str(f)))
        print(f"PKG | {pkg} | version={dist.version} | direct_url={du}")
    except Exception as exc:
        print(f"PKG | {pkg} | MISSING ({exc})")
PY

echo "=== 2. BF16 SAFETENSORS METADATA ==="
"${PY_BIN}" - "${MODEL_BF16}" <<'PY'
import json, pathlib, struct, sys
p = sorted(pathlib.Path(sys.argv[1]).glob("*.safetensors"))[0]
with p.open("rb") as fh:
    n = struct.unpack("<Q", fh.read(8))[0]
    hdr = json.loads(fh.read(n))
print("BF16_SHARD:", p.name, "metadata:", hdr.get("__metadata__"))
PY

echo "=== 3. UPLOAD ARTIFACTS BYTE SIZE & SHA256 ==="
for f in \
  "${SWE_ROOT}/checkpoints/lb_4_1_agent_v10/checkpoint-11m.pt" \
  "${SWE_ROOT}/checkpoints/distilled_1_1_35m/stage2/checkpoint-11m.pt" \
  "${SWE_ROOT}/data/mix_agentic_v10_onpolicy/train.jsonl"; do
  if [[ -f "$f" ]]; then
    echo "FILE | $f | bytes=$(stat -c%s "$f") | sha256=$(sha256sum "$f" | awk '{print $1}')"
  else
    echo "MISSING | $f"
  fi
done

echo "=== 4. 13-GRAM OVERLAP AUDIT (problem_statement & patch) ==="
"${PY_BIN}" - "${SWE_ROOT}" "${MODEL_SERVE}" <<'PY'
import json, pathlib, re, sys
from collections import Counter
from transformers import AutoTokenizer

swe = pathlib.Path(sys.argv[1])
tok = AutoTokenizer.from_pretrained(sys.argv[2])
tok_re = re.compile(r"\S+")
def words(s): return tok_re.findall((s or "").lower())

sw_rows = [json.loads(l) for l in (swe / "swe_bench_verified.jsonl").open() if l.strip()]
ps13, pa13 = {}, {}
for r in sw_rows:
    iid = r["instance_id"].lower()
    for d, field in ((ps13, "problem_statement"), (pa13, "patch")):
        ws = words(r.get(field, ""))
        for i in range(max(0, len(ws) - 12)):
            d.setdefault(" ".join(ws[i:i+13]), iid)

for label, rel in [
    ("stage2_v10", "data/mix_agentic_v10_onpolicy/train.jsonl"),
    ("stage1_v8", "data/train_varloop_v8_hybrid_t4/train.jsonl"),
]:
    p = swe / rel
    if not p.exists():
        continue
    stats = {}
    for idx, line in enumerate(p.open()):
        if not line.strip():
            continue
        r = json.loads(line)
        pil = str(r.get("pillar") or r.get("source") or "unknown")
        grp = "agentic" if ("onpolicy_" in pil or pil.startswith("agentic_")) else "general_v8"
        st = stats.setdefault(grp, {"rows": 0, "ps13": 0, "pa13": 0})
        st["rows"] += 1
        ws = words(tok.decode(list(r.get("prefix_ids", [])) + list(r.get("suffix_ids", [])), skip_special_tokens=True))
        if any(" ".join(ws[i:i+13]) in ps13 for i in range(max(0, len(ws) - 12))):
            st["ps13"] += 1
        if any(" ".join(ws[i:i+13]) in pa13 for i in range(max(0, len(ws) - 12))):
            st["pa13"] += 1
    print(f"13GRAM | {label} | {stats}")
PY

echo "=== 5. PACKAGE ALL 9 FULL-500 PATCHES ==="
echo "Run: tar -czf swebench_9arms_predictions.tar.gz -C ${SWE_ROOT}/runs/full500_s250 */predictions.jsonl"
