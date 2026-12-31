"""Build decontaminated multi-turn agentic LoopBridge distillation data from ZGCM-1.5-Data.

Constructs bit-exact Inkling-2 (`TML-d24-varloop`) `(prefix_ids, suffix_ids)` turn-boundary
splits from verified coding/SWE/terminal multi-turn trajectories (DeepSWE, SWE-Atlas-QnA,
NL2Repo) mixed with general single-turn `v8-hybrid` data.

Crucially, `train_inkling.py` supervises every suffix position strictly via frozen 4/4 teacher
Forward-KL / Generalized-JSD (`KL(p_{4/4} || p_{4/n})`) — zero external SFT label supervision —
so the adapter only learns to bridge long multi-turn code/bash KV caches (4K–48K) from the
frozen 4/4 teacher into fast n-loop decode (4/1 and 4/2).
"""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path
import random
import re
from typing import Any

try:
    from inkling.swebench.eval_swebench_minimal import TOOLS_SPEC, _sanitize_special
except ImportError:
    from eval_swebench_minimal import TOOLS_SPEC, _sanitize_special


SHELL_TOOL_ALIASES = frozenset({"bash", "exec_command", "execute_bash", "shell", "run_shell", "terminal"})
_WS_RE = re.compile(r"\s+")


def _normalize_text(text: str) -> str:
    return _WS_RE.sub(" ", text).strip().lower()


# Top-level /testbed/<pkg>/ source roots for the 12 SWE-bench Verified repositories (defends against paraphrased PRs)
SWEBENCH_TESTBED_PREFIXES = (
    "/testbed/astropy/",
    "/testbed/django/",
    "/testbed/src/flask/",
    "/testbed/flask/",
    "/testbed/lib/matplotlib/",
    "/testbed/pylint/",
    "/testbed/src/_pytest/",
    "/testbed/requests/",
    "/testbed/src/requests/",
    "/testbed/sklearn/",
    "/testbed/seaborn/",
    "/testbed/sphinx/",
    "/testbed/sympy/",
    "/testbed/xarray/",
)


def load_swebench_decontam_index(dataset_jsonl: Path) -> dict[str, set[str]]:
    """Build exact decontamination fingerprints from all 500 SWE-bench Verified instances."""
    instance_ids: set[str] = set()
    commits: set[str] = set()
    problem_anchors: set[str] = set()
    testbed_prefixes: set[str] = set(SWEBENCH_TESTBED_PREFIXES)
    with dataset_jsonl.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            iid = str(row.get("instance_id", "")).strip().lower()
            if iid:
                instance_ids.add(iid)
            repo = str(row.get("repo", "")).strip().lower()
            if "/" in repo:
                repo_name = repo.split("/", 1)[1].replace("-", "_")
                if repo_name == "scikit_learn":
                    testbed_prefixes.add("/testbed/sklearn/")
                else:
                    testbed_prefixes.add(f"/testbed/{repo_name}/")
            bc = str(row.get("base_commit", "")).strip().lower()
            if len(bc) >= 12:
                commits.add(bc[:12])
            ps = _normalize_text(str(row.get("problem_statement", "")))
            if len(ps) >= 100:
                # Take two distinct 100-char anchors per issue for high-recall exact match
                problem_anchors.add(ps[:100])
                mid = max(0, (len(ps) - 100) // 2)
                problem_anchors.add(ps[mid : mid + 100])
    return {
        "instance_ids": instance_ids,
        "commits": commits,
        "problem_anchors": problem_anchors,
        "testbed_prefixes": testbed_prefixes,
    }


def check_text_contamination(blob: str, decontam_idx: dict[str, set[str]]) -> str | None:
    """Return matched fingerprint reason if normalized text overlaps SWE-bench Verified, else None."""
    if not blob:
        return None
    for iid in decontam_idx["instance_ids"]:
        if iid in blob:
            return f"instance_id:{iid}"
    for bc in decontam_idx["commits"]:
        if bc in blob:
            return f"base_commit:{bc}"
    for anc in decontam_idx["problem_anchors"]:
        if anc in blob:
            return f"problem_anchor:{anc[:40]}"
    for tb in decontam_idx.get("testbed_prefixes", set()):
        if tb in blob:
            return f"testbed_repo:{tb}"
    return None


def check_trajectory_contamination(
    messages: list[dict[str, Any]],
    decontam_idx: dict[str, set[str]],
) -> str | None:
    """Return matched fingerprint reason if trajectory overlaps SWE-bench Verified, else None."""
    chunks: list[str] = []
    for m in messages:
        c = m.get("content")
        if isinstance(c, str) and c:
            chunks.append(c)
    blob = _normalize_text("\n".join(chunks))
    return check_text_contamination(blob, decontam_idx)


def _coerce_tool_call(raw_call: dict[str, Any]) -> tuple[str, dict[str, Any]] | None:
    """Parse an OpenAI/ZGCM tool_call object and normalize shell aliases to Inkling `bash`."""
    fn_obj = raw_call.get("function") if isinstance(raw_call.get("function"), dict) else raw_call
    if not isinstance(fn_obj, dict):
        return None
    name = str(fn_obj.get("name", "")).strip()
    if not name:
        return None
    raw_args = fn_obj.get("arguments", fn_obj.get("args", {}))
    if isinstance(raw_args, str):
        try:
            args = json.loads(raw_args)
        except json.JSONDecodeError:
            args = {"command": raw_args} if name in SHELL_TOOL_ALIASES else {"raw": raw_args}
    elif isinstance(raw_args, dict):
        args = dict(raw_args)
    else:
        args = {}

    if name in SHELL_TOOL_ALIASES:
        cmd = args.get("command", args.get("cmd", args.get("script", "")))
        if not isinstance(cmd, str):
            cmd = str(cmd)
        return "bash", {"command": cmd}
    return name, args


def _normalize_tools_spec(raw_tools: Any, used_tool_names: set[str]) -> list[dict[str, Any]]:
    """Build clean OpenAI-style tool schema matching normalized tool names."""
    specs: list[dict[str, Any]] = []
    seen: set[str] = set()
    if "bash" in used_tool_names:
        specs.append(TOOLS_SPEC[0])
        seen.add("bash")
    if isinstance(raw_tools, list):
        for t in raw_tools:
            if not isinstance(t, dict):
                continue
            fn = t.get("function") if isinstance(t.get("function"), dict) else t
            if not isinstance(fn, dict):
                continue
            name = str(fn.get("name", "")).strip()
            if not name or name in SHELL_TOOL_ALIASES or name in seen:
                continue
            if name not in used_tool_names:
                continue
            specs.append(
                {
                    "type": "function",
                    "function": {
                        "name": name,
                        "description": str(fn.get("description", ""))[:400],
                        "parameters": fn.get("parameters", {"type": "object", "properties": {}}),
                    },
                }
            )
            seen.add(name)
    for name in sorted(used_tool_names - seen):
        specs.append(
            {
                "type": "function",
                "function": {
                    "name": name,
                    "description": f"Invoke tool `{name}`.",
                    "parameters": {"type": "object", "properties": {}},
                },
            }
        )
    return specs or list(TOOLS_SPEC)


def format_assistant_turn_inkling(msg: dict[str, Any]) -> tuple[str, list[str]]:
    """Format one assistant turn into bit-exact Inkling-2 native tokens.

    Returns `(formatted_str_without_eos, called_tool_names)`.
    """
    parts: list[str] = []
    called_names: list[str] = []

    reasoning = msg.get("reasoning_content")
    if isinstance(reasoning, str) and reasoning.strip():
        parts.append(f"<|message_model|><|content_thinking|>{_sanitize_special(reasoning.strip())}<|end_message|>")

    content = msg.get("content")
    if isinstance(content, str) and content.strip():
        parts.append(f"<|message_model|><|content_text|>{_sanitize_special(content.strip())}<|end_message|>")

    raw_calls = msg.get("tool_calls") or []
    if isinstance(raw_calls, list):
        for tc in raw_calls:
            if not isinstance(tc, dict):
                continue
            parsed = _coerce_tool_call(tc)
            if parsed is None:
                continue
            fn, args = parsed
            called_names.append(fn)
            # Match official Inkling-2 `chat_template.jinja` bit-for-bit:
            # `{"name":<fn>,"args":{<case-sensitive sorted keys>}}` with compact separators=(",", ":")
            sorted_args = {k: args[k] for k in sorted(args.keys())} if isinstance(args, dict) else {}
            payload = _sanitize_special(
                json.dumps({"name": fn, "args": sorted_args}, ensure_ascii=False, separators=(",", ":"))
            )
            parts.append(f"<|message_model|>{fn}<|content_invoke_tool_json|>{payload}<|end_message|>")

    return "".join(parts), called_names


def format_tool_output_inkling(tool_name: str, content: Any, max_chars: int = 16000) -> str:
    """Format one tool response into bit-exact Inkling-2 `<|message_tool|>` framing."""
    text = content if isinstance(content, str) else json.dumps(content, ensure_ascii=False)
    if len(text) > max_chars:
        head = int(max_chars * 0.375)
        tail = max_chars - head
        text = f"{text[:head]}\n\n[... {len(text) - head - tail:,} chars omitted ...]\n\n{text[-tail:]}"
    safe = _sanitize_special(text)
    return f"<|message_tool|>{tool_name}<|content_text|>{safe}<|end_message|>"


def extract_turn_boundary_samples(
    record: dict[str, Any],
    *,
    source_name: str,
    rec_idx: int,
    tokenizer: Any,
    rng: random.Random,
    max_total_tokens: int = 50000,
    min_prefix_tokens: int = 512,
    min_suffix_tokens: int = 128,
    max_suffix_tokens: int = 4096,
    max_splits_per_traj: int = 10,
) -> list[dict[str, Any]]:
    """Convert one multi-turn ZGCM trajectory into stratified `(prefix_ids, suffix_ids)` rows.

    Prefix always ends at `<|end_message|>` (after initial user prompt or tool responses);
    suffix always starts at `<|message_model|>` and ends at `<|end_message|><|content_model_end_sampling|>`,
    matching `train_varloop_v8_hybrid_t4` and live Policy I-exact SWE serving bit-for-bit.
    """
    messages = record.get("messages") or []
    if not isinstance(messages, list) or len(messages) < 3:
        return []

    # Separate initial prompt (system + leading user messages) from turn stream
    sys_parts: list[str] = []
    user_parts: list[str] = []
    idx = 0
    while idx < len(messages) and messages[idx].get("role") in ("system", "user"):
        role = messages[idx].get("role")
        c = messages[idx].get("content")
        if isinstance(c, str) and c.strip():
            if role == "system":
                sys_parts.append(_sanitize_special(c.strip()))
            else:
                user_parts.append(_sanitize_special(c.strip()))
        idx += 1

    if not user_parts:
        return []

    # Group remaining turns as (assistant_str, tool_names, follow_obs_str)
    turns: list[tuple[str, str]] = []
    used_tools: set[str] = set()
    cur_asst_str: str | None = None
    cur_tool_queue: list[str] = []
    cur_obs_parts: list[str] = []

    def _flush_turn() -> None:
        nonlocal cur_asst_str, cur_tool_queue, cur_obs_parts
        if cur_asst_str:
            turns.append((cur_asst_str, "".join(cur_obs_parts)))
        cur_asst_str = None
        cur_tool_queue = []
        cur_obs_parts = []

    for m in messages[idx:]:
        role = m.get("role")
        if role == "assistant":
            _flush_turn()
            asst_s, tnames = format_assistant_turn_inkling(m)
            if asst_s:
                cur_asst_str = asst_s
                cur_tool_queue = list(tnames)
                used_tools.update(tnames)
        elif role == "tool":
            if cur_asst_str is None:
                continue
            tname = cur_tool_queue.pop(0) if cur_tool_queue else "bash"
            used_tools.add(tname)
            cur_obs_parts.append(format_tool_output_inkling(tname, m.get("content", "")))
        elif role == "user":
            if cur_asst_str is None:
                continue
            c = m.get("content")
            if isinstance(c, str) and c.strip():
                cur_obs_parts.append(f"<|message_user|><|content_text|>{_sanitize_special(c.strip())}<|end_message|>")
    _flush_turn()

    if len(turns) < 2:
        return []

    # Build Turn 0 prompt via Inkling-2's official chat template
    tools_spec = _normalize_tools_spec(record.get("tools"), used_tools)
    init_msgs: list[dict[str, str]] = []
    if sys_parts:
        # Keep concise system framing so issue + code history dominate context
        init_msgs.append({"role": "system", "content": "\n\n".join(sys_parts)[:4000]})
    init_msgs.append({"role": "user", "content": "\n\n".join(user_parts)})
    prompt0_str = tokenizer.apply_chat_template(
        init_msgs,
        tools=tools_spec,
        reasoning_effort="high",
        tokenize=False,
        add_generation_prompt=True,
    )

    eos_id = tokenizer.eos_token_id
    if eos_id is None:
        raise ValueError("Tokenizer missing eos_token_id")

    running_prefix: list[int] = list(tokenizer.encode(prompt0_str, add_special_tokens=False))
    if len(running_prefix) >= max_total_tokens - min_suffix_tokens:
        return []

    # Collect all valid candidate turn boundaries across the trajectory up to max_total_tokens
    candidates: list[tuple[int, list[int], list[int]]] = []
    for t_idx, (asst_s, obs_s) in enumerate(turns):
        asst_ids = list(tokenizer.encode(asst_s, add_special_tokens=False))
        asst_ids.append(int(eos_id))
        p_len = len(running_prefix)
        s_len = len(asst_ids)
        if p_len + s_len > max_total_tokens:
            break
        if p_len >= min_prefix_tokens and min_suffix_tokens <= s_len <= max_suffix_tokens:
            candidates.append((t_idx, list(running_prefix), asst_ids))
        # Advance prefix with this assistant turn + its tool observations
        running_prefix.extend(asst_ids)
        if obs_s:
            running_prefix.extend(tokenizer.encode(obs_s, add_special_tokens=False))
        if len(running_prefix) >= max_total_tokens - min_suffix_tokens:
            break

    if not candidates:
        return []

    # Stratify selected splits across prefix-length buckets (short / mid / long / ultra-long)
    # so long multi-turn code contexts (16K–48K) are heavily represented!
    if len(candidates) <= max_splits_per_traj:
        chosen = candidates
    else:
        buckets: dict[int, list[tuple[int, list[int], list[int]]]] = {0: [], 1: [], 2: [], 3: []}
        for cand in candidates:
            plen = len(cand[1])
            b = 0 if plen < 8000 else (1 if plen < 18000 else (2 if plen < 32000 else 3))
            buckets[b].append(cand)
        chosen = []
        # Round-robin from longest buckets downward to prioritize long-context multi-turn bridging
        order = [3, 2, 1, 0]
        for b in order:
            rng.shuffle(buckets[b])
        while len(chosen) < max_splits_per_traj:
            added = False
            for b in order:
                if buckets[b] and len(chosen) < max_splits_per_traj:
                    chosen.append(buckets[b].pop())
                    added = True
            if not added:
                break
        chosen.sort(key=lambda x: x[0])

    out: list[dict[str, Any]] = []
    for t_idx, p_ids, s_ids in chosen:
        out.append(
            {
                "id": f"zgcm::{source_name}/{rec_idx:05d}#t{t_idx:03d}",
                "pillar": f"agentic_{source_name}",
                "prefix_ids": p_ids,
                "suffix_ids": s_ids,
                "effective_tokens": len(s_ids),
            }
        )
    return out


def build_mixed_dataset(
    *,
    zgcm_dir: Path,
    v8_hybrid_jsonl: Path,
    swebench_jsonl: Path,
    model_path: Path,
    out_dir: Path,
    target_agentic_tokens: int = 14_000_000,
    target_general_tokens: int = 14_000_000,
    max_total_tokens: int = 50000,
    min_prefix_tokens: int = 512,
    seed: int = 42,
) -> dict[str, Any]:
    from transformers import AutoTokenizer

    rng = random.Random(seed)
    tokenizer = AutoTokenizer.from_pretrained(str(model_path))
    decontam_idx = load_swebench_decontam_index(swebench_jsonl)

    sources = [
        ("deepswe", zgcm_dir / "deepswe_train.jsonl.gz", 24),
        ("swe_atlas_qna", zgcm_dir / "swe_atlas_qna_train.jsonl.gz", 8),
        ("nl2repo", zgcm_dir / "nl2repo_train.jsonl.gz", 6),
    ]

    agentic_rows: list[dict[str, Any]] = []
    decontam_hits: list[dict[str, Any]] = []
    per_source_stats: dict[str, dict[str, int]] = {}

    for src_name, gz_path, max_splits in sources:
        if not gz_path.exists():
            continue
        raw_cnt = 0
        dropped = 0
        kept_samples = 0
        kept_tokens = 0
        with gzip.open(gz_path, "rt", encoding="utf-8") as f:
            for rec_idx, line in enumerate(f):
                if not line.strip():
                    continue
                raw_cnt += 1
                rec = json.loads(line)
                hit = check_trajectory_contamination(rec.get("messages") or [], decontam_idx)
                if hit is not None:
                    dropped += 1
                    decontam_hits.append({"source": src_name, "rec_idx": rec_idx, "reason": hit})
                    continue
                samples = extract_turn_boundary_samples(
                    rec,
                    source_name=src_name,
                    rec_idx=rec_idx,
                    tokenizer=tokenizer,
                    rng=rng,
                    max_total_tokens=max_total_tokens,
                    min_prefix_tokens=min_prefix_tokens,
                    max_splits_per_traj=max_splits,
                )
                agentic_rows.extend(samples)
                kept_samples += len(samples)
                kept_tokens += sum(s["effective_tokens"] for s in samples)
        per_source_stats[src_name] = {
            "raw_trajectories": raw_cnt,
            "decontam_dropped": dropped,
            "candidate_splits": kept_samples,
            "candidate_suffix_tokens": kept_tokens,
        }
        print(f"[ZGCM {src_name}] {per_source_stats[src_name]}", flush=True)

    # Balance & subsample agentic rows to target_agentic_tokens (upsampling long >=16K splits if helpful)
    rng.shuffle(agentic_rows)
    selected_agentic: list[dict[str, Any]] = []
    ag_toks = 0
    for r in agentic_rows:
        if ag_toks >= target_agentic_tokens:
            break
        selected_agentic.append(r)
        ag_toks += r["effective_tokens"]

    # Subsample general v8-hybrid rows proportionally across pillars to target_general_tokens
    gen_rows = [json.loads(l) for l in v8_hybrid_jsonl.open("r", encoding="utf-8") if l.strip()]
    rng.shuffle(gen_rows)
    selected_general: list[dict[str, Any]] = []
    gen_toks = 0
    for r in gen_rows:
        if gen_toks >= target_general_tokens:
            break
        selected_general.append(r)
        gen_toks += int(r.get("effective_tokens", len(r["suffix_ids"])))

    combined = selected_agentic + selected_general
    rng.shuffle(combined)

    out_dir.mkdir(parents=True, exist_ok=True)
    out_jsonl = out_dir / "train.jsonl"
    with out_jsonl.open("w", encoding="utf-8") as fout:
        for r in combined:
            fout.write(json.dumps(r, ensure_ascii=False) + "\n")

    ag_plens = sorted(len(r["prefix_ids"]) for r in selected_agentic) if selected_agentic else [0]
    all_tots = sorted(len(r["prefix_ids"]) + len(r["suffix_ids"]) for r in combined) if combined else [0]
    audit = {
        "seed": seed,
        "max_total_tokens": max_total_tokens,
        "decontam_checked_instances": len(decontam_idx["instance_ids"]),
        "decontam_dropped_total": len(decontam_hits),
        "decontam_hits_sample": decontam_hits[:20],
        "per_source_stats": per_source_stats,
        "selected_agentic_rows": len(selected_agentic),
        "selected_agentic_tokens": ag_toks,
        "selected_agentic_prefix_p50": ag_plens[len(ag_plens) // 2],
        "selected_agentic_prefix_p90": ag_plens[int(0.9 * (len(ag_plens) - 1))],
        "selected_agentic_prefix_max": ag_plens[-1],
        "selected_agentic_ge16k_rows": sum(1 for x in ag_plens if x >= 16000),
        "selected_general_rows": len(selected_general),
        "selected_general_tokens": gen_toks,
        "total_rows": len(combined),
        "total_effective_tokens": ag_toks + gen_toks,
        "combined_max_total_tokens": all_tots[-1],
        "output_jsonl": str(out_jsonl),
    }
    (out_dir / "decontam_audit.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(audit, indent=2), flush=True)
    return audit


def main() -> int:
    ap = argparse.ArgumentParser(description="Build decontaminated multi-turn agentic LoopBridge training mix.")
    ap.add_argument("--zgcm-dir", type=Path, required=True)
    ap.add_argument("--v8-hybrid-jsonl", type=Path, required=True)
    ap.add_argument("--swebench-jsonl", type=Path, required=True)
    ap.add_argument("--model-path", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--target-agentic-tokens", type=int, default=14_000_000)
    ap.add_argument("--target-general-tokens", type=int, default=14_000_000)
    ap.add_argument("--max-total-tokens", type=int, default=50000)
    ap.add_argument("--min-prefix-tokens", type=int, default=512)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    build_mixed_dataset(
        zgcm_dir=args.zgcm_dir,
        v8_hybrid_jsonl=args.v8_hybrid_jsonl,
        swebench_jsonl=args.swebench_jsonl,
        model_path=args.model_path,
        out_dir=args.out_dir,
        target_agentic_tokens=args.target_agentic_tokens,
        target_general_tokens=args.target_general_tokens,
        max_total_tokens=args.max_total_tokens,
        min_prefix_tokens=args.min_prefix_tokens,
        seed=args.seed,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
