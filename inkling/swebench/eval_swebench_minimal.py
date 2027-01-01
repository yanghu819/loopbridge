"""LoopBridge-native SWE-bench Verified evaluator for Linux (native overlayfs + nsenter).

Design invariants:
  - Bit-exact `Policy I-exact` (>95% APC): calls `/v1/completions` with integer `prompt_ids`
    and `return_token_ids=True`, appending the exact `token_ids` returned by vLLM (zero BPE
    re-encoding drift).
  - Strictly Apple-to-Apple across all arms: zero hidden nudges, zero free retries beyond
    `max_steps`, malformed tool JSON returns explicit error observation (never coerced to `{}`),
    and length-truncated turns are never labeled `model_finished`.
  - Pure Linux container engine: `unshare --mount --pid --net --ipc --uts --fork` + read-only
    read-only POSIX rootfs (`lowerdir`) + ephemeral `/dev/shm` tmpfs (`upperdir`/`workdir`) +
    `nsenter` with in-container `timeout -k 5` and clean `env -i`.
  - Official offline `swebench==4.1.0` Phase-2 grading requiring exact `Start/End Test Output`
    markers, plus standard `predictions.jsonl` export.
"""

from __future__ import annotations

import argparse
import base64
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager
import json
import os
from pathlib import Path
import random
import re
import select
import shutil
import signal
import subprocess
import sys
import threading
import time
from time import perf_counter
from types import SimpleNamespace
from typing import Any, Callable
import urllib.error
import urllib.request
import uuid

GOLD_SMOKE_IDS = (
    "django__django-11099",
    "sympy__sympy-11618",
    "pytest-dev__pytest-5262",
)

GIT_APPLY_CMDS = (
    "git apply --verbose",
    "git apply --verbose --reject",
    "patch --batch --fuzz=5 -p1 -i",
)

START_TEST_OUTPUT = ">>>>> Start Test Output"
END_TEST_OUTPUT = ">>>>> End Test Output"

SWE_PROMPT_TEMPLATE = """You are an expert software engineering agent solving a real GitHub issue in the repository located at `/testbed`.

Repository: {repo}
Instance ID: {instance_id}

Problem Statement:
{problem_statement}

Instructions:
1. Use the `bash` tool to explore `/testbed`, locate the relevant code, and reproduce the bug with a minimal script or targeted test command.
2. Implement a clean, minimal fix directly in the repository source files under `/testbed`.
3. Verify your fix by running the relevant unit tests (and edge cases) using the pre-activated `testbed` conda environment.
4. Keep the working tree clean of temporary files. Do NOT commit or stage scratch scripts; `git diff {base_commit}` will be extracted as your final patch (if you create a new source file that belongs in the fix, `git add` only that file).
5. Only stop calling tools — and write a concise summary of your fix — once your changes are in place and verified."""

TOOLS_SPEC = [
    {
        "type": "function",
        "function": {
            "name": "bash",
            "description": (
                "Execute a bash command inside the repository sandbox. "
                "Starts in /testbed with the `testbed` conda environment activated; "
                "working directory persists across calls."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {
                        "type": "string",
                        "description": "Shell command to execute via bash.",
                    },
                },
                "required": ["command"],
            },
        },
    }
]

# Official `SWE-agent/mini-swe-agent` v2.4.6 (`src/minisweagent/config/benchmarks/swebench.yaml`)
COMPLETE_TASK_SENTINEL = "COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"

OFFICIAL_MINISWE_TOOLS_SPEC = [
    {
        "type": "function",
        "function": {
            "name": "bash",
            "description": "Execute a bash command",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {
                        "type": "string",
                        "description": "The bash command to execute",
                    },
                },
                "required": ["command"],
            },
        },
    }
]

OFFICIAL_MINISWE_SYSTEM_PROMPT = (
    "You are a helpful assistant that can interact with a computer shell to solve programming tasks."
)

OFFICIAL_MINISWE_INSTANCE_TEMPLATE = """<pr_description>
Consider the following PR description:
{{task}}
</pr_description>

<instructions>
# Task Instructions

## Overview

You're a software engineer interacting continuously with a computer by submitting commands.
You'll be helping implement necessary changes to meet requirements in the PR description.
Your task is specifically to make changes to non-test files in the current directory in order to fix the issue described in the PR description in a way that is general and consistent with the codebase.
<IMPORTANT>This is an interactive process where you will think and issue AT LEAST ONE command, see the result, then think and issue your next command(s).</important>

For each response:

1. Include a THOUGHT section explaining your reasoning and what you're trying to accomplish
2. Provide one or more bash tool calls to execute

## Important Boundaries

- MODIFY: Regular source code files in /testbed (this is the working directory for all your subsequent commands)
- DO NOT MODIFY: Tests, configuration files (pyproject.toml, setup.cfg, etc.)

## Recommended Workflow

1. Analyze the codebase by finding and reading relevant files
2. Create a script to reproduce the issue
3. Edit the source code to resolve the issue
4. Verify your fix works by running your script again
5. Test edge cases to ensure your fix is robust

## Command Execution Rules

You are operating in an environment where

1. You issue at least one command
2. The system executes the command(s) in a subshell
3. You see the result(s)
4. You write your next command(s)

Each response should include:

1. **Reasoning text** where you explain your analysis and plan
2. At least one tool call with your command

**CRITICAL REQUIREMENTS:**

- Your response SHOULD include reasoning text explaining what you're doing
- Your response MUST include AT LEAST ONE bash tool call. You can make MULTIPLE tool calls in a single response when the commands are independent (e.g., searching multiple files, reading different parts of the codebase).
- Directory or environment variable changes are not persistent. Every action is executed in a new subshell.
- However, you can prefix any action with `MY_ENV_VAR=MY_VALUE cd /path/to/working/dir && ...` or write/load environment variables from files

Example of a CORRECT response:
<example_response>
I need to understand the Builder-related code. Let me find relevant files and check the project structure.

[Makes multiple bash tool calls: {"command": "ls -la"}, {"command": "find src -name '*.java' | grep -i builder"}, {"command": "cat README.md | head -50"}]
</example_response>

## Environment Details

- You have a full Linux shell environment
- Always use non-interactive flags (-y, -f) for commands
- Avoid interactive tools like vi, nano, or any that require user input
- You can use bash commands or invoke any tool that is available in the environment
- You can also create new tools or scripts to help you with the task
- If a tool isn't available, you can also install it

## Submission

When you've completed your work, you MUST submit your changes as a git patch.
Follow these steps IN ORDER, with SEPARATE commands:

Step 1: Create the patch file
Run `git diff -- path/to/file1 path/to/file2 > patch.txt` listing only the source files you modified.
Do NOT commit your changes.

<IMPORTANT>
The patch must only contain changes to the specific source files you modified to fix the issue.
Do not submit file creations or changes to any of the following files:

- test and reproduction files
- helper scripts, tests, or tools that you created
- installation, build, packaging, configuration, or setup scripts unless they are directly part of the issue you were fixing (you can assume that the environment is already set up for your client)
- binary or compiled files
</IMPORTANT>

Step 2: Verify your patch
Inspect patch.txt to confirm it only contains your intended changes and headers show `--- a/` and `+++ b/` paths.

Step 3: Submit (EXACT command required)
You MUST use this EXACT command to submit:

```bash
echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT && cat patch.txt
```

If the command fails (nonzero exit status), it will not submit.

<CRITICAL>
- Creating/viewing the patch and submitting it MUST be separate commands (not combined with &&).
- If you modify patch.txt after verifying, you SHOULD verify again before submitting.
- You CANNOT continue working (reading, editing, testing) in any way on this task after submitting.
</CRITICAL>
</instructions>"""


def _format_official_observation(
    output_text: str,
    returncode: int,
    exception_info: str = "",
    max_chars: int = 10000,
) -> str:
    """Render official `mini-swe-agent v2.4.6` `swebench.yaml` observation_template."""
    parts: list[str] = []
    if exception_info:
        parts.append(f"<exception>{exception_info}</exception>\n")
    parts.append(f"<returncode>{returncode}</returncode>\n")
    if len(output_text) < max_chars:
        parts.append(f"<output>\n{output_text}</output>")
    else:
        half = max_chars // 2
        elided = len(output_text) - max_chars
        parts.append(
            "<warning>\n"
            "The output of your last command was too long.\n"
            "Please try a different command that produces less output.\n"
            "If you're looking at a file you can try use head, tail or sed to view a smaller number of lines selectively.\n"
            "If you're using grep or find and it produced too much output, you can use a more selective search pattern.\n"
            "If you really need to see something from the full command's output, you can redirect output to a file and then search in that file.\n"
            "</warning>\n"
            f"<output_head>\n{output_text[:half]}\n</output_head>\n"
            f"<elided_chars>\n{elided} characters elided\n</elided_chars>\n"
            f"<output_tail>\n{output_text[-half:]}\n</output_tail>"
        )
    return "".join(parts)


def _format_official_format_error(error: str, finish_reason: str, has_tool_calls: bool) -> str:
    """Render official `mini-swe-agent v2.4.6` `swebench.yaml` format_error_template."""
    if finish_reason == "length" or (finish_reason == "tool_calls" and not has_tool_calls):
        return (
            f"Your previous response reached the output token limit (finish_reason={finish_reason}) "
            "before you produced a tool call, so it was cut off. Respond more concisely and finish "
            "with exactly one bash tool call. If you need to think more, do so briefly."
        )
    return (
        "Tool call error:\n\n"
        "<error>\n"
        f"{error}\n"
        "</error>\n\n"
        "Here is general guidance on how to submit correct toolcalls:\n\n"
        "Every response needs to use the 'bash' tool at least once to execute commands.\n\n"
        "Call the bash tool with your command as the argument:\n"
        "- Tool: bash\n"
        '- Arguments: {"command": "your_command_here"}\n\n'
        "If you have completed your assignment, please consult the first message about how to\n"
        "submit your solution (you will not be able to continue working on this task after that)."
    )


def _check_official_submission(raw_out: str, returncode: int | None) -> str | None:
    """Match `mini-swe-agent v2.4.6` `docker.py::_check_finished` verbatim."""
    if returncode != 0:
        return None
    lines = raw_out.lstrip().splitlines(keepends=True)
    if lines and lines[0].strip() == COMPLETE_TASK_SENTINEL:
        return "".join(lines[1:])
    return None

# Inkling-2 native framing regexes (matching `loopbridge/inkling/eval_browsecomp_plus.py`)
_TOOL_CALL_RE = re.compile(
    r"<\|message_model\|>([^\s<]*?)<\|content_invoke_tool_json\|>(.*?)<\|end_message\|>",
    re.DOTALL,
)
_TEXT_MSG_RE = re.compile(
    r"<\|message_model\|><\|content_text\|>(.*?)<\|end_message\|>",
    re.DOTALL,
)
_THINK_RE = re.compile(
    r"<\|message_model\|><\|content_thinking\|>.*?<\|end_message\|>",
    re.DOTALL,
)
_SPECIAL_RE = re.compile(r"<\|[^|>]+?\|>")
_PROM_HITS_RE = re.compile(r"^(?:vllm:)?prefix_cache_hits_total(?:\{[^}]*\})?\s+([0-9eE.+\-]+)$")
_PROM_QUERIES_RE = re.compile(r"^(?:vllm:)?prefix_cache_queries_total(?:\{[^}]*\})?\s+([0-9eE.+\-]+)$")


def _sanitize_special(text: str) -> str:
    """Neutralize literal Inkling special-token strings inside untrusted repo/tool output."""
    return _SPECIAL_RE.sub(lambda m: f"< |{m.group(0)[2:-2]}| >", text)


def _truncate_output(text: str, max_chars: int = 16000) -> str:
    if len(text) <= max_chars:
        return text
    head_chars = int(max_chars * 0.375)
    tail_chars = max_chars - head_chars
    omitted = len(text) - head_chars - tail_chars
    return f"{text[:head_chars]}\n\n[... {omitted:,} chars omitted ...]\n\n{text[-tail_chars:]}"


def _parse_tool_calls(raw_text: str) -> tuple[list[tuple[str, dict[str, Any]]], list[tuple[str, str]]]:
    """Parse Inkling-2 tool invocations.

    Returns `(valid_calls, parse_errors)` so malformed JSON is surfaced back to the model
    explicitly instead of being silently dropped or coerced to `{}`.
    """
    calls: list[tuple[str, dict[str, Any]]] = []
    errors: list[tuple[str, str]] = []
    for header_name, body in _TOOL_CALL_RE.findall(raw_text):
        fallback_fn = header_name.strip() or "tool"
        try:
            payload = json.loads(body.strip())
        except json.JSONDecodeError as exc:
            errors.append((fallback_fn, f"Malformed tool call JSON: {exc}"))
            continue
        if not isinstance(payload, dict):
            errors.append((fallback_fn, "Tool call JSON payload must be an object"))
            continue
        fn = str(payload.get("name") or header_name).strip()
        if not fn:
            errors.append((fallback_fn, "Tool call missing function name"))
            continue
        raw_args = payload.get("args", payload.get("arguments"))
        if raw_args is None:
            errors.append((fn, "Tool call missing `arguments`/`args` object"))
            continue
        if isinstance(raw_args, str):
            try:
                raw_args = json.loads(raw_args)
            except json.JSONDecodeError as exc:
                errors.append((fn, f"Malformed tool arguments JSON string: {exc}"))
                continue
        if not isinstance(raw_args, dict):
            errors.append((fn, "Tool arguments must be a JSON object"))
            continue
        calls.append((fn, raw_args))
    return calls, errors


def _extract_visible_text(raw_text: str) -> str:
    matches = _TEXT_MSG_RE.findall(raw_text)
    if matches:
        return "\n".join(m.strip() for m in matches if m.strip()).strip()
    cleaned = _THINK_RE.sub("", raw_text)
    cleaned = _TOOL_CALL_RE.sub("", cleaned)
    if "<|content_text|>" in cleaned:
        cleaned = cleaned.split("<|content_text|>", 1)[1]
    elif "<|content_thinking|>" in cleaned:
        return ""
    return _SPECIAL_RE.sub("", cleaned).strip()


# ---------------------------------------------------------------------------
# Deterministic Dataset Loading & Stratification
# ---------------------------------------------------------------------------


def repo_from_instance_id(instance_id: str) -> str:
    if "__" not in instance_id:
        raise ValueError(f"Unexpected SWE-bench instance_id format: {instance_id!r}")
    org, rest = instance_id.split("__", 1)
    return f"{org}/{rest.rsplit('-', 1)[0]}"


def select_stratified_ids(
    all_ids: list[str],
    target_n: int,
    seed: int = 0,
    min_per_repo: int = 1,
) -> list[str]:
    """Deterministically select `target_n` IDs stratified proportionally across all repos."""
    unique_sorted = sorted(set(all_ids))
    if target_n <= 0 or target_n > len(unique_sorted):
        raise ValueError(f"target_n={target_n} out of range 1..{len(unique_sorted)}")
    if target_n == len(unique_sorted):
        return unique_sorted

    by_repo: dict[str, list[str]] = {}
    for iid in unique_sorted:
        by_repo.setdefault(repo_from_instance_id(iid), []).append(iid)

    repos = sorted(by_repo.keys())
    if min_per_repo * len(repos) > target_n:
        raise ValueError(
            f"target_n={target_n} cannot satisfy min_per_repo={min_per_repo} across {len(repos)} repos"
        )

    total = len(unique_sorted)
    ideal = {r: target_n * len(by_repo[r]) / total for r in repos}
    alloc = {r: min(len(by_repo[r]), max(min_per_repo, int(ideal[r]))) for r in repos}

    while sum(alloc.values()) < target_n:
        candidates = [r for r in repos if alloc[r] < len(by_repo[r])]
        if not candidates:
            break
        best = max(candidates, key=lambda r: (ideal[r] - alloc[r], len(by_repo[r]), r))
        alloc[best] += 1

    while sum(alloc.values()) > target_n:
        candidates = [r for r in repos if alloc[r] > min_per_repo]
        if not candidates:
            break
        worst = max(candidates, key=lambda r: (alloc[r] - ideal[r], len(by_repo[r]), r))
        alloc[worst] -= 1

    rng = random.Random(seed)
    chosen: list[str] = []
    for r in repos:
        pool = list(by_repo[r])
        rng.shuffle(pool)
        chosen.extend(sorted(pool[: alloc[r]]))
    chosen.sort()
    assert len(chosen) == target_n, f"Expected {target_n}, selected {len(chosen)}"
    return chosen


def _spread_by_repo(items: list[Any], id_fn: Callable[[Any], str]) -> list[Any]:
    """Deterministically interleave tasks across repos so heavy images (e.g. 6.7 GB matplotlib) never cluster."""
    by_repo: dict[str, list[Any]] = {}
    for item in items:
        by_repo.setdefault(repo_from_instance_id(id_fn(item)), []).append(item)
    scored: list[tuple[float, str, Any]] = []
    for repo in sorted(by_repo.keys()):
        group = by_repo[repo]
        n = len(group)
        for k, item in enumerate(group):
            scored.append(((k + 0.5) / n, id_fn(item), item))
    scored.sort(key=lambda x: (x[0], x[1]))
    return [x[2] for x in scored]


def load_swebench_instances(dataset_jsonl: Path) -> dict[str, dict[str, Any]]:
    if not dataset_jsonl.exists():
        raise FileNotFoundError(f"Missing SWE-bench Verified JSONL: {dataset_jsonl}")
    rows: dict[str, dict[str, Any]] = {}
    with dataset_jsonl.open("r", encoding="utf-8") as fh:
        for lno, line in enumerate(fh, 1):
            if not line.strip():
                continue
            rec = json.loads(line)
            if "instance_id" not in rec:
                raise ValueError(f"Missing instance_id on line {lno} of {dataset_jsonl}")
            rows[str(rec["instance_id"])] = rec
    if not rows:
        raise ValueError(f"Dataset JSONL is empty: {dataset_jsonl}")
    return rows


class RootfsCacheManager:
    """Thread-safe, ref-counted LRU cache for local NVMe materialized OCI rootfs directories.

    Enables 50-task and 500-task sweeps on pods with 64 GB local `/tmp` without shared-filesystem inode bloat:
    blobs stay deduplicated in the OCI cache, each task unpacks on demand into local NVMe, stays pinned
    across Phase-1 agent + Phase-2 grading, and evicts unreferenced LRU dirs cleanly.
    """

    def __init__(
        self,
        rootfs_dir: Path,
        oci_cache_dir: Path | None = None,
        max_cached: int = 16,
        materialize_fn: Callable[[Path, Path, Path], Path] | None = None,
    ) -> None:
        self.rootfs_dir = rootfs_dir
        self.oci_cache_dir = oci_cache_dir
        self.max_cached = max_cached
        self._materialize_fn = materialize_fn
        self._lock = threading.Lock()
        self._inst_locks: dict[str, threading.Lock] = {}
        self._refs: dict[str, int] = {}
        self._lru: OrderedDict[str, None] = OrderedDict()
        self.rootfs_dir.mkdir(parents=True, exist_ok=True)
        for child in sorted(self.rootfs_dir.iterdir()):
            if child.is_dir() and (child.name.startswith(".evict_") or child.name.startswith(".staging_")):
                shutil.rmtree(child)
            elif child.is_dir() and not child.name.startswith(".") and (child / ".lb_rootfs_ready").exists():
                self._lru[child.name] = None

    def preflight(self, instance_ids: list[str]) -> None:
        """Verify BEFORE touching GPUs that every task has either a ready rootfs or complete OCI blobs."""
        if self.oci_cache_dir is None:
            missing = [iid for iid in instance_ids if not (self.rootfs_dir / iid / ".lb_rootfs_ready").exists()]
            if missing:
                raise FileNotFoundError(
                    f"{len(missing)}/{len(instance_ids)} materialized rootfs dir(s) missing under {self.rootfs_dir}: "
                    f"{missing[:5]}. Run `python3 oci_stage.py materialize` or pass `--oci-cache-dir`."
                )
            return

        man_dir = self.oci_cache_dir / "manifests"
        blob_dir = self.oci_cache_dir / "blobs"
        missing_man: list[str] = []
        missing_blobs: set[str] = set()
        for iid in instance_ids:
            if (self.rootfs_dir / iid / ".lb_rootfs_ready").exists():
                continue
            mp = man_dir / f"{iid}.json"
            if not mp.exists():
                missing_man.append(iid)
                continue
            manifest = json.loads(mp.read_text(encoding="utf-8"))
            for layer in manifest.get("layers", []):
                hex_id = str(layer["digest"]).split(":", 1)[1]
                if not (blob_dir / f"{hex_id}.tar.gz").exists():
                    missing_blobs.add(hex_id[:16])
        if missing_man or missing_blobs:
            raise FileNotFoundError(
                f"OCI cache incomplete under {self.oci_cache_dir}: "
                f"missing_manifests={len(missing_man)} {missing_man[:5]}, "
                f"missing_blobs={len(missing_blobs)} {sorted(missing_blobs)[:5]}"
            )

    def _evict_unlocked_paths(self, reserve_slots: int = 0) -> list[Path]:
        if self.oci_cache_dir is None or self.max_cached < 0:
            return []
        target_cap = max(0, self.max_cached - reserve_slots)
        to_delete: list[Path] = []
        while len(self._lru) > target_cap:
            victim = next((k for k in self._lru.keys() if self._refs.get(k, 0) == 0), None)
            if victim is None:
                break
            self._lru.pop(victim, None)
            target = self.rootfs_dir / victim
            if target.exists():
                evict_dst = self.rootfs_dir / f".evict_{victim}_{uuid.uuid4().hex[:8]}"
                target.rename(evict_dst)
                to_delete.append(evict_dst)
        return to_delete

    @contextmanager
    def use(self, instance_id: str):
        with self._lock:
            self._refs[instance_id] = self._refs.get(instance_id, 0) + 1
            inst_lock = self._inst_locks.setdefault(instance_id, threading.Lock())
            already_cached = instance_id in self._lru
            if already_cached:
                self._lru.move_to_end(instance_id)
            pre_evict = self._evict_unlocked_paths(reserve_slots=0 if already_cached else 1)

        try:
            for ep in pre_evict:
                if ep.exists():
                    shutil.rmtree(ep)
            with inst_lock:
                ready = self.rootfs_dir / instance_id / ".lb_rootfs_ready"
                if not ready.exists():
                    if self.oci_cache_dir is None:
                        raise FileNotFoundError(f"Materialized rootfs missing for {instance_id} under {self.rootfs_dir}")
                    mat_fn = self._materialize_fn
                    if mat_fn is None:
                        try:
                            import oci_stage
                        except ImportError as exc:
                            raise ImportError(
                                "Optional helper `oci_stage` is not installed; either pre-materialize rootfs dirs "
                                f"under {self.rootfs_dir} (and omit `--oci-cache-dir`) or provide `oci_stage.py` on PYTHONPATH."
                            ) from exc
                        mat_fn = oci_stage.materialize_instance_rootfs
                    mat_fn(
                        self.oci_cache_dir / "manifests" / f"{instance_id}.json",
                        self.oci_cache_dir / "blobs",
                        self.rootfs_dir,
                    )
                with self._lock:
                    self._lru[instance_id] = None
                    self._lru.move_to_end(instance_id)
            yield self.rootfs_dir / instance_id
        finally:
            with self._lock:
                rem = self._refs.get(instance_id, 1) - 1
                if rem <= 0:
                    self._refs.pop(instance_id, None)
                else:
                    self._refs[instance_id] = rem
                evict_paths = self._evict_unlocked_paths()
            for ep in evict_paths:
                if ep.exists():
                    shutil.rmtree(ep)


def select_instances(
    rows_by_id: dict[str, dict[str, Any]],
    rootfs_dir: Path,
    subset: str,
    cases: list[str] | None = None,
    limit: int = 0,
    subset_seed: int = 0,
    rootfs_cache: RootfsCacheManager | None = None,
) -> list[dict[str, Any]]:
    """Select ordered SWE-bench instances and pre-flight verify rootfs / OCI cache availability."""
    all_ids = sorted(rows_by_id.keys())
    if cases:
        missing = [c for c in cases if c not in rows_by_id]
        if missing:
            raise KeyError(f"Unknown instance_id(s): {missing}")
        selected_ids = list(dict.fromkeys(cases))
    elif subset == "gold3":
        missing = [c for c in GOLD_SMOKE_IDS if c not in rows_by_id]
        if missing:
            raise KeyError(f"GOLD_SMOKE_IDS missing from dataset: {missing}")
        selected_ids = list(GOLD_SMOKE_IDS)
    elif subset == "pilot50":
        selected_ids = select_stratified_ids(all_ids, target_n=50, seed=subset_seed, min_per_repo=1)
    elif subset == "blind100":
        pilot50_ids = set(select_stratified_ids(all_ids, target_n=50, seed=0, min_per_repo=1))
        forbidden = pilot50_ids | set(GOLD_SMOKE_IDS)
        blind_pool = [iid for iid in all_ids if iid not in forbidden]
        selected_ids = select_stratified_ids(blind_pool, target_n=100, seed=1, min_per_repo=1)
        if len(selected_ids) != 100 or (set(selected_ids) & forbidden):
            raise RuntimeError("blind100 invariant violated: size != 100 or overlaps pilot50/gold3")
    elif subset == "blind450":
        pilot50_ids = set(select_stratified_ids(all_ids, target_n=50, seed=0, min_per_repo=1))
        selected_ids = [iid for iid in all_ids if iid not in pilot50_ids]
        if set(selected_ids) & pilot50_ids:
            raise RuntimeError("blind450 invariant violated: overlaps pilot50")
    elif subset == "full":
        selected_ids = all_ids
    else:
        raise ValueError(f"Unsupported --subset: {subset!r}")

    if limit > 0:
        selected_ids = selected_ids[:limit]

    # Pre-flight verify EVERY selected task BEFORE launching any GPU work!
    if rootfs_cache is not None:
        rootfs_cache.preflight(selected_ids)
    else:
        missing_rootfs = [iid for iid in selected_ids if not (rootfs_dir / iid / ".lb_rootfs_ready").exists()]
        if missing_rootfs:
            raise FileNotFoundError(
                f"{len(missing_rootfs)}/{len(selected_ids)} materialized rootfs dir(s) missing under {rootfs_dir}: "
                f"{missing_rootfs[:5]}. Run `python3 oci_stage.py materialize` first."
            )

    return [dict(rows_by_id[iid]) for iid in selected_ids]


# ---------------------------------------------------------------------------
# vLLM Client (Bit-Exact `return_token_ids=True`) & Exact Prometheus APC
# ---------------------------------------------------------------------------


def fetch_apc_counters(urls: list[str], timeout: float = 10.0) -> dict[str, Any]:
    """Scrape exact vLLM Prometheus prefix_cache hits & queries counters across all endpoints."""
    total_hits = 0.0
    total_queries = 0.0
    per_url: dict[str, dict[str, float]] = {}
    for url in urls:
        hits, queries = 0.0, 0.0
        req = urllib.request.Request(f"{url.rstrip('/')}/metrics", method="GET")
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            txt = resp.read().decode("utf-8", errors="replace")
        for line in txt.splitlines():
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            mh = _PROM_HITS_RE.match(s)
            if mh:
                hits += float(mh.group(1))
                continue
            mq = _PROM_QUERIES_RE.match(s)
            if mq:
                queries += float(mq.group(1))
        per_url[url] = {"hits": hits, "queries": queries}
        total_hits += hits
        total_queries += queries
    return {"hits": total_hits, "queries": total_queries, "per_url": per_url}


def compute_apc_delta(before: dict[str, Any], after: dict[str, Any]) -> dict[str, float | None]:
    d_hits = float(after["hits"]) - float(before["hits"])
    d_queries = float(after["queries"]) - float(before["queries"])
    if d_hits < 0.0 or d_queries < 0.0:
        raise RuntimeError(
            f"vLLM Prometheus APC counters decreased during run (server restart?): "
            f"before=({before['hits']}, {before['queries']}) after=({after['hits']}, {after['queries']})"
        )
    rate = (100.0 * d_hits / d_queries) if d_queries > 0 else None
    return {
        "apc_hits_delta": round(d_hits, 2),
        "apc_queries_delta": round(d_queries, 2),
        "apc_hit_rate_pct": round(rate, 2) if rate is not None else None,
    }


def _post_completion(
    base_url: str,
    model: str,
    prompt_ids: list[int],
    max_tokens: int,
    temperature: float,
    top_p: float,
    seed: int,
    timeout: float = 600.0,
) -> tuple[str, list[int], int, int, str, float]:
    """Call vLLM `/v1/completions` with `return_token_ids=True` for bit-exact Policy I-exact."""
    payload = {
        "model": model,
        "prompt": prompt_ids,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": top_p,
        "seed": seed,
        "skip_special_tokens": False,
        "spaces_between_special_tokens": False,
        "ignore_eos": False,
        "return_token_ids": True,
    }
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/v1/completions",
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    body = None
    wall_s = 0.0
    last_err: Exception | None = None
    for attempt in range(3):
        t0 = perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            wall_s = perf_counter() - t0
            break
        except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
            last_err = exc
            if attempt < 2:
                time.sleep(2.0 * (attempt + 1))
    if body is None:
        raise last_err if last_err is not None else RuntimeError("vLLM completion failed")

    choice = body["choices"][0]
    raw_text = str(choice.get("text", ""))
    token_ids = choice.get("token_ids")
    if not isinstance(token_ids, list):
        raise RuntimeError(
            "vLLM `/v1/completions` did not return `choice['token_ids']` despite `return_token_ids=True`. "
            "Refusing lossy BPE re-encoding that breaks Policy I-exact."
        )
    usage = body.get("usage", {})
    prompt_toks = int(usage.get("prompt_tokens", len(prompt_ids)))
    gen_toks = int(usage.get("completion_tokens", len(token_ids)))
    fr = choice.get("finish_reason", "stop")
    reason = "max_new_tokens" if fr == "length" else "eos"
    return raw_text, [int(t) for t in token_ids], prompt_toks, gen_toks, reason, wall_s


# ---------------------------------------------------------------------------
# Native Linux OverlayFS + nsenter Air-Gapped Container Engine (Linux)
# ---------------------------------------------------------------------------


class SandboxRegistry:
    """Tracks live overlay containers so SIGINT/SIGTERM kills every active container cleanly."""

    def __init__(self, ledger_path: Path | None = None) -> None:
        self._lock = threading.Lock()
        self._active: dict[str, Any] = {}
        self._ledger_path = ledger_path

    def register(self, sb: Any, instance_id: str, phase: str) -> None:
        with self._lock:
            self._active[sb.id] = sb
            self._append_ledger(
                {"event": "created", "sandbox_id": sb.id, "instance_id": instance_id, "phase": phase, "ts": time.time()}
            )

    def unregister(self, sandbox_id: str, instance_id: str, phase: str) -> None:
        with self._lock:
            self._active.pop(sandbox_id, None)
            self._append_ledger(
                {"event": "deleted", "sandbox_id": sandbox_id, "instance_id": instance_id, "phase": phase, "ts": time.time()}
            )

    def active_ids(self) -> list[str]:
        with self._lock:
            return sorted(self._active.keys())

    def kill_all_tracked(self) -> list[str]:
        with self._lock:
            items = list(self._active.items())
        errors: list[str] = []
        for sid, sb in items:
            try:
                sb.kill()
                self.unregister(sid, "shutdown", "cleanup")
            except Exception as exc:
                errors.append(f"{sid}: {exc}")
        return errors

    def _append_ledger(self, record: dict[str, Any]) -> None:
        if self._ledger_path is None:
            return
        self._ledger_path.parent.mkdir(parents=True, exist_ok=True)
        with self._ledger_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record) + "\n")


class OverlaySandbox:
    """Air-gapped copy-on-write container via `unshare + overlayfs + chroot + nsenter`."""

    def __init__(
        self,
        container_id: str,
        holder_proc: Any,
        inner_pid: int,
        scratch_dir: Path,
        *,
        airgap_network: bool = True,
        runner: Callable[..., Any] = subprocess.run,
    ) -> None:
        self.id = container_id
        self._holder_proc = holder_proc
        self._inner_pid = inner_pid
        self._scratch_dir = scratch_dir
        self._airgap_network = airgap_network
        self._runner = runner
        self._killed = False
        self._kill_lock = threading.Lock()
        self.commands = SimpleNamespace(run=self._run_command)
        self.files = SimpleNamespace(write=self._write_file)

    def _clean_env(self) -> dict[str, str]:
        return {
            "PATH": "/opt/miniconda3/envs/testbed/bin:/opt/miniconda3/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin",
            "HOME": "/root",
            "LANG": "C.UTF-8",
            "LC_ALL": "C.UTF-8",
            "TERM": "xterm",
            "PAGER": "cat",
            "MANPAGER": "cat",
            "LESS": "-R",
            "GIT_PAGER": "cat",
            "DEBIAN_FRONTEND": "noninteractive",
            # Cap BLAS/OpenMP/joblib pools inside container so heavy scikit-learn/scipy tests
            # do not spawn 128 threads and starve co-located vLLM servers on the multi-GPU host.
            "OMP_NUM_THREADS": "4",
            "OPENBLAS_NUM_THREADS": "4",
            "MKL_NUM_THREADS": "4",
            "NUMEXPR_NUM_THREADS": "4",
            "LOKY_MAX_CPU_COUNT": "4",
        }

    def _nsenter_prefix(self) -> list[str]:
        # Note: in util-linux `nsenter`, `-p` forks into the PID namespace by default (`-F` disables fork).
        if self._airgap_network:
            return ["nsenter", "-t", str(self._inner_pid), "-m", "-p", "-n", "-i", "-u", "-r", "-w"]
        return ["nsenter", "-t", str(self._inner_pid), "-m", "-p", "-i", "-u", "-r", "-w"]

    def _run_command(self, cmd: str, cwd: str = "/testbed", timeout: int = 120) -> SimpleNamespace:
        # Wrap with in-container `timeout -k 5` so timed-out pytest processes are killed inside the PID ns.
        inner_cmd = f'cd "$1" && exec timeout -k 5 "{int(timeout)}" /bin/bash --noprofile --norc -c "$2"'
        ns_cmd = [*self._nsenter_prefix(), "/bin/bash", "--noprofile", "--norc", "-c", inner_cmd, "_", cwd, cmd]
        try:
            proc = self._runner(
                ns_cmd,
                capture_output=True,
                text=False,
                timeout=timeout + 15,
                env=self._clean_env(),
            )
            out_s = proc.stdout.decode("utf-8", errors="replace") if isinstance(proc.stdout, bytes) else (proc.stdout or "")
            err_s = proc.stderr.decode("utf-8", errors="replace") if isinstance(proc.stderr, bytes) else (proc.stderr or "")
            if proc.returncode == 124:
                return SimpleNamespace(stdout=out_s, stderr=err_s, exit_code=None)
            return SimpleNamespace(
                stdout=out_s,
                stderr=err_s,
                exit_code=int(proc.returncode),
            )
        except subprocess.TimeoutExpired as exc:
            out = exc.stdout.decode("utf-8", errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
            err = exc.stderr.decode("utf-8", errors="replace") if isinstance(exc.stderr, bytes) else (exc.stderr or "")
            return SimpleNamespace(stdout=out, stderr=err, exit_code=None)

    def _write_file(self, path: str, data: str | bytes) -> None:
        payload = data.encode("utf-8") if isinstance(data, str) else data
        proc = self._runner(
            [*self._nsenter_prefix(), "/bin/sh", "-c", 'cat > "$1"', "_", path],
            input=payload,
            capture_output=True,
            timeout=60,
            env=self._clean_env(),
        )
        if proc.returncode != 0:
            err = proc.stderr.decode("utf-8", errors="replace") if isinstance(proc.stderr, bytes) else (proc.stderr or "")
            raise RuntimeError(f"Failed writing {path} in overlay sandbox {self.id}: {err[:400]}")

    def kill(self) -> None:
        with self._kill_lock:
            if self._killed:
                return
            for pid in (self._inner_pid, getattr(self._holder_proc, "pid", None)):
                if pid:
                    try:
                        os.kill(int(pid), signal.SIGKILL)
                    except ProcessLookupError:
                        pass
            if self._holder_proc is not None:
                for stream in (getattr(self._holder_proc, "stdout", None), getattr(self._holder_proc, "stderr", None)):
                    if stream is not None:
                        stream.close()
                self._holder_proc.wait(timeout=15)
            if self._scratch_dir.exists():
                shutil.rmtree(self._scratch_dir)
            self._killed = True


def create_overlay_sandbox(
    instance_id: str,
    name: str,
    *,
    rootfs_dir: Path,
    overlay_tmp_dir: Path = Path("/dev/shm/lb_swe"),
    ignore_file_mode: bool = True,
    airgap_network: bool = True,
) -> OverlaySandbox:
    """Boot a copy-on-write container in <20 ms with isolated mount/PID/IPC/UTS (and net when `airgap_network=True`).

    Phase-1 agent rollouts ALWAYS use `airgap_network=True` (zero network access).
    Phase-2 static-patch grading uses `airgap_network=False` to match official SWE-bench Docker
    bridge routing (so e.g. `psf/requests` non-routable RFC 1918 tarpit connect-timeout tests do not
    fail spuriously with `ENETUNREACH`).
    """
    lower = rootfs_dir / instance_id
    if not (lower / ".lb_rootfs_ready").exists():
        raise FileNotFoundError(
            f"Materialized rootfs not ready at {lower}. Run `python3 oci_stage.py materialize` first."
        )

    scratch = overlay_tmp_dir / name
    upper = scratch / "upper"
    work = scratch / "work"
    merged = scratch / "merged"
    for d in (upper, work, merged):
        d.mkdir(parents=True, exist_ok=True)

    git_mode_cmd = "git config core.fileMode false && " if ignore_file_mode else ""
    net_setup_cmd = (
        "if command -v ip >/dev/null 2>&1; then ip link set lo up; else ifconfig lo up; fi"
        if airgap_network
        else ":"
    )
    hosts_setup_cmd = (
        f"mkdir -p \"{merged}/etc\"\nprintf '127.0.0.1\\tlocalhost swebench-sandbox\\n::1\\tlocalhost\\n' > \"{merged}/etc/hosts\""
        if airgap_network
        else f"mkdir -p \"{merged}/etc\"\nprintf '127.0.0.1\\tlocalhost swebench-sandbox\\n::1\\tlocalhost\\n' > \"{merged}/etc/hosts\"\n[ -f /etc/resolv.conf ] && cp /etc/resolv.conf \"{merged}/etc/resolv.conf\" || true"
    )
    boot_script = f"""
set -euo pipefail
mount --make-rprivate /
{net_setup_cmd}
hostname swebench-sandbox
mount -t overlay overlay -o "lowerdir={lower},upperdir={upper},workdir={work}" "{merged}"
mkdir -p "{merged}/dev" "{merged}/dev/pts" "{merged}/dev/shm" "{merged}/proc" "{merged}/sys" "{merged}/tmp"
chmod 1777 "{merged}/tmp" "{merged}/dev/shm"
for d in null zero urandom random tty; do
  rm -f "{merged}/dev/$d" && touch "{merged}/dev/$d" && mount --bind "/dev/$d" "{merged}/dev/$d"
done
if [ -d /dev/pts ]; then
  mount --bind /dev/pts "{merged}/dev/pts"
fi
if [ -e /dev/ptmx ]; then
  rm -f "{merged}/dev/ptmx" && touch "{merged}/dev/ptmx" && mount --bind /dev/ptmx "{merged}/dev/ptmx"
fi
ln -sfn /proc/self/fd "{merged}/dev/fd"
ln -sfn /proc/self/fd/0 "{merged}/dev/stdin"
ln -sfn /proc/self/fd/1 "{merged}/dev/stdout"
ln -sfn /proc/self/fd/2 "{merged}/dev/stderr"
mount -t proc proc "{merged}/proc"
mount -o bind,ro /sys "{merged}/sys"
mount -t tmpfs -o size=512m tmpfs "{merged}/dev/shm"
{hosts_setup_cmd}
cd "{merged}"
exec chroot "{merged}" /bin/sh -c 'cd /testbed && {git_mode_cmd}echo /testbed > /tmp/.lb_cwd && echo __LB_OVERLAY_READY__ && exec sleep 86400'
"""
    unshare_cmd = ["unshare", "--mount", "--pid"]
    if airgap_network:
        unshare_cmd.append("--net")
    unshare_cmd.extend(["--ipc", "--uts", "--fork", "bash", "-c", boot_script])
    holder = subprocess.Popen(
        unshare_cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    assert holder.stdout is not None
    ready_fds, _, _ = select.select([holder.stdout], [], [], 30.0)
    ready_line = holder.stdout.readline().strip() if ready_fds else "__TIMEOUT__"
    if ready_line != "__LB_OVERLAY_READY__":
        err = holder.stderr.read() if holder.stderr else ""
        holder.kill()
        holder.stdout.close()
        if holder.stderr:
            holder.stderr.close()
        holder.wait(timeout=10)
        shutil.rmtree(scratch)
        raise RuntimeError(f"Overlay sandbox failed to boot ({name}): stdout={ready_line!r} stderr={err[:600]}")

    child_pid: int | None = None
    for _ in range(40):
        pg = subprocess.run(["pgrep", "-P", str(holder.pid)], capture_output=True, text=True, timeout=5)
        pids = [int(x) for x in pg.stdout.split() if x.strip().isdigit()]
        if pids:
            child_pid = pids[0]
            break
        time.sleep(0.05)
    if child_pid is None:
        holder.kill()
        holder.stdout.close()
        if holder.stderr:
            holder.stderr.close()
        holder.wait(timeout=10)
        shutil.rmtree(scratch)
        raise RuntimeError(f"Could not find child PID for overlay sandbox {name} (holder={holder.pid})")

    return OverlaySandbox(
        container_id=name,
        holder_proc=holder,
        inner_pid=child_pid,
        scratch_dir=scratch,
        airgap_network=airgap_network,
    )


def _strip_mode_only_diffs(raw_diff: str) -> str:
    """Drop mode-only git diff blocks while preserving hunks, binaries, renames, and empty new/deleted files."""
    if not raw_diff.strip():
        return ""
    blocks = re.split(r"(?=^diff --git )", raw_diff, flags=re.MULTILINE)
    kept: list[str] = []
    for blk in blocks:
        if not blk.strip():
            continue
        if any(
            marker in blk
            for marker in ("@@", "Binary files ", "GIT binary patch", "rename from ", "new file mode ", "deleted file mode ")
        ):
            kept.append(blk)
    return "".join(kept).rstrip("\r\n")


class ContainerBashSession:
    """Single-layer persistent-cwd bash runner with strict conda `testbed` activation."""

    def __init__(
        self,
        sb: Any,
        workdir: str = "/testbed",
        cmd_timeout: int = 120,
        max_output_chars: int = 16000,
    ) -> None:
        self.sb = sb
        self.cwd = workdir
        self.workdir = workdir
        self.cmd_timeout = cmd_timeout
        self.max_output_chars = max_output_chars

    def run_bash(self, command: str) -> tuple[str, int | None, float]:
        cmd_b64 = base64.b64encode(command.encode("utf-8")).decode("ascii")
        # Execute user command in a subshell so `exit N` or `trap` inside user command cannot
        # prevent saving updated `pwd` or cleaning up the temp script.
        script = (
            'source /opt/miniconda3/etc/profile.d/conda.sh && conda activate testbed; '
            '__rc_act=$?; if [ $__rc_act -ne 0 ]; then echo "[FATAL: conda activate testbed failed rc=$__rc_act]" >&2; exit $__rc_act; fi; '
            '__cwd=$(cat /tmp/.lb_cwd 2>/dev/null || echo /testbed); '
            'cd "$__cwd"; '
            '__tmp=$(mktemp /tmp/.lb_cmd.XXXXXX); '
            f'printf %s {cmd_b64} | base64 -d > "$__tmp"; '
            '(__lb_save() { pwd > /tmp/.lb_cwd; }; trap __lb_save EXIT; source "$__tmp"); '
            '__rc=$?; rm -f "$__tmp"; exit $__rc'
        )
        t0 = perf_counter()
        res = self.sb.commands.run(script, cwd=self.workdir, timeout=self.cmd_timeout)
        elapsed = perf_counter() - t0
        if res.exit_code is None:
            raw_out = "\n".join(p for p in (res.stdout or "", res.stderr or "") if p).strip()
            msg = f"[Command timed out after {self.cmd_timeout}s]"
            if raw_out:
                msg = f"{msg}\n{raw_out}"
            return _truncate_output(msg, self.max_output_chars), None, elapsed

        cwd_res = self.sb.commands.run("cat /tmp/.lb_cwd", cwd=self.workdir, timeout=10)
        cand = (cwd_res.stdout or "").strip()
        if cand.startswith("/"):
            self.cwd = cand

        combined = "\n".join(p for p in ((res.stdout or "").strip(), (res.stderr or "").strip()) if p)
        formatted = f"[exit_code={res.exit_code} | cwd={self.cwd}]\n{combined}" if combined else f"[exit_code={res.exit_code} | cwd={self.cwd}]"
        return _truncate_output(formatted, self.max_output_chars), int(res.exit_code), elapsed

    def run_bash_raw(self, command: str) -> tuple[str, int, float, str]:
        """Stateless subshell runner matching official `mini-swe-agent v2.4.6` (`swebench.yaml`)."""
        cmd_b64 = base64.b64encode(command.encode("utf-8")).decode("ascii")
        script = (
            'export PAGER=cat MANPAGER=cat LESS=-R PIP_PROGRESS_BAR=off TQDM_DISABLE=1; '
            '{ source /opt/miniconda3/etc/profile.d/conda.sh && conda activate testbed; } >/dev/null; '
            '__rc_act=$?; if [ $__rc_act -ne 0 ]; then echo "[FATAL: conda activate testbed failed rc=$__rc_act]" >&2; exit $__rc_act; fi; '
            f'cd {self.workdir}; '
            '__tmp=$(mktemp /tmp/.lb_cmd.XXXXXX); '
            f'printf %s {cmd_b64} | base64 -d > "$__tmp"; '
            'bash "$__tmp" 2>&1; '
            '__rc=$?; rm -f "$__tmp"; exit $__rc'
        )
        t0 = perf_counter()
        res = self.sb.commands.run(script, cwd=self.workdir, timeout=self.cmd_timeout)
        elapsed = perf_counter() - t0
        raw_out = (res.stdout or "") + (res.stderr or "")
        if res.exit_code is None:
            return (
                raw_out,
                -1,
                elapsed,
                f"Command timed out after {self.cmd_timeout}s",
            )
        return raw_out, int(res.exit_code), elapsed, ""

    def extract_patch(self, base_commit: str) -> str:
        cmd = (
            f"git -c core.fileMode=false --no-pager diff {base_commit}"
            if base_commit
            else "git -c core.fileMode=false --no-pager diff"
        )
        res = self.sb.commands.run(cmd, cwd=self.workdir, timeout=60)
        if res.exit_code != 0:
            raise RuntimeError(
                f"git diff failed (rc={res.exit_code}): {(res.stderr or res.stdout or '')[:500]}"
            )
        # Preserve trailing single-space blank context lines (never `.strip()`!), and drop mode-only blocks.
        return _strip_mode_only_diffs(res.stdout or "")


# ---------------------------------------------------------------------------
# Official Offline SWE-bench Eval Script Generation & Strict Grading
# ---------------------------------------------------------------------------


def _parse_list_field(data: dict[str, Any], key: str) -> list[str]:
    val = data.get(key, [])
    if isinstance(val, str):
        return list(json.loads(val))
    return list(val or [])


def generate_eval_script(inst: dict[str, Any]) -> str:
    """Generate official SWE-bench bash verification script offline (`swebench==4.1.0`)."""
    from swebench.harness.constants import MAP_REPO_VERSION_TO_SPECS
    from swebench.harness.test_spec.create_scripts import make_eval_script_list

    repo = str(inst["repo"])
    version = str(inst["version"])
    base_commit = str(inst["base_commit"])
    test_patch = str(inst["test_patch"])
    specs = MAP_REPO_VERSION_TO_SPECS[repo][version]
    script_lines = make_eval_script_list(inst, specs, "testbed", "/testbed", base_commit, test_patch)
    return "\n".join(["#!/bin/bash", "set -uxo pipefail"] + script_lines) + "\n"


def grade_eval_output(eval_output: str, inst: dict[str, Any]) -> dict[str, Any]:
    """Grade marker-bounded verification stdout with `swebench==4.1.0` repo log parsers.

    Unlike upstream `swebench.harness.grading.get_logs_eval` (which falls back to parsing the full
    log when the marker block yields an empty status map), this function parses strictly between
    `START_TEST_OUTPUT` and `END_TEST_OUTPUT` and returns `UNPARSED` when no test entries match.
    """
    from swebench.harness.constants import EvalType, FAIL_ONLY_REPOS, FAIL_TO_PASS, PASS_TO_PASS
    from swebench.harness.grading import (
        ResolvedStatus,
        compute_fail_to_pass,
        compute_pass_to_pass,
        get_eval_tests_report,
        get_resolution_status,
    )
    from swebench.harness.log_parsers import MAP_REPO_TO_PARSER

    repo = str(inst["repo"])
    log_parser = MAP_REPO_TO_PARSER.get(repo)
    if log_parser is None:
        raise KeyError(f"No official swebench log parser registered for repo {repo!r}")

    f2p_list = _parse_list_field(inst, "FAIL_TO_PASS")
    p2p_list = _parse_list_field(inst, "PASS_TO_PASS")
    test_spec = SimpleNamespace(
        instance_id=str(inst["instance_id"]),
        repo=repo,
        version=str(inst["version"]),
        FAIL_TO_PASS=f2p_list,
        PASS_TO_PASS=p2p_list,
    )

    if START_TEST_OUTPUT not in eval_output or END_TEST_OUTPUT not in eval_output:
        return {
            "resolved": False,
            "resolution_status": "MISSING_TEST_MARKERS",
            "f2p_rate": 0.0,
            "p2p_rate": 0.0,
            "f2p_failed_count": len(f2p_list),
            "p2p_failed_count": len(p2p_list),
            "grading_error": "missing_test_output_markers",
        }

    test_content = eval_output.split(START_TEST_OUTPUT, 1)[1].split(END_TEST_OUTPUT, 1)[0]
    status_map = log_parser(test_content, test_spec)
    if not status_map:
        return {
            "resolved": False,
            "resolution_status": "UNPARSED",
            "f2p_rate": 0.0,
            "p2p_rate": 0.0,
            "f2p_failed_count": len(f2p_list),
            "p2p_failed_count": len(p2p_list),
            "grading_error": "no_test_results_parsed",
        }

    eval_ref = {FAIL_TO_PASS: f2p_list, PASS_TO_PASS: p2p_list}
    eval_type = EvalType.FAIL_ONLY if repo in FAIL_ONLY_REPOS else EvalType.PASS_AND_FAIL
    report = get_eval_tests_report(status_map, eval_ref, eval_type=eval_type)
    resolution = get_resolution_status(report)
    return {
        "resolved": resolution == ResolvedStatus.FULL.value,
        "resolution_status": resolution,
        "f2p_rate": round(float(compute_fail_to_pass(report)), 4),
        "p2p_rate": round(float(compute_pass_to_pass(report)), 4),
        "f2p_failed_count": len(report[FAIL_TO_PASS]["failure"]),
        "p2p_failed_count": len(report[PASS_TO_PASS]["failure"]),
        "grading_error": "",
    }


def _split_diff_by_file(diff_text: str) -> list[tuple[str, str]]:
    """Split a unified `git diff` into `(header_line, block_text)` pairs."""
    if not diff_text.strip():
        return []
    blocks: list[list[str]] = []
    cur: list[str] = []
    for line in diff_text.splitlines(keepends=True):
        if line.startswith("diff --git "):
            if cur:
                blocks.append(cur)
            cur = [line]
        else:
            if cur:
                cur.append(line)
    if cur:
        blocks.append(cur)
    return [(b[0].strip(), "".join(b)) for b in blocks]


def apply_patch_in_sandbox(sb: Any, patch: str, base_commit: str, workdir: str = "/testbed") -> tuple[bool, str]:
    # Capture container `pre_install` working-tree patches (e.g. `swebench`'s `sed -i 's/pytest/pytest -rA/' tox.ini`
    # in sphinx, or `pyproject.toml` pins in astropy) before resetting to `base_commit`, so agent patches that
    # cleaned `tox.ini` (or Gold patches) do not lose `-rA` test output parsing.
    pristine_blocks: list[tuple[str, str]] = []
    if base_commit:
        pre_res = sb.commands.run("git -c core.fileMode=false --no-pager diff", cwd=workdir, timeout=60)
        if pre_res.exit_code == 0 and pre_res.stdout:
            pristine_blocks = _split_diff_by_file(pre_res.stdout)
        # NEVER run `git clean -fdx` here: official SWE-bench images store pre-built untracked
        # files (`_version.py`, `.egg-info`, compiled Cython `.so` extensions) in `/testbed`.
        reset_res = sb.commands.run(f"git reset --hard {base_commit}", cwd=workdir, timeout=120)
        if reset_res.exit_code != 0:
            raise RuntimeError(
                f"Pre-apply git reset failed (rc={reset_res.exit_code}): "
                f"{(reset_res.stderr or reset_res.stdout or '')[:400]}"
            )

    def _restore_missing_pristine(applied_patch: str) -> None:
        if not pristine_blocks:
            return
        patch_headers = {hdr for hdr, _ in _split_diff_by_file(applied_patch)}
        missing_txt = "".join(blk for hdr, blk in pristine_blocks if hdr not in patch_headers)
        if not missing_txt.strip():
            return
        sb.files.write("/tmp/pristine_preinstall.diff", missing_txt if missing_txt.endswith("\n") else missing_txt + "\n")
        res = sb.commands.run("git apply /tmp/pristine_preinstall.diff", cwd=workdir, timeout=60)
        if res.exit_code != 0:
            raise RuntimeError(
                f"Failed restoring container pre_install diff (rc={res.exit_code}): "
                f"{(res.stderr or res.stdout or '')[:300]}"
            )

    if not patch.strip():
        _restore_missing_pristine("")
        return True, "empty_patch_skipped"

    normalized = patch if patch.endswith("\n") else patch + "\n"
    sb.files.write("/tmp/patch.diff", normalized)
    errors: list[str] = []
    for apply_cmd in GIT_APPLY_CMDS:
        res = sb.commands.run(f"{apply_cmd} /tmp/patch.diff", cwd=workdir, timeout=120)
        if res.exit_code == 0:
            _restore_missing_pristine(normalized)
            return True, apply_cmd
        errors.append(f"{apply_cmd} -> rc={res.exit_code}: {(res.stderr or res.stdout or '')[:200]}")
    return False, "; ".join(errors)


def grade_patch_in_sandbox(
    inst: dict[str, Any],
    patch: str,
    *,
    sandbox_prefix: str,
    registry: SandboxRegistry,
    rootfs_dir: Path,
    overlay_tmp_dir: Path = Path("/dev/shm/lb_swe"),
    verifier_timeout: int = 600,
    run_empty_in_sandbox: bool = False,
    sandbox_factory: Callable[..., Any] | None = None,
    eval_script_fn: Callable[[dict[str, Any]], str] = generate_eval_script,
    grade_output_fn: Callable[[str, dict[str, Any]], dict[str, Any]] = grade_eval_output,
) -> dict[str, Any]:
    """Run Phase-2 verification inside a fresh pristine overlay container on the offline grading host.

    Note: default `create_overlay_sandbox` passes `airgap_network=False` (relying on the offline host
    environment, matching the five later Phase-2 gradings: Original 3/3, Distilled 1/1, and Stage-2
    Seeds 42-44; earlier Original 4/4, 2/2, 1/1, and Stage-1 gradings additionally enabled per-sandbox
    network-namespace air-gapping).
    """
    if not patch.strip() and not run_empty_in_sandbox:
        return {
            "resolved": False,
            "resolution_status": "EMPTY_PATCH",
            "f2p_rate": 0.0,
            "p2p_rate": 0.0,
            "patch_applied": False,
            "apply_method": "empty_patch",
            "verifier_exit_code": None,
            "verifier_wall_s": 0.0,
            "grading_error": "",
            "verifier_output_tail": "",
        }

    instance_id = str(inst["instance_id"])
    eval_script = eval_script_fn(inst)
    sb_name = f"{sandbox_prefix}verify-{uuid.uuid4().hex[:10]}"
    t0 = perf_counter()
    sb = None
    try:
        if sandbox_factory is not None:
            sb = sandbox_factory(instance_id=instance_id, name=sb_name)
        else:
            sb = create_overlay_sandbox(
                instance_id=instance_id,
                name=sb_name,
                rootfs_dir=rootfs_dir,
                overlay_tmp_dir=overlay_tmp_dir,
                ignore_file_mode=False,
                airgap_network=False,
            )
        registry.register(sb, instance_id, "verify")

        applied, apply_info = apply_patch_in_sandbox(sb, patch, str(inst.get("base_commit", "")))
        if not applied:
            return {
                "resolved": False,
                "resolution_status": "PATCH_APPLY_FAILED",
                "f2p_rate": 0.0,
                "p2p_rate": 0.0,
                "patch_applied": False,
                "apply_method": apply_info,
                "verifier_exit_code": None,
                "verifier_wall_s": round(perf_counter() - t0, 3),
                "grading_error": "patch_apply_failed",
                "verifier_output_tail": "",
            }

        sb.files.write("/tmp/eval_script.sh", eval_script)
        chmod_res = sb.commands.run("chmod +x /tmp/eval_script.sh", cwd="/testbed", timeout=30)
        if chmod_res.exit_code != 0:
            raise RuntimeError(f"chmod eval_script failed (rc={chmod_res.exit_code})")

        # Block accidental slow PyPI index downloads during offline Phase-2 pip install while keeping local/tarpit routing
        eval_res = sb.commands.run("PIP_NO_INDEX=1 bash /tmp/eval_script.sh 2>&1", cwd="/testbed", timeout=verifier_timeout)
        eval_wall_s = perf_counter() - t0
        eval_output = (eval_res.stdout or "") + (("\n" + eval_res.stderr) if eval_res.stderr else "")
        if eval_res.exit_code is None:
            return {
                "resolved": False,
                "resolution_status": "VERIFIER_TIMEOUT",
                "f2p_rate": 0.0,
                "p2p_rate": 0.0,
                "patch_applied": True,
                "apply_method": apply_info,
                "verifier_exit_code": None,
                "verifier_wall_s": round(eval_wall_s, 3),
                "grading_error": f"verifier_timeout_{verifier_timeout}s",
                "verifier_output_tail": eval_output[-4000:],
            }

        graded = grade_output_fn(eval_output, inst)
        return {
            **graded,
            "patch_applied": True,
            "apply_method": apply_info,
            "verifier_exit_code": int(eval_res.exit_code),
            "verifier_wall_s": round(eval_wall_s, 3),
            "verifier_output_tail": eval_output[-4000:],
        }
    finally:
        if sb is not None:
            sid = sb.id
            sb.kill()
            registry.unregister(sid, instance_id, "verify")


# ---------------------------------------------------------------------------
# Phase 1: Bit-Exact Append-Only LoopBridge Bash Agent (Strictly Apple-to-Apple)
# ---------------------------------------------------------------------------


def run_agent_episode(
    inst: dict[str, Any],
    idx: int,
    tokenizer: Any,
    base_url: str,
    session: ContainerBashSession,
    *,
    model: str,
    reasoning_effort: str = "high",
    max_steps: int = 250,
    max_tokens_per_step: int = 16384,
    max_context_tokens: int = 245760,
    temperature: float = 1.0,
    top_p: float = 1.0,
    seed: int = 42,
    prompt_style: str = "minimal",
    max_consecutive_format_errors: int = 3,
    completion_fn: Callable[..., tuple[str, list[int], int, int, str, float]] = _post_completion,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run one strictly append-only, bit-exact token-ID Inkling-2 SWE-bench episode.

    Fairness invariants:
      - Exact vLLM `token_ids` appended directly (no lossy BPE re-encode).
      - Every LLM call counts against `max_steps` (zero free extra steps).
      - Zero hidden empty-diff nudges.
      - Malformed tool JSON produces an explicit tool-error observation.
      - Truncated non-EOS turns are never disguised as `model_finished`.
      - `prompt_style="official_miniswe"` reproduces `SWE-agent/mini-swe-agent v2.4.6`
        (`swebench.yaml`, `default.py`, `actions_toolcall.py`, `docker.py`) verbatim.
    """
    if prompt_style not in ("minimal", "official_miniswe"):
        raise ValueError(f"Unsupported prompt_style: {prompt_style!r}")
    is_official = prompt_style == "official_miniswe"

    eos_id = tokenizer.eos_token_id
    end_msg_ids = list(tokenizer.encode("<|end_message|>", add_special_tokens=False))
    if is_official:
        instance_prompt = OFFICIAL_MINISWE_INSTANCE_TEMPLATE.replace(
            "{{task}}", _sanitize_special(str(inst["problem_statement"]))
        )
        init_messages = [
            {"role": "system", "content": OFFICIAL_MINISWE_SYSTEM_PROMPT},
            {"role": "user", "content": instance_prompt},
        ]
        tools_spec = OFFICIAL_MINISWE_TOOLS_SPEC
    else:
        user_prompt = SWE_PROMPT_TEMPLATE.format(
            repo=_sanitize_special(str(inst["repo"])),
            instance_id=_sanitize_special(str(inst["instance_id"])),
            problem_statement=_sanitize_special(str(inst["problem_statement"])),
            base_commit=_sanitize_special(str(inst.get("base_commit", "HEAD"))),
        )
        init_messages = [{"role": "user", "content": user_prompt}]
        tools_spec = TOOLS_SPEC
    prompt_str = tokenizer.apply_chat_template(
        init_messages,
        tools=tools_spec,
        reasoning_effort=reasoning_effort,
        tokenize=False,
        add_generation_prompt=True,
    )
    prompt_ids: list[int] = list(tokenizer.encode(prompt_str, add_special_tokens=False))
    turn0_toks = len(prompt_ids)

    step_logs: list[dict[str, Any]] = []
    trajectory_turns: list[dict[str, Any]] = []
    n_bash_calls = 0
    truncated_steps = 0
    unclosed_think_rollbacks = 0
    tool_parse_errors = 0
    consecutive_format_errors = 0
    submitted_patch: str | None = None
    stop_cause = "max_steps"
    final_summary = ""
    env_wall_s = 0.0
    t0 = perf_counter()

    ctx_hard_margin = 4096

    for step in range(max_steps):
        remaining_ctx = max_context_tokens - len(prompt_ids) - ctx_hard_margin
        if remaining_ctx <= 256:
            stop_cause = "max_context"
            break
        eff_max = min(max_tokens_per_step, remaining_ctx)

        raw_txt, gen_ids, p_toks, g_toks, reason, wall_s = completion_fn(
            base_url=base_url,
            model=model,
            prompt_ids=list(prompt_ids),
            max_tokens=eff_max,
            temperature=temperature,
            top_p=top_p,
            seed=seed + idx * 97 + step * 131,
        )
        calls, parse_errs = _parse_tool_calls(raw_txt)
        vis = _extract_visible_text(raw_txt)
        if reason != "eos":
            truncated_steps += 1

        step_logs.append(
            {
                "step": step,
                "prompt_tokens": p_toks,
                "gen_tokens": g_toks,
                "n_calls": len(calls),
                "n_parse_errors": len(parse_errs),
                "stop_reason": reason,
                "llm_wall_s": round(wall_s, 4),
            }
        )

        # Unclosed thinking / empty turn:
        #   - minimal: discard without polluting prompt_ids (step is still charged).
        #   - official_miniswe: append closed turn + official format_error_template (matches default.py).
        if not is_official and not calls and not parse_errs and not vis:
            unclosed_think_rollbacks += 1
            trajectory_turns.append({"step": step, "unclosed_thinking_rollback": True, "stop_reason": reason})
            continue

        # Append exact vLLM token_ids (bit-exact Policy I-exact invariant!)
        prompt_ids.extend(gen_ids)
        if reason != "eos":
            if not raw_txt.endswith("<|end_message|>"):
                prompt_ids.extend(end_msg_ids)
            if eos_id is not None and (not prompt_ids or prompt_ids[-1] != eos_id):
                prompt_ids.append(eos_id)
        elif eos_id is not None and (not gen_ids or gen_ids[-1] != eos_id):
            prompt_ids.append(eos_id)

        if is_official:
            oa_finish_reason = "length" if reason != "eos" else "stop"
            format_err_msg = ""
            has_any_tc = bool(calls or parse_errs)
            if not calls and not parse_errs:
                format_err_msg = (
                    "No tool calls found in the response. Every response MUST include at least one tool call."
                )
            elif parse_errs:
                tool_parse_errors += len(parse_errs)
                format_err_msg = " ".join(err_msg for _, err_msg in parse_errs)
            else:
                bad_parts: list[str] = []
                for fn, fargs in calls:
                    if fn != "bash":
                        bad_parts.append(f"Unknown tool '{fn}'.")
                    if not isinstance(fargs, dict) or "command" not in fargs or not isinstance(fargs["command"], str):
                        bad_parts.append("Missing 'command' argument in bash tool call.")
                if bad_parts:
                    tool_parse_errors += len(bad_parts)
                    format_err_msg = " ".join(bad_parts)

            if format_err_msg:
                consecutive_format_errors += 1
                err_user_msg = _format_official_format_error(
                    error=format_err_msg.strip(),
                    finish_reason=oa_finish_reason,
                    has_tool_calls=has_any_tc,
                )
                prompt_ids.extend(
                    tokenizer.encode(
                        f"<|message_user|><|content_text|>{_sanitize_special(err_user_msg)}<|end_message|>",
                        add_special_tokens=False,
                    )
                )
                trajectory_turns.append(
                    {
                        "step": step,
                        "assistant_text": vis[:1000],
                        "format_error": format_err_msg,
                        "consecutive_format_errors": consecutive_format_errors,
                        "stop_reason": reason,
                    }
                )
                if 0 < max_consecutive_format_errors <= consecutive_format_errors:
                    final_summary = vis
                    stop_cause = "repeated_format_error"
                    break
                continue

            consecutive_format_errors = 0
            tool_chunks = []
            turn_tool_records = []
            for fn, fargs in calls:
                n_bash_calls += 1
                cmd = str(fargs["command"])
                raw_out, rc, cmd_wall, exc_info = session.run_bash_raw(cmd)
                env_wall_s += cmd_wall
                sub = _check_official_submission(raw_out, rc)
                turn_tool_records.append(
                    {
                        "tool": "bash",
                        "command": cmd,
                        "exit_code": rc,
                        "env_wall_s": round(cmd_wall, 4),
                        "output_preview": raw_out[:1000],
                        "submitted": sub is not None,
                    }
                )
                if sub is not None:
                    submitted_patch = sub
                    stop_cause = "submitted"
                    final_summary = vis
                    break
                obs_text = _format_official_observation(
                    output_text=raw_out,
                    returncode=rc,
                    exception_info=exc_info,
                    max_chars=10000,
                )
                safe_obs = _sanitize_special(obs_text)
                tool_chunks.append(f"<|message_tool|>bash<|content_text|>{safe_obs}<|end_message|>")

            trajectory_turns.append(
                {
                    "step": step,
                    "assistant_text": vis[:1000],
                    "tool_calls": turn_tool_records,
                    **({"stop_cause": "submitted"} if submitted_patch is not None else {}),
                }
            )
            if submitted_patch is not None:
                break
            prompt_ids.extend(tokenizer.encode("".join(tool_chunks), add_special_tokens=False))
            continue

        if not calls and not parse_errs:
            final_summary = vis
            stop_cause = "model_finished" if reason == "eos" else "truncated_turn"
            trajectory_turns.append({"step": step, "assistant_text": vis[:1000], "tool_calls": [], "stop_cause": stop_cause})
            break

        tool_chunks: list[str] = []
        turn_tool_records: list[dict[str, Any]] = []

        for bad_fn, err_msg in parse_errs:
            tool_parse_errors += 1
            safe_obs = _sanitize_special(json.dumps({"error": err_msg}))
            tool_chunks.append(f"<|message_tool|>{bad_fn}<|content_text|>{safe_obs}<|end_message|>")
            turn_tool_records.append({"tool": bad_fn, "parse_error": err_msg})

        for fn, fargs in calls:
            if fn == "bash":
                n_bash_calls += 1
                cmd = str(fargs.get("command", "")).strip()
                if not cmd:
                    obs_text = "[error: empty command]"
                    rc, cmd_wall = 1, 0.0
                else:
                    obs_text, rc, cmd_wall = session.run_bash(cmd)
                    env_wall_s += cmd_wall
                safe_obs = _sanitize_special(obs_text)
                turn_tool_records.append(
                    {
                        "tool": "bash",
                        "command": cmd,
                        "exit_code": rc,
                        "env_wall_s": round(cmd_wall, 4),
                        "output_preview": obs_text[:1000],
                    }
                )
            else:
                safe_obs = _sanitize_special(json.dumps({"error": f"Unknown tool: {fn}"}))
                turn_tool_records.append({"tool": fn, "args": fargs, "error": "unknown_tool"})
            tool_chunks.append(f"<|message_tool|>{fn}<|content_text|>{safe_obs}<|end_message|>")

        prompt_ids.extend(tokenizer.encode("".join(tool_chunks), add_special_tokens=False))
        trajectory_turns.append({"step": step, "assistant_text": vis[:1000], "tool_calls": turn_tool_records})

    wt_patch = session.extract_patch(str(inst.get("base_commit", "")))
    if is_official:
        if submitted_patch is not None and submitted_patch.strip():
            patch = (
                _strip_mode_only_diffs(submitted_patch)
                if "diff --git " in submitted_patch
                else submitted_patch.rstrip("\r\n")
            )
        else:
            patch = ""
    else:
        patch = wt_patch
    agent_wall_s = perf_counter() - t0
    llm_wall_s = sum(s["llm_wall_s"] for s in step_logs)
    total_gen_tokens = sum(s["gen_tokens"] for s in step_logs)
    max_prompt_tokens = max((s["prompt_tokens"] for s in step_logs), default=turn0_toks)

    row = {
        "instance_id": str(inst["instance_id"]),
        "repo": str(inst["repo"]),
        "prompt_style": prompt_style,
        "patch": patch,
        "patch_chars": len(patch),
        "working_tree_patch_chars": len(wt_patch),
        "empty_patch": not bool(patch.strip()),
        "stop_cause": stop_cause,
        "num_steps": len(step_logs),
        "num_bash_calls": n_bash_calls,
        "turn0_prompt_tokens": turn0_toks,
        "max_prompt_tokens": max_prompt_tokens,
        "final_prompt_tokens": len(prompt_ids),
        "total_gen_tokens": total_gen_tokens,
        "truncated_steps": truncated_steps,
        "unclosed_think_rollbacks": unclosed_think_rollbacks,
        "tool_parse_errors": tool_parse_errors,
        "llm_wall_s": round(llm_wall_s, 3),
        "env_wall_s": round(env_wall_s, 3),
        "agent_wall_s": round(agent_wall_s, 3),
        "final_summary": final_summary[:2000],
        "infra_error": "",
    }
    traj = {
        "instance_id": str(inst["instance_id"]),
        "repo": str(inst["repo"]),
        "stop_cause": stop_cause,
        "step_logs": step_logs,
        "turns": trajectory_turns,
    }
    return row, traj


# ---------------------------------------------------------------------------
# End-to-End Orchestration Modes (gold_smoke, eval, grade, cleanup)
# ---------------------------------------------------------------------------


def write_swebench_predictions(rows: list[dict[str, Any]], out_path: Path, model_name: str) -> None:
    ordered = sorted(rows, key=lambda r: str(r["instance_id"]))
    lines = [
        json.dumps(
            {
                "instance_id": str(r["instance_id"]),
                "model_name_or_path": model_name,
                "model_patch": str(r.get("patch") or ""),
            },
            ensure_ascii=False,
        )
        + "\n"
        for r in ordered
    ]
    tmp = out_path.with_suffix(".jsonl.tmp")
    tmp.write_text("".join(lines), encoding="utf-8")
    tmp.replace(out_path)


def _load_existing_jsonl_strict(path: Path) -> dict[str, dict[str, Any]]:
    """Load existing checkpoint JSONL strictly (fail loudly on corruption, never silently overwrite)."""
    done: dict[str, dict[str, Any]] = {}
    if not path.exists():
        return done
    with path.open("r", encoding="utf-8") as fh:
        for lno, line in enumerate(fh, 1):
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
                iid = str(rec["instance_id"])
            except (json.JSONDecodeError, KeyError) as exc:
                raise RuntimeError(f"Corrupt JSONL line {lno} in {path}: {exc}") from exc
            done[iid] = rec
    return done


def _summarize_results(
    rows: list[dict[str, Any]],
    *,
    arm_name: str,
    subset: str,
    model: str,
    apc_stats: dict[str, Any] | None = None,
) -> dict[str, Any]:
    n = len(rows)
    graded_rows = [r for r in rows if r.get("graded", False)]
    n_graded = len(graded_rows)
    resolved_count = sum(1 for r in graded_rows if r.get("resolved"))
    infra_errors = sum(1 for r in rows if r.get("infra_error") or r.get("grading_error"))
    empty_patches = sum(1 for r in rows if r.get("empty_patch"))
    repeated_format_errors = sum(1 for r in rows if r.get("stop_cause") == "repeated_format_error")
    unsubmitted_wt_patches = sum(
        1 for r in rows if r.get("empty_patch") and int(r.get("working_tree_patch_chars", 0)) > 0
    )
    mean_llm = sum(float(r["llm_wall_s"]) for r in rows) / max(1, n)
    mean_env = sum(float(r["env_wall_s"]) for r in rows) / max(1, n)
    mean_total = sum(float(r["agent_wall_s"]) for r in rows) / max(1, n)
    mean_steps = sum(int(r["num_steps"]) for r in rows) / max(1, n)
    mean_gen = sum(int(r["total_gen_tokens"]) for r in rows) / max(1, n)
    mean_max_ctx = sum(int(r["max_prompt_tokens"]) for r in rows) / max(1, n)
    resolve_rate = (resolved_count / n_graded) if n_graded > 0 else None

    summary: dict[str, Any] = {
        "arm_name": arm_name,
        "subset": subset,
        "model": model,
        "n_total": n,
        "n_graded": n_graded,
        "resolved_count": resolved_count,
        "resolved_pct": round(100.0 * resolve_rate, 2) if resolve_rate is not None else None,
        "empty_patch_count": empty_patches,
        "empty_patch_pct": round(100.0 * empty_patches / max(1, n), 2),
        "repeated_format_error_count": repeated_format_errors,
        "unsubmitted_wt_patch_count": unsubmitted_wt_patches,
        "infra_errors": infra_errors,
        "mean_llm_wall_s": round(mean_llm, 3),
        "mean_env_wall_s": round(mean_env, 3),
        "mean_agent_wall_s": round(mean_total, 3),
        "llm_cost_per_solved_s": round(mean_llm / resolve_rate, 2) if (resolve_rate and resolve_rate > 0) else None,
        "mean_steps": round(mean_steps, 2),
        "mean_gen_tokens": round(mean_gen, 1),
        "mean_max_prompt_tokens": round(mean_max_ctx, 1),
    }
    if apc_stats is not None:
        summary.update(apc_stats)
    return summary


def run_gold_smoke(args: argparse.Namespace) -> int:
    """Gate 0: Verify 3/3 Gold Oracle RESOLVED and 0/3 Empty Patch Control UNRESOLVED."""
    rootfs_dir = Path(args.rootfs_dir)
    overlay_tmp_dir = Path(args.overlay_tmp_dir)
    oci_cache_dir = Path(args.oci_cache_dir) if args.oci_cache_dir else None
    rootfs_cache = RootfsCacheManager(rootfs_dir, oci_cache_dir=oci_cache_dir, max_cached=args.max_rootfs_cache)
    rows_by_id = load_swebench_instances(Path(args.dataset_jsonl))
    instances = select_instances(
        rows_by_id,
        rootfs_dir,
        subset=args.subset or "gold3",
        cases=args.cases,
        limit=args.limit,
        rootfs_cache=rootfs_cache,
    )
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    registry = SandboxRegistry(out_dir / "active_sandboxes.jsonl")

    print(
        f"[Gate 0: Gold & Empty Control] n={len(instances)} concurrency={args.concurrency} "
        f"ids={[i['instance_id'] for i in instances]}",
        flush=True,
    )

    def _check_one(inst: dict[str, Any]) -> dict[str, Any]:
        gold_patch = str(inst.get("patch") or "")
        if not gold_patch.strip():
            raise ValueError(f"Instance {inst['instance_id']} has empty gold patch")
        with rootfs_cache.use(str(inst["instance_id"])):
            gold_res = grade_patch_in_sandbox(
                inst,
                gold_patch,
                sandbox_prefix=args.sandbox_prefix,
                registry=registry,
                rootfs_dir=rootfs_dir,
                overlay_tmp_dir=overlay_tmp_dir,
                verifier_timeout=args.verifier_timeout,
            )
            empty_res = grade_patch_in_sandbox(
                inst,
                "",
                sandbox_prefix=args.sandbox_prefix,
                registry=registry,
                rootfs_dir=rootfs_dir,
                overlay_tmp_dir=overlay_tmp_dir,
                verifier_timeout=args.verifier_timeout,
                run_empty_in_sandbox=True,
            )
        return {
            "instance_id": inst["instance_id"],
            "gold_resolved": bool(gold_res["resolved"]),
            "gold_status": gold_res["resolution_status"],
            "gold_wall_s": gold_res["verifier_wall_s"],
            "gold_error": gold_res.get("grading_error", ""),
            "empty_resolved": bool(empty_res["resolved"]),
            "empty_status": empty_res["resolution_status"],
            "empty_wall_s": empty_res["verifier_wall_s"],
            "empty_error": empty_res.get("grading_error", ""),
        }

    records: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=min(args.concurrency, len(instances))) as ex:
        futs = [ex.submit(_check_one, inst) for inst in instances]
        for fut in as_completed(futs):
            rec = fut.result()
            records.append(rec)
            print(
                f"  [Gate 0] {rec['instance_id']} | gold={rec['gold_status']} ({rec['gold_wall_s']}s) "
                f"| empty={rec['empty_status']} ({rec['empty_wall_s']}s)",
                flush=True,
            )

    gold_passed = sum(1 for r in records if r["gold_resolved"])
    empty_passed = sum(1 for r in records if r["empty_resolved"])
    leaked = registry.active_ids()
    summary = {
        "mode": "gold_smoke",
        "n_total": len(records),
        "gold_passed": gold_passed,
        "empty_passed": empty_passed,
        "tracked_active_sandboxes": leaked,
        "gate_passed": (gold_passed == len(records) and empty_passed == 0 and not leaked),
        "records": sorted(records, key=lambda r: r["instance_id"]),
    }
    (out_dir / "gold_smoke_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[Gate 0 RESULT] {json.dumps(summary, indent=2)}", flush=True)
    return 0 if summary["gate_passed"] else 1


def run_eval_mode(args: argparse.Namespace) -> int:
    if not args.urls or not args.model or not args.output:
        raise ValueError("--mode eval requires --urls, --model, and --output")

    subset_name = args.subset or "pilot50"
    rootfs_dir = Path(args.rootfs_dir)
    overlay_tmp_dir = Path(args.overlay_tmp_dir)
    oci_cache_dir = Path(args.oci_cache_dir) if args.oci_cache_dir else None
    rootfs_cache = RootfsCacheManager(rootfs_dir, oci_cache_dir=oci_cache_dir, max_cached=args.max_rootfs_cache)
    rows_by_id = load_swebench_instances(Path(args.dataset_jsonl))
    instances = select_instances(
        rows_by_id,
        rootfs_dir,
        subset=subset_name,
        cases=args.cases,
        limit=args.limit,
        subset_seed=args.subset_seed,
        rootfs_cache=rootfs_cache,
    )

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model)

    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    traj_dir = out_dir / "trajectories"
    traj_dir.mkdir(exist_ok=True)
    out_jsonl = out_dir / "results.jsonl"
    registry = SandboxRegistry(out_dir / "active_sandboxes.jsonl")

    done_by_id = _load_existing_jsonl_strict(out_jsonl)
    if not args.skip_grade:
        ungraded_existing = [iid for iid, r in done_by_id.items() if not r.get("graded", False)]
        if ungraded_existing:
            raise RuntimeError(
                f"Existing {out_jsonl} has {len(ungraded_existing)} ungraded rows (from `--skip-grade`). "
                "Run `--mode grade` instead of re-running `--mode eval` without `--skip-grade`."
            )

    todo = _spread_by_repo(
        [(i, inst) for i, inst in enumerate(instances) if str(inst["instance_id"]) not in done_by_id],
        id_fn=lambda pair: str(pair[1]["instance_id"]),
    )
    all_rows = list(done_by_id.values())

    print(
        f"[LoopBridge SWE-bench Verified] arm={args.arm_name or out_dir.name} subset={subset_name} "
        f"prompt_style={args.prompt_style} total={len(instances)} done={len(done_by_id)} todo={len(todo)} "
        f"urls={len(args.urls)} conc={args.concurrency} max_steps={args.max_steps} "
        f"max_ctx={args.max_context_tokens} skip_grade={args.skip_grade} "
        f"T={args.temperature} top_p={args.top_p} effort={args.reasoning_effort}",
        flush=True,
    )

    stopping = threading.Event()

    def _handle_sig(_signum: int, _frame: Any) -> None:
        # Never acquire locks inside a signal handler; workers & finally block reap sandboxes safely.
        stopping.set()

    signal.signal(signal.SIGINT, _handle_sig)
    signal.signal(signal.SIGTERM, _handle_sig)

    apc_prev = fetch_apc_counters(args.urls)
    lock = threading.Lock()
    url_inflight: dict[str, int] = {u: 0 for u in args.urls}
    t0 = perf_counter()

    def _acquire_url() -> str:
        with lock:
            u = min(args.urls, key=lambda x: url_inflight[x])
            url_inflight[u] += 1
            return u

    def _release_url(u: str) -> None:
        with lock:
            url_inflight[u] = max(0, url_inflight[u] - 1)

    def _run_one(item: tuple[int, dict[str, Any]]) -> dict[str, Any]:
        idx, inst = item
        if stopping.is_set():
            raise RuntimeError("Interrupted before task start")
        instance_id = str(inst["instance_id"])
        sb_name = f"{args.sandbox_prefix}agent-{uuid.uuid4().hex[:10]}"
        # Unpack rootfs BEFORE acquiring a GPU URL so CPU unpacking never holds a GPU slot idle.
        try:
            with rootfs_cache.use(instance_id):
                url = _acquire_url()
                try:
                    sb = None
                    try:
                        sb = create_overlay_sandbox(
                            instance_id=instance_id,
                            name=sb_name,
                            rootfs_dir=rootfs_dir,
                            overlay_tmp_dir=overlay_tmp_dir,
                        )
                        registry.register(sb, instance_id, "agent")
                        session = ContainerBashSession(
                            sb,
                            workdir="/testbed",
                            cmd_timeout=args.cmd_timeout,
                            max_output_chars=args.max_output_chars,
                        )
                        row, traj = run_agent_episode(
                            inst=inst,
                            idx=idx,
                            tokenizer=tokenizer,
                            base_url=url,
                            session=session,
                            model=args.model,
                            reasoning_effort=args.reasoning_effort,
                            max_steps=args.max_steps,
                            max_tokens_per_step=args.max_tokens_per_step,
                            max_context_tokens=args.max_context_tokens,
                            temperature=args.temperature,
                            top_p=args.top_p,
                            seed=args.seed,
                            prompt_style=args.prompt_style,
                        )
                    finally:
                        if sb is not None:
                            sid = sb.id
                            sb.kill()
                            registry.unregister(sid, instance_id, "agent")
                finally:
                    _release_url(url)

                (traj_dir / f"{instance_id}.json").write_text(
                    json.dumps(traj, ensure_ascii=False, indent=2), encoding="utf-8"
                )

                if args.skip_grade:
                    row["graded"] = False
                    row["resolved"] = None
                    row["resolution_status"] = "UNGRADED"
                else:
                    grade_res = grade_patch_in_sandbox(
                        inst,
                        row["patch"],
                        sandbox_prefix=args.sandbox_prefix,
                        registry=registry,
                        rootfs_dir=rootfs_dir,
                        overlay_tmp_dir=overlay_tmp_dir,
                        verifier_timeout=args.verifier_timeout,
                    )
                    row["graded"] = True
                    row.update(grade_res)
            return row
        except Exception as exc:
            if stopping.is_set():
                raise
            print(f"  [INFRA_ERROR] {instance_id}: {exc!r}", file=sys.stderr, flush=True)
            return {
                "instance_id": instance_id,
                "repo": str(inst.get("repo", "")),
                "patch": "",
                "patch_chars": 0,
                "empty_patch": True,
                "num_steps": 0,
                "num_bash_calls": 0,
                "tool_parse_errors": 0,
                "truncated_steps": 0,
                "unclosed_think_rollbacks": 0,
                "stop_cause": "infra_error",
                "final_summary": "",
                "turn0_prompt_tokens": 0,
                "final_prompt_tokens": 0,
                "max_prompt_tokens": 0,
                "total_gen_tokens": 0,
                "llm_wall_s": 0.0,
                "env_wall_s": 0.0,
                "agent_wall_s": 0.0,
                "verifier_wall_s": 0.0,
                "graded": not args.skip_grade,
                "resolved": False if not args.skip_grade else None,
                "resolution_status": "INFRA_ERROR",
                "patch_applied": False,
                "apply_method": "none",
                "f2p_rate": 0.0,
                "p2p_rate": 0.0,
                "f2p_failed_count": 0,
                "p2p_failed_count": 0,
                "verifier_exit_code": None,
                "verifier_output_tail": "",
                "infra_error": repr(exc),
                "grading_error": None,
            }

    apc_ledger = out_dir / "apc_ledger.jsonl"
    since_last_apc = 0

    def _flush_apc_increment(n_inc: int) -> None:
        nonlocal apc_prev
        if n_inc <= 0:
            return
        apc_now = fetch_apc_counters(args.urls)
        inc = compute_apc_delta(apc_prev, apc_now)
        apc_prev = apc_now
        with apc_ledger.open("a", encoding="utf-8") as af:
            af.write(
                json.dumps(
                    {
                        "n_tasks": n_inc,
                        "apc_hits_delta": inc["apc_hits_delta"],
                        "apc_queries_delta": inc["apc_queries_delta"],
                        "ts": time.time(),
                    }
                )
                + "\n"
            )

    if todo:
        try:
            with out_jsonl.open("a", encoding="utf-8") as fout, ThreadPoolExecutor(
                max_workers=args.concurrency
            ) as ex:
                futs = {ex.submit(_run_one, item): item[1]["instance_id"] for item in todo}
                for fut in as_completed(futs):
                    iid = futs[fut]
                    row = fut.result()
                    with lock:
                        fout.write(json.dumps(row, ensure_ascii=False) + "\n")
                        fout.flush()
                        all_rows.append(row)
                        since_last_apc += 1
                        n = len(all_rows)
                        if since_last_apc >= 5 or n == len(instances):
                            _flush_apc_increment(since_last_apc)
                            since_last_apc = 0
                            graded = [r for r in all_rows if r.get("graded")]
                            res_str = (
                                f"{100.0 * sum(1 for r in graded if r.get('resolved')) / len(graded):.1f}% "
                                f"({sum(1 for r in graded if r.get('resolved'))}/{len(graded)})"
                                if graded
                                else "ungraded"
                            )
                            mean_llm = sum(r["llm_wall_s"] for r in all_rows) / n
                            mean_env = sum(r["env_wall_s"] for r in all_rows) / n
                            emp = sum(1 for r in all_rows if r["empty_patch"])
                            print(
                                f"  [SWE] {n}/{len(instances)} ({iid}) | resolved={res_str} "
                                f"| empty={emp} | llm_s={mean_llm:.1f}s env_s={mean_env:.1f}s "
                                f"| elapsed={perf_counter()-t0:.1f}s",
                                flush=True,
                            )
        finally:
            with lock:
                if since_last_apc > 0:
                    try:
                        _flush_apc_increment(since_last_apc)
                        since_last_apc = 0
                    except Exception as apc_exc:
                        print(f"  [APC Warning] Flush on exit failed: {apc_exc}", flush=True)
            errs = registry.kill_all_tracked()
            if errs:
                raise RuntimeError(f"Container cleanup failures on exit: {errs}")

    if apc_ledger.exists():
        ledger_rows = [json.loads(l) for l in apc_ledger.read_text(encoding="utf-8").splitlines() if l.strip()]
        tot_hits = sum(float(r["apc_hits_delta"]) for r in ledger_rows)
        tot_queries = sum(float(r["apc_queries_delta"]) for r in ledger_rows)
        tot_tracked = sum(int(r.get("n_tasks", 0)) for r in ledger_rows)
        apc_delta = {
            "apc_hits_delta": round(tot_hits, 2),
            "apc_queries_delta": round(tot_queries, 2),
            "apc_hit_rate_pct": round(100.0 * tot_hits / tot_queries, 2) if tot_queries > 0 else 0.0,
            "apc_tracked_tasks": tot_tracked,
            "apc_increments": len(ledger_rows),
        }
    else:
        apc_delta = compute_apc_delta(apc_prev, fetch_apc_counters(args.urls))
    arm_label = args.arm_name or out_dir.name
    write_swebench_predictions(all_rows, out_dir / "predictions.jsonl", model_name=arm_label)
    summary = _summarize_results(
        all_rows,
        arm_name=arm_label,
        subset=subset_name,
        model=args.model,
        apc_stats=apc_delta,
    )
    summary["tracked_active_sandboxes"] = registry.active_ids()
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[DONE] {json.dumps(summary, indent=2)}", flush=True)
    return 0


def run_grade_mode(args: argparse.Namespace) -> int:
    if not args.output:
        raise ValueError("--mode grade requires --output directory containing results.jsonl")
    out_dir = Path(args.output)
    in_jsonl = out_dir / "results.jsonl"
    if not in_jsonl.exists():
        raise FileNotFoundError(f"Missing Phase-1 results file: {in_jsonl}")

    rootfs_dir = Path(args.rootfs_dir)
    overlay_tmp_dir = Path(args.overlay_tmp_dir)
    oci_cache_dir = Path(args.oci_cache_dir) if args.oci_cache_dir else None
    rootfs_cache = RootfsCacheManager(rootfs_dir, oci_cache_dir=oci_cache_dir, max_cached=args.max_rootfs_cache)
    rows_by_id = load_swebench_instances(Path(args.dataset_jsonl))
    existing = _load_existing_jsonl_strict(in_jsonl)
    graded_jsonl = out_dir / "results_graded.jsonl"
    already_graded = _load_existing_jsonl_strict(graded_jsonl)
    registry = SandboxRegistry(out_dir / "active_sandboxes.jsonl")

    todo_rows = _spread_by_repo(
        [r for iid, r in sorted(existing.items()) if iid not in already_graded],
        id_fn=lambda r: str(r["instance_id"]),
    )
    rootfs_cache.preflight([str(r["instance_id"]) for r in todo_rows])

    final_rows = list(already_graded.values())
    print(
        f"[Phase-2 Grade] dir={out_dir} total={len(existing)} already_graded={len(already_graded)} "
        f"todo={len(todo_rows)} concurrency={args.concurrency}",
        flush=True,
    )

    def _grade_one(row: dict[str, Any]) -> dict[str, Any]:
        if row.get("infra_error"):
            merged = dict(row)
            merged["graded"] = True
            merged["resolved"] = False
            merged["resolution_status"] = "INFRA_ERROR"
            return merged
        iid = str(row["instance_id"])
        inst = dict(rows_by_id[iid])
        with rootfs_cache.use(iid):
            grade_res = grade_patch_in_sandbox(
                inst,
                str(row.get("patch") or ""),
                sandbox_prefix=args.sandbox_prefix,
                registry=registry,
                rootfs_dir=rootfs_dir,
                overlay_tmp_dir=overlay_tmp_dir,
                verifier_timeout=args.verifier_timeout,
            )
        merged = dict(row)
        merged["graded"] = True
        merged.update(grade_res)
        return merged

    lock = threading.Lock()
    if todo_rows:
        try:
            with graded_jsonl.open("a", encoding="utf-8") as fout, ThreadPoolExecutor(
                max_workers=args.concurrency
            ) as ex:
                futs = [ex.submit(_grade_one, r) for r in todo_rows]
                for fut in as_completed(futs):
                    rec = fut.result()
                    with lock:
                        fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        fout.flush()
                        final_rows.append(rec)
        finally:
            errs = registry.kill_all_tracked()
            if errs:
                raise RuntimeError(f"Container cleanup failures on exit: {errs}")

    # Atomically deduplicate & rewrite results_graded.jsonl by instance_id so resumed grading never leaves duplicate rows
    dedup_graded: dict[str, dict[str, Any]] = {}
    for r in final_rows:
        dedup_graded[str(r["instance_id"])] = r
    final_rows = [dedup_graded[k] for k in sorted(dedup_graded.keys())]
    tmp_graded = graded_jsonl.with_suffix(".jsonl.tmp")
    tmp_graded.write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in final_rows),
        encoding="utf-8",
    )
    tmp_graded.replace(graded_jsonl)

    prior_summary = (
        json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
        if (out_dir / "summary.json").exists()
        else {}
    )
    apc_stats = {
        k: prior_summary[k]
        for k in ("apc_hits_delta", "apc_queries_delta", "apc_hit_rate_pct", "apc_tracked_tasks", "apc_increments")
        if k in prior_summary
    }
    arm_label = args.arm_name or prior_summary.get("arm_name") or out_dir.name
    write_swebench_predictions(final_rows, out_dir / "predictions.jsonl", model_name=arm_label)
    resolved_subset = (
        prior_summary.get("subset")
        or args.subset
        or ("full" if len(final_rows) == len(rows_by_id) else f"n{len(final_rows)}")
    )
    summary = _summarize_results(
        final_rows,
        arm_name=arm_label,
        subset=resolved_subset,
        model=prior_summary.get("model") or args.model,
        apc_stats=apc_stats or None,
    )
    summary["tracked_active_sandboxes"] = registry.active_ids()
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[GRADED] {json.dumps(summary, indent=2)}", flush=True)
    return 0


def run_cleanup_mode(args: argparse.Namespace) -> int:
    tmp_root = Path(args.overlay_tmp_dir)
    removed = 0
    if tmp_root.exists():
        for child in sorted(tmp_root.iterdir()):
            if child.name.startswith(args.sandbox_prefix):
                shutil.rmtree(child)
                removed += 1
    print(f"[Cleanup] Removed {removed} scratch dir(s) under {tmp_root}", flush=True)
    return 0


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="LoopBridge-native SWE-bench Verified evaluator (Linux overlayfs + nsenter)."
    )
    ap.add_argument("--mode", choices=("gold_smoke", "eval", "grade", "cleanup"), required=True)
    ap.add_argument("--dataset-jsonl", required=False, default="", help="Path to local SWE-bench Verified 500-row JSONL.")
    ap.add_argument("--rootfs-dir", required=False, default="", help="Parent directory of materialized POSIX rootfs dirs.")
    ap.add_argument("--oci-cache-dir", default="", help="Optional OCI manifests/blobs cache dir for on-demand LRU rootfs materialization.")
    ap.add_argument("--max-rootfs-cache", type=int, default=16, help="Max unreferenced rootfs dirs retained on local NVMe when --oci-cache-dir is set.")
    ap.add_argument("--overlay-tmp-dir", default="/dev/shm/lb_swe", help="Ephemeral tmpfs scratch root.")
    ap.add_argument(
        "--subset",
        choices=("gold3", "pilot50", "blind100", "blind450", "full"),
        default=None,
        help="Subset to run: defaults to 'gold3' for --mode gold_smoke and 'pilot50' for --mode eval.",
    )
    ap.add_argument("--subset-seed", type=int, default=0)
    ap.add_argument("--cases", nargs="+", default=None)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--urls", nargs="+", default=[])
    ap.add_argument("--model", default="")
    ap.add_argument("--arm-name", default="")
    ap.add_argument("--output", default="")
    ap.add_argument("--reasoning-effort", default="high")
    ap.add_argument(
        "--prompt-style",
        choices=("minimal", "official_miniswe"),
        default="minimal",
        help="Prompt/execution harness: 'minimal' (legacy) or 'official_miniswe' (SWE-agent/mini-swe-agent v2.4.6 swebench.yaml).",
    )
    ap.add_argument("--max-steps", type=int, default=250)
    ap.add_argument("--max-tokens-per-step", type=int, default=16384)
    ap.add_argument("--max-context-tokens", type=int, default=245760)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--top-p", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--concurrency", type=int, default=16)
    ap.add_argument("--skip-grade", action="store_true")
    ap.add_argument("--cmd-timeout", type=int, default=120)
    ap.add_argument("--max-output-chars", type=int, default=16000)
    ap.add_argument("--verifier-timeout", type=int, default=600)
    ap.add_argument("--sandbox-prefix", default="lb-swe-")
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    if args.mode == "cleanup":
        return run_cleanup_mode(args)
    if not args.dataset_jsonl or not args.rootfs_dir:
        raise ValueError(f"--mode {args.mode} requires --dataset-jsonl and --rootfs-dir")
    if args.mode == "gold_smoke":
        return run_gold_smoke(args)
    if args.mode == "eval":
        return run_eval_mode(args)
    if args.mode == "grade":
        return run_grade_mode(args)
    raise ValueError(f"Unhandled mode: {args.mode}")


if __name__ == "__main__":
    sys.exit(main())
