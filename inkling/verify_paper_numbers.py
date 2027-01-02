"""Automated, zero-tolerance paper-to-repo provenance & numeric verifier for LoopBridge.

Parses `paper/latex/main.tex` directly and asserts EVERY SINGLE printed cell across all
26.4B Inkling-2 tables (Tables 1, 2, 3, 5, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31), Ouro Table 19,
key SWE-bench prose claims, provenance manifest (`inkling/results/provenance.json`), LaTeX
figure/table citations, and file provenance against committed JSON records. Run with `--with-ouro`
to also invoke `ouro/scripts/paper_numbers.py compute --check-only` for complete single-command
verification.

Usage:
  python3 inkling/verify_paper_numbers.py
  python3 inkling/verify_paper_numbers.py --with-ouro
"""

from __future__ import annotations

import argparse
from decimal import Decimal, ROUND_HALF_UP
import json
from pathlib import Path
import re
import subprocess
import sys


def r_hu(x: float, ndigits: int = 1) -> float:
    q = Decimal("1") if ndigits == 0 else Decimal("1." + "0" * ndigits)
    return float(Decimal(str(x)).quantize(q, rounding=ROUND_HALF_UP))


def pct(x: float) -> float:
    return x * 100.0 if x <= 1.0001 else x

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
TEX_PATH = REPO_ROOT / "paper" / "latex" / "main.tex"
RES_DIR = REPO_ROOT / "inkling" / "results"

_JSON_CACHE: dict[Path, dict] = {}


def _load_json(path: Path) -> dict:
    key = path.resolve()
    data = _JSON_CACHE.get(key)
    if data is None:
        data = json.loads(key.read_text())
        _JSON_CACHE[key] = data
    return data


def _strip_tex(s: str) -> str:
    s = re.sub(r"\\rowcolor\{[^}]*\}", "", s)
    s = re.sub(r"\\textcolor\{[^}]*\}\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\\color\{[^}]*\}", "", s)
    s = re.sub(r"\\texttt\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\\(?:textbf|texttt|emph|mbox)\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\$\^\\(?:ast|star|dagger|ddagger|S)\$", "", s)
    s = re.sub(r"\^\\(?:ast|star|dagger|ddagger|S)", "", s)
    s = s.replace("$\\times$", "x").replace("\\times", "x").replace("$", "").replace("\\%", "%")
    s = s.replace("\\,", "").replace("~", " ").replace("---", "--").replace("\\_", "_")
    return re.sub(r"\s+", " ", s).strip()


def _extract_table_block(tex: str, label: str) -> str:
    target = f"\\label{{{label}}}"
    for m in re.finditer(r"\\begin\{table\*?\}.*?\\end\{table\*?\}", tex, re.S):
        if target in m.group(0):
            return m.group(0)
    raise RuntimeError(f"Could not find table with {target}")


def _strip_latex_comments(tex: str) -> str:
    """Strip LaTeX `%` comments (outside escaped `\\%`) before prose/provenance regex scans."""
    out_lines = []
    for line in tex.splitlines():
        if re.match(r"^\s*%", line):
            continue
        out_lines.append(re.sub(r"(?<!\\)%.*$", "", line))
    return "\n".join(out_lines)


def _parse_rows(table_tex: str) -> list[list[str]]:
    m = re.search(r"\\begin\{tabular\*?\}.*?\\toprule(.*?)\\bottomrule", table_tex, re.S)
    if not m:
        return []
    body = m.group(1)
    rows = []
    for raw in body.splitlines():
        line = raw.strip()
        if not line or line.startswith("%"):
            continue
        line = re.sub(r"^\\rowcolor\{[^}]*\}\s*", "", line)
        if not line or any(line.startswith(cmd) for cmd in ("\\midrule", "\\cmidrule", "\\addlinespace", "\\multicolumn")):
            continue
        if "\\\\" not in line:
            continue
        line = line.split("\\\\")[0]
        cells = [_strip_tex(c) for c in re.split(r"(?<!\\)&", line)]
        if len(cells) >= 3:
            rows.append(cells)
    return rows


def _floats(s: str) -> list[float]:
    s = s.replace("−", "-").replace("+", "")
    return [float(x) for x in re.findall(r"-?\d+(?:\.\d+)?", s)]


class Verifier:
    def __init__(self) -> None:
        self.checked = 0
        self.errors: list[str] = []

    def eq(self, tag: str, printed: float, expected: float, tol: float = 0.0) -> None:
        self.checked += 1
        if abs(printed - expected) > tol + 1e-9:
            self.errors.append(f"MISMATCH [{tag}]: printed={printed} vs expected={expected} (tol={tol})")

    def eq_str(self, tag: str, printed: str, expected: str) -> None:
        self.checked += 1
        if printed != expected:
            self.errors.append(f"MISMATCH [{tag}]: printed={printed!r} vs expected={expected!r}")

    def check_true(self, tag: str, cond: bool, detail: str = "") -> None:
        self.checked += 1
        if not cond:
            self.errors.append(f"FAILED [{tag}]: {detail}")


def verify_latex_and_provenance(tex: str, v: Verifier) -> None:
    # 1. No draft/placeholder markers or disallowed hardware SKU names in published LaTeX source & inlined tables
    scan_tex = _strip_latex_comments(tex)
    for tab_p in sorted((REPO_ROOT / "paper" / "figs").glob("tab_*.tex")):
        scan_tex += "\n" + _strip_latex_comments(tab_p.read_text())
    for bad in ("TODO:", "FIXME:", "TBD"):
        v.check_true(f"clean_text:{bad}", bad not in scan_tex, f"Found draft marker {bad!r} in main.tex")
    for tag, pat in (
        ("gpu_sku_ab", r"\b[ABH][123]00\b"),
        ("gpu_sku_gb", r"\bGB[23]00\b"),
        ("arch_bw", r"\bBlack" r"well\b"),
        ("arch_hp", r"\bHop" r"per\b"),
        ("fp_quant", r"\b(?:NVFP4|MXFP8)\b"),
        ("dc_term", r"\bdata" r"center\b"),
        ("internal_rev", r"\brebut" r"tal\b"),
    ):
        v.check_true(
            f"hw_scrub:{tag}",
            re.search(pat, scan_tex, re.I) is None,
            f"Found disallowed hardware/internal term ({tag}) in main.tex",
        )
    nvidia_prose = re.findall(r"(?<!-)\bNVIDIA\b(?!-smi)", scan_tex, re.I)
    v.eq("hw_single_nvidia_mention", len(nvidia_prose), 1)
    v.check_true("hw_dummy_gpu_a_defined", "GPU-A" in scan_tex, "Missing GPU-A label in main.tex")
    v.check_true("hw_dummy_gpu_b_defined", "GPU-B" in scan_tex, "Missing GPU-B label in main.tex")

    # 2. All \label{fig:*} and \label{tab:*} must be referenced; zero broken \ref
    all_labels = set(re.findall(r"\\label\{([^}]+)\}", scan_tex))
    all_refs = set()
    for m in re.finditer(r"\\ref\{([^}]+)\}", scan_tex):
        all_refs.add(m.group(1))
    broken = sorted(all_refs - all_labels)
    v.check_true("latex_no_broken_refs", len(broken) == 0, f"Broken refs: {broken}")
    fig_tab_labels = {l for l in all_labels if l.startswith(("fig:", "tab:"))}
    orphans = sorted(fig_tab_labels - all_refs)
    v.check_true("latex_no_orphan_figs_or_tables", len(orphans) == 0, f"Orphan labels: {orphans}")

    # 3. Every \includegraphics & @@input exists on disk
    for m in re.finditer(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", scan_tex):
        rel = m.group(1)
        p = (TEX_PATH.parent / rel).resolve()
        v.check_true(f"fig_exists:{rel}", p.exists(), f"Missing figure {p}")
    for m in re.finditer(r"@@input\\endcsname\s+([^\s}]+)", scan_tex):
        rel = m.group(1)
        p = (TEX_PATH.parent / rel).resolve()
        v.check_true(f"tab_input_exists:{rel}", p.exists(), f"Missing table input {p}")

    # 4. All concrete JSON files backing Appendix Q exist
    for fn in (
        "eval_swebench_verified.json",
        "eval_official_align_topp1.json",
        "eval_browsecomp_plus_v2_avg2.json",
        "eval_browsecomp_plus_s100_extended.json",
        "eval_browsecomp_plus_v2.json",
        "eval_browsecomp_agent_tts.json",
        "eval_gpqa_tts_pareto.json",
        "eval_tau2_bench_qwen235b_avg4.json",
        "eval_systems_hero.json",
        "eval_hardware_pareto.json",
        "eval_mrcr_capacity_decay.json",
        "eval_official_exact_avg4.json",
        "eval_official_exact.json",
        "poisson_saturated.json",
        "multiturn_systems_iex.json",
        "multiturn_systems.json",
        "eval_tau2_bench_v2_avg4.json",
        "provenance.json",
    ):
        v.check_true(f"json_exists:{fn}", (RES_DIR / fn).exists(), f"Missing {RES_DIR / fn}")

    # 5. Provenance manifest completeness & exact 64-hex SHA256 format
    prov = _load_json(RES_DIR / "provenance.json")
    ck_shas = prov.get("modelscope_checkpoint_sha256", {})
    ds_shas = prov.get("modelscope_dataset_sha256", {})
    v.check_true("provenance_24_checkpoints", len(ck_shas) >= 24, f"got {len(ck_shas)}")
    v.check_true("provenance_9_datasets", len(ds_shas) >= 9, f"got {len(ds_shas)}")
    for grp_name, mapping in (("ckpt", ck_shas), ("dataset", ds_shas)):
        for k, h in mapping.items():
            ok = isinstance(h, str) and len(h) == 64 and all(c in "0123456789abcdef" for c in h)
            v.check_true(f"sha256_fmt:{grp_name}:{k}", ok, f"Invalid SHA256 {h!r}")

    # 6. Table 19 caption & Ouro figure caption consistency (regression guards)
    t19 = _extract_table_block(tex, "tab:ouro_controls")
    ouro_path = REPO_ROOT / "ouro" / "results" / "paper_numbers.json"
    v.check_true("ouro_paper_numbers_exists", ouro_path.exists(), f"Missing {ouro_path}")
    ouro_nums = _load_json(ouro_path)
    mt_rows = ouro_nums["main_table"]
    r16_22 = round(sum(r["LoRA-distilled 2/2"] for r in mt_rows) / len(mt_rows), 1)
    r80_22 = round(sum(r["distilled r80 2/2"] for r in mt_rows) / len(mt_rows), 1)
    v.check_true("tab19_caption_distilled_r80_22", f"{r16_22:.1f}/{r80_22:.1f}" in t19, f"Expected {r16_22:.1f}/{r80_22:.1f} in Table 19 caption")
    eq = {r["bench"]: r for r in ouro_nums["equal_aligned"] if r.get("model", "2.6B-T") == "2.6B-T"}
    for b, lbl in (("HELMET", "HELMET"), ("MMLU-Pro", "MMLU-Pro"), ("BBH", "BBH")):
        d = round(eq[b]["ours"] - eq[b]["native2"], 1)
        v.check_true(f"fig_equal_cap:{b}", f"$+{d:.1f}$ {lbl}" in tex, f"Expected $+{d:.1f}$ {lbl} in fig:equal caption")
    bs = ouro_nums["batched_serving"]
    tok41_32 = round(bs["a4x1pm@32"]["tokens"])
    tok11_32 = round(bs["native1st@32"]["tokens"])
    v.check_true("fig_batched_cap_b32_tokens", f"({tok41_32} vs.\\" in tex and f"{tok11_32} tokens)" in tex,
                 f"Expected ({tok41_32} vs. {tok11_32} tokens) in fig:batched caption")

    # 7. Zero uncited BibTeX entries in references.bib
    bib_path = TEX_PATH.parent / "references.bib"
    if bib_path.exists():
        bib_keys = set(re.findall(r"@\w+\{([^,\s]+)\s*,", bib_path.read_text()))
        cited_keys: set[str] = set()
        for m in re.finditer(r"\\cite\w*(?:\[[^\]]*\])*\{([^}]+)\}", scan_tex):
            for k in m.group(1).split(","):
                k = k.strip()
                if k:
                    cited_keys.add(k)
        uncited = sorted(bib_keys - cited_keys)
        v.check_true("bib_no_uncited_entries", len(uncited) == 0, f"Uncited BibTeX entries: {uncited}")
        missing_bib = sorted(cited_keys - bib_keys)
        v.check_true("bib_no_missing_entries", len(missing_bib) == 0, f"Cited keys missing from references.bib: {missing_bib}")


def verify_table3_and_22(tex: str, v: Verifier) -> None:
    tp1 = _load_json(RES_DIR / "eval_official_align_topp1.json")["arms"]
    bc2 = _load_json(RES_DIR / "eval_browsecomp_plus_v2_avg2.json")["arms"]
    t2 = _load_json(RES_DIR / "eval_tau2_bench_qwen235b_avg4.json")["arms"]

    def sse_128k_b4(stem: str) -> float:
        rows = _load_json(RES_DIR / f"vllm_sse_vl_{stem}_long.json")["results"]
        return next(r["agg_decode_tok_s"] for r in rows if r["L"] == 131072 and r["B"] == 4)

    sse_base_44 = sse_128k_b4("vl_orig_4_4")
    bc_lat_44 = bc2["vl_orig_4_4_apc"]["mean_llm_s"]
    t2_lat_44 = t2["vl_orig_4_4_apc"]["mean_llm_s"]

    # --- Table 3 (tab:inkling_pareto): 7-column summary (8 rows: 4/4, 3/3, 4/3, 2/2, 4/2 r=0, 4/2 +LoRA, 1/1, 4/1 +LoRA) ---
    t3_map = [
        ("4/4", "vl_orig_4_4", "vl_orig_4_4_apc", "vl_orig_4_4_apc", "vl_orig_4_4"),
        ("3/3", "vl_orig_3_3", "vl_orig_3_3_apc", "vl_orig_3_3_apc", "vl_orig_3_3"),
        ("4/3", "vl_lb_4_3_kvonly", "vl_lb_4_3_kv_policy_iex", "vl_lb_4_3_kv_policy_iex", "vl_lb_4_3_kvonly_12m"),
        ("2/2", "vl_orig_2_2", "vl_orig_2_2_apc", "vl_orig_2_2_apc", "vl_orig_2_2"),
        ("4/2_kv", "vl_lb_4_2_kvonly", "vl_lb_4_2_kv_policy_iex", "vl_lb_4_2_kv_policy_iex", "vl_lb_4_2_kvonly_12m"),
        ("4/2_lora", "vl_lb_4_2_onpolicy", "vl_lb_4_2_onpolicy_iex", "vl_lb_4_2_onpolicy_iex", "vl_lb_4_2_kvonly_12m"),
        ("1/1", "vl_orig_1_1", "vl_orig_1_1_apc", "vl_orig_1_1_apc", "vl_orig_1_1"),
        ("4/1", "vl_lb_4_1_v8_hybrid", "vl_lb_4_1_v8_policy_iex", "vl_lb_4_1_v8_policy_iex", "vl_lb_4_1_24m"),
    ]
    rows = _parse_rows(_extract_table_block(tex, "tab:inkling_pareto"))
    data_rows = [r for r in rows if r[0].startswith(("Original", "LoopBridge"))]
    v.eq("tab3_row_count", len(data_rows), len(t3_map))
    for row, (tag, k_tp1, k_bc, k_t2, k_sse) in zip(data_rows, t3_map):
        gpqa = pct(tp1[k_tp1]["gpqa_diamond_high"]["score"])
        gw = pct(tp1[k_tp1]["graphwalks_bfs_256k"]["score"])
        mrcr = pct(tp1[k_tp1]["mrcr_8n_256k_512k"]["score"])
        avg3 = (gpqa + gw + mrcr) / 3.0
        spd_dec = sse_128k_b4(k_sse) / sse_base_44
        bc_src = bc2[k_bc]
        if "per_task_mean_judge" in bc_src:
            pts = bc_src["per_task_mean_judge"]
            bc_acc = 100.0 * sum(pts.values()) / len(pts)
        else:
            bc_acc = bc_src["avg2_judge_acc_pct"]
        bc_lat = bc_src["mean_llm_s"]
        bc_spd = bc_lat_44 / bc_lat
        t2_src = t2[k_t2]
        if "per_task_mean" in t2_src:
            t2_acc = 100.0 * sum(t2_src["per_task_mean"].values()) / len(t2_src["per_task_mean"])
        else:
            t2_acc = t2_src["avg4_pass_all_pct"]
        t2_lat = t2_src["mean_llm_s"]
        t2_spd = t2_lat_44 / t2_lat

        v.eq(f"tab3:{tag}:gpqa", _floats(row[1])[0], r_hu(gpqa, 1))
        v.eq(f"tab3:{tag}:gw", _floats(row[2])[0], r_hu(gw, 1))
        v.eq(f"tab3:{tag}:mrcr", _floats(row[3])[0], r_hu(mrcr, 1))
        avg_cell = _floats(row[4])
        v.eq(f"tab3:{tag}:avg3", avg_cell[0], r_hu(avg3, 1))
        v.eq(f"tab3:{tag}:dec_spd", avg_cell[1], r_hu(spd_dec, 2))
        bc_cell = _floats(row[5])
        v.eq(f"tab3:{tag}:bc_acc", bc_cell[0], r_hu(bc_acc, 1))
        v.eq(f"tab3:{tag}:bc_spd", bc_cell[1], r_hu(bc_spd, 2))
        t2_cell = _floats(row[6])
        v.eq(f"tab3:{tag}:t2_acc", t2_cell[0], r_hu(t2_acc, 1))
        v.eq(f"tab3:{tag}:t2_spd", t2_cell[1], r_hu(t2_spd, 2))

    # --- Table 22 (tab:official_align) ---
    t22_rows = _parse_rows(_extract_table_block(tex, "tab:official_align"))
    t22_data = [r for r in t22_rows if r[0].startswith(("Inkling-2-Mini", "TML-d24-varloop", "LoopBridge", "Training-free", "Universal"))]
    native_keys = [
        ("mini_orig_3_3", (86.6, 69.7, 46.4)),
        ("vl_orig_1_1", (69.6, 21.1, 26.2)),
        ("vl_orig_2_2", (79.2, 54.5, 65.2)),
        ("vl_orig_3_3", (84.2, 63.2, 89.2)),
        ("vl_orig_4_4", (81.9, 64.3, 93.4)),
        ("vl_orig_5_5", (83.1, 64.9, 92.1)),
    ]
    lb_keys = [
        ("vl_lb_3_1", "vl_orig_1_1"),
        ("vl_lb_4_1_v8_hybrid", "vl_orig_1_1"),
        ("vl_lb_4_1", "vl_orig_1_1"),
        ("vl_lb_4_2_kvonly", "vl_orig_2_2"),
        ("vl_lb_4_2_onpolicy", "vl_orig_2_2"),
        ("vl_lb_4_2_v7_vonly", "vl_orig_2_2"),
        ("vl_univ_3_2", "vl_orig_2_2"),
        ("vl_lb_4_3_kvonly", "vl_orig_3_3"),
        ("vl_lb_4_3_v8_vonly", "vl_orig_3_3"),
        ("vl_tf_4_3_anchored", "vl_orig_3_3"),
        ("vl_lb_4_3_onpolicy", "vl_orig_3_3"),
        ("vl_lb_5_3_kvonly", "vl_orig_3_3"),
    ]
    benches = ("gpqa_diamond_high", "graphwalks_bfs_256k", "mrcr_8n_256k_512k")
    v.eq("tab22_row_count", len(t22_data), len(native_keys) + len(lb_keys))
    for row, (ak, offs) in zip(t22_data[:6], native_keys):
        for bi, (bk, off) in enumerate(zip(benches, offs)):
            sc = pct(tp1[ak][bk]["score"])
            v.eq(f"tab22:{ak}:{bk}:off", _floats(row[1 + 3 * bi])[0], off)
            v.eq(f"tab22:{ak}:{bk}:repro", _floats(row[2 + 3 * bi])[0], r_hu(sc, 2))
            v.eq(f"tab22:{ak}:{bk}:delta", _floats(row[3 + 3 * bi])[0], r_hu(sc - off, 2))
    for row, (ak, refk) in zip(t22_data[6:], lb_keys):
        for bi, bk in enumerate(benches):
            if row[2 + 3 * bi] == "--":
                v.check_true(f"tab22:{ak}:{bk}:absent", bk not in tp1[ak], f"Dashed cell {ak}:{bk} exists in JSON")
                continue
            sc = pct(tp1[ak][bk]["score"])
            ref_sc = pct(tp1[refk][bk]["score"])
            v.eq(f"tab22:{ak}:{bk}:repro", _floats(row[2 + 3 * bi])[0], r_hu(sc, 2))
            v.eq(f"tab22:{ak}:{bk}:delta", _floats(row[3 + 3 * bi])[0], r_hu(sc - ref_sc, 2))


def verify_tables_23_24(tex: str, v: Verifier) -> None:
    ea4 = _load_json(RES_DIR / "eval_official_exact_avg4.json")
    ea1 = {k: dict(val) if isinstance(val, dict) else val for k, val in _load_json(RES_DIR / "eval_official_exact.json").items()}
    for fallback_fn, prefix in (
        ("eval_vllm_varloop.json", ""),
        ("eval_vllm_lcb_fixed_v3.json", "mini_"),
        ("eval_vllm_official_v3.json", "mini_"),
    ):
        fp = RES_DIR / fallback_fn
        if fp.exists():
            fb = _load_json(fp)
            for raw_k, metrics in fb.items():
                ak = raw_k if raw_k in ea1 else f"{prefix}{raw_k}"
                if ak in ea1 and isinstance(metrics, dict):
                    for bk in ("gpqa_diamond_high", "livecodebench_v6_high"):
                        if bk not in ea1[ak] and bk in metrics:
                            ea1[ak][bk] = metrics[bk]
    b5 = ("gpqa_diamond_high", "livecodebench_v6_high", "mrcr_8n_256k_512k", "graphwalks_bfs_256k", "longbench_v2_1m")

    def check_arm_row(tag: str, row: list[str], arm_key: str, src: dict | None = None, has_pure4: bool = True, idx: int = 0) -> None:
        d = (src if src is not None else ea4)[arm_key]
        vals = [pct(d[b]["score"]) for b in b5]
        pure4 = sum(vals[:4]) / 4.0
        long3 = sum(vals[2:]) / 3.0
        avg5 = sum(vals) / 5.0
        if has_pure4:
            cols_def = (("gpqa", "lcb", "mrcr", "gw", "lbv2", "pure4", "long3", "avg5"), (*vals, pure4, long3, avg5))
        else:
            cols_def = (("gpqa", "lcb", "mrcr", "gw", "lbv2", "long3", "avg5"), (*vals, long3, avg5))
        for ci, (cname, raw_exp) in enumerate(zip(*cols_def)):
            v.eq(f"{tag}:{arm_key}:{cname}", _floats(row[2 + ci])[idx], r_hu(raw_exp, 1))

    # Table 20 Panel (a) + Panel (b) avg@4 rows
    t20_rows = _parse_rows(_extract_table_block(tex, "tab:varloop"))
    t20_map = {
        "Original 4/4": "vl_native_4_4",
        "Original 3/3": "vl_native_3_3",
        "KV-Only 3/3": "vl_kvonly_3_3_t4_12m",
        "Training-free 4/3 Tail": "vl_tf_4_3_tail",
        "Training-free 4/3 Anchored": "vl_tf_4_3_anchored",
        "LoopBridge 4/3 KV-Only (12M 0%-synth": "vl_lb_4_3_kvonly_nosynth_12m",
        "Universal 4/3 KV-Only": "vl_lb_univ_4_3_nosynth",
        "LoopBridge 4/3 KV+AttnRes+JSD": "vl_lb_4_3_kv_attnres_jsd_18m",
        "LoopBridge 4/3 KV-Only (12M, r=0": "vl_lb_4_3_kvonly_12m",
        "Original 2/2": "vl_native_2_2",
        "KV-Only 2/2 (12M v5_onpolicy": "vl_kvonly_2_2_t4_12m",
        "KV-Only 2/2 (12M 0%-synth": "vl_kvonly_2_2_nosynth_12m",
        "Distilled 2/2 (12M v5_onpolicy": "vl_distilled_2_2_t4_12m",
        "Cross-Ridge 4/2": "vl_crossridge_4_2",
        "Procrustes 4/2": "vl_procrustes_4_2",
        "Training-free 5/2 Anchored": "vl_tf_5_2_anchored",
        "Training-free 4/2 Anchored": "vl_tf_4_2_anchored",
        "Training-free 4/2 Tail": "vl_tf_4_2_tail",
        "Universal 4/2 KV-Only": "vl_lb_univ_4_2_nosynth",
        "LoopBridge 4/2 KV-Only (12M 0%-synth": "vl_lb_4_2_kvonly_nosynth_12m",
        "LoopBridge 4/2 Full-LoRA (12M": "vl_lb_4_2_lora64_t4_12m",
        "LoopBridge 4/2 Full-LoRA (24M": "vl_lb_4_2_onpolicy_24m",
        "LoopBridge 4/2 KV-Only (12M, r=0": "vl_lb_4_2_kvonly_12m",
        "Universal 3/2 KV-Only": "vl_lb_univ_3_2_nosynth",
        "Distilled 1/1 (24M": "vl_distilled_1_1_24m",
        "LB 3/1, no KV maps": "vl_abl_3_1_no_kvmaps",
        "LB 3/1, 1-pass KV map": "vl_abl_3_1_singlepass_kv",
        "LoopBridge 3/1 (24M": "vl_lb_3_1_24m",
    }
    t20_at1_single = {
        "LoopBridge 4/1 (24M": "vl_lb_4_1_24m",
    }
    t20_at1_pairs = {
        "Original 1/1 / Training-free 3/1": ("vl_native_1_1", "vl_tf_3_1"),
        "Orig 5/5": ("vl_native_5_5", "vl_native_4_4"),
        "TF 5/3 Anch.": ("vl_tf_5_3_anchored", "vl_lb_5_3_kvonly_12m"),
        "LB 4/3 v5": ("vl_lb_4_3_v5_24m", "vl_lb_4_3_kvonly_12m"),
        "LB 4/2 v5": ("vl_lb_4_2_v5_48m", "vl_lb_4_2_onpolicy_24m"),
        "LB 4/2 KV": ("vl_lb_4_2_kvonly_12m", "vl_tf_3_2_anchored"),
        "LB 3/2 v2": ("vl_lb_3_2_v2_48m", "vl_lb_3_1_v2_48m"),
    }
    matched_t20 = 0
    matched_t20_at1 = 0
    for row in t20_rows:
        lbl = row[0].replace("\\_", "_").replace("{=}", "=")
        for prefix, ak in t20_map.items():
            if lbl.startswith(prefix) and ak in ea4:
                check_arm_row("tab20", row, ak)
                matched_t20 += 1
                break
        for prefix, ak in t20_at1_single.items():
            if lbl.startswith(prefix) and ak in ea1:
                check_arm_row("tab20_at1", row, ak, src=ea1)
                matched_t20_at1 += 1
                break
        for prefix, (ak0, ak1) in t20_at1_pairs.items():
            if lbl.startswith(prefix) and ak0 in ea1 and ak1 in ea1:
                check_arm_row("tab20_at1", row, ak0, src=ea1, idx=0)
                check_arm_row("tab20_at1", row, ak1, src=ea1, idx=1)
                matched_t20_at1 += 2
                break
    v.eq("tab20_matched_avg4_rows", matched_t20, len(t20_map))
    v.eq("tab20_matched_at1_arms", matched_t20_at1, len(t20_at1_single) + 2 * len(t20_at1_pairs))

    # Table 21 (Inkling-2-Mini) avg@4 + avg@1 rows
    t21_rows = _parse_rows(_extract_table_block(tex, "tab:mini"))
    t21_map = {
        "Original 3/3": "mini_orig_3_3_cap57k",
        "Distilled 2/2": "mini_distilled_2_2_v3",
        "LoopBridge 3/2 (24M": "mini_lb_3_2_24m",
    }
    t21_at1_full = {
        "Training-free 3/2 Anchored": "mini_tf_3_2_anchored",
        "Distilled 1/1 (24M": "mini_distilled_1_1_v3",
        "LoopBridge 3/1 (24M": "mini_lb_3_1_24m",
        "LoopBridge 3/2 v2": "mini_lb_3_2_v2_48m",
    }
    matched_t21 = 0
    matched_t21_at1 = 0
    for row in t21_rows:
        lbl = row[0]
        for prefix, ak in t21_map.items():
            if lbl.startswith(prefix) and ak in ea4:
                check_arm_row("tab21", row, ak, has_pure4=False)
                matched_t21 += 1
                break
        for prefix, ak in t21_at1_full.items():
            if lbl.startswith(prefix) and ak in ea1:
                check_arm_row("tab21_at1", row, ak, src=ea1, has_pure4=False)
                matched_t21_at1 += 1
                break
        if lbl.startswith("Original 2/2 / TF 3/2 Tail"):
            v.eq("tab21_at1:mini_orig_2_2:gpqa", _floats(row[2])[0], r_hu(pct(ea1["mini_orig_2_2"]["gpqa_diamond_high"]["score"]), 1))
            v.eq("tab21_at1:mini_tf_3_2_tail:gpqa", _floats(row[2])[1], r_hu(pct(ea1["mini_tf_3_2_tail"]["gpqa_diamond_high"]["score"]), 1))
            matched_t21_at1 += 2
        elif lbl.startswith("Procrustes 3/2"):
            v.eq("tab21_at1:mini_procrustes_3_2:gpqa", _floats(row[2])[0], r_hu(pct(ea1["mini_procrustes_3_2"]["gpqa_diamond_high"]["score"]), 1))
            matched_t21_at1 += 1
    v.eq("tab21_matched_avg4_rows", matched_t21, len(t21_map))
    v.eq("tab21_matched_at1_arms", matched_t21_at1, len(t21_at1_full) + 3)


def verify_table_25(tex: str, v: Verifier) -> None:
    def load_sse(stem: str) -> dict[tuple[int, int, int], dict]:
        out = {}
        for suf in ("short", "long"):
            p = RES_DIR / f"vllm_sse_vl_{stem}_{suf}.json"
            if p.exists():
                for r in _load_json(p)["results"]:
                    out[(r["L"], r["B"], r["gen_len"])] = r
        return out

    cols = [
        ("orig_5_5", load_sse("vl_orig_5_5")),
        ("orig_4_4", load_sse("vl_orig_4_4")),
        ("orig_3_3", load_sse("vl_orig_3_3")),
        ("lb_4_3", load_sse("vl_lb_4_3_kvonly_12m")),
        ("orig_2_2", load_sse("vl_orig_2_2")),
        ("tf_5_2", load_sse("vl_tf_5_2_anchored")),
        ("lb_4_2", load_sse("vl_lb_4_2_kvonly_12m")),
        ("orig_1_1", load_sse("vl_orig_1_1")),
        ("lb_3_1", load_sse("vl_lb_3_1_24m")),
    ]
    warm_42 = _load_json(RES_DIR / "systems_parity_poisson" / "vllm_sse_vl_vl_lb_4_2_kvonly_12m_short_warm.json")["results"]
    cols[6][1][(512, 1, 256)] = next(r for r in warm_42 if (r["L"], r["B"], r["gen_len"]) == (512, 1, 256))

    t22_rows = _parse_rows(_extract_table_block(tex, "tab:vllm_speed"))
    dec_specs = [
        (512, 1, 256), (512, 16, 1024), (65536, 4, 512),
        (131072, 4, 512), (262144, 1, 512), (262144, 2, 512),
    ]
    e2e_specs = [(512, 16, 1024), (65536, 1, 512), (262144, 1, 512), (262144, 2, 512)]
    dec_rows = [r for r in t22_rows if "(" in r[1] and "x)" in r[1]]
    e2e_rows = [r for r in t22_rows if " / " in r[1] and not r[0].startswith(("Poisson", "Sat.", "KV peak"))]
    v.eq("tab22_dec_row_count", len(dec_rows), len(dec_specs))
    v.eq("tab22_e2e_row_count", len(e2e_rows), len(e2e_specs))
    for row, spec in zip(dec_rows, dec_specs):
        base_tps = cols[1][1][spec]["agg_decode_tok_s"]
        for ci, (cname, cmap) in enumerate(cols):
            r = cmap[spec]
            nums = _floats(row[1 + ci])
            v.eq(f"tab22:dec:{spec}:{cname}:tps", nums[0], round(r["agg_decode_tok_s"]))
            v.eq(f"tab22:dec:{spec}:{cname}:spd", nums[1], round(r["agg_decode_tok_s"] / base_tps, 2))
    for row, spec in zip(e2e_rows, e2e_specs):
        prec = 1 if spec[0] == 262144 else 0
        for ci, (cname, cmap) in enumerate(cols):
            r = cmap[spec]
            nums = _floats(row[1 + ci])
            v.eq(f"tab22:e2e:{spec}:{cname}:tps", nums[0], round(r["agg_e2e_tok_s"], prec))
            v.eq(f"tab22:e2e:{spec}:{cname}:ttft", nums[1], round(r["ttft_mean_ms"]))

    # Moderate Poisson, Saturated Poisson, and KV peak rows (columns 2,3,4,5,7,9 in 0-indexed row)
    pois_col_map = [
        (2, "orig_4_4"),
        (3, "orig_3_3"),
        (4, "lb_4_3_kvonly_12m"),
        (5, "orig_2_2"),
        (7, "lb_4_2_kvonly_12m"),
        (9, "lb_3_1_24m"),
    ]
    sat_data = _load_json(RES_DIR / "poisson_saturated.json")
    mod_data = {
        ak: _load_json(RES_DIR / "systems_parity_poisson" / f"poisson_{ak}.json")["results"]
        for _, ak in pois_col_map
    }
    p_rows = {r[0]: r for r in t22_rows if r[0].startswith(("Poisson ", "Sat.", "KV peak"))}
    v.eq("tab22_poisson_kv_row_count", len(p_rows), 5)
    for row_lbl, row in p_rows.items():
        for col_i, ak in pois_col_map:
            nums = _floats(row[col_i])
            if row_lbl.startswith("Poisson 4K"):
                rec = next(x for x in mod_data[ak] if x["kind"] == "poisson" and x["L"] == 4096)
                v.eq(f"tab22:pois4k:{ak}:p50", nums[0], r_hu(rec["itl_p50_ms"], 2))
                v.eq(f"tab22:pois4k:{ak}:p99", nums[1], r_hu(rec["itl_p99_ms"], 1))
            elif row_lbl.startswith("Poisson 64K"):
                rec = next(x for x in mod_data[ak] if x["kind"] == "poisson" and x["L"] == 65536)
                v.eq(f"tab22:pois64k:{ak}:p50", nums[0], r_hu(rec["itl_p50_ms"], 2))
                v.eq(f"tab22:pois64k:{ak}:p99", nums[1], r_hu(rec["itl_p99_ms"], 2))
            elif row_lbl.startswith("Sat. 4K"):
                rec = next(x for x in sat_data[ak]["results"] if x["L"] == 4096)
                v.eq(f"tab22:sat4k:{ak}:e2e", nums[0], r_hu(rec["agg_e2e_tok_s"], 0))
                v.eq(f"tab22:sat4k:{ak}:p50", nums[1], r_hu(rec["itl_p50_ms"], 1))
            elif row_lbl.startswith("Sat. 64K"):
                rec = next(x for x in sat_data[ak]["results"] if x["L"] == 65536)
                v.eq(f"tab22:sat64k:{ak}:e2e", nums[0], r_hu(rec["agg_e2e_tok_s"], 0))
                v.eq(f"tab22:sat64k:{ak}:p50", nums[1], r_hu(rec["itl_p50_ms"], 1))
            elif row_lbl.startswith("KV peak"):
                r64 = next(x for x in mod_data[ak] if x["kind"] == "kv_capacity" and x["L"] == 65536)
                r256 = next(x for x in mod_data[ak] if x["kind"] == "kv_capacity" and x["L"] == 262144)
                v.eq(f"tab22:kvpeak:{ak}:64k", nums[0], r_hu(r64["peak_kv_usage_frac"] * 100.0, 1))
                v.eq(f"tab22:kvpeak:{ak}:256k", nums[1], r_hu(r256["peak_kv_usage_frac"] * 100.0, 1))


def verify_tables_26_27_28(tex: str, v: Verifier) -> None:
    # --- Table 26 (BrowseComp-Plus, tab:browsecomp) ---
    bc2 = _load_json(RES_DIR / "eval_browsecomp_plus_v2_avg2.json")["arms"]
    bcs = _load_json(RES_DIR / "eval_browsecomp_plus_s100_extended.json")["arms"]
    bc_lat44 = bc2["vl_orig_4_4_apc"]["mean_llm_s"]
    t23_rows = _parse_rows(_extract_table_block(tex, "tab:browsecomp"))
    t23_core = [r for r in t23_rows if r[1] == "1,660"]
    t23_ext = [r for r in t23_rows if r[1] == "830"]
    core_keys = [
        "vl_orig_4_4_apc", "vl_orig_3_3_apc", "vl_orig_2_2_apc", "vl_orig_1_1_apc",
        "vl_lb_4_3_kv_policy_iex", "vl_lb_4_2_kv_policy_iex", "vl_lb_4_2_onpolicy_iex",
        "vl_lb_4_1_v8_policy_iex", "vl_lb_3_1_policy_iex", "mini_orig_3_3_apc",
    ]
    v.eq("tab23_core_row_count", len(t23_core), len(core_keys))
    for row, ak in zip(t23_core, core_keys):
        a = bc2[ak]
        if row[2] not in ("--", "on"):
            v.eq(f"tab23:{ak}:apc", _floats(row[2])[0], r_hu(a["apc_hit_rate_pct"], 1))
        v.eq(f"tab23:{ak}:acc", _floats(row[3])[0], round(a["avg2_judge_acc_pct"], 2))
        v.eq(f"tab23:{ak}:em", _floats(row[4])[0], round(a["avg2_em_pct"], 2))
        v.eq(f"tab23:{ak}:rec", _floats(row[5])[0], round(a["avg2_gold_recall_pct"], 2))
        v.eq(f"tab23:{ak}:empty", _floats(row[6])[0], a["empty_responses_total"])
        v.eq(f"tab23:{ak}:lat", _floats(row[7])[0], round(a["mean_llm_s"], 2))
        if row[8] != "--":
            v.eq(f"tab23:{ak}:spd", _floats(row[8])[0], round(bc_lat44 / a["mean_llm_s"], 2))
    # Table 26 Panel (c): Expanded 3-4 seed audit rows (2,490 / 3,320 eps)
    bc_tts = _load_json(RES_DIR / "eval_browsecomp_agent_tts.json")["arms"]
    t23_c = [r for r in t23_rows if r[1] in ("2,490", "3,320")]
    c_keys = [
        "vl_orig_4_4_apc", "vl_orig_2_2_apc",
        "vl_lb_4_3_kv_policy_iex", "vl_lb_4_2_kv_policy_iex", "vl_lb_4_1_v8_policy_iex",
    ]
    v.eq("tab23_panelc_row_count", len(t23_c), len(c_keys))
    c_lat44 = bc_tts["vl_orig_4_4_apc"]["by_k"]["1"]["parallel_wall_s"]
    for row, ak in zip(t23_c, c_keys):
        k1 = bc_tts[ak]["by_k"]["1"]
        v.eq(f"tab23_c:{ak}:eps", int(row[1].replace(",", "")), 830 * bc_tts[ak]["n_seeds"])
        v.eq(f"tab23_c:{ak}:acc", _floats(row[3])[0], round(k1["symconf_pct"], 2))
        v.eq(f"tab23_c:{ak}:lat", _floats(row[7])[0], round(k1["parallel_wall_s"], 2))
        v.eq(f"tab23_c:{ak}:spd", _floats(row[8])[0], round(c_lat44 / k1["parallel_wall_s"], 2))
    bcv2_arms = _load_json(RES_DIR / "eval_browsecomp_plus_v2.json")["arms"]
    ext_specs = [
        ("vl_lb_5_3_kv_policy_iex", bcs["vl_lb_5_3_kv_policy_iex"], False),
        ("vl_univ_3_2_policy_iex", bcv2_arms["vl_univ_3_2_policy_iex"], True),
        ("mini_lb_3_2_policy_iex", bcv2_arms["mini_lb_3_2_policy_iex"], True),
    ]
    v.eq("tab23_ext_row_count", len(t23_ext), len(ext_specs))
    for row, (ak, a, is_v2) in zip(t23_ext, ext_specs):
        gs = a["graded_summary"] if is_v2 else a
        lat = a["summary"]["mean_llm_s"] if is_v2 else a["mean_llm_s"]
        if row[2] not in ("--", "on"):
            v.eq(f"tab23_ext:{ak}:apc", _floats(row[2])[0], r_hu(a["apc_hit_rate_pct"], 1))
        v.eq(f"tab23_ext:{ak}:acc", _floats(row[3])[0], round(gs["judge_acc_pct"], 2))
        v.eq(f"tab23_ext:{ak}:em", _floats(row[4])[0], round(gs["exact_match_pct"], 2))
        v.eq(f"tab23_ext:{ak}:rec", _floats(row[5])[0], round(gs["gold_doc_recall_pct"], 2))
        v.eq(f"tab23_ext:{ak}:empty", _floats(row[6])[0], gs["empty_responses"])
        v.eq(f"tab23_ext:{ak}:lat", _floats(row[7])[0], round(lat, 2))
        if row[8] != "--":
            v.eq(f"tab23_ext:{ak}:spd", _floats(row[8])[0], round(bc_lat44 / lat, 2))

    # --- Table 27 (tau2-bench Qwen3-235B, tab:tau2) ---
    t2 = _load_json(RES_DIR / "eval_tau2_bench_qwen235b_avg4.json")["arms"]
    t2_lat44 = t2["vl_orig_4_4_apc"]["mean_llm_s"]
    t24_rows = _parse_rows(_extract_table_block(tex, "tab:tau2"))
    t24_data = [r for r in t24_rows if r[0].startswith(("Original ", "LoopBridge ", "Think-Fast "))]
    t2_keys = [
        "vl_orig_4_4_apc", "vl_orig_3_3_apc", "vl_orig_2_2_apc", "vl_orig_1_1_apc",
        "vl_lb_4_3_kv_policy_iex", "vl_lb_5_3_kv_policy_iex", "vl_lb_4_2_kv_policy_iex",
        "vl_lb_4_2_onpolicy_iex", "vl_lb_4_1_v8_policy_iex", "vl_lb_3_1_policy_iex",
        "vl_tf_4_2_act_4_4", "vl_tf_4_1_act_4_4",
    ]
    v.eq("tab24_row_count", len(t24_data), len(t2_keys))
    for row, ak in zip(t24_data, t2_keys):
        a = t2[ak]
        if row[1] not in ("--", "on"):
            v.eq(f"tab24:{ak}:apc", _floats(row[1])[0], round(a["apc_hit_rate_pct"], 1))
        v.eq(f"tab24:{ak}:avg4", _floats(row[2])[0], round(a["avg4_pass_all_pct"], 2))
        v.eq(f"tab24:{ak}:det", _floats(row[3])[0], round(a["avg4_pass_det_pct"], 2))
        def _dom_exact(dom: str) -> float:
            if "per_task_mean" in a:
                vals = [val for k, val in a["per_task_mean"].items() if k.startswith(f"{dom}::")]
                if vals:
                    return 100.0 * sum(vals) / len(vals)
            return a["by_domain"][dom]

        v.eq(f"tab24:{ak}:air", _floats(row[4])[0], r_hu(_dom_exact("airline"), 1))
        v.eq(f"tab24:{ak}:ret", _floats(row[5])[0], r_hu(_dom_exact("retail"), 1))
        v.eq(f"tab24:{ak}:tel", _floats(row[6])[0], r_hu(_dom_exact("telecom"), 1))
        lat_cell = _floats(row[7])
        v.eq(f"tab24:{ak}:lat", lat_cell[0], round(a["mean_llm_s"], 2))
        v.eq(f"tab24:{ak}:spd", lat_cell[1], round(t2_lat44 / a["mean_llm_s"], 2))

    # --- Table 28 (Single-GPU Systems Hero Matrix, tab:mt_systems) ---
    hero = _load_json(RES_DIR / "eval_systems_hero.json")["arms"]
    t25_rows = _parse_rows(_extract_table_block(tex, "tab:mt_systems"))
    t25_data = [r for r in t25_rows if any(r[0].startswith(p) for p in ("Original ", "LB "))]
    h_keys = [
        "vl_orig_4_4", "vl_orig_3_3", "vl_orig_2_2", "vl_orig_1_1",
        "vl_lb_4_3_kv", "vl_lb_4_2_kv", "vl_lb_4_2_onpolicy", "vl_lb_4_1",
    ]
    v.eq("tab25_row_count", len(t25_data), len(h_keys))

    def get_cold_tpot(ak: str, plen: int) -> float:
        return next(r["tpot_mean_ms"] for r in hero[ak]["matrix_a_cold"] if abs(r["prompt_len"] - plen) <= 6000 and r["batch"] == 1)

    def get_reas_tpot(ak: str, plen: int) -> float:
        return next(r["tpot_mean_ms"] for r in hero[ak]["matrix_b_reasoning_2k"] if abs(r["prompt_len"] - plen) <= 4000 and r["batch"] == 1)

    def get_reas(ak: str, plen: int) -> float:
        return next(r["e2e_mean_s"] for r in hero[ak]["matrix_b_reasoning_2k"] if abs(r["prompt_len"] - plen) <= 4000 and r["batch"] == 1)

    def get_mt(ak: str, init_l: int) -> float:
        return next(r["mean_session_wall_s"] for r in hero[ak]["matrix_c_multiturn_apc"] if abs(r["init_len"] - init_l) <= 4000 and r["batch"] == 1)

    base_r8, base_r32, base_r128 = get_reas("vl_orig_4_4", 8192), get_reas("vl_orig_4_4", 32768), get_reas("vl_orig_4_4", 131072)
    base_m64, base_m128 = get_mt("vl_orig_4_4", 65536), get_mt("vl_orig_4_4", 131072)
    for row, ak in zip(t25_data, h_keys):
        vr = hero[ak]["vram"]
        vram_gib = vr["nvidia_smi_startup_mib"] / 1024.0
        sh_gib = vr.get("shadow_gib") or 0.0
        sh_pct = round(vr.get("true_shadow_pct_of_kv") or 0.0)
        v.eq(f"tab25:{ak}:vram", _floats(row[1])[0], round(vram_gib, 1))
        sh_nums = _floats(row[2])
        v.eq(f"tab25:{ak}:shadow_gib", sh_nums[0], round(sh_gib, 1))
        v.eq(f"tab25:{ak}:shadow_pct", sh_nums[1], sh_pct)
        v.eq(f"tab25:{ak}:tpot128", _floats(row[3])[0], round(get_reas_tpot(ak, 131072), 2))
        v.eq(f"tab25:{ak}:tpot240", _floats(row[4])[0], round(get_cold_tpot(ak, 240000), 2))
        for ci, (lbl, val, base) in enumerate([
            ("8k", get_reas(ak, 8192), base_r8),
            ("32k", get_reas(ak, 32768), base_r32),
            ("128k", get_reas(ak, 131072), base_r128),
            ("64k5t", get_mt(ak, 65536), base_m64),
            ("128k5t", get_mt(ak, 131072), base_m128),
        ]):
            nums = _floats(row[5 + ci])
            v.eq(f"tab25:{ak}:{lbl}_s", nums[0], round(val, 2))
            v.eq(f"tab25:{ak}:{lbl}_spd", nums[1], round(base / val, 2))


def _extract_figure_block(tex: str, label: str) -> str:
    target = f"\\label{{{label}}}"
    for m in re.finditer(r"\\begin\{figure\*?\}.*?\\end\{figure\*?\}", tex, re.S):
        if target in m.group(0):
            return m.group(0)
    raise RuntimeError(f"Could not find figure with {target}")


def verify_gpqa_tts(tex: str, v: Verifier) -> None:
    p = RES_DIR / "eval_gpqa_tts_pareto.json"
    if not p.exists():
        v.errors.append(f"Missing {p}")
        return
    d = _load_json(p)["arms"]
    v.eq("gpqa_tts:n_arms", len(d), 7)
    expected = {
        "vl_orig_4_4": (78.41, 80.81, 81.88, 83.51, 83.71, 84.09),
        "vl_orig_2_2": (74.12, 78.54, 78.09, 80.03, 80.27, 81.31),
        "vl_orig_1_1": (67.42, 66.92, 69.26, 72.82, 73.55, 75.51),
        "vl_lb_4_2_kvonly": (73.86, 78.16, 80.18, 81.42, 81.68, 82.32),
        "vl_lb_4_2_lora": (74.24, 78.54, 80.11, 82.02, 82.47, 83.84),
        "vl_lb_4_1_lora": (66.54, 69.82, 73.23, 76.29, 76.76, 77.90),
    }
    for ak, (lo, me, hi, m3, m4, m8) in expected.items():
        r = d[ak]
        v.eq(f"gpqa_tts:{ak}:low", round(r["efforts"]["low"]["acc_pct"], 2), lo)
        v.eq(f"gpqa_tts:{ak}:med", round(r["efforts"]["medium"]["acc_pct"], 2), me)
        v.eq(f"gpqa_tts:{ak}:hi8", round(r["efforts"]["high"]["acc_pct"], 2), hi)
        v.eq(f"gpqa_tts:{ak}:m3", round(r["maj_at_k_high"]["3"]["acc_pct"], 2), m3)
        v.eq(f"gpqa_tts:{ak}:m4", round(r["maj_at_k_high"]["4"]["acc_pct"], 2), m4)
        v.eq(f"gpqa_tts:{ak}:m8", round(r["maj_at_k_high"]["8"]["acc_pct"], 2), m8)
    r8 = d["vl_lb_4_1_v8_lora"]
    v.eq("gpqa_tts:vl_lb_4_1_v8_lora:hi8", round(r8["efforts"]["high"]["acc_pct"], 2), 71.72)
    v.eq("gpqa_tts:vl_lb_4_1_v8_lora:m3", round(r8["maj_at_k_high"]["3"]["acc_pct"], 2), 75.85)
    v.eq("gpqa_tts:vl_lb_4_1_v8_lora:m4", round(r8["maj_at_k_high"]["4"]["acc_pct"], 2), 76.74)
    v.eq("gpqa_tts:vl_lb_4_1_v8_lora:m8", round(r8["maj_at_k_high"]["8"]["acc_pct"], 2), 79.55)
    # Cross-check printed numbers in Fig. 18 (fig:tts_pareto) caption against JSON
    fig18 = _extract_figure_block(tex, "fig:tts_pareto")
    for tag, val in [
        ("orig22_m8", d["vl_orig_2_2"]["maj_at_k_high"]["8"]["acc_pct"]),
        ("orig44_m1", d["vl_orig_4_4"]["maj_at_k_high"]["1"]["acc_pct"]),
        ("lb42_m3", d["vl_lb_4_2_lora"]["maj_at_k_high"]["3"]["acc_pct"]),
        ("lb42_m8", d["vl_lb_4_2_lora"]["maj_at_k_high"]["8"]["acc_pct"]),
        ("orig44_m4", d["vl_orig_4_4"]["maj_at_k_high"]["4"]["acc_pct"]),
    ]:
        s = f"{r_hu(val, 1):.1f}\\%"
        v.check_true(f"fig18_gpqa:{tag}", s in fig18, f"Expected {s} in fig:tts_pareto")
    trunc_41 = r8["efforts"]["high"]["trunc_pct"]
    v.check_true("fig18_gpqa:trunc41", f"{trunc_41:.2f}\\%" in fig18, f"Expected {trunc_41:.2f}% in fig:tts_pareto")


def verify_browsecomp_agent_tts(tex: str, v: Verifier) -> None:
    p = RES_DIR / "eval_browsecomp_agent_tts.json"
    if not p.exists():
        v.errors.append(f"Missing {p}")
        return
    raw = _load_json(p)
    d = raw["arms"]
    v.check_true("bc_tts:n_arms", len(d) >= 5, f"got {len(d)}")
    expected = {
        "vl_orig_4_4_apc": {"1": 48.88, "2": 57.47, "3": 61.67},
        "vl_lb_4_3_kv_policy_iex": {"1": 47.35, "2": 55.14, "3": 58.88, "4": 61.18},
        "vl_lb_4_2_kv_policy_iex": {"1": 42.83, "2": 51.08, "3": 55.53, "4": 58.35},
        "vl_orig_2_2_apc": {"1": 41.39, "2": 48.92, "3": 52.76, "4": 55.27},
        "vl_lb_4_1_v8_policy_iex": {"1": 39.43, "2": 47.35, "3": 51.84, "4": 55.13},
    }
    for ak, ks in expected.items():
        byk = d[ak]["by_k"]
        for k, exp_acc in ks.items():
            v.eq(f"bc_tts:{ak}:k{k}", round(byk[k]["symconf_pct"], 2), exp_acc)
    sc = raw.get("prefill_scout_n200", {})
    v.eq("bc_scout:tf43", sc["bc200_tf_4_3_anchored"]["judge_acc_pct"], 45.5)
    v.eq("bc_scout:tf53", sc["bc200_tf_5_3_anchored"]["judge_acc_pct"], 47.0)
    v.eq("bc_scout:tf63", sc["bc200_tf_6_3_anchored"]["judge_acc_pct"], 48.5)
    v.eq("bc_scout:tf52", sc["bc200_tf_5_2_anchored"]["judge_acc_pct"], 38.0)
    # Cross-check printed accuracy, wall-s, and GPU-s in Fig. 18 (fig:tts_pareto) caption
    fig18 = _extract_figure_block(tex, "fig:tts_pareto")
    b44 = d["vl_orig_4_4_apc"]["by_k"]
    b22 = d["vl_orig_2_2_apc"]["by_k"]
    b43 = d["vl_lb_4_3_kv_policy_iex"]["by_k"]
    b42 = d["vl_lb_4_2_kv_policy_iex"]["by_k"]
    b41 = d["vl_lb_4_1_v8_policy_iex"]["by_k"]
    for tag, token in [
        ("lb42_c2", f"{r_hu(b42['2']['symconf_pct'], 1):.1f}\\%"),
        ("lb42_c4", f"{r_hu(b42['4']['symconf_pct'], 1):.1f}\\%"),
        ("orig22_c4", f"{r_hu(b22['4']['symconf_pct'], 1):.1f}\\%"),
        ("orig44_c2", f"{r_hu(b44['2']['symconf_pct'], 1):.1f}\\%"),
        ("lb43_c4", f"{r_hu(b43['4']['symconf_pct'], 1):.1f}\\%"),
        ("orig44_c3", f"{r_hu(b44['3']['symconf_pct'], 1):.1f}\\%"),
        ("lb41_c4", f"{r_hu(b41['4']['symconf_pct'], 1):.1f}\\%"),
        ("lb43_wall4", f"{round(b43['4']['parallel_wall_s'])}~s"),
        ("orig44_wall3", f"{round(b44['3']['parallel_wall_s'])}~s"),
        ("lb42_gpu4", f"{round(b42['4']['total_gpu_s'])} vs.\\"),
        ("orig44_gpu2", f"{round(b44['2']['total_gpu_s'])}~s"),
        ("lb41_gpu4", f"{round(b41['4']['total_gpu_s'])} vs.\\ {round(b22['4']['total_gpu_s'])}~s"),
    ]:
        v.check_true(f"fig18_bc:{tag}", token in fig18, f"Expected {token!r} in fig:tts_pareto")


def verify_mrcr_decay_and_hw_pareto(tex: str, v: Verifier) -> None:
    # 1. MRCR v2 16K-512K capacity decay (Fig. 16)
    md = _load_json(RES_DIR / "eval_mrcr_capacity_decay.json")["arms"]
    fig16 = _extract_figure_block(tex, "fig:mrcr_decay")
    bins = ["mrcr_8n_16k_32k", "mrcr_8n_32k_64k", "mrcr_8n_64k_128k", "mrcr_8n_128k_256k", "mrcr_8n_256k_512k"]
    y42 = [md["vl_lb_4_2_onpolicy"][b]["score_pct"] for b in bins]
    y22 = [md["vl_orig_2_2"][b]["score_pct"] for b in bins]
    y41 = [md["vl_lb_4_1"][b]["score_pct"] for b in bins]
    y11 = [md["vl_orig_1_1"][b]["score_pct"] for b in bins]
    for tag, token in [
        ("lb42_min_256k", f"{min(y42[:4]):.1f}--{max(y42[:4]):.1f}\\%"),
        ("orig22_256k", f"{y22[3]:.1f}\\% at 256K"),
        ("orig22_512k", f"{y22[4]:.1f}\\% at 512K"),
        ("lb41_128k", f"{y41[2]:.1f}\\% at 64K--128K"),
        ("orig11_32k", f"{r_hu(y11[0], 1):.1f}\\% at"),
        ("lb41_d128k", f"$+{y41[2]-y11[2]:.1f}^\\ast$"),
        ("lb41_d512k", f"$+{y41[4]-y11[4]:.1f}^\\ast$"),
        ("lb42_d512k", f"$+{y42[4]-y22[4]:.1f}^\\ast$ at 256K--512K"),
    ]:
        v.check_true(f"fig16_mrcr:{tag}", token in fig16, f"Expected {token!r} in fig:mrcr_decay")

    # 2. Hardware serving Pareto & <=80 GiB VRAM check (Fig. 6c & Fig. 17)
    hw = _load_json(RES_DIR / "eval_hardware_pareto.json")
    s2a = hw["step2a_hw_pareto"]
    va = hw["step2b_80g_cap"]["vram_audit"]
    s1 = hw["step1_sequential_1gpu"]

    def _hw_row(arm: str, L: int, B: int) -> dict:
        return next(r for r in s2a[arm] if r["L"] == L and r["B"] == B)

    r42_4k = _hw_row("vl_lb_4_2_kv", 4096, 64)
    r22_4k = _hw_row("vl_orig_2_2", 4096, 64)
    r44_4k16 = _hw_row("vl_orig_4_4", 4096, 16)
    r44_4k64 = _hw_row("vl_orig_4_4", 4096, 64)
    r41_4k = _hw_row("vl_lb_4_1", 4096, 64)
    r42_64k = _hw_row("vl_lb_4_2_kv", 65536, 8)
    r44_64k = _hw_row("vl_orig_4_4", 65536, 8)
    r41_64k = _hw_row("vl_lb_4_1", 65536, 8)

    fig17 = _extract_figure_block(tex, "fig:hw_pareto")
    fig6 = _extract_figure_block(tex, "fig:multiturn")
    spd41_64 = r41_64k["agg_decode_tok_s"] / r44_64k["agg_decode_tok_s"]
    pct42_64 = (r42_64k["agg_decode_tok_s"] / r44_64k["agg_decode_tok_s"] - 1.0) * 100.0
    for tag, blk, token in [
        ("fig17_42_4k", fig17, f"{round(r42_4k['agg_decode_tok_s']):,} vs.\\"),
        ("fig17_22_4k", fig17, f"{round(r22_4k['agg_decode_tok_s']):,}~tok/s/GPU"),
        ("fig17_4k_sla", fig17, f"${r42_4k['agg_decode_tok_s'] / r44_4k16['agg_decode_tok_s']:.2f}\\times$"),
        ("fig17_41_4k", fig17, f"{round(r41_4k['agg_decode_tok_s']):,}~tok/s/GPU"),
        ("fig17_41_4k_spd", fig17, f"${r41_4k['agg_decode_tok_s'] / r44_4k64['agg_decode_tok_s']:.2f}\\times$"),
        ("fig17_42_64k", fig17, f"{round(r42_64k['agg_decode_tok_s']):,}~tok/s/GPU"),
        ("fig17_42_64k_pct", fig17, f"$+{pct42_64:.0f}\\%$"),
        ("fig17_41_64k_spd", fig17, f"${spd41_64:.2f}\\times$"),
        ("fig17_41_64k", fig17, f"{round(r41_64k['agg_decode_tok_s']):,}~tok/s"),
        ("fig6_41_64k_spd", fig6, f"${spd41_64:.2f}\\times$"),
        ("fig17_80g_st", fig17, f"{va['lb_4_2_st_80g']['nvidia_smi_startup_gib']:.1f} vs.\\ {va['orig_4_4_80g']['nvidia_smi_startup_gib']:.1f}~GiB"),
        ("fig17_80g_iex", fig17, f"{va['lb_4_2_iex_80g']['nvidia_smi_startup_gib']:.1f}~GiB"),
        ("fig17_seq_lb31_240k", fig17, f"LB~3/1 at {round(next(r['agg_decode_tok_s'] for r in s1['vl_lb_3_1_seq'] if r['L'] == 245760))}~tok/s"),
    ]:
        v.check_true(tag, token in blk, f"Expected {token!r} in figure caption")


def verify_mini_sse_parity_and_mt_logs(tex: str, v: Verifier) -> None:
    # 1. Mini 256K B=2 isolated decode speeds & ratios (Tables 24 & 25)
    def mini_256k(fn: str) -> float:
        rows = _load_json(RES_DIR / fn)["results"]
        return next(r["agg_decode_tok_s"] for r in rows if r["L"] == 262144 and r["B"] == 2)

    m_base = mini_256k("vllm_sse_mini_orig_3_3_long.json")
    m_32 = mini_256k("vllm_sse_mini_lb_3_2_24m_long.json")
    m_d22 = mini_256k("vllm_sse_mini_distilled_2_2_v3_long.json")
    m_31 = mini_256k("vllm_sse_mini_lb_3_1_24m_long.json")
    m_d11 = mini_256k("vllm_sse_mini_distilled_1_1_v3_long.json")
    t22 = re.sub(r"\s+", " ", _extract_table_block(tex, "tab:vllm_speed"))
    v.check_true("tab22_mini_32_vs_d22", f"LB~3/2 {m_32:.1f} vs.\\ Distilled~2/2 {m_d22:.1f}" in t22, f"Expected {m_32:.1f} vs. {m_d22:.1f} in Table 22")
    v.check_true("tab22_mini_31_vs_d11", f"LB~3/1 {m_31:.1f} vs.\\ Distilled~1/1 {m_d11:.1f}" in t22, f"Expected {m_31:.1f} vs. {m_d11:.1f} in Table 22")
    t21 = _extract_table_block(tex, "tab:mini")
    for tag, spd in [("mini_32", m_32 / m_base), ("mini_d22", m_d22 / m_base), ("mini_31", m_31 / m_base)]:
        v.check_true(f"tab21_spd:{tag}", f"${spd:.2f}\\times$" in t21, f"Expected ${spd:.2f}\\times$ in Table 21")

    # 2. PyTorch-to-vLLM parity logs (9/9 step-0 exact & 96.8-97.9% 31-step top-1)
    step0_ok = 0
    step0_tot = 0
    top1s = []
    for name in ("parity_lb_3_1_24m.log", "parity_lb_4_2_kvonly_12m.log", "parity_lb_4_3_kvonly_12m.log"):
        lines = (RES_DIR / "systems_parity_poisson" / name).read_text().strip().splitlines()
        for ln in lines:
            if ln.startswith("PARITY "):
                rec = json.loads(ln[len("PARITY "):])
                step0_tot += 1
                step0_ok += int(rec["step0_match"])
        summary = json.loads(lines[-1])
        top1s.append(summary["mean_decode_top1_eq"] * 100.0)
    v.eq("parity_step0_total", step0_tot, 9)
    v.eq("parity_step0_exact", step0_ok, 9)
    v.check_true("parity_top1_range_in_tex", f"{min(top1s):.1f}--{max(top1s):.1f}\\%" in tex,
                 f"Expected {min(top1s):.1f}--{max(top1s):.1f}% parity range in main.tex")

    # 3. Local-Mini tau2 v2 episode count, zero-Distilled guard, and negative controls (Table 27 caption)
    t2v2 = _load_json(RES_DIR / "eval_tau2_bench_v2_avg4.json")["arms"]
    tot_eps = sum(a.get("n_episodes", 278 * a.get("n_seeds", 4)) for a in t2v2.values())
    t27 = _extract_table_block(tex, "tab:tau2")
    v.check_true("tab27_local_mini_episodes", f"{tot_eps:,} episodes" in t27, f"Expected {tot_eps:,} episodes in Table 27")
    v.eq("tau2_v2_zero_distilled_arms", sum("distill" in k.lower() for k in t2v2), 0)
    v.check_true("tab27_no_false_distilled_claim", "and Distilled controls" not in t27, "False Distilled controls claim in Table 27")
    v.check_true("tab27_discloses_iex_vs_r_31", f"{t2v2['vl_lb_3_1_policy_iex']['avg4_pass_all_pct']:.2f}\\%" in t27 and f"{t2v2['vl_lb_3_1_policy_r']['avg4_pass_all_pct']:.2f}\\%" in t27, "Missing local-Mini 3/1 Policy I-exact vs R disclosure in Table 27")
    v.check_true("tab27_discloses_mini_32_drop", f"{t2v2['mini_lb_3_2_policy_iex']['avg4_pass_all_pct']:.2f}\\%" in t27, "Missing Mini LB 3/2 drop disclosure in Table 27")

    # 3b. BrowseComp-Plus 4-seed non-significance & provenance recipe checks (anti-blindspot guards)
    t26 = _extract_table_block(tex, "tab:browsecomp")
    bc_tts = _load_json(RES_DIR / "eval_browsecomp_agent_tts.json")["arms"]
    v.check_true("tab26_4seed_lb42_ns", f"{bc_tts['vl_lb_4_2_kv_policy_iex']['by_k']['1']['symconf_pct']:.2f}" in t26 and f"{bc_tts['vl_orig_2_2_apc']['by_k']['1']['symconf_pct']:.2f}" in t26, "Missing 4-seed LB 4/2 vs 2/2 disclosure in Table 26")
    v.check_true("tab26_4seed_lb43", f"{bc_tts['vl_lb_4_3_kv_policy_iex']['by_k']['1']['symconf_pct']:.2f}" in t26, "Missing 4-seed LB 4/3 disclosure in Table 26")
    prov_all = _load_json(RES_DIR / "provenance.json")["training_runs"]
    v.eq("prov_v8_vonly_43_jsd0", prov_all["vl_lb_4_3_v8_vonly_fkl"]["setup.json"]["system_config"]["jsd_beta"], 0.0)
    v.eq("prov_v7_vonly_42_32m", prov_all["vl_lb_4_2_v7_vonly_fkl"]["setup.json"]["planned_tokens"], 32000000)

    # 3c. Ouro Table 4 (tab_main_pareto.tex) cell-for-cell check incl. LoopBridge 1/1 & Distilled 1/1, 2/2 rows
    tab4_tex = (REPO_ROOT / "paper" / "figs" / "tab_main_pareto.tex").read_text()
    tab4_rows = _parse_rows("\\begin{tabular}{l}\\toprule\n" + tab4_tex + "\n\\bottomrule\\end{tabular}")
    ouro_pn = _load_json(REPO_ROOT / "ouro" / "results" / "paper_numbers.json")
    ouro_mt = ouro_pn["main_table"]
    ouro_ac = {r["bench"]: r for r in ouro_pn["aligned_cells"]}
    t4_cols = [
        ("Original", "1/1", "native 1/1"),
        ("LoopBridge", "1/1", "aligned adapter 1/1"),
        ("Training-free", "4/1", "training-free 4/1"),
        ("Distilled (r=16)", "1/1", "LoRA-distilled 1/1"),
        ("LoopBridge", "4/1", "aligned adapter 4/1"),
        ("Original", "2/2", "native 2/2"),
        ("Training-free", "4/2", "training-free 4/2"),
        ("Distilled (r=16)", "2/2", "LoRA-distilled 2/2"),
        ("LoopBridge", "4/2", "aligned adapter 4/2"),
        ("Original", "4/4", "native 4/4"),
    ]
    v.eq("tab4_row_count", len(tab4_rows), len(t4_cols))
    for row, (m_lbl, mn, col_k) in zip(tab4_rows, t4_cols):
        row_lbl = re.sub(r"\{\\scriptsize\s*([^}]*)\}", r"\1", row[0]).replace("{", "").replace("}", "")
        row_lbl = re.sub(r"\s+", " ", row_lbl).strip()
        v.eq_str(f"tab4:{col_k}:label", row_lbl, m_lbl)
        v.eq_str(f"tab4:{col_k}:mn", row[1], mn)
        vals_b = []
        for bi, b_rec in enumerate(ouro_mt):
            val = ouro_ac[b_rec["bench"]]["a11"] if col_k == "aligned adapter 1/1" else b_rec[col_k]
            vals_b.append(val)
            v.eq(f"tab4:{col_k}:{b_rec['bench']}", _floats(row[2 + bi])[0], r_hu(val, 1))
        exp_avg = sum(float(f"{x:.1f}") for x in vals_b) / len(vals_b)
        v.eq(f"tab4:{col_k}:avg", _floats(row[2 + len(ouro_mt)])[0], round(exp_avg, 1))

    # 4. Multiturn Policy R (0.52x) & Policy I-exact 8-turn APC (83.74%)
    mt_b = _load_json(RES_DIR / "multiturn_systems.json")["arms"]
    mt_i = _load_json(RES_DIR / "multiturn_systems_iex.json")["arms"]
    v.check_true("multiturn_systems_nonempty", len(mt_b) >= 5, f"got {len(mt_b)}")
    v.check_true("multiturn_iex_nonempty", len(mt_i) >= 5, f"got {len(mt_i)}")
    sc_r64 = next(s for s in mt_b["vl_lb_4_2_policy_r"]["scenarios"] if s["scenario"] == "L0=65536_LU=2048_LA=128_T=8")
    sc_44 = next(s for s in mt_b["vl_orig_4_4_apc"]["scenarios"] if s["scenario"] == "L0=65536_LU=2048_LA=128_T=8")
    v.eq("multiturn_policy_r_64k_ratio", r_hu(sc_44["median_sum_total_ms"] / sc_r64["median_sum_total_ms"], 2), 0.52)
    v.check_true("multiturn_policy_r_in_tex", "$0.52\\times$" in tex, "Expected $0.52\\times$ Policy R in main.tex")
    v.eq("multiturn_iex_apc_42", round(mt_i["vl_lb_4_2_policy_iex"]["apc"]["hit_rate_pct"], 2), 83.74)
    v.eq("multiturn_iex_apc_43", round(mt_i["vl_lb_4_3_policy_iex"]["apc"]["hit_rate_pct"], 2), 83.74)
    v.check_true("multiturn_iex_apc_in_tex", "83.74\\% APC" in tex, "Expected 83.74% APC in main.tex")

    # 5. Table 26(b) N=200 rows (eval_browsecomp_plus_v2.json & eval_browsecomp_agent_tts.json)
    bc_v2 = _load_json(RES_DIR / "eval_browsecomp_plus_v2.json")["arms"]
    t23_rows = _parse_rows(_extract_table_block(tex, "tab:browsecomp"))
    t23_n200 = [r for r in t23_rows if r[1] == "200"]
    v.eq("tab23_n200_row_count", len(t23_n200), 7)
    d22 = bc_v2["vl_distilled_2_2_apc"]
    v.eq("tab23_n200:d22:apc", _floats(t23_n200[0][2])[0], r_hu(d22["apc_hit_rate_pct"], 1))
    v.eq("tab23_n200:d22:acc", _floats(t23_n200[0][3])[0], round(d22["graded_summary"]["judge_acc_pct"], 2))
    v.eq("tab23_n200:d22:em", _floats(t23_n200[0][4])[0], round(d22["graded_summary"]["exact_match_pct"], 2))
    v.eq("tab23_n200:d22:rec", _floats(t23_n200[0][5])[0], round(d22["graded_summary"]["gold_doc_recall_pct"], 2))
    v.eq("tab23_n200:d22:empty", _floats(t23_n200[0][6])[0], d22["graded_summary"]["empty_responses"])
    v.eq("tab23_n200:d22:lat", _floats(t23_n200[0][7])[0], round(d22["summary"]["mean_llm_s"], 2))
    for pi, pak in enumerate(("vl_lb_4_2_kv_policy_d0", "vl_lb_4_2_kv_policy_ic", "vl_lb_4_2_kv_policy_ri")):
        pa = bc_v2[pak]
        prow = t23_n200[1 + pi]
        if pa.get("apc_hit_rate_pct") is not None:
            v.eq(f"tab23_n200:{pak}:apc", _floats(prow[2])[0], r_hu(pa["apc_hit_rate_pct"], 1))
        else:
            v.eq(f"tab23_n200:{pak}:apc", _floats(prow[2])[0], 0.0)
        v.eq(f"tab23_n200:{pak}:acc", _floats(prow[3])[0], round(pa["graded_summary"]["judge_acc_pct"], 2))
        v.eq(f"tab23_n200:{pak}:em", _floats(prow[4])[0], round(pa["graded_summary"]["exact_match_pct"], 2))
        v.eq(f"tab23_n200:{pak}:rec", _floats(prow[5])[0], round(pa["graded_summary"]["gold_doc_recall_pct"], 2))
        v.eq(f"tab23_n200:{pak}:empty", _floats(prow[6])[0], pa["graded_summary"]["empty_responses"])
        v.eq(f"tab23_n200:{pak}:lat", _floats(prow[7])[0], round(pa["summary"]["mean_llm_s"], 2))
    sc200 = _load_json(RES_DIR / "eval_browsecomp_agent_tts.json")["prefill_scout_n200"]
    for si, sak in enumerate(("bc200_tf_4_3_anchored", "bc200_tf_5_3_anchored", "bc200_tf_6_3_anchored")):
        srow = t23_n200[4 + si]
        v.eq(f"tab26_n200:{sak}:acc", _floats(srow[3])[0], round(sc200[sak]["judge_acc_pct"], 1))
        v.eq(f"tab26_n200:{sak}:em", _floats(srow[4])[0], round(sc200[sak]["exact_match_pct"], 1))
        v.eq(f"tab26_n200:{sak}:lat", _floats(srow[7])[0], round(sc200[sak]["mean_llm_s"], 2))

    # 6. Table 25 extra speed claims: TF 4/3 & 4/2 (<=0.8% at L>=64K) and LB 3/2 v2 (<=2.2% all cells)
    def load_sse_map(stem: str) -> dict[tuple[int, int], float]:
        out: dict[tuple[int, int], float] = {}
        for suf in ("short", "long"):
            p = RES_DIR / f"vllm_sse_vl_{stem}_{suf}.json"
            if p.exists():
                for r in _load_json(p)["results"]:
                    out[(r["L"], r["B"])] = r["agg_decode_tok_s"]
        return out

    for a_stem, b_stem, min_l, lim in (
        ("vl_tf_4_3_anchored", "vl_lb_4_3_kvonly_12m", 65536, 0.8),
        ("vl_tf_4_2_anchored", "vl_lb_4_2_kvonly_12m", 65536, 0.8),
        ("vl_lb_3_2_v2_48m", "vl_orig_2_2", 0, 2.2),
    ):
        ma, mb = load_sse_map(a_stem), load_sse_map(b_stem)
        diffs = [abs(ma[k] - mb[k]) / mb[k] * 100.0 for k in set(ma) & set(mb) if k[0] >= min_l]
        v.check_true(f"tab25_extra:{a_stem}_vs_{b_stem}", max(diffs) <= lim, f"max diff {max(diffs):.2f}% > {lim}%")

    # 7. Table 28 caption/body extras: APC 78.82%/79.39%, B=4 64K 5t, 240K B=32, physical KV pools
    hero = _load_json(RES_DIR / "eval_systems_hero.json")["arms"]
    t28 = _extract_table_block(tex, "tab:mt_systems")
    for ak in ("vl_orig_4_4", "vl_lb_4_2_kv", "vl_lb_4_1"):
        m64 = next(r for r in hero[ak]["matrix_c_multiturn_apc"] if r["init_len"] == 65536 and r["batch"] == 1)
        m128 = next(r for r in hero[ak]["matrix_c_multiturn_apc"] if r["init_len"] == 131072 and r["batch"] == 1)
        v.eq(f"tab28_apc64:{ak}", round(m64["apc_hit_rate_pct"], 2), 78.82)
        v.eq(f"tab28_apc128:{ak}", round(m128["apc_hit_rate_pct"], 2), 79.39)
    b4_44 = next(r["mean_session_wall_s"] for r in hero["vl_orig_4_4"]["matrix_c_multiturn_apc"] if r["init_len"] == 65536 and r["batch"] == 4)
    b4_41 = next(r["mean_session_wall_s"] for r in hero["vl_lb_4_1"]["matrix_c_multiturn_apc"] if r["init_len"] == 65536 and r["batch"] == 4)
    b4_42 = next(r["mean_session_wall_s"] for r in hero["vl_lb_4_2_kv"]["matrix_c_multiturn_apc"] if r["init_len"] == 65536 and r["batch"] == 4)
    b4_43 = next(r["mean_session_wall_s"] for r in hero["vl_lb_4_3_kv"]["matrix_c_multiturn_apc"] if r["init_len"] == 65536 and r["batch"] == 4)
    v.check_true("tab28_b4_64k_vals", f"{b4_41:.2f} / {b4_42:.2f} / {b4_43:.2f}~s" in t28 and f"{b4_44:.2f}~s" in t28, "B=4 64K 5t mismatch")
    v.check_true("tab28_b4_64k_spd", f"${b4_44/b4_43:.2f}$--${b4_44/b4_41:.2f}\\times$" in t28, "B=4 64K 5t speedup mismatch")
    pools = [hero[ak]["vram"]["available_kv_gib"] for ak in ("vl_lb_4_3_kv", "vl_lb_4_2_kv", "vl_lb_4_2_onpolicy", "vl_lb_4_1")]
    pool_str = "/".join(f"${p:.1f}$" for p in pools) + "~GiB"
    v.check_true("tab28_kv_pool_order", pool_str in t28, f"Expected {pool_str!r} in Table 28 caption")
    c240_44 = next(r["agg_out_tok_s"] for r in hero["vl_orig_4_4"]["matrix_a_cold"] if r["prompt_len"] == 245760 and r["batch"] == 32)
    c240_ratios = [
        next(r["agg_out_tok_s"] for r in hero[ak]["matrix_a_cold"] if r["prompt_len"] == 245760 and r["batch"] == 32) / c240_44
        for ak in ("vl_lb_4_3_kv", "vl_lb_4_2_kv", "vl_lb_4_2_onpolicy", "vl_lb_4_1")
    ]
    v.check_true("tab28_240k_b32_range", min(c240_ratios) >= 0.975 and max(c240_ratios) <= 1.015, f"got {c240_ratios}")

    # 8. 2-fold split-half dark-memory CV (N=71 5-Bench & N=50 Pure-4)
    sys.path.insert(0, str(REPO_ROOT))
    from inkling.audit_dark_memory_and_geometry import BENCH_5, BENCH_PURE4, compute_dark_memory_cv

    ea4 = _load_json(RES_DIR / "eval_official_exact_avg4.json")
    dm5 = compute_dark_memory_cv(ea4, BENCH_5)
    dm4 = compute_dark_memory_cv(ea4, BENCH_PURE4)
    v.eq("dark_mem_n71", dm5["n_item_folds"], 71)
    v.eq("dark_mem_n50", dm4["n_item_folds"], 50)
    for tag, token in [
        ("dm5_o22", f"{dm5['heldout_acc_pct']['vl_native_2_2']:.1f}\\%"),
        ("dm5_o44", f"{dm5['heldout_acc_pct']['vl_native_4_4']:.1f}\\%"),
        ("dm5_kv22_rec", f"{dm5['gap_recovery_pct']['vl_kvonly_2_2_t4_12m']:.1f}\\%"),
        ("dm5_kv22_ns_rec", f"{dm5['gap_recovery_pct']['vl_kvonly_2_2_nosynth_12m']:.1f}\\%"),
        ("dm5_tftail_rec", f"{dm5['gap_recovery_pct']['vl_tf_4_2_tail']:.1f}\\%"),
        ("dm5_nosynth_rec", f"{dm5['gap_recovery_pct']['vl_lb_4_2_kvonly_nosynth_12m']:.1f}\\%"),
        ("dm5_tfanch_rec", f"{dm5['gap_recovery_pct']['vl_tf_4_2_anchored']:.1f}\\%"),
        ("dm5_proc_rec", f"{dm5['gap_recovery_pct']['vl_procrustes_4_2']:.1f}\\%"),
        ("dm5_cr_rec", f"{dm5['gap_recovery_pct']['vl_crossridge_4_2']:.1f}\\%"),
        ("dm5_lb42_acc", f"{dm5['heldout_acc_pct']['vl_lb_4_2_kvonly_12m']:.1f}\\%"),
        ("dm5_lb42_rec", f"{dm5['gap_recovery_pct']['vl_lb_4_2_kvonly_12m']:.1f}\\%"),
        ("dm4_lb42_rec", f"{dm4['gap_recovery_pct']['vl_lb_4_2_kvonly_12m']:.1f}\\%"),
        ("dm4_kv22_ns_rec", f"{dm4['gap_recovery_pct']['vl_kvonly_2_2_nosynth_12m']:.1f}\\%"),
        ("dm4_tfanch_rec", f"{dm4['gap_recovery_pct']['vl_tf_4_2_anchored']:.1f}\\%"),
        ("dm4_proc_rec", f"{dm4['gap_recovery_pct']['vl_procrustes_4_2']:.1f}\\%"),
    ]:
        v.check_true(f"dark_mem_tex:{tag}", token in tex, f"Expected {token!r} in main.tex")

    # 9. Matched-context Table 25 CoT wall-clock estimates (Appendix N)
    ex1 = {k: dict(val) if isinstance(val, dict) else val for k, val in _load_json(RES_DIR / "eval_official_exact.json").items()}
    vv1 = _load_json(RES_DIR / "eval_vllm_varloop.json")
    for bk in ("gpqa_diamond_high", "livecodebench_v6_high"):
        if bk in vv1.get("vl_native_1_1", {}):
            ex1["vl_native_1_1"][bk] = vv1["vl_native_1_1"][bk]
    b5_l1 = [("gpqa_diamond_high", 512), ("livecodebench_v6_high", 512), ("mrcr_8n_256k_512k", 262144), ("graphwalks_bfs_256k", 131072), ("longbench_v2_1m", 65536)]
    b5_lb = [("gpqa_diamond_high", 512, 16), ("livecodebench_v6_high", 512, 16), ("mrcr_8n_256k_512k", 262144, 2), ("graphwalks_bfs_256k", 131072, 4), ("longbench_v2_1m", 65536, 4)]
    sse_by_arm = {
        "vl_lb_3_1_24m": load_sse_map("vl_lb_3_1_24m"),
        "vl_lb_3_1_v2_48m": load_sse_map("vl_lb_3_1_24m"),
        "vl_distilled_1_1_24m": load_sse_map("vl_orig_1_1"),
        "vl_native_1_1": load_sse_map("vl_orig_1_1"),
        "vl_native_2_2": load_sse_map("vl_orig_2_2"),
    }
    cot_b1 = {a: sum(ex1[a][bk]["mean_gen_tok"] / sse_by_arm[a][(L, 1)] for bk, L in b5_l1) / 5.0 for a in sse_by_arm}
    cot_bat = {a: sum(ex1[a][bk]["mean_gen_tok"] / sse_by_arm[a][(L, B)] for bk, L, B in b5_lb) / 5.0 for a in sse_by_arm}
    v.check_true("cot_b1_line", f"{cot_b1['vl_lb_3_1_24m']:.1f}~s vs.\\ {cot_b1['vl_distilled_1_1_24m']:.1f}~s / {cot_b1['vl_native_1_1']:.1f}~s [3/1~v2: {cot_b1['vl_lb_3_1_v2_48m']:.1f}~s]" in tex, "Matched-L B=1 CoT wall-clock mismatch")
    v.check_true("cot_bat_line", f"{cot_bat['vl_lb_3_1_24m']:.1f}~s vs.\\ {cot_bat['vl_distilled_1_1_24m']:.1f}~s / {cot_bat['vl_native_1_1']:.1f}~s" in tex and f"({cot_bat['vl_lb_3_1_v2_48m']:.1f}~s)" in tex and f"Original~2/2 ({cot_bat['vl_native_2_2']:.1f}~s)" in tex, "Matched-L batched CoT wall-clock mismatch")

    # 10. Teaser (Fig. 1), Cost-per-solved (Fig. 19), tau2 token overhead (~11-12%), and provenance.json times/params
    fig1 = _extract_figure_block(tex, "fig:teaser")
    bc2 = _load_json(RES_DIR / "eval_browsecomp_plus_v2_avg2.json")["arms"]
    t2 = _load_json(RES_DIR / "eval_tau2_bench_qwen235b_avg4.json")["arms"]
    ag_acc = lambda k: 0.5 * (bc2[k]["avg2_judge_acc_pct"] + t2[k]["avg4_pass_all_pct"])
    ag_spd = lambda k: ((bc2["vl_orig_4_4_apc"]["mean_llm_s"] / bc2[k]["mean_llm_s"]) * (t2["vl_orig_4_4_apc"]["mean_llm_s"] / t2[k]["mean_llm_s"])) ** 0.5
    v.check_true("fig1_agents_43", f"{ag_acc('vl_lb_4_3_kv_policy_iex'):.1f}\\% vs.\\ {ag_acc('vl_orig_4_4_apc'):.1f}\\%, ${ag_spd('vl_lb_4_3_kv_policy_iex'):.2f}\\times$" in fig1, "Fig 1b 4/3 mismatch")
    v.check_true("fig1_agents_42", f"$+{ag_acc('vl_lb_4_2_kv_policy_iex') - ag_acc('vl_orig_2_2_apc'):.1f}$ (${ag_spd('vl_lb_4_2_kv_policy_iex'):.2f}\\times$)" in fig1, "Fig 1b 4/2 mismatch")
    v.check_true("fig1_agents_41", f"$+{ag_acc('vl_lb_4_1_v8_policy_iex') - ag_acc('vl_orig_1_1_apc'):.1f}$ (${ag_spd('vl_lb_4_1_v8_policy_iex'):.2f}\\times$)" in fig1, "Fig 1b 4/1 mismatch")

    fig19 = _extract_figure_block(tex, "fig:cost_per_solved")
    cps_bc = lambda k: bc2[k]["mean_llm_s"] / (bc2[k]["avg2_judge_acc_pct"] / 100.0)
    cps_t2 = lambda k: t2[k]["mean_llm_s"] / (t2[k]["avg4_pass_all_pct"] / 100.0)
    for tag, tok_s in [
        ("cps_bc_u", f"({round(cps_bc('vl_orig_1_1_apc'))} vs.\\ {round(cps_bc('vl_orig_2_2_apc'))}~s/solved)"),
        ("cps_bc_41", f"({round(cps_bc('vl_lb_4_1_v8_policy_iex'))} vs.\\ {round(cps_bc('vl_orig_4_4_apc'))}~s/solved)"),
        ("cps_bc_42", f"({round(cps_bc('vl_lb_4_2_kv_policy_iex'))}~s/solved)"),
        ("cps_t2_u", f"{cps_t2('vl_orig_1_1_apc'):.1f} vs.\\ {cps_t2('vl_orig_2_2_apc'):.1f}~s/solved"),
        ("cps_t2_42", f"{cps_t2('vl_lb_4_2_kv_policy_iex'):.1f}~s/solved"),
        ("cps_t2_44", f"{cps_t2('vl_orig_4_4_apc'):.1f}~s"),
        ("cps_t2_42lora", f"{cps_t2('vl_lb_4_2_onpolicy_iex'):.1f}~s/solved"),
        ("cps_t2_41", f"({cps_t2('vl_lb_4_1_v8_policy_iex'):.1f}~s"),
    ]:
        v.check_true(tag, tok_s in fig19, f"Expected {tok_s!r} in fig:cost_per_solved")
    tok_ratio_vs_22 = (t2["vl_lb_4_1_v8_policy_iex"]["mean_gen_tokens"] / t2["vl_orig_2_2_apc"]["mean_gen_tokens"] - 1.0) * 100.0
    tok_ratio_vs_42 = (t2["vl_lb_4_1_v8_policy_iex"]["mean_gen_tokens"] / t2["vl_lb_4_2_kv_policy_iex"]["mean_gen_tokens"] - 1.0) * 100.0
    v.check_true("tau2_n1_tok_overhead", 11.0 <= tok_ratio_vs_22 <= 12.5 and 11.0 <= tok_ratio_vs_42 <= 12.5,
                 f"got +{tok_ratio_vs_22:.1f}% vs 2/2, +{tok_ratio_vs_42:.1f}% vs 4/2")

    prov_runs = _load_json(RES_DIR / "provenance.json")["training_runs"]
    el_42 = prov_runs["vl_lb_4_2_lora64_t4_12m"]["result.json"]["elapsed_sec"]
    el_43 = prov_runs["vl_lb_4_3_onpolicy_12m"]["result.json"]["elapsed_sec"]
    el_d22 = prov_runs["vl_distilled_2_2_t4_12m"]["result.json"]["elapsed_sec"]
    el_d11 = prov_runs["vl_distilled_1_1_24m"]["result.json"]["elapsed_sec"]
    v.check_true("prov_train_12m_times", f"{el_42/3600:.2f}~h" in tex and f"{el_43/3600:.2f}~h" in tex and f"{el_d22/3600:.2f}~h" in tex and f"${el_d22/el_42:.2f}\\times$" in tex, "Logged 12M training times mismatch")
    v.check_true("prov_train_d11_min", f"{el_d11/60:.1f}m train" in tex, "Logged Distilled 1/1 training minutes mismatch")
    for rk, expected_m in (("vl_distilled_2_2_t4_12m", 46.9), ("vl_distilled_1_1_24m", 43.7), ("vl_lb_4_2_lora64_t4_12m", 40.6), ("vl_lb_4_2_onpolicy_24m", 66.8), ("distilled_2_2_v3", 47.4)):
        tp = prov_runs[rk]["setup.json"]["trainable_parameters"] / 1e6
        v.eq(f"prov_params:{rk}", round(tp, 1), expected_m)


def verify_table5_mechanism(tex: str, v: Verifier) -> None:
    """Verify every numeric cell in Main-Body Table 5 (tab:mechanism_ablation, 6 cols) against live JSONs."""
    t5_rows = [r for r in _parse_rows(_extract_table_block(tex, "tab:mechanism_ablation")) if not r[0].startswith("Variant")]
    ouro_full = _load_json(REPO_ROOT / "ouro" / "results" / "paper_numbers.json")
    ouro_nums = ouro_full["main_table"]
    ruler_row = next(r for r in ouro_nums if r["bench"] == "RULER-16K")
    r80_a41 = ouro_full["lora80"]["a41"]
    ea4 = _load_json(RES_DIR / "eval_official_exact_avg4.json")
    ex1 = _load_json(RES_DIR / "eval_official_exact.json")

    b5 = ["gpqa_diamond_high", "livecodebench_v6_high", "mrcr_8n_256k_512k", "graphwalks_bfs_256k", "longbench_v2_1m"]
    b3 = ["mrcr_8n_256k_512k", "graphwalks_bfs_256k", "longbench_v2_1m"]

    def avg_b(src: dict, arm: str, keys: list[str]) -> float:
        return sum(pct(src[arm][k]["score"]) for k in keys) / len(keys)

    # Row order matches the 3 panels in tab:mechanism_ablation: Ouro (7 incl. param-matched r80), Mini (3), VarLoop (5) = 15 rows
    ouro_cols = [
        "native 1/1",
        "distilled r80 1/1",
        "training-free 4/1",
        "aligned LoRA-only 4/1",
        "__lora80_a41__",
        "fixed-4 LoRA 4/1",
        "aligned adapter 4/1",
    ]
    ink_specs = [
        (ex1, "mini_tf_3_2_anchored", b5, b3),
        (ea4, "mini_distilled_2_2_v3", b5, b3),
        (ea4, "mini_lb_3_2_24m", b5, b3),
        (ea4, "vl_native_2_2", b5, ["mrcr_8n_256k_512k"]),
        (ea4, "vl_kvonly_2_2_t4_12m", b5, ["mrcr_8n_256k_512k"]),
        (ea4, "vl_tf_4_2_anchored", b5, ["mrcr_8n_256k_512k"]),
        (ea4, "vl_tf_4_2_tail", b5, ["mrcr_8n_256k_512k"]),
        (ea4, "vl_lb_4_2_kvonly_12m", b5, ["mrcr_8n_256k_512k"]),
    ]
    v.eq("tab5_row_count", len(t5_rows), len(ouro_cols) + len(ink_specs))
    for row, col in zip(t5_rows[:len(ouro_cols)], ouro_cols):
        if col == "__lora80_a41__":
            exp_avg = r80_a41["avg"]["LoRA r80, maps frozen"]
            exp_rlr = r80_a41["ruler"]["LoRA r80, maps frozen"]
        else:
            exp_avg = sum(r[col] for r in ouro_nums) / len(ouro_nums)
            exp_rlr = ruler_row[col]
        v.eq(f"tab5:{col}:avg", _floats(row[4])[0], r_hu(exp_avg, 1))
        v.eq(f"tab5:{col}:ruler", _floats(row[5])[0], r_hu(exp_rlr, 1))
    for row, (src, ak, k_all, k_long) in zip(t5_rows[len(ouro_cols):], ink_specs):
        v.eq(f"tab5:{ak}:overall", _floats(row[4])[0], r_hu(avg_b(src, ak, k_all), 1))
        v.eq(f"tab5:{ak}:longctx", _floats(row[5])[0], r_hu(avg_b(src, ak, k_long), 1))


def verify_swebench_per_item_csvs(swe: dict[str, Any], v: Verifier) -> None:
    """Independently recompute Full-500, Blind-450, 3-Seed, 5-Bucket, Common-239, Holm-16, and CIs from 4,500 CSV rows."""
    import csv
    from math import comb
    from statistics import mean, stdev
    import numpy as np

    swe_dir = RES_DIR / "swebench"
    base_csv = swe_dir / "swebench_per_item_baselines.csv"
    lb_csv = swe_dir / "swebench_per_item_loopbridge.csv"
    dev50_path = swe_dir / "dev50_ids.json"
    holm_path = swe_dir / "holm16_mcnemar.csv"
    for p in (base_csv, lb_csv, dev50_path, holm_path):
        v.check_true(f"swe_csv_exists:{p.name}", p.exists(), f"Missing {p}")
    if not all(p.exists() for p in (base_csv, lb_csv, dev50_path, holm_path)):
        return

    dev50 = set(json.loads(dev50_path.read_text(encoding="utf-8"))["instance_ids"])
    v.eq("swe_csv:dev50_n", len(dev50), 50)
    by_arm: dict[str, dict[str, dict[str, Any]]] = {}
    for p in (base_csv, lb_csv):
        with p.open("r", encoding="utf-8", newline="") as fh:
            for row in csv.DictReader(fh):
                by_arm.setdefault(row["arm"], {})[row["instance_id"]] = {
                    "in_dev50": row["in_dev50"].lower() == "true",
                    "resolved": int(row["resolved"]),
                    "status": row["status"],
                    "steps": int(row["steps"]),
                    "output_tokens": int(row["output_tokens"]),
                    "max_prompt_tokens": int(row["max_prompt_tokens"]),
                    "llm_seconds": float(row["llm_seconds"]),
                }
    csv_to_json_arm = {
        "orig_4_4": "orig_4_4",
        "orig_3_3": "orig_3_3",
        "orig_2_2": "orig_2_2",
        "orig_1_1": "orig_1_1",
        "distilled_1_1_35m": "distilled_1_1_35m",
        "lb_4_1_stage1": "lb_4_1_v8",
        "lb_4_1_stage2_s42": "lb_4_1_agent_v10_s42",
    }
    all_arms = list(csv_to_json_arm.keys()) + ["lb_4_1_stage2_s43", "lb_4_1_stage2_s44"]
    for a in all_arms:
        v.eq(f"swe_csv:rows:{a}", len(by_arm.get(a, {})), 500)
    all_ids = sorted(by_arm["orig_4_4"].keys())
    blind_ids = sorted(set(all_ids) - dev50)
    v.eq("swe_csv:blind_n", len(blind_ids), 450)

    # Full-500 & Blind-450 arm-by-arm exact recomputation vs eval_swebench_verified.json
    for split, ids in (("full500", all_ids), ("blind450", blind_ids)):
        for ca, ja in csv_to_json_arm.items():
            rows = [by_arm[ca][k] for k in ids]
            res = sum(r["resolved"] for r in rows)
            res_pct = 100.0 * res / len(rows)
            m_llm = mean(r["llm_seconds"] for r in rows)
            cps = m_llm / (res / len(rows))
            m_stp = mean(r["steps"] for r in rows)
            exp = swe[split]["arms"][ja]
            v.eq(f"swe_csv:{split}:{ca}:cnt", res, exp["resolved_count"])
            v.eq(f"swe_csv:{split}:{ca}:pct", round(res_pct, 2), exp["resolved_pct"])
            v.eq(f"swe_csv:{split}:{ca}:llm", round(m_llm, 2), exp["mean_llm_s"])
            v.eq(f"swe_csv:{split}:{ca}:cps", round(cps, 2), exp["cost_per_solved_s"], tol=0.02)
            v.eq(f"swe_csv:{split}:{ca}:stp", round(m_stp, 1), exp["mean_steps"], tol=0.11)

    # 3-Seed Stage-2 exact recomputation
    s3_arms = ("lb_4_1_stage2_s42", "lb_4_1_stage2_s43", "lb_4_1_stage2_s44")
    for split, ids in (("full500", all_ids), ("blind450", blind_ids)):
        res_s = [100.0 * sum(by_arm[a][k]["resolved"] for k in ids) / len(ids) for a in s3_arms]
        llm_s = [mean(by_arm[a][k]["llm_seconds"] for k in ids) for a in s3_arms]
        cps_s = [l / (r / 100.0) for l, r in zip(llm_s, res_s)]
        exp = swe[split]["arms"]["lb_4_1_agent_v10_3seed"]
        v.eq(f"swe_csv:{split}:3seed:res", round(mean(res_s), 2), exp["resolved_pct"])
        v.eq(f"swe_csv:{split}:3seed:res_sd", round(stdev(res_s), 2), exp["resolved_sd"])
        v.eq(f"swe_csv:{split}:3seed:llm", round(mean(llm_s), 2), exp["mean_llm_s"])
        v.eq(f"swe_csv:{split}:3seed:llm_sd", round(stdev(llm_s), 2), exp["mean_llm_sd"])
        v.eq(f"swe_csv:{split}:3seed:cps", round(mean(cps_s), 2), exp["cost_per_solved_s"], tol=0.02)
        v.eq(f"swe_csv:{split}:3seed:cps_sd", round(stdev(cps_s), 2), exp["cost_per_solved_sd"], tol=0.02)

    # 5 reference-4/4 prompt-length buckets (binary KiB thresholds)
    bkt_defs = [
        ("lt32k", 0, 32768),
        ("32_64k", 32768, 65536),
        ("64_128k", 65536, 131072),
        ("lt128k", 0, 131072),
        ("ge128k", 131072, 10**9),
    ]
    for bk, lo, hi in bkt_defs:
        bids = [k for k in all_ids if lo <= by_arm["orig_4_4"][k]["max_prompt_tokens"] < hi]
        v.eq(f"swe_csv:bkt_n:{bk}", len(bids), swe["exogenous_buckets"]["n_by_bucket"][bk])
        for ca, ja in csv_to_json_arm.items():
            pct = round(100.0 * sum(by_arm[ca][k]["resolved"] for k in bids) / len(bids), 2)
            v.eq(f"swe_csv:bkt:{bk}:{ca}", pct, swe["exogenous_buckets"]["arms"][ja][bk])
        s3_b = [100.0 * sum(by_arm[a][k]["resolved"] for k in bids) / len(bids) for a in s3_arms]
        v.eq(f"swe_csv:bkt:{bk}:3seed", round(mean(s3_b), 2), swe["exogenous_buckets"]["arms"]["lb_4_1_agent_v10_3seed"][bk])
        v.eq(f"swe_csv:bkt:{bk}:3seed_sd", round(stdev(s3_b), 2), swe["exogenous_buckets"]["arms"]["lb_4_1_agent_v10_3seed"][f"{bk}_sd"])

    # Common-239 intersection
    common_ids = sorted(
        set.intersection(*[{k for k in all_ids if by_arm[ca][k]["resolved"] == 1} for ca in csv_to_json_arm])
    )
    v.eq("swe_csv:common239_n", len(common_ids), 239)
    for ca, ja in csv_to_json_arm.items():
        rows = [by_arm[ca][k] for k in common_ids]
        exp = swe["common_239"]["arms"][ja]
        v.eq(f"swe_csv:c239:{ca}:tok", round(mean(r["output_tokens"] for r in rows)), exp["gen_tok"], tol=1.0)
        v.eq(f"swe_csv:c239:{ca}:stp", round(mean(r["steps"] for r in rows), 1), exp["steps"], tol=0.11)
        tps = sum(r["output_tokens"] for r in rows) / sum(r["llm_seconds"] for r in rows)
        v.eq(f"swe_csv:c239:{ca}:tps", round(tps, 1), exp["tps"], tol=0.11)
        v.eq(f"swe_csv:c239:{ca}:llm", round(mean(r["llm_seconds"] for r in rows), 2), exp["llm_s"])

    # 16-test Holm-Bonferroni exact two-sided McNemar verification vs holm16_mcnemar.csv
    pairs16 = [
        ("orig_4_4", "distilled_1_1_35m"),
        ("orig_3_3", "distilled_1_1_35m"),
        ("orig_2_2", "distilled_1_1_35m"),
        ("distilled_1_1_35m", "orig_1_1"),
        ("lb_4_1_stage1", "distilled_1_1_35m"),
        ("lb_4_1_stage2_s42", "distilled_1_1_35m"),
        ("lb_4_1_stage2_s43", "distilled_1_1_35m"),
        ("lb_4_1_stage2_s44", "distilled_1_1_35m"),
    ]
    holm_calc = []
    for split, ids in (("full500", all_ids), ("blind450", blind_ids)):
        for a, b in pairs16:
            n10 = sum(1 for k in ids if by_arm[a][k]["resolved"] == 1 and by_arm[b][k]["resolved"] == 0)
            n01 = sum(1 for k in ids if by_arm[a][k]["resolved"] == 0 and by_arm[b][k]["resolved"] == 1)
            m = n10 + n01
            kk = min(n10, n01)
            p = 1.0 if m == 0 else min(1.0, 2.0 * sum(comb(m, i) for i in range(kk + 1)) / (2 ** m))
            holm_calc.append({"split": split, "arm_a": a, "arm_b": b, "b_n10": n10, "c_n01": n01, "p": p})
    order = sorted(range(len(holm_calc)), key=lambda i: holm_calc[i]["p"])
    rmax = 0.0
    for rnk, idx in enumerate(order):
        rmax = max(rmax, min(1.0, holm_calc[idx]["p"] * (len(holm_calc) - rnk)))
        holm_calc[idx]["p_adj"] = rmax
    holm_rows = list(csv.DictReader(holm_path.open("r", encoding="utf-8")))
    v.eq("swe_csv:holm16_rows", len(holm_rows), 16)
    for hr, hc in zip(holm_rows, holm_calc):
        v.eq(f"swe_csv:holm:{hr['split']}:{hr['arm_a']}:b", int(hr["b_n10"]), hc["b_n10"])
        v.eq(f"swe_csv:holm:{hr['split']}:{hr['arm_a']}:c", int(hr["c_n01"]), hc["c_n01"])
        v.eq(f"swe_csv:holm:{hr['split']}:{hr['arm_a']}:p", float(hr["mcnemar_p"]), hc["p"], tol=1e-8)
        v.eq(f"swe_csv:holm:{hr['split']}:{hr['arm_a']}:padj", float(hr["p_adj_holm16"]), hc["p_adj"], tol=1e-7)
    v.eq("swe_csv:holm16_max_padj", round(max(h["p_adj"] for h in holm_calc) * 1e3, 2), 4.65)

    # 3-seed paired bootstrap 95% CIs (5,000 resamples, seed 0) + uniform 10 offline/parser 0/9 tasks + s43 sandbox error
    s3 = np.mean([[by_arm[a][k]["resolved"] for k in all_ids] for a in s3_arms], axis=0)
    for tag, ref_arm, exp_mean, exp_lo, exp_hi in [
        ("3seed_vs_33", "orig_3_3", -2.53, -4.73, -0.33),
        ("3seed_vs_22", "orig_2_2", 1.67, -0.54, 4.00),
        ("3seed_vs_dist11", "distilled_1_1_35m", 8.27, 5.13, 11.27),
    ]:
        ref = np.array([by_arm[ref_arm][k]["resolved"] for k in all_ids], dtype=float)
        arr = (s3 - ref) * 100.0
        idx = np.random.default_rng(0).integers(0, len(all_ids), size=(5000, len(all_ids)))
        boots = arr[idx].mean(axis=1)
        v.eq(f"swe_csv:boot:{tag}:mean", round(float(arr.mean()), 2), exp_mean)
        v.eq(f"swe_csv:boot:{tag}:lo", round(float(np.percentile(boots, 2.5)), 2), exp_lo)
        v.eq(f"swe_csv:boot:{tag}:hi", round(float(np.percentile(boots, 97.5)), 2), exp_hi)

    offline_10 = (
        "psf__requests-1724", "psf__requests-1766", "psf__requests-1921", "psf__requests-2317",
        "sphinx-doc__sphinx-7985", "sphinx-doc__sphinx-8269", "sphinx-doc__sphinx-8475", "sphinx-doc__sphinx-10435",
        "matplotlib__matplotlib-20488", "astropy__astropy-7606",
    )
    for iid in offline_10:
        v.eq(f"swe_csv:zero9:{iid}", sum(by_arm[a][iid]["resolved"] for a in all_arms), 0)
    v.check_true(
        "swe_csv:s43_sandbox_err",
        by_arm["lb_4_1_stage2_s43"]["psf__requests-2317"]["status"] == "sandbox_error",
        "Expected sandbox_error on lb_4_1_stage2_s43 psf__requests-2317",
    )


def verify_swebench_tables_and_claims(tex: str, v: Verifier) -> None:
    """Verify every numeric cell across SWE-bench Verified Tables (tab:swe_main, tab:swe_buckets_common, tab:swe_full, tab:swe_buckets_full, tab:swe_ablations)."""
    swe = _load_json(RES_DIR / "eval_swebench_verified.json")
    verify_swebench_per_item_csvs(swe, v)

    arm_order = [
        "orig_4_4", "orig_3_3", "orig_2_2", "orig_1_1",
        "distilled_1_1_35m", "lb_4_1_v8", "lb_4_1_agent_v10_s42", "lb_4_1_agent_v10_3seed",
    ]
    main_7_order = [
        "orig_4_4", "orig_3_3", "orig_2_2", "orig_1_1",
        "distilled_1_1_35m", "lb_4_1_v8", "lb_4_1_agent_v10_3seed",
    ]

    # 1a. Main-Body Table 1 tab:swe_main (7 rows x 7 cols, 1-decimal summary)
    t_main_compact = _parse_rows(_extract_table_block(tex, "tab:swe_main"))
    mc_rows = [r for r in t_main_compact if not r[0].startswith("Method") and r[0] != ""]
    v.eq("swe_main_compact_row_count", len(mc_rows), 7)
    for row, ak in zip(mc_rows, main_7_order):
        ef = swe["full500"]["arms"][ak]
        eb = swe["blind450"]["arms"][ak]
        tag = f"swe_main_compact:{ak}"
        f_nums = _floats(row[1])
        v.eq(f"{tag}:f500", f_nums[0], r_hu(ef["resolved_pct"], 1))
        if "resolved_sd" in ef:
            v.eq(f"{tag}:f500_sd", f_nums[1], r_hu(ef["resolved_sd"], 1))
        b_nums = _floats(row[2])
        v.eq(f"{tag}:b450", b_nums[0], r_hu(eb["resolved_pct"], 1))
        if "resolved_sd" in eb:
            v.eq(f"{tag}:b450_sd", b_nums[1], r_hu(eb["resolved_sd"], 1))
        lat_nums = _floats(row[3])
        v.eq(f"{tag}:lat", lat_nums[0], r_hu(ef["mean_llm_s"], 1))
        if "mean_llm_sd" in ef:
            v.eq(f"{tag}:lat_sd", lat_nums[1], r_hu(ef["mean_llm_sd"], 1))
        v.eq(f"{tag}:spd44", _floats(row[4])[0], ef["spd_vs_44"])
        cps_nums = _floats(row[5])
        v.eq(f"{tag}:cps", cps_nums[0], r_hu(ef["cost_per_solved_s"], 1))
        if len(cps_nums) > 1:
            v.eq(f"{tag}:dcps44", cps_nums[1], round(ef["delta_cost_vs_44_pct"]))
        v.eq(f"{tag}:steps", _floats(row[6])[0], ef["mean_steps"])

    # 1b. Appendix P Table tab:swe_full (8 Full-500 rows + 8 Blind-450 rows = 16 data rows, 9 cols; TML card in caption)
    t_main_blk = _extract_table_block(tex, "tab:swe_full")
    t_main = _parse_rows(t_main_blk)
    data_rows = [r for r in t_main if not r[0].startswith("Arm") and r[0] != ""]
    v.eq("swe_full_row_count", len(data_rows), 16)
    for ak in ("orig_4_4", "orig_3_3", "orig_2_2", "orig_1_1"):
        tc = swe["full500"]["arms"][ak]["tml_card_pct"]
        v.check_true(f"swe_full:tml_card_cap:{ak}", f"{tc:.1f}\\%" in t_main_blk, f"Missing TML card {tc:.1f}% in Table 29 caption")
    for panel_key, offset in (("full500", 0), ("blind450", 8)):
        arms = swe[panel_key]["arms"]
        for i, ak in enumerate(arm_order):
            row = data_rows[offset + i]
            exp = arms[ak]
            tag = f"swe_full:{panel_key}:{ak}"
            res_nums = _floats(row[1])
            v.eq(f"{tag}:resolved", res_nums[0], exp["resolved_pct"])
            if "resolved_sd" in exp:
                v.eq(f"{tag}:resolved_sd", res_nums[1], exp["resolved_sd"])
            else:
                v.eq(f"{tag}:resolved_count", res_nums[1], exp["resolved_count"])
            if "delta_vs_dist11_pp" in exp:
                dnums = _floats(row[2])
                v.eq(f"{tag}:delta", dnums[0], exp["delta_vs_dist11_pp"])
                v.eq(f"{tag}:ci_lo", dnums[1], exp["delta_vs_dist11_ci"][0])
                v.eq(f"{tag}:ci_hi", dnums[2], exp["delta_vs_dist11_ci"][1])
            # Verify McNemar p column (row[3])
            p_cell = row[3]
            if "mcnemar_p_vs_dist11" in exp:
                p_nums = _floats(p_cell)
                p_val = p_nums[0] * (10.0 ** p_nums[2]) if len(p_nums) >= 3 else p_nums[0]
                v.eq(f"{tag}:mcnemar_p", p_val, exp["mcnemar_p_vs_dist11"], tol=exp["mcnemar_p_vs_dist11"] * 0.02)
            elif "mcnemar_p_max_vs_dist11" in exp:
                p_nums = _floats(p_cell)
                p_val = p_nums[0] * (10.0 ** p_nums[2]) if len(p_nums) >= 3 else p_nums[0]
                v.eq(f"{tag}:mcnemar_p_max", p_val, exp["mcnemar_p_max_vs_dist11"], tol=exp["mcnemar_p_max_vs_dist11"] * 0.02)
            lat_nums = _floats(row[4])
            v.eq(f"{tag}:llm_s", lat_nums[0], exp["mean_llm_s"])
            if "mean_llm_sd" in exp:
                v.eq(f"{tag}:llm_sd", lat_nums[1], exp["mean_llm_sd"])
            spd_nums = _floats(row[5])
            v.eq(f"{tag}:spd44", spd_nums[0], exp["spd_vs_44"])
            v.eq(f"{tag}:spd33", spd_nums[1], exp["spd_vs_33"])
            cps_nums = _floats(row[6])
            v.eq(f"{tag}:cps", cps_nums[0], exp["cost_per_solved_s"])
            if "cost_per_solved_sd" in exp:
                v.eq(f"{tag}:cps_sd", cps_nums[1], exp["cost_per_solved_sd"])
                v.eq(f"{tag}:dcps44", cps_nums[2], exp["delta_cost_vs_44_pct"])
            else:
                v.eq(f"{tag}:dcps44", cps_nums[1], exp["delta_cost_vs_44_pct"])
            if panel_key == "full500":
                v.eq(f"{tag}:apc", _floats(row[7])[0], exp["apc_pct"])
            else:
                v.check_true(f"{tag}:apc_blank", row[7] in ("--", "---"), f"Blind-450 APC must be blank, got {row[7]!r}")
            st_nums = _floats(row[8])
            v.eq(f"{tag}:steps", st_nums[0], exp["mean_steps"])
            v.eq(f"{tag}:empty", st_nums[1], exp["empty_pct"])

    # 2a. Main-Body Table 2 tab:swe_buckets_common (7 rows x 7 cols, 1-decimal summary)
    t_bkt_c = _parse_rows(_extract_table_block(tex, "tab:swe_buckets_common"))
    bkt_c_rows = [r for r in t_bkt_c if not r[0].startswith("Method") and r[0] != ""]
    v.eq("swe_bkt_compact_row_count", len(bkt_c_rows), 7)
    b_arms = swe["exogenous_buckets"]["arms"]
    c_arms = swe["common_239"]["arms"]
    n_lt128 = swe["exogenous_buckets"]["n_by_bucket"]["lt128k"]
    n_ge128 = swe["exogenous_buckets"]["n_by_bucket"]["ge128k"]
    for row, ak in zip(bkt_c_rows, main_7_order):
        eb = b_arms[ak]
        lt_nums = _floats(row[1])
        lt_exact = eb["lt128k"] if "lt128k_sd" in eb else 100.0 * round(eb["lt128k"] / 100.0 * n_lt128) / n_lt128
        v.eq(f"swe_bkt_c:{ak}:lt128k", lt_nums[0], r_hu(lt_exact, 1))
        if "lt128k_sd" in eb:
            v.eq(f"swe_bkt_c:{ak}:lt128k_sd", lt_nums[1], r_hu(eb["lt128k_sd"], 1))
        ge_nums = _floats(row[2])
        ge_exact = eb["ge128k"] if "ge128k_sd" in eb else 100.0 * round(eb["ge128k"] / 100.0 * n_ge128) / n_ge128
        v.eq(f"swe_bkt_c:{ak}:ge128k", ge_nums[0], r_hu(ge_exact, 1))
        if "ge128k_sd" in eb:
            v.eq(f"swe_bkt_c:{ak}:ge128k_sd", ge_nums[1], r_hu(eb["ge128k_sd"], 1))
        c_key = "lb_4_1_agent_v10_s42" if ak == "lb_4_1_agent_v10_3seed" else ak
        ec = c_arms[c_key]
        v.eq(f"swe_c239_c:{ak}:gen_tok", _floats(row[3].replace(",", ""))[0], ec["gen_tok"])
        v.eq(f"swe_c239_c:{ak}:steps", _floats(row[4])[0], ec["steps"])
        v.eq(f"swe_c239_c:{ak}:tps", _floats(row[5])[0], ec["tps"])
        v.eq(f"swe_c239_c:{ak}:llm_s", _floats(row[6])[0], r_hu(ec["llm_s"], 1))

    # 2b. Appendix P Table tab:swe_buckets_full (8 rows x 10 cols, full 2-decimal audit)
    t_bkt = _parse_rows(_extract_table_block(tex, "tab:swe_buckets_full"))
    bkt_rows = [r for r in t_bkt if not r[0].startswith("Arm") and not r[0].startswith("(") and r[0] != ""]
    v.eq("swe_bkt_full_row_count", len(bkt_rows), 8)
    b_keys = ("lt32k", "32_64k", "64_128k", "lt128k", "ge128k")
    for i, ak in enumerate(arm_order):
        row = bkt_rows[i]
        eb = b_arms[ak]
        for bi, bk in enumerate(b_keys):
            nums = _floats(row[1 + bi])
            v.eq(f"swe_bkt:{ak}:{bk}", nums[0], eb[bk])
            if f"{bk}_sd" in eb:
                v.eq(f"swe_bkt:{ak}:{bk}_sd", nums[1], eb[f"{bk}_sd"])
        if ak in c_arms:
            ec = c_arms[ak]
            v.eq(f"swe_c239:{ak}:gen_tok", float(row[6].replace(",", "")), ec["gen_tok"])
            v.eq(f"swe_c239:{ak}:steps", _floats(row[7])[0], ec["steps"])
            v.eq(f"swe_c239:{ak}:tps", _floats(row[8])[0], ec["tps"])
            v.eq(f"swe_c239:{ak}:llm_s", _floats(row[9])[0], ec["llm_s"])

    # 3. Table tab:swe_ablations (12 pilot50 rows + 1 short-budget row = 13 rows)
    t_abl = _parse_rows(_extract_table_block(tex, "tab:swe_ablations"))
    abl_rows = [r for r in t_abl if not r[0].startswith("Ablation")]
    p50 = swe["ablations_pilot50_and_short"]["pilot50"]
    p50_order = [
        "orig_4_4_minimal", "orig_2_2_minimal", "orig_1_1_minimal",
        "lb_4_2_r0", "lb_4_2_vonly_lora_32m", "lb_4_1_v8_unfixed", "lb_4_1_v8_fixed",
        "lb_4_1_offpolicy_v9_20m", "lb_4_1_agent_v10", "lb_4_1_adapt_64k",
        "orig_4_4_miniswe", "orig_2_2_miniswe",
    ]
    v.eq("swe_abl_row_count", len(abl_rows), len(p50_order) + 1)
    for i, ak in enumerate(p50_order):
        row = abl_rows[i]
        ep = p50[ak]
        if ep["resolved_pct"] is not None:
            v.eq(f"swe_abl:{ak}:res", _floats(row[2])[0], ep["resolved_pct"])
            v.eq(f"swe_abl:{ak}:cnt", _floats(row[2])[1], ep["count"])
        v.eq(f"swe_abl:{ak}:llm_s", _floats(row[3])[0], ep["mean_llm_s"])
    s60 = swe["ablations_pilot50_and_short"]["short_budget_s60_full500"]
    s60_nums = _floats(abl_rows[-1][2])
    v.eq("swe_abl:s60:44", s60_nums[0], s60["orig_4_4"])
    v.eq("swe_abl:s60:22", s60_nums[1], s60["orig_2_2"])
    v.eq("swe_abl:s60:11", s60_nums[2], s60["orig_1_1"])
    v.eq("swe_abl:s60:v8", s60_nums[3], s60["lb_4_1_v8"])

    # 4. Guard key SWE-bench headline prose claims across Abstract, Intro, Sec 3.3, Sec 5.2, Conclusion, App P
    f_v10 = swe["full500"]["arms"]["lb_4_1_agent_v10_3seed"]
    f_33 = swe["full500"]["arms"]["orig_3_3"]
    neg = swe["falsified_and_probes"]
    for tag, needle in [
        ("swe_prose:ret_pct", f"{f_v10['retention_vs_33_pct']:.1f}"),
        ("swe_prose:res_v10", f"{f_v10['resolved_pct']:.2f}"),
        ("swe_prose:res_33", f"{f_33['resolved_pct']:.2f}"),
        ("swe_prose:delta_dist", f"+{f_v10['delta_vs_dist11_pp']:.2f}"),
        ("swe_prose:spd_dist", f"{f_v10['spd_vs_dist11']:.2f}"),
        ("swe_prose:spd_33", f"{f_v10['spd_vs_33']:.2f}"),
        ("swe_prose:dcps_33", f"{abs(f_v10['delta_cost_vs_33_pct']):.1f}"),
        ("swe_prose:dcps_44", f"{abs(f_v10['delta_cost_vs_44_pct']):.1f}"),
        ("swe_prose:piecewise_pct", f"{swe['protocol']['piecewise_affected_pct']:.1f}"),
        ("swe_prose:oracle_p2", f"{neg['oracle_pass_at_2_pct']:.2f}"),
        ("swe_prose:oracle_p3", f"{neg['oracle_pass_at_3_pct']:.2f}"),
        ("swe_prose:bok2", f"{neg['best_of_2_text_pct']:.2f}"),
        ("swe_prose:bok3", f"{neg['best_of_3_text_pct']:.2f}"),
        ("swe_prose:spec_lo", f"{neg['self_spec_pure_1pass_accept_pct'][0]:.1f}"),
        ("swe_prose:spec_hi", f"{neg['self_spec_pure_1pass_accept_pct'][1]:.1f}"),
        ("swe_prose:no_kib_tokens", None),
    ]:
        if needle is None:
            v.check_true(tag, "128\\,\\text{KiB}" not in tex and "128 KiB" not in tex, "KiB unit used for token count")
        else:
            v.check_true(tag, needle in tex, f"Expected {needle!r} in main.tex")
    v.check_true("swe_prose:fkl_v10", f"{swe['training']['stage2_agent_v10']['final_forward_kl']:.4f}" in tex, "Missing LB Forward-KL")
    v.check_true("swe_prose:fkl_d11", f"{swe['training']['distilled_1_1_35m']['final_forward_kl']:.4f}" in tex, "Missing Distilled Forward-KL")
    v.check_true("swe_prose:no_training_free_42", "training-free LB~4/2" not in tex, "Trained LB 4/2 r=0 mislabeled training-free")


def verify_longbench_v2_overlap(v: Verifier) -> None:
    """Recompute 13-word and contiguous 20-token-ID overlap splits and paired bootstrap CIs from longbench_v2_overlap_audit.json."""
    from collections import defaultdict
    import random
    import numpy as np

    audit_path = RES_DIR / "longbench_v2_overlap_audit.json"
    v.check_true("lbv2_audit_exists", audit_path.exists(), f"Missing {audit_path}")
    if not audit_path.exists():
        return
    audit = _load_json(audit_path)
    ea4 = _load_json(RES_DIR / "eval_official_exact_avg4.json")
    ea1 = _load_json(RES_DIR / "eval_official_exact.json")
    tp1 = _load_json(RES_DIR / "eval_official_align_topp1.json")["arms"]
    ov196 = set(audit["overlapped_ids_196"])
    cl307 = set(audit["clean_ids_307"])
    all_ids = {r["id"].split("#")[0] for r in ea4["vl_lb_4_2_kvonly_12m"]["longbench_v2_1m"]["items"]}
    v.eq("lbv2_audit:ov_n", len(ov196), 196)
    v.eq("lbv2_audit:clean_n", len(cl307), 307)
    v.check_true("lbv2_audit:partition_503", len(ov196 & cl307) == 0 and (ov196 | cl307) == all_ids, "LBv2 196/307 partition mismatch")
    v.check_true("lbv2_audit:q_overlap_excluded", set(audit["matching_rule"]["question_overlap_ids"]).issubset(ov196), "Question overlap not in ov196")

    def by_item_bench(src: dict, arm: str, bench: str = "longbench_v2_1m") -> dict[str, float]:
        m: dict[str, list[float]] = defaultdict(list)
        for r in src[arm][bench]["items"]:
            m[r["id"].split("#")[0]].append(float(r["score"]))
        return {k: sum(vs) / len(vs) for k, vs in m.items()}

    m22 = by_item_bench(ea4, "vl_native_2_2")
    for tag, arm, ids, exp_m, exp_lo, exp_hi, exp_p in [
        ("lb42_clean307", "vl_lb_4_2_kvonly_12m", sorted(cl307), 3.34, 0.98, 5.78, 0.0052),
        ("lb42_ov196", "vl_lb_4_2_kvonly_12m", sorted(ov196), -0.13, -2.81, 2.55, None),
        ("nosynth42_clean307", "vl_lb_4_2_kvonly_nosynth_12m", sorted(cl307), 3.99, 1.63, 6.35, None),
    ]:
        ma = by_item_bench(ea4, arm)
        diffs = np.array([(ma[i] - m22[i]) * 100.0 for i in ids], dtype=float)
        idx = np.random.default_rng(0).integers(0, len(ids), size=(5000, len(ids)))
        boots = diffs[idx].mean(axis=1)
        lo, hi = np.percentile(boots, [2.5, 97.5])
        v.eq(f"lbv2_audit:{tag}:mean", round(float(diffs.mean()), 2), exp_m)
        v.eq(f"lbv2_audit:{tag}:lo", round(float(lo), 2), exp_lo)
        v.eq(f"lbv2_audit:{tag}:hi", round(float(hi), 2), exp_hi)
        if exp_p is not None:
            pval = 2.0 * min(float(np.mean(boots <= 0)), float(np.mean(boots >= 0)))
            v.eq(f"lbv2_audit:{tag}:p", round(pval, 4), exp_p)

    # Contiguous 20-token-ID partition & bootstrap CIs (LBv2 211/292/254, LCB 4/175, MRCR 7/100 -> 93 clean, GW 0/100)
    t20 = audit["v5_contiguous_20tok_overlap"]
    ov211 = set(t20["lbv2_matched_ids_211"])
    cl292 = set(t20["lbv2_unmatched_ids_292"])
    cl254 = set(t20["lbv2_unmatched_both_ids_254"])
    v.eq("tok20:lbv2_ov211_n", len(ov211), 211)
    v.eq("tok20:lbv2_cl292_n", len(cl292), 292)
    v.eq("tok20:lbv2_cl254_n", len(cl254), 254)
    v.check_true("tok20:lbv2_partition", len(ov211 & cl292) == 0 and (ov211 | cl292) == all_ids, "LBv2 211/292 partition mismatch")
    v.check_true("tok20:lbv2_both254", cl254 == (all_ids - (ov211 | ov196)), "LBv2 254 doubly-clean set mismatch")
    v.eq("tok20:lcb_n", len(t20["lcb_matched_ids_4"]), 4)
    v.eq("tok20:mrcr_n", len(t20["mrcr_256k_512k_matched_ids_7"]), 7)
    v.eq("tok20:gw_n", len(t20["graphwalks_matched_ids_0"]), 0)

    ma42 = by_item_bench(ea4, "vl_lb_4_2_kvonly_12m")
    for tag, ids, exp_m, exp_lo, exp_hi in [
        ("lbv2_cl292", sorted(cl292), 3.85, 1.54, 6.25),
        ("lbv2_ov211", sorted(ov211), -0.59, -3.32, 2.01),
        ("lbv2_cl254", sorted(cl254), 3.84, 1.18, 6.50),
    ]:
        diffs = np.array([(ma42[i] - m22[i]) * 100.0 for i in ids], dtype=float)
        idx = np.random.default_rng(0).integers(0, len(ids), size=(5000, len(ids)))
        lo, hi = np.percentile(diffs[idx].mean(axis=1), [2.5, 97.5])
        v.eq(f"tok20:{tag}:mean", round(float(diffs.mean()), 2), exp_m)
        v.eq(f"tok20:{tag}:lo", round(float(lo), 2), exp_lo)
        v.eq(f"tok20:{tag}:hi", round(float(hi), 2), exp_hi)

    mrcr_all = sorted({r["id"].split("#")[0] for r in ea4["vl_native_2_2"]["mrcr_8n_256k_512k"]["items"]})
    mrcr_cl93 = [i for i in mrcr_all if i not in set(t20["mrcr_256k_512k_matched_ids_7"])]
    v.eq("tok20:mrcr_cl93_n", len(mrcr_cl93), 93)
    for tag, src, a_arm, b_arm, exp_m, exp_lo, exp_hi in [
        ("mrcr93_p095", ea4, "vl_lb_4_2_kvonly_12m", "vl_native_2_2", 9.23, 3.80, 14.75),
        ("mrcr93_p100", tp1, "vl_lb_4_2_kvonly", "vl_orig_2_2", 2.09, -4.01, 8.03),
    ]:
        ma_m, mb_m = by_item_bench(src, a_arm, "mrcr_8n_256k_512k"), by_item_bench(src, b_arm, "mrcr_8n_256k_512k")
        diffs = np.array([(ma_m[i] - mb_m[i]) * 100.0 for i in mrcr_cl93], dtype=float)
        idx = np.random.default_rng(0).integers(0, len(mrcr_cl93), size=(5000, len(mrcr_cl93)))
        lo, hi = np.percentile(diffs[idx].mean(axis=1), [2.5, 97.5])
        v.eq(f"tok20:{tag}:mean", round(float(diffs.mean()), 2), exp_m)
        v.eq(f"tok20:{tag}:lo", round(float(lo), 2), exp_lo)
        v.eq(f"tok20:{tag}:hi", round(float(hi), 2), exp_hi)

    # v3 (226 all rows -> 277 clean; 200 LongAlign prompts) & v8 (232 all rows) 13-word LBv2 splits
    v38 = audit["v3_and_v8_lbv2_13word_overlap"]
    v3_226 = set(v38["v3_all_rows_matched_ids_226"])
    v.eq("v3_13w:all_n", len(v3_226), 226)
    v.eq("v3_13w:lp_n", len(v38["v3_longalign_prompts_matched_ids_200"]), 200)
    v.eq("v8_13w:all_n", len(v38["v8_all_rows_matched_ids_232"]), 232)
    cl277 = sorted(all_ids - v3_226)
    v.eq("v3_13w:cl277_n", len(cl277), 277)
    for tag, src, a_arm, b_arm, exp_m, exp_lo, exp_hi in [
        ("tml31_vs_d11", ea4, "vl_lb_3_1_24m", "vl_distilled_1_1_24m", 10.20, 6.68, 13.72),
        ("mini32_vs_d22", ea4, "mini_lb_3_2_24m", "mini_distilled_2_2_v3", 6.32, 3.43, 9.21),
        ("mini31_vs_d11", ea1, "mini_lb_3_1_24m", "mini_distilled_1_1_v3", 17.33, 11.19, 23.47),
    ]:
        ma_v, mb_v = by_item_bench(src, a_arm), by_item_bench(src, b_arm)
        diffs = np.array([(ma_v[i] - mb_v[i]) * 100.0 for i in cl277], dtype=float)
        idx = np.random.default_rng(0).integers(0, len(cl277), size=(5000, len(cl277)))
        lo, hi = np.percentile(diffs[idx].mean(axis=1), [2.5, 97.5])
        v.eq(f"v3_cl277:{tag}:mean", round(float(diffs.mean()), 2), exp_m)
        v.eq(f"v3_cl277:{tag}:lo", round(float(lo), 2), exp_lo)
        v.eq(f"v3_cl277:{tag}:hi", round(float(hi), 2), exp_hi)

    # 2x2 factorial interaction CI (5 benchmarks, random.Random(0) randrange) + LCB-139 sensitivity
    bks5 = ("gpqa_diamond_high", "livecodebench_v6_high", "mrcr_8n_256k_512k", "graphwalks_bfs_256k", "longbench_v2_1m")
    lcb36 = set(audit["lcb_single_int_5_15_digit_sensitivity"]["candidate_ids_36"])
    v.eq("lcb_int36:n", len(lcb36), 36)
    m5 = {a: {bk: by_item_bench(ea4, a, bk) for bk in bks5} for a in ("vl_lb_4_2_kvonly_12m", "vl_kvonly_2_2_t4_12m", "vl_lb_4_2_kvonly_nosynth_12m", "vl_kvonly_2_2_nosynth_12m")}
    for tag, drop_set, fn, exp_m, exp_lo, exp_hi in [
        ("2x2_full", set(), lambda bk, i: (m5["vl_lb_4_2_kvonly_12m"][bk][i] - m5["vl_kvonly_2_2_t4_12m"][bk][i]) * 100.0, 2.65, 1.14, 4.16),
        ("2x2_nosynth", set(), lambda bk, i: (m5["vl_lb_4_2_kvonly_nosynth_12m"][bk][i] - m5["vl_kvonly_2_2_nosynth_12m"][bk][i]) * 100.0, 0.70, -0.93, 2.27),
        ("2x2_inter", set(), lambda bk, i: ((m5["vl_lb_4_2_kvonly_12m"][bk][i] - m5["vl_kvonly_2_2_t4_12m"][bk][i]) - (m5["vl_lb_4_2_kvonly_nosynth_12m"][bk][i] - m5["vl_kvonly_2_2_nosynth_12m"][bk][i])) * 100.0, 1.96, -0.09, 4.03),
        ("lcb139_full", lcb36, lambda bk, i: (m5["vl_lb_4_2_kvonly_12m"][bk][i] - m5["vl_kvonly_2_2_t4_12m"][bk][i]) * 100.0, 2.25, 0.76, 3.75),
        ("lcb139_inter", lcb36, lambda bk, i: ((m5["vl_lb_4_2_kvonly_12m"][bk][i] - m5["vl_kvonly_2_2_t4_12m"][bk][i]) - (m5["vl_lb_4_2_kvonly_nosynth_12m"][bk][i] - m5["vl_kvonly_2_2_nosynth_12m"][bk][i])) * 100.0, 1.62, -0.43, 3.79),
    ]:
        per_b = [[fn(bk, i) for i in sorted(set(m5["vl_lb_4_2_kvonly_12m"][bk]) - (drop_set if bk == "livecodebench_v6_high" else set()))] for bk in bks5]
        obs = sum(sum(vs) / len(vs) for vs in per_b) / len(bks5)
        rng = random.Random(0)
        draws = sorted(sum(sum(vs[rng.randrange(len(vs))] for _ in range(len(vs))) / len(vs) for vs in per_b) / len(bks5) for _ in range(5000))
        v.eq(f"fact:{tag}:mean", round(obs, 2), exp_m)
        v.eq(f"fact:{tag}:lo", round(draws[int(0.025 * 5000)], 2), exp_lo)
        v.eq(f"fact:{tag}:hi", round(draws[int(0.975 * 5000)], 2), exp_hi)

    # Expanded LCB comparator sensitivity (51 stdin + 28 functional = 79 at cap 0, 78 at cap 25; 4-bench ex-LCB)
    lcb_ext = audit["lcb_expanded_comparator_sensitivity"]
    s51 = set(lcb_ext["stdin_5_15_digit_any_token_ids_51"])
    f28 = set(lcb_ext["functional_single_int_ids_28"])
    c79 = set(lcb_ext["combined_candidate_ids_79"])
    c78 = set(lcb_ext["combined_candidate_ids_78_cap25"])
    v.eq("lcb_ext:s51_n", len(s51), 51)
    v.eq("lcb_ext:f28_n", len(f28), 28)
    v.eq("lcb_ext:c79_n", len(c79), 79)
    v.eq("lcb_ext:c78_n", len(c78), 78)
    v.check_true("lcb_ext:disjoint_union", len(s51 & f28) == 0 and (s51 | f28) == c79 and lcb36.issubset(s51),
                 "Expanded LCB stdin/functional sets must be disjoint with s36 <= s51")
    def _lcb_raw_passes(arm: str) -> dict[str, int]:
        out: dict[str, int] = defaultdict(int)
        for row in ea4[arm]["livecodebench_v6_high"]["items"]:
            out[row["id"].split("#")[0]] += int(round(float(row["score"])))
        return out
    lp42, lp22 = _lcb_raw_passes("vl_lb_4_2_kvonly_12m"), _lcb_raw_passes("vl_kvonly_2_2_t4_12m")
    all_lcb = set(lp42)
    for tag, grp, exp42, exp22 in [
        ("s36", lcb36, 92, 77),
        ("s15", s51 - lcb36, 32, 30),
        ("f28", f28, 84, 82),
        ("rem96", all_lcb - c79, 278, 278),
        ("all175", all_lcb, 486, 467),
    ]:
        v.eq(f"lcb_ext:pass42:{tag}", sum(lp42[i] for i in grp), exp42)
        v.eq(f"lcb_ext:pass22:{tag}", sum(lp22[i] for i in grp), exp22)
    for tag, drop_set, use_bks, exp_lcb, exp_m, exp_lo, exp_hi in [
        ("ex51", s51, bks5, 0.40, 2.19, 0.71, 3.67),
        ("ex28", f28, bks5, 2.89, 2.69, 1.18, 4.20),
        ("ex78", c78, bks5, 0.00, 2.11, 0.53, 3.68),
        ("ex79", c79, bks5, 0.00, 2.11, 0.48, 3.65),
        ("ex_lcb_4b", set(), tuple(b for b in bks5 if b != "livecodebench_v6_high"), None, 2.64, 0.92, 4.35),
    ]:
        per_b = [[(m5["vl_lb_4_2_kvonly_12m"][bk][i] - m5["vl_kvonly_2_2_t4_12m"][bk][i]) * 100.0
                  for i in sorted(set(m5["vl_lb_4_2_kvonly_12m"][bk]) - (drop_set if bk == "livecodebench_v6_high" else set()))]
                 for bk in use_bks]
        obs = sum(sum(vs) / len(vs) for vs in per_b) / len(use_bks)
        rng = random.Random(0)
        draws = sorted(sum(sum(vs[rng.randrange(len(vs))] for _ in range(len(vs))) / len(vs) for vs in per_b) / len(use_bks) for _ in range(5000))
        if exp_lcb is not None:
            v.eq(f"lcb_ext:{tag}:lcb", round(sum(per_b[1]) / len(per_b[1]), 2), exp_lcb)
        v.eq(f"lcb_ext:{tag}:mean", round(obs, 2), exp_m)
        v.eq(f"lcb_ext:{tag}:lo", round(draws[int(0.025 * 5000)], 2), exp_lo)
        v.eq(f"lcb_ext:{tag}:hi", round(draws[int(0.975 * 5000)], 2), exp_hi)

    # k=3 Bonferroni 98.33% vs nominal 95% CIs for LB 4/2 KV-Only vs Native 2/2 (Table 24 footnote †)
    for tag, keys, exp_m, exp_lo95, exp_hi95, exp_lo98, exp_hi98 in [
        ("5bench", bks5, 2.78, 1.14, 4.37, 0.82, 4.67),
        ("pure4", bks5[:4], 2.98, 0.91, 5.00, 0.43, 5.41),
        ("3long", ("mrcr_8n_256k_512k", "graphwalks_bfs_256k", "longbench_v2_1m"), 4.29, 1.94, 6.68, 1.37, 7.18),
        ("mrcr", ("mrcr_8n_256k_512k",), 9.54, 4.19, 15.13, 2.91, 16.49),
        ("lbv2", ("longbench_v2_1m",), 1.99, 0.25, 3.73, -0.20, 4.22),
    ]:
        per_b = [[(by_item_bench(ea4, "vl_lb_4_2_kvonly_12m", bk)[i] - by_item_bench(ea4, "vl_native_2_2", bk)[i]) * 100.0
                  for i in sorted(by_item_bench(ea4, "vl_native_2_2", bk))] for bk in keys]
        obs = sum(sum(vs) / len(vs) for vs in per_b) / len(keys)
        rng = random.Random(0)
        draws = sorted(sum(sum(vs[rng.randrange(len(vs))] for _ in range(len(vs))) / len(vs) for vs in per_b) / len(keys) for _ in range(5000))
        v.eq(f"bonf_k3:{tag}:mean", round(obs, 2), exp_m)
        v.eq(f"bonf_k3:{tag}:lo95", round(draws[int(0.025 * 5000)], 2), exp_lo95)
        v.eq(f"bonf_k3:{tag}:hi95", round(draws[int(0.975 * 5000)], 2), exp_hi95)
        v.eq(f"bonf_k3:{tag}:lo9833", round(draws[int(0.008333 * 5000)], 2), exp_lo98)
        v.eq(f"bonf_k3:{tag}:hi9833", round(draws[int(0.991667 * 5000)], 2), exp_hi98)

    # Item-paired truncation-stratified decomposition on LongBench v2 (503 & 254) and MRCR (100)
    def _load_score_trunc(arm: str, bk: str) -> dict[str, list[tuple[float, bool]]]:
        out: dict[str, list[tuple[float, bool]]] = defaultdict(list)
        for row in ea4[arm][bk]["items"]:
            out[row["id"].split("#")[0]].append((float(row["score"]), bool(row.get("trunc", False))))
        return out
    for tag, bk, sub_ids, exp_tn, exp_un, exp_td, exp_tlo, exp_thi, exp_ud, exp_ulo, exp_uhi in [
        ("lbv2_503", "longbench_v2_1m", sorted(all_ids), 20, 483, 26.25, 16.25, 36.25, 0.98, -0.78, 2.85),
        ("lbv2_254", "longbench_v2_1m", sorted(cl254), 17, 237, 27.94, 17.65, 38.24, 2.11, -0.53, 4.64),
        ("mrcr_100", "mrcr_8n_256k_512k", sorted(mrcr_all), 20, 80, 22.68, 3.72, 40.43, 6.25, 1.67, 10.80),
    ]:
        sa, sb = _load_score_trunc("vl_lb_4_2_kvonly_12m", bk), _load_score_trunc("vl_native_2_2", bk)
        t_ids = [i for i in sub_ids if any(t for _, t in sa[i]) or any(t for _, t in sb[i])]
        u_ids = [i for i in sub_ids if i not in set(t_ids)]
        v.eq(f"trunc_dec:{tag}:t_n", len(t_ids), exp_tn)
        v.eq(f"trunc_dec:{tag}:u_n", len(u_ids), exp_un)
        for st, ids_s, em, elo, ehi in [("trunc", t_ids, exp_td, exp_tlo, exp_thi), ("untrunc", u_ids, exp_ud, exp_ulo, exp_uhi)]:
            diffs = np.array([(sum(s for s, _ in sa[i]) / len(sa[i]) - sum(s for s, _ in sb[i]) / len(sb[i])) * 100.0 for i in ids_s], dtype=float)
            idx = np.random.default_rng(0).integers(0, len(ids_s), size=(5000, len(ids_s)))
            lo, hi = np.percentile(diffs[idx].mean(axis=1), [2.5, 97.5])
            v.eq(f"trunc_dec:{tag}:{st}:mean", round(float(diffs.mean()), 2), em)
            v.eq(f"trunc_dec:{tag}:{st}:lo", round(float(lo), 2), elo)
            v.eq(f"trunc_dec:{tag}:{st}:hi", round(float(hi), 2), ehi)


def verify_motivation_figure(tex: str, v: Verifier) -> None:
    """Independently recompute the 800-request joint Ouro-2.6B table (Figure 1 / Intro P2) directly from
    ouro/results/e2e/ raw logs and cross-check every printed number in fig:motivation + Intro P5 bidirectional control."""
    import numpy as np
    if str(REPO_ROOT / "ouro" / "scripts") not in sys.path:
        sys.path.insert(0, str(REPO_ROOT / "ouro" / "scripts"))
    import paper_numbers as pn

    def load_joint(cond: str):
        out = {}
        for task in pn.TIME_TASKS:
            for block in pn.TIME_BLOCKS:
                use = [pn._e2e_file(f"{p}-{cond}-{task}") for p in block]
                passes = [pn._read_e2e_jsonl(f) for f in use if f.exists()]
                passes = [p for p in passes if len(p) >= 100]
                v.eq(f"fig1_passes:{cond}:{task}:{block[0]}", len(passes), 2)
                if len(passes) != 2:
                    continue
                by_id = [{r["id"]: r for r in p} for p in passes]
                for r in passes[0]:
                    rid = r["id"]
                    pf = float(np.mean([b[rid]["prefill_s"] for b in by_id]))
                    dc = float(np.mean([b[rid]["decode_s"] for b in by_id]))
                    tt = float(np.mean([b[rid]["total_s"] for b in by_id]))
                    sc = pn.replay_score(rid, r["text"], r["target"])
                    ot = float(r.get("new_tokens", 0))
                    out[f"{task}/{rid}"] = (sc, pf, dc, tt, ot)
        return out

    d4, d2, d1 = load_joint("native4st"), load_joint("native2st"), load_joint("native1st")
    v.eq("fig1_n800_44", len(d4), 800)
    v.eq("fig1_n800_22", len(d2), 800)
    v.eq("fig1_n800_11", len(d1), 800)
    v.check_true("fig1_keys_match", set(d4) == set(d2) == set(d1), "Mismatched 800-request IDs across 4/4, 2/2, 1/1")
    a4 = np.array(list(d4.values()))
    a2 = np.array(list(d2.values()))
    a1 = np.array(list(d1.values()))

    acc4, pf4, dc4, tt4, ot4 = a4[:, 0].mean() * 100, a4[:, 1].mean(), a4[:, 2].mean(), a4[:, 3].mean(), a4[:, 4].mean()
    acc2, pf2, dc2, tt2, ot2 = a2[:, 0].mean() * 100, a2[:, 1].mean(), a2[:, 2].mean(), a2[:, 3].mean(), a2[:, 4].mean()
    acc1 = a1[:, 0].mean() * 100
    dtot, dpf, ddc, dacc = tt4 - tt2, pf4 - pf2, dc4 - dc2, acc4 - acc2

    v.eq("fig1_acc4", round(acc4, 3), 69.125)
    v.eq("fig1_acc2", round(acc2, 3), 57.125)
    v.eq("fig1_acc1", round(acc1, 3), 27.750)
    v.eq("fig1_dtot", round(dtot, 2), 19.65)
    v.eq("fig1_dpf", round(dpf, 2), 0.13)
    v.eq("fig1_ddc", round(ddc, 2), 19.52)
    v.eq("fig1_dpf_pct", round(dpf / dtot * 100, 1), 0.7)
    v.eq("fig1_ddc_pct", round(ddc / dtot * 100, 1), 99.3)
    v.eq("fig1_dacc", round(dacc, 1), 12.0)

    fig_m = _extract_figure_block(tex, "fig:motivation")
    for tag, needle in [
        ("fig1_tex:dtot", f"{dtot:.2f}~s"),
        ("fig1_tex:dacc", f"{dacc:.1f}~percentage points"),
        ("fig1_tex:tt4_tt2", f"{tt4:.2f} to {tt2:.2f}~s"),
        ("fig1_tex:acc4_acc2", f"{acc4:.1f}\\% to {acc2:.1f}\\%"),
        ("fig1_tex:ddc", f"{ddc:.2f}~s ({ddc / dtot * 100:.1f}\\%)"),
        ("fig1_tex:dpf", f"{dpf:.2f}~s ({dpf / dtot * 100:.1f}\\%)"),
        ("fig1_tex:ot", f"{ot4:.1f} vs.\\ {ot2:.1f} tokens"),
    ]:
        v.check_true(tag, needle in fig_m, f"Expected {needle!r} in fig:motivation caption")

    # Intro P5 bidirectional control (same shared adapter on Ouro-2.6B from aligned_cells)
    ouro_pn = _load_json(REPO_ROOT / "ouro" / "results" / "paper_numbers.json")
    ac = ouro_pn["aligned_cells"]
    m22 = round(sum(r["a22"] for r in ac) / len(ac), 1)
    m42 = round(sum(r["a42"] for r in ac) / len(ac), 1)
    m24 = round(sum(r["a24"] for r in ac) / len(ac), 1)
    v.eq("intro_p5:a22", m22, 65.1)
    v.eq("intro_p5:a42", m42, 69.1)
    v.eq("intro_p5:a24", m24, 66.3)
    v.check_true("intro_p5:tex_bidir", "65.1\\%" in tex and "$+4.0$" in tex and "$+1.2$" in tex and "66.3\\%" in tex,
                 "Missing P5 bidirectional 2/2 -> 4/2 vs 2/4 numbers in main.tex")


def verify_acl_and_repo_hygiene(v: Verifier) -> None:
    """Verify Codex forensic audit invariants across prepare_official_exact.py, SWE error docs,
    historical_pilot155_ids.json sensitivity splits, and the standalone anonymous acl/ review manuscript."""
    import csv
    import random
    from collections import defaultdict
    from statistics import quantiles
    import numpy as np

    # 1. LiveCodeBench v6 175-item builder pin (no post-hoc 2025-02-01 date drop)
    prep_txt = (REPO_ROOT / "inkling" / "prepare_official_exact.py").read_text(encoding="utf-8")
    v.check_true("lcb_builder:rev_pin", "0fe84c3912ea0c4d4a78037083943e8f0c4dd505" in prep_txt,
                 "prepare_official_exact.py missing pinned LCB test6 revision")
    v.check_true("lcb_builder:assert_175", "assert len(rows) == 175" in prep_txt,
                 "prepare_official_exact.py missing 175-row assertion")
    v.check_true("lcb_builder:no_feb_filter", '"2025-02-01"' not in prep_txt,
                 "prepare_official_exact.py still contains erroneous 2025-02-01 date filter")

    # 2. CSV timeout & sandbox_error parity with grader_offset_and_errors.md
    swe_dir = RES_DIR / "swebench"
    err_md = (swe_dir / "grader_offset_and_errors.md").read_text(encoding="utf-8")
    timeouts = []
    sandbox_errs = []
    scores = defaultdict(dict)
    for g in ("baselines", "loopbridge"):
        with (swe_dir / f"swebench_per_item_{g}.csv").open(encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                if r["status"] == "timeout":
                    timeouts.append((r["arm"], r["instance_id"]))
                elif r["status"] == "sandbox_error":
                    sandbox_errs.append((r["arm"], r["instance_id"]))
                if r["in_dev50"] == "false":
                    scores[r["arm"]][r["instance_id"]] = int(r["resolved"])
    v.eq("swe_err_doc:timeout_count", len(timeouts), 24)
    v.eq("swe_err_doc:sandbox_err_count", len(sandbox_errs), 2)
    for arm, iid in timeouts + sandbox_errs:
        v.check_true(f"swe_err_doc:{arm}:{iid}", iid in err_md, f"Missing {arm} {iid} in grader_offset_and_errors.md")

    # 3. Historical 155-issue prototype & 3-issue gold_smoke holdout sensitivity
    pilot_path = swe_dir / "historical_pilot155_ids.json"
    v.check_true("swe_pilot155:exists", pilot_path.exists(), f"Missing {pilot_path}")
    if pilot_path.exists():
        pmeta = _load_json(pilot_path)
        p155 = set(pmeta["historical_pilot155_instance_ids"])
        g3 = set(pmeta["gold_smoke_3_ids"])
        v.eq("swe_pilot155:n", len(p155), 155)
        b450_ids = sorted(scores["orig_3_3"])
        v.eq("swe_pilot155:in_blind450", len(p155 & set(b450_ids)), 142)
        lb_arms = [f"lb_4_1_stage2_s{s}" for s in (42, 43, 44)]
        for tag, excl, exp_n, exp_d, py_lo, py_hi, np_lo, np_hi in [
            ("blind308", p155, 308, 7.47, 4.22, 10.93, 4.11, 10.82),
            ("blind447", g3, 447, 7.23, 4.10, 10.44, 4.10, 10.37),
            ("blind306", p155 | g3, 306, 7.52, 4.03, 11.00, 4.25, 11.00),
        ]:
            sub = [i for i in b450_ids if i not in excl]
            v.eq(f"swe_{tag}:n", len(sub), exp_n)
            d3 = [sum(scores[a][i] for a in lb_arms) - 3 * scores["distilled_1_1_35m"][i] for i in sub]
            v.eq(f"swe_{tag}:delta", round(100.0 * sum(d3) / (3 * exp_n), 2), exp_d)
            r0 = random.Random(0)
            bs_py = [100.0 * sum(d3[j] for j in r0.choices(range(exp_n), k=exp_n)) / (3 * exp_n) for _ in range(5000)]
            q_py = quantiles(bs_py, n=1000, method="inclusive")
            v.eq(f"swe_{tag}:py_lo", round(q_py[24], 2), py_lo)
            v.eq(f"swe_{tag}:py_hi", round(q_py[974], 2), py_hi)
            arr = np.array(d3, dtype=float) * (100.0 / 3.0)
            idx = np.random.default_rng(0).integers(0, exp_n, size=(5000, exp_n))
            lo_np, hi_np = np.percentile(arr[idx].mean(axis=1), [2.5, 97.5])
            v.eq(f"swe_{tag}:np_lo", round(float(lo_np), 2), np_lo)
            v.eq(f"swe_{tag}:np_hi", round(float(hi_np), 2), np_hi)

    # 3b. SWE UNPARSED count, LCB exact integer comparator, v3 source-order launcher & SWE module entrypoint
    unparsed = []
    for g in ("baselines", "loopbridge"):
        with (swe_dir / f"swebench_per_item_{g}.csv").open(encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                if r["status"].lower() == "unparsed":
                    unparsed.append((r["arm"], r["instance_id"]))
    v.eq("swe_csv:unparsed_count", len(unparsed), 8)
    from inkling.scoring import lcb_score
    v.check_true("lcb_int:abc387a_rejected", lcb_score("```python\nprint(9834497)\n```", [{"input": "2025 1111\n", "output": "9834496\n"}], "")[0] is False,
                 "lcb_score accepted ABC387 A off-by-1 program")
    v.check_true("lcb_int:line_break_preserved", lcb_score("```python\nprint('1 2')\n```", [{"input": "", "output": "1\n2\n"}], "")[0] is False,
                 "lcb_score accepted collapsed line break")
    v.check_true("lcb_int:decimal_equal", lcb_score("```python\nprint('42.00')\n```", [{"input": "", "output": "42\n"}], "")[0] is True,
                 "lcb_score rejected Decimal-equal output")
    fn_case_3817 = [{"testtype": "functional", "input": "1000\n1\n100000", "output": "100000"}]
    v.check_true("lcb_fn:exact_float_accepted", lcb_score("```python\nclass Solution:\n    def maxContainers(self, n, w, maxWeight):\n        return 100000.0\n```", fn_case_3817, "maxContainers")[0] is True,
                 "lcb_score rejected exact float 100000.0 == 100000")
    v.check_true("lcb_fn:off_by_1_float_rejected", lcb_score("```python\nclass Solution:\n    def maxContainers(self, n, w, maxWeight):\n        return 100001.0\n```", fn_case_3817, "maxContainers")[0] is False,
                 "lcb_score accepted off-by-1 float 100001.0 for integer target 100000")
    v.check_true("lcb_fn:nested_list_float_rejected", lcb_score("```python\nclass Solution:\n    def f(self):\n        return [100001.0]\n```", [{"testtype": "functional", "input": "", "output": "[100000]"}], "f")[0] is False,
                 "lcb_score accepted off-by-1 float inside integer list")
    flag_sh = (REPO_ROOT / "inkling" / "scripts" / "train_flagship_arms.sh").read_text(encoding="utf-8")
    for v3_arm in ("vl_lb_4_1_24m", "vl_lb_3_1_24m"):
        m_blk = re.search(rf"run_train\s+{v3_arm}\b.*?(?=\n\n|\Z)", flag_sh, re.S)
        v.check_true(f"train_sh:no_bucket:{v3_arm}", m_blk is not None and "--length-bucket" not in m_blk.group(0),
                     f"{v3_arm} in train_flagship_arms.sh must preserve source order")
    for b_arm in ("vl_lb_4_2_kvonly_12m", "vl_lb_4_1_v8_hybrid_jsd03"):
        m_blk = re.search(rf"run_train\s+{b_arm}\b.*?(?=\n\n|\Z)", flag_sh, re.S)
        v.check_true(f"train_sh:has_bucket:{b_arm}", m_blk is not None and "--length-bucket" in m_blk.group(0),
                     f"{b_arm} in train_flagship_arms.sh must retain --length-bucket")
    repro_swe_sh = (REPO_ROOT / "inkling" / "swebench" / "reproduce_commands.sh").read_text(encoding="utf-8")
    v.eq("swe_sh:module_torchrun", repro_swe_sh.count("-m inkling.swebench.train_chunked_jsd_oom"), 3)
    v.check_true("swe_sh:gold_gate_guard", "gate_passed" in repro_swe_sh and "n_total" in repro_swe_sh,
                 "reproduce_commands.sh missing gate_passed/n_total guard on gold_smoke_summary.json")

    # Verify Table 24 footnote † separates LBv2 nominal 95% CI from k=3 98.33% CI [-0.20, 4.22]
    full_tex = TEX_PATH.read_text(encoding="utf-8")
    t24_blk = _extract_table_block(full_tex, "tab:varloop")
    v.check_true("tab24:bonf_pure4", "\\ci{0.43}{5.41}" in t24_blk, "Missing Pure-4 98.33% CI in Table 24 caption")
    v.check_true("tab24:bonf_lbv2_9833", "\\ci{-0.20}{4.22}" in t24_blk, "Table 24 caption must state LBv2 98.33% CI [-0.20, 4.22] crosses zero")
    v.check_true("main_tex:no_26pct_coding", "26\\% coding" not in full_tex and "{\\sim}26\\%" not in full_tex,
                 "main.tex still contains unrecoverable ~26% coding summary note")
    v.check_true("main_tex:dev50_rounding", "244.6~s" in full_tex and "156.0~s" in full_tex and "244.7~s" not in full_tex and "155.9~s" not in full_tex,
                 "main.tex Dev-50 subset timings must be rounded to 244.6 s and 156.0 s")
    v.check_true("main_tex:no_007_boot_claim", "at most 0.07" not in full_tex,
                 "main.tex Table 30 must not claim 0.07 pp max bootstrap difference")
    v.check_true("main_tex:sse_197", "1.25$--$1.97\\times" in full_tex,
                 "main.tex Table 26 caption must state 1.25--1.97x median SSE speedup for 4/3 & 4/2")
    v.check_true("main_tex:net_correct_rollouts", "net\ncorrect rollouts" in full_tex or "net correct rollouts" in full_tex,
                 "main.tex LBv2 truncation decomposition must say net correct rollouts")

    # Verify Dev-50 subset of Full-500 timings (244.6459 -> 244.6, 155.9557 -> 156.0) from raw CSVs
    d50_llm = defaultdict(list)
    with (swe_dir / "swebench_per_item_baselines.csv").open(encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            if r["in_dev50"] == "true":
                d50_llm[r["arm"]].append(float(r["llm_seconds"]))
    v.eq("swe_dev50_sub:orig_4_4_s", round(sum(d50_llm["orig_4_4"]) / len(d50_llm["orig_4_4"]), 1), 244.6)
    v.eq("swe_dev50_sub:orig_2_2_s", round(sum(d50_llm["orig_2_2"]) / len(d50_llm["orig_2_2"]), 1), 156.0)

    # 4. Standalone anonymous acl/ review manuscript hygiene & factual alignment
    acl_dir = REPO_ROOT / "acl"
    if acl_dir.exists():
        acl_files = sorted(list(acl_dir.glob("*.tex")) + [acl_dir / "references.bib"])
        acl_blob = "\n".join(p.read_text(encoding="utf-8") for p in acl_files if p.exists())
        for leak in ("yanghu819", "torushy", "Yang Hu", "loopbridge.pdf", "Antigravity", "B300", "H200", "H100", "B200", "A100"):
            v.check_true(f"acl_scrub:{leak}", leak not in acl_blob, f"Identity/SKU leak {leak!r} in acl/")
        v.check_true("acl_no_unicode_emdash", "\u2014" not in acl_blob and "\u2013" not in acl_blob,
                     "Unicode dash in acl/*.tex causes missing glyph in ptmr8t")
        v.check_true("acl_no_26pct_coding", "26\\%" not in acl_blob,
                     "acl/*.tex still contains unrecoverable 26% coding summary")
        v.check_true("acl_mmlupro_eos", "without emitting an end-of-sequence token" in acl_blob and "without an answer" not in acl_blob,
                     "MMLU-Pro 2,048-cap wording not updated in acl/appendix.tex")
        for tag, needle in [
            ("acl_nondev450", "Non-Dev-450"),
            ("acl_pilot60_timeline", "60-step"),
            ("acl_r80_row", "57.7 & 55.8"),
            ("acl_r80_3seed", "58.31"),
            ("acl_anch_ci5", "[-0.15,2.53]"),
            ("acl_anch_ci3", "[0.13,3.78]"),
            ("acl_exlcb_4t", "[0.92,4.35]"),
            ("acl_evalplus_extra", "extra tests only"),
            ("acl_bidir_11", "+10.19"),
            ("acl_noncode9", "69.51"),
            ("acl_dev50_156", "156.0 seconds"),
            ("acl_net_rollouts", "net correct rollouts"),
            ("acl_blind450_ci", "[4.07,10.37]"),
            ("acl_blind308_ci", "[4.22,10.93]"),
            ("acl_blind447_ci", "[4.10,10.44]"),
            ("acl_blind306_ci", "[4.03,11.00]"),
            ("acl_lbv2_211", "211"),
            ("acl_lcb_ex79", "[0.48,3.65]"),
            ("acl_lbv2_trunc20", "[16.25,36.25]"),
            ("acl_2x2_inter", "[-0.09,4.03]"),
            ("acl_he_discordant", "66 to 72"),
            ("acl_3long_clean", "64.0 to 65.9"),
            ("acl_lcb_rev", "0fe84c39"),
        ]:
            v.check_true(tag, needle in acl_blob, f"Missing {needle!r} in acl/*.tex")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--with-ouro", action="store_true", help="Also invoke ouro/scripts/paper_numbers.py compute")
    args = ap.parse_args()

    tex = TEX_PATH.read_text()
    v = Verifier()
    verify_latex_and_provenance(tex, v)
    verify_table3_and_22(tex, v)
    verify_table5_mechanism(tex, v)
    verify_tables_23_24(tex, v)
    verify_table_25(tex, v)
    verify_tables_26_27_28(tex, v)
    verify_gpqa_tts(tex, v)
    verify_browsecomp_agent_tts(tex, v)
    verify_mrcr_decay_and_hw_pareto(tex, v)
    verify_mini_sse_parity_and_mt_logs(tex, v)
    verify_swebench_tables_and_claims(tex, v)
    verify_longbench_v2_overlap(v)
    verify_motivation_figure(tex, v)
    verify_acl_and_repo_hygiene(v)

    print(f"[verify_paper_numbers] Checked {v.checked} paper assertions across main.tex -> {len(v.errors)} discrepancies.")
    if v.errors:
        for e in v.errors[:40]:
            print("  ERROR:", e)
        sys.exit(1)

    if args.with_ouro:
        print("[verify_paper_numbers] Running ouro/scripts/paper_numbers.py compute --check-only ...")
        res = subprocess.run([sys.executable, str(REPO_ROOT / "ouro" / "scripts" / "paper_numbers.py"), "compute", "--check-only"], check=False)
        if res.returncode != 0:
            sys.exit(res.returncode)

    print("ALL PAPER-TO-REPO PROVENANCE & NUMBER CHECKS PASSED (0 DISCREPANCIES)!")


if __name__ == "__main__":
    main()
