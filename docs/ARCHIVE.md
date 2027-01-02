# Archive

The Ouro phase finished on 2026-11-19, the 26.4B sparse-MoE vLLM phase (31-arm controlled `5×avg@4` sweep,
unified official `top_p=1.0` single-turn frontier, 16K–512K MRCR capacity decay, single-GPU hardware Pareto & `≤80 GiB` VRAM check,
parallel test-time scaling on GPQA `Maj@1..8` & BrowseComp-Plus `SymConf@1..4`, full `BrowseComp-Plus avg@2` [16,600 core eps],
external `Qwen3-235B` `τ²-bench avg@4` [13,344 eps], and isolated single-GPU live vLLM hero systems matrix) finished on 2026-12-02,
and the autonomous software engineering **SWE-bench Verified** phase (Full 500 & Non-Dev-450 [450 issues outside Dev-50, archived as Blind-450], 3-seed `N=1,500`, equal-budget
`Distilled 1/1 (35M tok)` control, `PIECEWISE`/twin-`G_full` vLLM fix, and offline `swebench==4.1.0` forensic audit in
`inkling/results/eval_swebench_verified.json`) finished on 2026-12-17. Working directories from the 8-GPU training nodes
are archived to private cold storage once all results and winning checkpoints are verified. This file says what survived, and where.

The tag `paper-arxiv` is the commit the arXiv version was built from. Dead/dropped model lines and non-paper artifacts
were pruned during release cleanup while keeping every module, launcher, and score file required to reproduce the paper
(see [`DEPRECATED.md`](DEPRECATED.md) for the few legacy training-arm branches kept inside core Ouro modules). The raw
source tree snapshots from the training boxes are archived as they stood when the runs ended.

## In this repository

Everything the paper's directly verifiable numbers are made of: the source, launchers for Ouro, Lev, 26.4B single-turn/BrowseComp-Plus/τ²-bench, and SWE-bench Verified (`inkling/swebench/`), the Ouro per-item scores
(`ouro/results/items/`), compressed per-request timings (`ouro/results/e2e/`), compressed Lev outputs (`ouro/results/lev/`), and compact provenance records
(`ouro/results/provenance/`: `runs/` manifests, `training/` configs/logs, and the 2 BBH early-stop `outputs/` traces; bulk raw logs and generative text dumps stay in cold storage), plus the 26.4B sparse-MoE SWE-bench Verified **per-item CSVs (4,500 rows across 9 Full-500 runs), `dev50_ids.json`, `historical_pilot155_ids.json`, `holm16_mcnemar.csv`, and verbatim `swebench==4.1.0` grader/error logs** (`inkling/results/swebench/`, cross-checked with `eval_swebench_verified.json`),
official-exact `avg@4` & `avg@1` per-item records, and isolated single-GPU vLLM timing logs (`inkling/results/`), all figures,
and the LaTeX source.
`python inkling/verify_paper_numbers.py --with-ouro` and `python ouro/scripts/paper_numbers.py compute` recompute Ouro, Lev, Inkling, LongBench v2 / LCB / MRCR / GraphWalks 20-token-ID & 13-word clean-split audits (`inkling/results/longbench_v2_overlap_audit.json`), and SWE-bench per-item statistics and assert 2,656 assertions on a CPU, and `ouro/scripts/paper_figs.py` + `inkling/make_figs.py` + `paper/make_swe_figs.py` +
`docs/assets/make_teaser.py` redraw every figure. The Ouro environment is pinned in
`environments/ouro/` (`pyproject.toml`, `uv.lock`).

## Public release on Hugging Face & ModelScope

All **24 core LoopBridge adapter checkpoints** (8 Ouro adapters SHA256-matched to `ouro/results/provenance/runs/` plus **16 26.4B sparse-MoE adapters** for `TML-d24-varloop-research` and `Inkling-2-Mini` — covering every Table 3 flagship arm including `loopbridge-4x3-kvonly-12m`, `loopbridge-4x2-kvonly-12m`, `loopbridge-4x2-onpolicy-24m`, `loopbridge-4x1-v8-hybrid-24m`, `loopbridge-4x1-24m`, `loopbridge-3x1-24m`, `loopbridge-4x2-v7-vonly-32m`, `loopbridge-4x3-v8-vonly-24m`, `loopbridge-5x3-kvonly-12m`, `loopbridge-4x3-onpolicy-12m`, and `loopbridge-univ-0synth-18m`, every file SHA256-verified in `inkling/results/provenance.json` and in `SHA256SUMS.txt` on both hosts; note trained Lev adapter checkpoints remain in the private cold archive below) and all **9 SHA256-verified dataset archives** (**6 GPQA-free 26.4B corpora** screened at build time with a pre-patch 4K-window 13-gram filter — post-hoc audit identified 211/503 LBv2, 4/175 LCB, 7/100 MRCR, and 0/100 GraphWalks contiguous 20-token-ID matches against `v5` plus 196/503 LBv2 full-text 13-word matches [226/503 across all `v3` rows, 232/503 on `v8`], see `provenance.json`, `longbench_v2_overlap_audit.json`, and Appendix N; not agent-benchmark filtered; Stage-1 mixes include `1.95–7.21%` `APIGen-MT-5k` rows [`0.2–0.6%` tokens] and `~32–41%` custom MRCR/BFS templates except `nosynth`: `train-varloop-v5-onpolicy-t4`, `train-varloop-v5-t4`, `train-varloop-v5-nosynth-t4`, `train-varloop-v8-hybrid-t4`, `train-inkling-v3`, `train-mini-v4-gkd`; **1 un-decontaminated Ouro 48M training mix** `mix-data-48m` [post-hoc 13-gram audited in Appendix G; `fineweb_train.bin` inside `mix-data-48m.tar.gz` was packaged as a symlink and can be materialized via `ouro/prepare_adapter_data.py --fineweb-only --min-windows 239395`, see [`REPRODUCE.md`](../REPRODUCE.md)]; and **2 Ouro eval sets** `bench`, `bench-mini`) are publicly available with byte-exact SHA256 parity on both Hugging Face and ModelScope. The **2 Stage-2 SWE-bench checkpoints** (`lb_4_1_agent_v10/checkpoint-11m.pt` [732.8 MB] and `distilled_1_1_35m/stage2/checkpoint-11m.pt`), the **Stage-2 11.25M mix** (`mix_agentic_v10_onpolicy.jsonl`, reconstructible from MIT-licensed `zgcagi/ZGCM-1.5-Data` via `inkling/swebench/`), and the **9-arm patch tarball** (`~3 MB` compressed) are queued for cluster upload (`inkling/swebench/cluster_export_remaining.sh`; see [`REPRODUCE.md`](../REPRODUCE.md)).

- **Checkpoints (24 live + 2 SWE Stage-2 queued):** [Hugging Face (`yanghu819/LoopBridge`)](https://huggingface.co/yanghu819/LoopBridge) · [ModelScope (`torushy/LoopBridge`)](https://modelscope.cn/models/torushy/LoopBridge)
- **Data (9 live + 1 SWE Stage-2 queued):** [Hugging Face (`yanghu819/LoopBridge-Data`)](https://huggingface.co/datasets/yanghu819/LoopBridge-Data) · [ModelScope (`torushy/LoopBridge-Data`)](https://modelscope.cn/datasets/torushy/LoopBridge-Data)

## Private cold archive

The heavy artifacts are stored in a private cold archive (115.8 GB across 10,679 files), organized by training host
(`a1/` and `a2/`).

| path | what | size |
|---|---|---|
| `a1/train/`, `a2/train/` | one folder per training run: setup, logs, progress and the **final checkpoint** | 95.7 GB |
| `a1/lmeval/`, `a2/lmeval/` | one `.tar.gz` per lm-evaluation-harness run: samples and results | 10.4 GB |
| `a1/bench/`, `a2/bench/` | `evaluate_bench.py` outputs (RULER, HELMET, LongBench) | 0.07 GB |
| `a1/e2e/`, `a2/e2e/` | per-request timing records, including the runs the paper does not use | 0.35 GB |
| `a1/lev/`, `a2/lev/` | the Lev decision-model work: 56 training runs with their adapters, LevBench development outputs, scored rows, logs | 5.1 GB |
| `a1/extra/data/`, `a2/extra/data/` | the distillation corpus (`adapter-distill-200m`; each box's copy, because their file lists differ), the Thinking and older mixtures, the local benchmark copies, the exported per-item scores | 3.7 GB |
| `a1/data/` | the 48M-token training mixture and the `bench` / `bench-mini` benchmark copies | 0.41 GB |
| `a1/extra/env/`, `a2/extra/env/` | `pip freeze`, Python and driver versions, and each base model's config, tokenizer and `modeling_*.py` with the SHA256 of its weight files | 0.04 GB |
| `a1/extra/code-on-box.tar.gz`, `a2/extra/code-on-box.tar.gz` | the source tree as the runs left it on each box | 5 MB |
| `a1/extra/pn.tar.gz`, `a2/extra/pn.tar.gz` | the paper-number and packaging logs, and the training-free Huginn-0125 check | 4 MB |
| `a1/queue_logs/`, `a2/queue_logs/` | which job ran on which GPU, and when | 4 MB |

Spot-checked before decommissioning the training nodes: sampled files from `a1/lmeval/`, `a2/lmeval/`, `a1/train/`,
`a2/lev/train/` and `a1/extra/data/` were downloaded and opened, and every file of one archived Lev run matched the
original copy by SHA256. The remaining files in the 10,679-file cold archive were not individually read back. The two
nodes' copies of `mix-data-48m`, `bench` and `bench-mini` were compared by file list and size before archiving `a1`'s copy.

The repository is private, and it stays private: it holds GPQA items, which are never redistributed, and raw outputs
of runs that are not in the paper. Ask the author (an issue on GitHub reaches him) for access or for a single
checkpoint; GPQA data is not shared in any case.

## Deliberately not kept

- **Base model weights** (Ouro-1.4B / 2.6B and their Thinking versions, Nanbeige-3B, SenseNova-Loop-9B). They are
  public upstream; their config, tokenizer and modeling files and the SHA256 of every weight file are in `extra/env/`,
  so a download can be checked against what ran.
- **Third-party data and models with their own licence**: LevBench, Lev-train-v2, the released Lev adapters and the
  Lev base models. LevBench's locked test split was never evaluated. The local benchmark copies that *are* archived
  (`hf-lmeval`, GPQA, IFEval) are there so the evaluations stay reproducible if the upstream sets move; the archive is
  private and GPQA items are never passed on, in the repository or out of it (the public repository holds only
  per-item scores, keyed by index).
- **Intermediate training checkpoints.** Only the final checkpoint of each run is archived.
- **Package and download caches** (`lmeval-pkgs`, the FineWeb download cache), the SenseNova and Nanbeige mixtures
  (that line is not in the paper), and an October restore copy of material that is archived anyway. `pip freeze` and
  the pinned `uv.lock` describe the environment instead; a locally patched package would not be captured by either.
