# Reproducing the paper

> **Quick jump:** [Main-text map](#main-text-results-and-where-they-come-from) · [Environment & data](#environment-models-data) · [Provenance](#provenance) · [Training](#training-one-gpu-node-18-gpus-per-run) · [Evaluation](#evaluation) · [Appendix map](#appendix-elements--source)

All numbers in the 62-page paper (20 figures, 32 tables) come from files committed in this repository:

1. **Per-item scores** (`ouro/results/items/`): one file per Ouro evaluation run used by the paper (item id → score).
   `python ouro/scripts/paper_numbers.py compute` recomputes every paired comparison, interval, and mean in the tables
   and text (paired bootstrap, 5,000 resamples, seed 0) and writes `ouro/results/paper_numbers.json`. It requires `numpy` and `math-verify` (Python 3.10+; MATH-500 answers are scored with `math-verify`).
2. **Timing records** (`ouro/results/e2e/`, `ouro/results/throughput-sb4/`): gzipped per-request timing logs, pass summaries, and decode throughput, also recomputed by `paper_numbers.py compute`.
3. **Decision-model records** (`ouro/results/lev/`): gzipped per-depth LevBench development outputs for Appendix M.
4. **26.4B sparse-MoE vLLM & multi-turn agentic records** (`inkling/results/swebench/swebench_per_item_{baselines,loopbridge}.csv`, `dev50_ids.json`, `holm16_mcnemar.csv`, `grader_offset_and_errors.md`, `eval_swebench_verified.json`, `eval_official_align_topp1.json`, `eval_mrcr_capacity_decay.json`, `eval_hardware_pareto.json`, `eval_gpqa_tts_pareto.json`, `eval_browsecomp_agent_tts.json`, `eval_browsecomp_plus_v2_avg2.json`, `eval_browsecomp_plus_s100_extended.json`, `eval_browsecomp_plus_v2.json`, `eval_tau2_bench_qwen235b_avg4.json`, `eval_systems_hero.json`, `provenance.json`, plus Appendix controls in `eval_official_exact_avg4.json`, `eval_official_exact.json`, `eval_vllm_*.json`, `vllm_sse_*.json`, `poisson_saturated.json`, `systems_parity_poisson/`, `multiturn_systems_iex.json`, `multiturn_systems.json`, and `eval_tau2_bench_v2_avg4.json`):
   Full-500 & Non-Dev-450 (450 issues outside `Dev-50`, archived as `Blind-450`) **SWE-bench Verified** (`4,500` per-item rows across all 9 Full-500 runs in `inkling/results/swebench/`, `dev50_ids.json`, 16-test `holm16_mcnemar.csv`, verbatim `swebench==4.1.0` grader/error logs in `grader_offset_and_errors.md`, and cross-checked summary archive `eval_swebench_verified.json`), unified official uncapped `T=1.0, top_p=1.0, avg@4` single-turn scores (`GPQA Diamond` 198×4, `GraphWalks BFS 256K` 100×4, `MRCR v2 8n 256K–512K` 100×4; all 6/6 native models = 18/18 official cards + `TF 4/3 Anchored` + LoopBridge variants), 5-bucket MRCR v2 8-needle capacity decay (`16K–512K`), single-GPU hardware serving Pareto (`4K B=1→64`, `64K B=1→8`, plus `≤80 GiB` startup VRAM verification), parallel test-time scaling (`GPQA Maj@1..8` & `BrowseComp-Plus SymConf@1..4`), full **BrowseComp-Plus avg@2** (`N=830×2 × 10 arms = 16,600` core episodes, external `Qwen3-32B-FP8` judge + seed-100 OOD `5/3` probe), full **external `Qwen3-235B` τ²-bench avg@4** (`N=278×4 × 12 arms = 13,344` episodes), isolated 8-GPU single-GPU-per-arm live vLLM systems & physical VRAM hero matrix, and Appendix N 65K-cap controlled `5×avg@4` sweeps (31 arms = 133,424 rollouts).
   `uv run --with numpy --with math-verify python inkling/verify_paper_numbers.py --with-ouro` recomputes Ouro, Lev, Inkling, the **LongBench v2 / LCB / MRCR / GraphWalks 20-token-ID & 13-word overlap audit** (`inkling/results/longbench_v2_overlap_audit.json`), **and all 4,500 SWE-bench Verified per-item rows** (Full-500, Blind-450, 3-Seed, 5 prompt-length buckets, Common-239, 16-test Holm-Bonferroni McNemar, and paired bootstrap 95% CIs) and asserts **0 discrepancies across all 2,656 assertions plus full Ouro statistics** in one command (standalone zero-dependency SWE verifier: `python3 inkling/swebench/verify_swebench_metrics.py --csv inkling/results/swebench/swebench_per_item_baselines.csv inkling/results/swebench/swebench_per_item_loopbridge.csv --dev50 inkling/results/swebench/dev50_ids.json`); `uv run --with numpy --with matplotlib python paper/make_swe_figs.py` redraws `fig_swe_pareto_causal.{pdf,png}` and `fig_swe_mechanism_decomp.{pdf,png}`; `uv run --with numpy --with matplotlib python inkling/make_figs.py` recomputes every 26.4B and multi-turn item-clustered paired bootstrap 95% CI (5,000 resamples, seed 0) and redraws `fig_inkling_main`, `fig_multiturn_agentic`, `fig_inkling_speed`, `fig_inkling_controls`, `fig_mrcr_decay`, `fig_hardware_pareto`, `fig_tts_pareto`, and `fig_cost_per_solved`.

`ouro/scripts/paper_figs.py` draws `fig_motivation`, `fig_tps_teaser`, `fig0_method`, `fig_depth`, `fig_taskmap_domains`, `fig_equal`, `fig_batched`, `fig_tbatched`, and `fig_lev` (plus generated Ouro tables) from `paper_numbers.json`.

## Main-text results and where they come from

| Paper item | Generator / verifier | Source runs / code |
|---|---|---|
| Figure 1 (`fig_motivation`: 800-request Ouro-2.6B phase asymmetry decomposition & 4/2 hypothesis) | `ouro/scripts/paper_figs.py` (`time_breakdown`) & `inkling/verify_paper_numbers.py` (`verify_motivation_figure`) | `ouro/runs_scripts/time_controls.sh`, `ouro/results/e2e/` |
| Figure 2 (`fig0_method`: base cache pairing & one-time KV mapping in LoopBridge; pseudocode in Appendix E Fig. 11) | `ouro/scripts/paper_figs.py` | `ouro/adapter_model.py`, `ouro/batched.py`, `inkling/vllm_loopbridge.py` |
| Figure 3 (`fig_tps_teaser`: 4-panel `m/n` Pareto across SWE-bench Verified, Search/Tool Agents, 26.4B Single-Turn, and Ouro-2.6B) | `ouro/scripts/paper_figs.py` (`aligned_cells`, `time_breakdown`, `eval_swebench_verified.json`, `eval_official_align_topp1.json`, `vllm_sse_vl_*_long.json`, `eval_browsecomp_plus_v2_avg2.json`, `eval_tau2_bench_qwen235b_avg4.json`) | `ouro/runs_scripts/launch_aligned.sh`, `time_controls.sh`, `inkling/` vLLM evals & timing |
| Figures 4–5 & Tables 1–2, Section 5.2 (`fig_swe_pareto_causal`, `fig_swe_mechanism_decomp`, `tab:swe_main`, `tab:swe_buckets_common`: SWE-bench Verified Full 500 & Blind-450, equal-budget `Distilled 1/1 (35M)` matched training-stream control, reference-4/4 `binary 128K` scaling, `Common-239`) | `inkling/verify_paper_numbers.py`, `inkling/swebench/verify_swebench_metrics.py`, `paper/make_swe_figs.py` (`inkling/results/swebench/swebench_per_item_*.csv`, `dev50_ids.json`, `historical_pilot155_ids.json`, `eval_swebench_verified.json`) | `inkling/swebench/{build_agentic_data,generate_onpolicy_suffixes,train_chunked_jsd_oom,vllm_loopbridge_dualgraph,eval_swebench_minimal}.py`, offline `swebench==4.1.0` |
| Figure 6, Section 5.3 (`fig_inkling_main`: 26.4B Inkling-2 unified official `top_p=1.0` single-turn Pareto frontier) | `inkling/make_figs.py` (`eval_official_align_topp1.json`) | `inkling/train_inkling.py`, `inkling/eval_vllm.py`, `inkling/bench_vllm_timing.py` |
| Figure 7, Section 5.4 (`fig_multiturn_agentic`: BrowseComp-Plus avg@2, external `Qwen3-235B` `τ²-bench avg@4`, KV-bound 64K hardware serving Pareto) | `inkling/make_figs.py` (`eval_browsecomp_plus_v2_avg2.json`, `eval_tau2_bench_qwen235b_avg4.json`, `eval_hardware_pareto.json`) | `inkling/eval_browsecomp_plus.py`, `inkling/eval_tau2_bench.py`, `inkling/scripts/run_pareto_frontier_suite.sh`, `inkling/bench_systems_hero.py` |
| Table 3, Sections 5.3–5.4 (`tab:inkling_pareto`: unified 26.4B official `top_p=1.0` single-turn & agentic summary) | `inkling/verify_paper_numbers.py` | `inkling/eval_vllm.py`, `inkling/bench_vllm_timing.py`, `inkling/eval_browsecomp_plus.py`, `inkling/eval_tau2_bench.py` |
| Table 4, Section 5.5 (`tab:main`, `tab_main_pareto.tex`: Ouro-2.6B Pareto vs. Original `n/n`) | `ouro/scripts/paper_numbers.py` (`main_table`, `main_gains`) → `paper_figs.py` | `ouro/runs_scripts/launch_aligned.sh`, `seed_main.sh`, `launch_x26_distill.sh` |
| Table 5, Section 5.6 (`tab:mechanism_ablation`: component ablation across Ouro-2.6B, fixed-depth `Inkling-2-Mini`, and variable-depth `TML-d24-varloop`) | `inkling/verify_paper_numbers.py` (`main_table`, `eval_official_exact_avg4.json`, `eval_official_exact.json`, `audit_dark_memory_and_geometry.py`) | `ouro/runs_scripts/launch_variant.sh`, `inkling/scripts/train_flagship_arms.sh` |

Every number quoted in the Ouro text has a check in `paper_numbers.py`; `compute` prints `!!` next to any that disagrees.
To regenerate the per-item scores themselves you need GPUs: train the LoopBridge adapters, run the evaluations, then `python ouro/scripts/paper_numbers.py export RUNS_DIR` collects the items used by the paper.

## Environment, models, data

```bash
cd environments/ouro && uv sync --extra eval && cd ../..   # core Ouro runtime (incl. math-verify) + lm-eval, evalplus, evaluate, matplotlib
```

The pinned `environments/ouro/pyproject.toml` / `uv.lock` covers the core PyTorch/Transformers/RULER/LongBench/`math-verify` runtime, and `--extra eval` installs `lm-eval`, `evalplus`, `evaluate`, and `matplotlib` (for CPU-only verification of every paper number and figure, `uv run --with numpy --with math-verify python inkling/verify_paper_numbers.py --with-ouro` and `uv run --with numpy --with matplotlib python ouro/scripts/paper_figs.py` require no GPU or `uv sync`). For the 26.4B sparse-MoE vLLM runtime, see `environments/inkling/requirements.txt`.

- **Released LoopBridge Checkpoints (Hugging Face & ModelScope, public, SHA256-verified — 24 live adapters; 2 SWE Stage-2 queued):**
  [Hugging Face (`yanghu819/LoopBridge`)](https://huggingface.co/yanghu819/LoopBridge) · [ModelScope (`torushy/LoopBridge`)](https://modelscope.cn/models/torushy/LoopBridge)
  (8 Ouro adapters: `ouro-2.6b/loopbridge`, `loopbridge-wide`, `loopbridge-onecache`; `ouro-2.6b-thinking/loopbridge`, `loopbridge-onecache`; `ouro-1.4b/loopbridge`, `loopbridge-onecache`; `ouro-1.4b-thinking/loopbridge-onecache`; plus **16 26.4B sparse-MoE adapters**: `tml-d24-varloop/loopbridge-4x3-kvonly-12m`, `loopbridge-4x2-kvonly-12m`, `loopbridge-4x2-onpolicy-24m`, `loopbridge-4x1-v8-hybrid-24m`, `loopbridge-4x1-24m`, `loopbridge-3x1-24m`, `loopbridge-4x2-v7-vonly-32m`, `loopbridge-4x3-v8-vonly-24m`, `loopbridge-5x3-kvonly-12m`, `loopbridge-4x3-onpolicy-12m`, `loopbridge-univ-0synth-18m`, `loopbridge-3x2-v2-48m`, `loopbridge-3x1-v2-48m`; and `inkling-2-mini/loopbridge-3x2-v2-48m`, `loopbridge-3x2-24m`, `loopbridge-3x1-24m`; SHA256s archived in `inkling/results/provenance.json` and `SHA256SUMS.txt` on both hosts).
- **Prepared Distillation & Eval Data (Hugging Face & ModelScope, public, SHA256-verified — 9 live archives; 1 SWE Stage-2 mix pending):**
  [Hugging Face (`yanghu819/LoopBridge-Data`)](https://huggingface.co/datasets/yanghu819/LoopBridge-Data) · [ModelScope (`torushy/LoopBridge-Data`)](https://modelscope.cn/datasets/torushy/LoopBridge-Data)
  (6 GPQA-free 26.4B corpora screened at build time with a pre-patch 4K-window 13-gram filter — post-hoc full-text audit identified 211/503 LBv2, 4/175 LCB, 7/100 MRCR, and 0/100 GraphWalks contiguous 20-token-ID matches against `v5` plus 196/503 LBv2 13-word matches [226/503 across all `v3` rows, 232/503 on `v8`], see `inkling/results/provenance.json`, `longbench_v2_overlap_audit.json`, and Appendix N; not agent-benchmark filtered; Stage-1 mixes include `1.95–7.21%` `APIGen-MT-5k` rows [`0.2–0.6%` tokens] and `~32–41%` custom MRCR/BFS templates except `nosynth`: `train-varloop-v5-onpolicy-t4.tar.gz`, `train-varloop-v5-t4.tar.gz`, `train-varloop-v5-nosynth-t4.tar.gz`, `train-varloop-v8-hybrid-t4.tar.gz`, `train-inkling-v3.tar.gz`, `train-mini-v4-gkd.tar.gz`; plus 1 un-decontaminated Ouro 48M training mix `mix-data-48m.tar.gz` [post-hoc 13-gram audited in Appendix G; note `fineweb_train.bin` inside `mix-data-48m.tar.gz` was packaged as a symlink to the staging host's 200M-token base FineWeb binary—materialize windows `0..239394` (`1.96 GB`) directly into the unpacked `mix-data-48m/` directory via `python ouro/prepare_adapter_data.py --model-path /path/to/Ouro-1.4B --output ./loopbridge-data/mix-data-48m --cache-dir ./hf_cache --fineweb-only --min-windows 239395`, or export `OURO_FINEWEB_BIN=/path/to/fineweb_train.bin`] and 2 Ouro evaluation sets `bench.tar.gz`, `bench-mini.tar.gz`).
- **Base Models (Hugging Face / ModelScope):**
  `ByteDance/Ouro-2.6B` ([ModelScope](https://modelscope.cn/models/bytedance-community/Ouro-2.6B)),
  `ByteDance/Ouro-1.4B` ([ModelScope](https://modelscope.cn/models/bytedance-community/Ouro-1.4B)),
  `ByteDance/Ouro-2.6B-Thinking` ([ModelScope](https://modelscope.cn/models/bytedance-community/Ouro-2.6B-Thinking)),
  `ByteDance/Ouro-1.4B-Thinking` ([ModelScope](https://modelscope.cn/models/bytedance-community/Ouro-1.4B-Thinking)),
  `thinkingmachines/TML-d24-varloop-research` ([Hugging Face](https://huggingface.co/thinkingmachines/TML-d24-varloop-research)),
  `thinkingmachines/Inkling-2-Mini` ([Hugging Face](https://huggingface.co/thinkingmachines/Inkling-2-Mini)),
  and `OpenLAIR/lev` (`Lev-1.4B`/`2.6B`/`3B` decision models for Appendix M).
  Note: the official Hugging Face release of `TML-d24-varloop-research` is the 19 GB quantized multimodal checkpoint (mixed 4-bit/8-bit MoE + BF16 projections) used directly for vLLM serving (historical cluster runs used `Python 3.11` with Thinking Machines' `vllm 0.35.0.dev0`; tooling & verification support `Python 3.11–3.12`; SWE-bench Phase-2 uses offline `swebench==4.1.0` grading components); PyTorch training (`inkling/train_inkling.py` / `inkling/swebench/train_chunked_jsd_oom.py`) uses a pre-staged ~49 GB BF16 text-only conversion (`TML-d24-varloop-bf16-text`, dequantized to BF16 with multimodal towers stripped; exact `vllm`/`torch`/`transformers` minor commits queued via `inkling/swebench/cluster_export_remaining.sh`).
- Training mix (48M KL tokens): `ouro/prepare_mix.py` (OpenThoughts, Tulu SFT, LongAlpaca, FineWeb-Edu; base models — requires `--base-data` prepared by `ouro/prepare_adapter_data.py --effective-kl-tokens 200000000` so FineWeb windows `230001..239394` exist, or materialize `fineweb_train.bin` directly into unpacked `mix-data-48m/` with `python ouro/prepare_adapter_data.py --model-path /path/to/Ouro-1.4B --output ./loopbridge-data/mix-data-48m --cache-dir ./hf_cache --fineweb-only --min-windows 239395`),
  `ouro/scripts/prepare_think_mix.py` (same samples in the thinking chat template).
- Benchmarks: `ouro/prepare_full_qa.py` (RULER 4K/8K/16K, 13 tasks × 500 rows, plus LongBench; the exact 520-row `ruler{4k,8k,16k}.jsonl` and 400-row `longbench.jsonl` evaluated in the paper are archived in `bench.tar.gz`), `ouro/prepare_helmet.py` (HELMET),
  `ouro/runs_scripts/mk_bench_mini.py` (the 1,108-row HELMET and 260-row RULER subsets). GSM8K, MMLU, MMLU-Pro,
  ARC-Challenge, BBH, HellaSwag, Winogrande, HumanEval+, MBPP+, and MATH-500 come from `lm-evaluation-harness`
  (`ouro/lmeval_tasks/` adds the zero-shot thinking tasks, evalplus local wrappers, and MATH-500). MATH-500 is scored on
  the final answer (last `\boxed{}`, else the Minerva closing sentence) with `math-verify` (`paper_numbers.py boxed`),
  not with `lm-eval`'s strict Minerva sentence match.

The Ouro launchers resolve `REPO_ROOT` and `SCRIPTS_DIR` automatically from their own location and default to `M=${M:-/dev/shm/big-small-ouro}` (models in `$M/model-2.6b`, …, data in `$M/mix-data-48m`, benchmarks in `$M/bench`, outputs in `$M/runs`); override `M` in the environment to use another storage root. GPQA-Diamond is read from a local CSV (`$M/gpqa-data/`, not redistributed), IFEval from `$M/ifeval-data/`, and EvalPlus chat tasks (`ouro/lmeval_tasks/evalplus_local/*.yaml`) from `$M/evalplus-data/` (originally `/root/.cache/evalplus/`). If re-running local `lm-eval` tasks from scratch under a different storage root, regenerate `gpqa_n_shot_local` / `humaneval_local` / `mbpp_local` / `evalplus_local` with `mk_gpqa_local.py`, `mk_code_local.py`, and `ouro/scripts/mk_evalplus_local.py`, and update `data_files` in `ifeval_local/ifeval_local.yaml`.

## Provenance

`ouro/results/provenance/` traces Ouro paper results to their runs: run manifests (`runs/`), evaluation configurations, software versions, times, training configurations and logs (`training/`), checkpoint SHA256 hashes, and the BBH early-stop traces (`outputs/`) checked by `paper_numbers.py` (see [`ouro/results/provenance/README.md`](ouro/results/provenance/README.md); bulk raw stdout logs and per-item output dumps stay in cold storage to keep the git checkout compact). Regenerate with `python ouro/scripts/provenance.py RUNS_DIR OUT_DIR` on each evaluation machine. 26.4B Inkling-2 checkpoint/dataset SHA256s and training run manifests are archived in `inkling/results/provenance.json`.

## Training (one GPU node, 1–8 GPUs per run)

| Checkpoint | Used for | Launcher |
|---|---|---|
| Ouro-2.6B LoopBridge `X26-a-universal` (`arm a`, main method) | Tables 4–5, Figs. 1–3, Fig. 9, Table 12, App. A/B/D/K | `launch_aligned.sh` (seeds 2/3: `ARM=a seed_main.sh`) |
| Ouro-2.6B wide-depth & trainable-prefill `X26-a-wide`, `X26-a-w8`, `X26-a-pf8` | Fig. 8, Tables 8–10 (App. B) | `launch_variant.sh wide / w8 / prefill` (`SEED=2,3`) |
| Ouro-2.6B ablations `X26-a-lora`, `X26-a-lora-r80`, `X26-a-fixed4-lora` | Table 5, Table 21a (rank 16 / rank 80 maps-frozen), App. L (fixed `m=4` LoRA) | `launch_variant.sh lora` (`RANK=80`), `launch_variant.sh fixed4` |
| Ouro-1.4B and Thinking LoopBridge `O14-a-universal`, `T26-a-universal` | Table 11, Table 15, Fig. 10, Table 17, Fig. 13, Table 19 | `launch_aligned_more.sh 14 / think`, `eval_think_aligned.sh`, `seed14.sh`, `fixed14.sh`, `think_seed.sh` |
| Ouro one-cache LoopBridge `X26-S-universal`, `T26-S-universal`, `O14-S-universal` (`arm S`) | Table 21a/b (`tab_build`, `tab_tokens`), Table 16 (`tab:models`), App. K/L | `launch_s.sh`, `launch_scale.sh`, `launch_think.sh`, `launch_think14.sh`, `ablate_tokens.sh` |
| LoRA distillation baseline `T26-Df-native22` (`arm D`, Thinking 2/2) | Table 17, Figs. 10 & 13, Table 19, timing | `launch_t26df.sh` |
| LoRA distillation baselines `X26-{E,D,H}48f-*`, `X14-{E,D}48f-*` (base 1/1, 2/2, 3/3) | Table 20, Table 21c (`tab_lr`), Table 15, Fig. 12, Table 18 | `launch_x26_distill.sh ARM GPUS PORT first` (`SIZE=14`, `RANK=80`, `LRS=0.3/3`), `after_x26_distill.sh`, `dist14r80.sh`, `dist26r80s3.sh` |
| Unrestricted key-map variant `X26-V-universal` | App. L (unrestricted vs. RoPE-commuting key maps against one-cache LoopBridge) | `launch_v.sh` |
| Lev continuations (untied arm and control, four seeds, 2× control) | Fig. 14, Table 22 (Sec. 5.5 & App. M) | `ouro/lev/train_rd.sh`, `ouro/lev/after_train.sh`, `lev_mn.sh`, `lev_mn_seeds.sh` |

## Evaluation

A configuration is a *condition* string: `native<n>` (Original `n/n`: unmodified model, `n` loops for prefill and decode), `a<m><n>` (or `a<m>x<n>pm` with folded maps for timing: LoopBridge, prefill `m`, decode `n`), or `S<m><n>` (one-cache LoopBridge); `E`/`D`/`H` are the tied-loop distillation baselines (`1/1`, `2/2`, `3/3`) and `V` is the Appendix L unrestricted key-map variant.

```bash
# lm-evaluation-harness through our runner
./ouro/runs_scripts/lm1.sh GPU X26-a41-math0shot - "path=$M/model-2.6b,condition=a41,checkpoint=$CK,max_length=16384" \
    "--tasks minerva_math500 --num_fewshot 0"
# RULER / HELMET with our scripts (evaluate_bench.py)
MODEL=$M/model-2.6b DATA=$M/bench BENCHES='ruler4k ruler8k ruler16k' ./ouro/runs_scripts/bench3.sh X26-a41f a41 $CK GPU 1
```

## Appendix elements → source

The main text (Figures 1–7, Tables 1–5) is mapped at the top of this file; this table maps every appendix figure (Figures 8–20) and table (Tables 6–32) to its runs and generators.

| Appendix item | Runs (launcher) | Computed by |
|---|---|---|
| Table 6 (`tab:impl`: implementation behind each result) | — | prose table in `paper/latex/main.tex` |
| Appendix A: Table 7 (`tab:time`, per-request time distributions; visual decomposition in Fig. 1a–b) | `time_controls.sh`, `time_sweep.sh`, `time_set2.sh`, `time_math0.sh`, `time_helmet.sh` | `paper_numbers.py` `time_breakdown` → `paper_figs.py tab_time` |
| Appendix B: Fig. 8 (`fig_depth`), Table 8 (`tab:plateau`), Table 9 (`tab:prefilltrn`), Table 10 (`tab:depthwide`) | `launch_variant.sh prefill / w8 / wide`, `sweep_depth.sh` | `prefill_trainable`, `plateau`, `depth_sweep` → `fig_depth`, `tab_plateau`, `tab_prefilltrn`, `tab_depthwide` |
| Appendix C: Table 11 (`tab:depth14`, Ouro-1.4B prefill depth) | `launch_aligned_more.sh 14` | `depth_sweep_14` → `tab_depth14` |
| Appendix D: Fig. 9 (`fig_taskmap_domains`), Fig. 10 (`fig_equal`, Ouro-2.6B-Thinking 4/2), Table 12 (`tab:alignedcells`, full 4×4 LoopBridge grid) | `launch_aligned.sh`, `eval_think_aligned.sh`, `launch_t26df.sh` | `aligned_cells`, `equal("a")` → `fig_taskmap_domains`, `fig_equal`, `tab_aligned` |
| Appendix E: Fig. 11 (`alg:loopbridge`, LoopBridge PyTorch pseudocode) | — | `ouro/adapter_model.py`, `ouro/single_bank.py` |
| Appendix F: Table 13 (`tab:related_compare`, structural related-work comparison) & Extended Related Work | — | prose & comparison table in `paper/latex/main.tex` |
| Appendix G: training details & 13-gram overlap audit | `ouro/scripts/overlap_audit.py` | `overlap_check` (`ouro/results/overlap/mix-data-48m.json`) |
| Appendix H: Table 14 (`tab:repro`, Ouro-2.6B 4/4 reproduction) | `ARM=a math0_q.sh`, `evalplus_q.sh` (+ `score_evalplus_all.sh`), `protocol_q.sh` | `repro` → `tab_repro` |
| Appendix I: Table 15 (`tab:main14`, Ouro-1.4B), Table 16 (`tab:models`, fixed-decoder comparison) | `launch_aligned_more.sh`, `launch_s.sh`, `launch_scale.sh`, `launch_think.sh`, `launch_think14.sh`, `t14_head.sh`, `seed14.sh`, `fixed14.sh`, `dist14r80.sh` | `main_table_14`, `comparisons` → `tab_main14` |
| Appendix J: Table 17 (`tab:think`, Fig. 10 in numbers) | `eval_think_aligned.sh`, `launch_t26df.sh`, `think_seed.sh` | `equal("a")` → `tab_equal("2.6B-T")` |
| Appendix K: Table 18 (`tab:batched`), Fig. 12 (`fig_batched`, B=1/8/32 frontiers), Table 19 (`tab:tbatched`), Fig. 13 (`fig_tbatched`) & 8K one-cache microbenchmark | `time_controls.sh`, `time_batch.sh`, `batch_set2.sh`, `time_batch_think.sh`, `time_more.sh`, `time_repeat.sh`, `time_small.sh`, `time_t26d.sh`, `time_think_aligned.sh`, `time_think_sweep.sh`, `tput_sb.sh`, `tput_aligned.sh`, `tput_ctx.sh`, `tput_batch.sh`, `e2e_latency.py` | `time_breakdown`, `batched_serving`, `thinking_batched`, `think_frontier`, `throughput`, `appendix_checks` → `fig_batched`, `tab_batched`, `tab_tbatched`, `fig_tbatched` |
| Appendix L: Tables 20–21 (`tab:ouro_controls`, `tab:ablate`), unrestricted key maps & fixed-depth `m=4` LoRA | `launch_v.sh`, `launch_s.sh`, `launch_fz.sh`, `launch_m.sh`, `launch_o.sh`, `launch_seed2.sh`, `seed2_q.sh`, `raw_q.sh`, `launch_variant.sh fixed4 / lora / lr`, `launch_x26_distill.sh`, `dist26r80s3.sh`, `ablate_tokens.sh` | `main_table`, `ablations`, `lr_check`, `lora80` → `tab_main`, `tab_build`, `tab_tokens`, `tab_lr` |
| Appendix M: Table 22 (`tab:lev`) & Fig. 14 (`fig_lev`, Lev decision models, both directions) | `ouro/lev/train_rd.sh`, `ouro/lev/after_train.sh`, `lev_mn.sh`, `lev_mn_seeds.sh` | `lev` → `tab_lev`, `fig_lev` |
| Appendix N: Figs. 15–19 (`fig_inkling_speed`, `fig_inkling_controls`, `fig_mrcr_decay`, `fig_hardware_pareto`, `fig_tts_pareto`), Tables 23–26 (`tab:official_align` official `top_p=1.0` card alignment, `tab:varloop` 31-arm `5×avg@4` VarLoop grid, `tab:mini` fixed-depth Mini grid, `tab:vllm_speed` vLLM throughput/Poisson/KV grid, plus dark-memory CV) | `inkling/scripts/train_flagship_arms.sh`, `run_official_topp1.sh`, `run_pareto_frontier_suite.sh`, `run_gpqa_tts_pareto.sh`, `inkling/prepare_official_exact.py`, `eval_vllm.py`, `bench_vllm_timing.py`, `bench_poisson_capacity.py`, `audit_dark_memory_and_geometry.py` | `inkling/verify_paper_numbers.py`, `inkling/audit_dark_memory_and_geometry.py`, `inkling/make_figs.py` |
| Appendix O: Fig. 20 (`fig_cost_per_solved`), Tables 27–29 (`tab:browsecomp` BrowseComp-Plus avg@2 [16,600 core eps] + `m=4..6` scout, `tab:tau2` external `Qwen3-235B` `τ²-bench avg@4` [13,344 eps], `tab:mt_systems` isolated 8-GPU single-GPU-per-arm live Policy I-exact & physical VRAM hero matrix) | `inkling/scripts/run_browsecomp_plus.sh`, `run_tau2_qwen235b.sh`, `run_systems_hero.sh` | `inkling/verify_paper_numbers.py`, `inkling/make_figs.py` |
| Appendix P: Tables 30–32 (`tab:swe_full` Full-500 & Blind-450 2-decimal audit, `tab:swe_buckets_full` full 5-bucket + Common-239 audit, `tab:swe_ablations` `Dev-50` & short-budget ablations), offline `swebench==4.1.0` grader audit, and negative results (`Adapt-64K`, text-only `Best-of-K`, self-speculative probes) | `inkling/swebench/{build_agentic_data,generate_onpolicy_suffixes,train_chunked_jsd_oom,vllm_loopbridge_dualgraph,eval_swebench_minimal}.py` | `inkling/verify_paper_numbers.py`, `inkling/swebench/verify_swebench_metrics.py`, `paper/make_swe_figs.py` (`inkling/results/swebench/`, `eval_swebench_verified.json`) |
| Appendix Q: Reproducibility, provenance manifest, from-scratch re-runs & single-bank exactness checks | `verify_q.sh`, `inkling/verify_paper_numbers.py`, `inkling/audit_dark_memory_and_geometry.py`, `ouro/scripts/verify_compare.py`, `check_aligned_runner.py`, `single_bank_check.py`, `check_replay_scorer.py` | `ouro/results/verify_rerun.txt`, `inkling/results/provenance.json` |
| Paper PDF, standalone ACL review draft, README heroes, and arXiv package | — | in order: `paper_numbers.py compute`, `paper_figs.py`, `inkling/make_figs.py`, `paper/make_swe_figs.py`, `docs/assets/make_teaser.py`, `inkling/verify_paper_numbers.py --with-ouro`, `paper/build_arxiv.py`, and `(cd acl && python3 blind450.py && tectonic --reruns 3 main.tex)` |

### 26.4B Sparse-MoE vLLM Commands (`inkling/`)

Requires Thinking Machines' official vLLM runtime (`vllm`, PyTorch + CUDA, NVIDIA GPU; see `environments/inkling/requirements.txt`). When you run `python -m inkling.vllm_loopbridge serve`, the launcher auto-generates a small `sitecustomize.py` bootstrap directory in a temporary folder and prepends it to `PYTHONPATH` so the vLLM patch activates inside both the API server and spawned `EngineCore` workers without modifying the venv (optional: `python -m inkling.vllm_loopbridge install-hook` writes an equivalent `.pth` file).

```bash
# 1. Single-command CPU verification of 2,656 assertions (incl. 4,500 SWE per-item rows, Non-Dev-308/447/306 sensitivity, acl/ review checks & 20-token-ID / 13-word overlap audit), Ouro statistics, unit tests & dark-memory CV
uv run --with numpy --with math-verify python inkling/verify_paper_numbers.py --with-ouro
python3 inkling/swebench/verify_swebench_metrics.py \
    --csv inkling/results/swebench/swebench_per_item_baselines.csv inkling/results/swebench/swebench_per_item_loopbridge.csv \
    --dev50 inkling/results/swebench/dev50_ids.json | head -n 40
uv run --with numpy python inkling/audit_dark_memory_and_geometry.py dark_memory
uv run --with numpy --with math-verify python inkling/test_scorers.py
uv run --with numpy --with matplotlib python inkling/make_figs.py

# 2. Download the 24 live checkpoints & 9 dataset archives from Hugging Face (or ModelScope mirror) and extract .tar.gz
hf download yanghu819/LoopBridge --local-dir ./checkpoints
hf download --repo-type dataset yanghu819/LoopBridge-Data --local-dir ./data_ms
# ModelScope mirror:
#   modelscope download --model torushy/LoopBridge --local_dir ./checkpoints
#   modelscope download --dataset torushy/LoopBridge-Data --local_dir ./data_ms
for f in ./data_ms/*.tar.gz; do tar -xzf "$f" -C ./data_ms; done

# 3. Prepare exact official 256K-1M evaluation splits directly from Hugging Face
#    (Requires HF_TOKEN with gated access to Idavidrein/gpqa; rebuilds the identical 175 Jan-Apr 2025 problems of
#    LiveCodeBench test6.jsonl @ 0fe84c39 evaluated across all 31 archived arms. Note: historical runs used pre-staged
#    inputs whose exact prompt header and private-test cap [7,000 uncapped vs 4,655 with --lcb-max-private-tests 25]
#    were not archived, and archived LCB scores predated the stdin Decimal & functional exact-integer fixes in inkling/scoring.py)
export HF_TOKEN=hf_...
python -m inkling.prepare_official_exact --model-path /path/to/TML-d24-varloop-research --output ./eval_official_exact --from-hf

# 4. Example training command (4/3 KV-only; independent of the 4/2 serving example in Steps 5a/5b/6 below;
#    see inkling/scripts/train_flagship_arms.sh for every flagship arm).
#    Note: PyTorch training (--model-path) expects the local BF16 text-only weights of TML-d24-varloop-research;
#    vLLM serving (Steps 5a/5b/6/8 serve) uses the official 19 GB mixed-precision quantized checkpoint directly.
torchrun --standalone --nproc_per_node=8 -m inkling.train_inkling \
    --model-path /path/to/TML-d24-varloop-bf16-text --data ./data_ms/train_varloop_v5_onpolicy_t4/train.jsonl \
    --output ./runs/vl_lb_4_3_kvonly_12m --mode loopbridge --cells 4x3 --teacher-passes 4 \
    --pass-pairing anchored --lora-rank 0 --kv-map-layers global --no-router --no-attnres --no-rel-sink \
    --jsd-beta 0.0 --micro 1 --global-batch 32 --length-bucket \
    --planned-tokens 12000000 --stop-tokens 12000000 --save-every-m 12 --peak-lr 1e-4 --min-lr 1e-5

# 5a. Example serving command (4/2 KV-only, downloaded from HF/MS in Step 2) for 512K uncapped single-turn eval (Step 6; Tables 3 & 23)
#     Uses --multi-turn-policy reprefill + --max-model-len 1048576 so 512K MRCR prompts + 131K outputs fit without HTTP 400
python -m inkling.vllm_loopbridge serve --model /path/to/TML-d24-varloop-research --mode loopbridge \
    --checkpoint ./checkpoints/tml-d24-varloop/loopbridge-4x2-kvonly-12m/checkpoint-12m.pt \
    --m 4 --n 2 --pass-pairing anchored --multi-turn-policy reprefill \
    --max-model-len 1048576 --gpu-memory-utilization 0.94 --port 8000

# 5b. Example serving command (4/2 KV-only) for multi-turn agents with Policy I-exact APC (Tables 27-29 & SWE-bench)
#     (Run separately from 5a; auto-sizes gpu_memory_utilization to fit static Global-3 shadow buffers)
python -m inkling.vllm_loopbridge serve --model /path/to/TML-d24-varloop-research --mode loopbridge \
    --checkpoint ./checkpoints/tml-d24-varloop/loopbridge-4x2-kvonly-12m/checkpoint-12m.pt \
    --m 4 --n 2 --pass-pairing anchored --multi-turn-policy inc_exact --enable-prefix-caching \
    --max-model-len 262144 --port 8001

# 6. Run official uncapped top_p=1.0, T=1.0, avg@4 single-turn evaluation against Step 5a (Table 3 & Table 23)
#    Use a distinct --output directory per arm (e.g., ./eval_out_lb_4x2_kvonly) to avoid resuming into another arm's files
python -m inkling.eval_vllm --urls http://127.0.0.1:8000 --model /path/to/TML-d24-varloop-research \
    --data ./eval_official_exact --output ./eval_out_lb_4x2_kvonly --n-samples 4 --temperature 1.0 --top-p 1.0 --seed 42 \
    --max-new-tokens-map gpqa_diamond_high=131072,graphwalks_bfs_256k=196608,mrcr_8n_256k_512k=131072 \
    --benches gpqa_diamond_high graphwalks_bfs_256k mrcr_8n_256k_512k

# 7. Full-suite portable 8-GPU launchers (Tables 3, 23, 26-29 & Figures 7, 17-20)
#    inkling/scripts/train_flagship_arms.sh
#    inkling/scripts/run_official_topp1.sh
#    inkling/scripts/run_pareto_frontier_suite.sh  # 4K/64K hardware serving Pareto + <=80 GiB VRAM check + 16K-256K MRCR decay
#    inkling/scripts/run_gpqa_tts_pareto.sh        # GPQA Diamond effort scaling (low/med/high) + avg@8 Maj@1..8
#    inkling/scripts/run_browsecomp_plus.sh        # expects BC_DATA with Tevatron/browsecomp-plus queries_ds/ & corpus_ds/
#    inkling/scripts/run_tau2_qwen235b.sh          # requires editable tau2-bench install + TAU2_DATA_DIR
#    inkling/scripts/run_systems_hero.sh

# 8. SWE-bench Verified end-to-end data construction, training, serving, and evaluation (inkling/swebench/reproduce_commands.sh)
#    All per-item Full-500/Blind-450 CSVs (4,500 rows), dev50_ids.json, holm16_mcnemar.csv, verbatim grader/error logs,
#    and sanitized data/training/serving/evaluation scripts are committed in inkling/results/swebench/ and inkling/swebench/.
#    Stage-2 prefixes come from MIT-licensed zgcagi/ZGCM-1.5-Data (deepswe_train, swe_atlas_qna_train, nl2repo_train);
#    the 2 Stage-2 checkpoints (lb_4_1_agent_v10 [732.8 MB], distilled_1_1_35m), raw JSONL mix, and 9-arm patch tarball
#    are queued for cluster upload (inkling/swebench/cluster_export_remaining.sh):
torchrun --standalone --nproc_per_node=8 -m inkling.train_inkling \
    --model-path /path/to/TML-d24-varloop-bf16-text --data ./data_ms/mix_agentic_v10_onpolicy.jsonl \
    --output ./runs/loopbridge-4x1-agent-v10 \
    --init-ckpt ./checkpoints/tml-d24-varloop/loopbridge-4x1-v8-hybrid-24m/checkpoint-24m.pt \
    --micro 1 --global-batch 32 --length-bucket --mode loopbridge --cells 4x1 --teacher-passes 4 \
    --pass-pairing tail --planned-tokens 11000000 --stop-tokens 11000000 --lora-rank 128 \
    --kv-map-layers global --freeze-sink --jsd-beta 0.30 --peak-lr 5e-5 --min-lr 5e-6 --seed 41847

# Equal-budget Distilled 1/1 (35M tok, 78.23M params): Stage-1 (24M) + Stage-2 (11M) with identical stream & LR schedule
torchrun --standalone --nproc_per_node=8 -m inkling.train_inkling \
    --model-path /path/to/TML-d24-varloop-bf16-text --data ./data_ms/train_varloop_v8_hybrid_t4/train.jsonl \
    --output ./runs/distilled-1x1-35m/stage1 --micro 1 --global-batch 32 --length-bucket \
    --mode distilled --cells 1x1 --teacher-passes 4 --pass-pairing tail \
    --planned-tokens 24000000 --stop-tokens 24000000 --lora-rank 128 --kv-map-layers global \
    --freeze-sink --jsd-beta 0.30 --gradient-checkpointing --peak-lr 1.5e-4 --min-lr 1.5e-5 --seed 31847
torchrun --standalone --nproc_per_node=8 -m inkling.train_inkling \
    --model-path /path/to/TML-d24-varloop-bf16-text --data ./data_ms/mix_agentic_v10_onpolicy.jsonl \
    --output ./runs/distilled-1x1-35m/stage2 --init-ckpt ./runs/distilled-1x1-35m/stage1/checkpoint-24m.pt \
    --micro 1 --global-batch 32 --length-bucket --mode distilled --cells 1x1 --teacher-passes 4 --pass-pairing tail \
    --planned-tokens 11000000 --stop-tokens 11000000 --lora-rank 128 --kv-map-layers global \
    --freeze-sink --jsd-beta 0.30 --gradient-checkpointing --peak-lr 5e-5 --min-lr 5e-6 --seed 41847

# Serve Stage-2 LB 4/1 (Agent-v10) with Policy I-exact APC & PIECEWISE/twin-G_full prefill guards
python -m inkling.vllm_loopbridge serve --model /path/to/TML-d24-varloop-research --mode loopbridge --m 4 --n 1 \
    --pass-pairing tail --checkpoint ./runs/loopbridge-4x1-agent-v10/checkpoint-11m.pt \
    --multi-turn-policy inc_exact --enable-prefix-caching --port 8000 --max-model-len 262144

# Serve Distilled 1/1 (mode=distilled merges LoRA in-place with full APC & GPU util)
python -m inkling.vllm_loopbridge serve --model /path/to/TML-d24-varloop-research --mode distilled --m 1 --n 1 \
    --checkpoint ./runs/distilled-1x1-35m/stage2/checkpoint-11m.pt \
    --enable-prefix-caching --gpu-memory-utilization 0.90 --port 8000 --max-model-len 262144
```

`paper_numbers.py compute` checks every number quoted in the Ouro text against hard-coded expectations and reports any mismatch with `!!` (must end with `0 printed values differ`).

## Helpers

`grid_worker.sh` (queue runner), `wait_gpus.sh` (start a job when `K` GPUs are free), `lm1.sh` (one `lm-evaluation-harness` job), `bench3.sh` (RULER / HELMET shards), `run_mix2.sh` (training), `mk_code_local.py` and `mk_gpqa_local.py` (local task files), `ouro/lev/levbench_compare.py` (Lev comparisons), `launch_think_o.sh` (shared answer KV, Thinking), `mn_low_prefill.sh` / `mn_math_grid.sh` / `sweep_think.sh` (supplementary `m/n` grid slices), `inkling/test_model.py` (26.4B PyTorch parity & KV-bridge unit tests), and `inkling/bench_multiturn_systems.py` (isolated multi-turn Policy I-exact latency/VRAM bench). Historical cluster queue files recording the original Ouro grid runs are archived in `ouro/runs_scripts/queues/` (for provenance, not portable queues), and remaining legacy training-arm branches are documented in [`docs/DEPRECATED.md`](docs/DEPRECATED.md).

## What is not here

- **Raw sample logs & checkpoints:** Raw `lm-evaluation-harness` sample files (16 GB), raw SWE-bench trajectories/patches, and trained Lev adapter weights (in private cold archive, see `docs/ARCHIVE.md`) are not checked into git. Committed per-item scores recompute all Ouro, Lev, Inkling single-turn, LongBench v2 clean-split (`longbench_v2_overlap_audit.json`), BrowseComp-Plus, τ²-bench, **SWE-bench Verified (4,500 rows across 9 Full-500 runs)**, TTS, and dark-memory statistics on CPU.
- **Pending release approval / cluster export:** The 2 Stage-2 SWE-bench checkpoints (`lb_4_1_agent_v10/checkpoint-11m.pt` [732.8 MB], `distilled_1_1_35m/stage2/checkpoint-11m.pt`), raw tokenized `mix_agentic_v10_onpolicy.jsonl` (reconstructible from MIT-licensed `zgcagi/ZGCM-1.5-Data` via `inkling/swebench/{build_agentic_data,generate_onpolicy_suffixes}.py`), the 9-arm patch tarball (`~3 MB` compressed), per-turn cumulative `input_tokens` & Dev-50 per-item rows, and exact `vllm 0.35.0.dev0` / `torch` / `transformers` commit hashes are queued via `inkling/swebench/cluster_export_remaining.sh` pending release approval; PyTorch training uses a pre-staged ~49 GB BF16 text-only conversion of `TML-d24-varloop-research` without a local conversion script.
- **Hardware dependence:** Wall-clock timings use two single-GPU classes—higher-throughput **GPU-A** (Ouro, Lev, 26.4B single-turn, BrowseComp-Plus, τ²-bench, and isolated live vLLM serving sweeps) and lower-throughput **GPU-B** (SWE-bench Verified); every latency comparison and speedup is computed strictly within the same GPU class and harness.
