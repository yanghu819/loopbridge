# Reproducing the paper

> **Quick jump:** [Main-text map](#main-text-results-and-where-they-come-from) · [Environment & data](#environment-models-data) · [Provenance](#provenance) · [Training](#training-one-gpu-node-18-gpus-per-run) · [Evaluation](#evaluation) · [Appendix map](#appendix-elements--source)

The paper's numbers come from these places, all in this commit:

1. **Per-item scores** (`ouro/results/items/`): one file per evaluation run used by the paper (item id → score).
   `python ouro/scripts/paper_numbers.py compute` recomputes every paired comparison, interval and mean in the tables
   and text (paired bootstrap, 5,000 resamples, seed 0) and writes `ouro/results/paper_numbers.json`. It needs numpy and math-verify (Python 3.10+;
   MATH-500 answers are scored with math-verify).
2. **Timing records** (`ouro/results/e2e/`, `ouro/results/throughput-sb4/`): the end-to-end timing table, time ratios
   and decode throughput, also recomputed by `paper_numbers.py compute`.
3. **Decision-model records** (`ouro/results/lev/`): per-depth LevBench development outputs for the Lev appendix.
4. **26.4B sparse-MoE Day-0 vLLM & multi-turn agentic records** (`inkling/results/eval_swebench_verified.json`, `eval_official_align_topp1.json`, `eval_mrcr_capacity_decay.json`, `eval_hardware_pareto_b300.json`, `eval_gpqa_tts_pareto.json`, `eval_browsecomp_agent_tts.json`, `eval_browsecomp_plus_v2_avg2.json`, `eval_browsecomp_plus_s100_extended.json`, `eval_browsecomp_plus_v2.json`, `eval_tau2_bench_qwen235b_avg4.json`, `eval_b300_systems_hero.json`, `provenance.json`, plus Appendix controls in `eval_official_exact_avg4.json`, `eval_official_exact.json`, `eval_vllm_*.json`, `vllm_sse_*.json`, `poisson_saturated_rebuttal.json`, `systems_rebuttal/`, `multiturn_systems_iex_b300.json`, `multiturn_systems_b300.json`, and `eval_tau2_bench_v2_avg4.json`):
   Full-500 & disjoint Blind-450 **SWE-bench Verified** (`N=500`, 3-seed `N=1,500` on `LB 4/1 Agent-v10`, exact token-for-token equal-budget `Distilled 1/1 (35M)` causal control, exogenous `binary 128K (131,072-token)` context buckets, `Common-239` token-inflation decomposition, `pilot50` ablations, and forensic offline grader audit in `eval_swebench_verified.json`), unified official uncapped `T=1.0, top_p=1.0, avg@4` single-turn scores (`GPQA Diamond` 198×4, `GraphWalks BFS 256K` 100×4, `MRCR v2 8n 256K–512K` 100×4; all 6/6 native models = 18/18 official cards + zero-parameter `TF 4/3 Anchored` + LoopBridge `3/1, 4/1 v8/v3, 4/2 r=0, 4/2 +LoRA, 4/2 V-only, 4/3 r=0, 4/3 V-only, 4/3 +LoRA, 5/3 r=0`), 5-bucket MRCR v2 8-needle capacity decay (`16K–512K`, `eval_mrcr_capacity_decay.json`), single-GPU hardware serving Pareto (`4K B=1→64`, `64K B=1→8`, plus `≤80 GiB` VRAM verification in `eval_hardware_pareto_b300.json`), parallel test-time scaling (`eval_gpqa_tts_pareto.json` `Maj@1..8` & `eval_browsecomp_agent_tts.json` `SymConf@1..4` + `m=4,5,6` prefill scout), full **BrowseComp-Plus avg@2** (`N=830×2 × 10 arms = 16,600` core episodes, external `Qwen3-32B-FP8` blind judge, `0` parse errors + seed-100 OOD `5/3` probe), full **external `Qwen3-235B` τ²-bench avg@4** (`N=278×4 × 12 arms = 13,344` episodes, `0` errors / `0` truncations), isolated 8-GPU single-GPU-per-arm live vLLM systems & physical VRAM hero matrix (`eval_b300_systems_hero.json`), and Appendix N 65K-cap controlled `5×avg@4` sweeps (31 arms = 133,424 rollouts).
   `uv run --with numpy --with math-verify python inkling/verify_paper_numbers.py --with-ouro` asserts **0 discrepancies across all 1,892 printed Inkling/SWE-bench/TTS/LaTeX assertions plus full Ouro statistics** in one command; `uv run --with numpy --with matplotlib python paper/make_swe_figs.py` redraws `fig_swe_pareto_causal.{pdf,png}` and `fig_swe_mechanism_decomp.{pdf,png}`; `uv run --with numpy --with matplotlib python inkling/make_figs.py` recomputes every 26.4B and multi-turn item-clustered paired bootstrap 95% CI (5,000 resamples, seed 0) and redraws `fig_inkling_main`, `fig_multiturn_agentic`, `fig_inkling_speed`, `fig_inkling_controls`, `fig_mrcr_decay`, `fig_hardware_pareto`, `fig_tts_pareto`, and `fig_cost_per_solved`.

`ouro/scripts/paper_figs.py` draws `fig_tps_teaser`, `fig_depth`, `fig_taskmap_domains`, `fig_equal`, `fig_batched`, `fig_tbatched`, and `fig_lev` (plus generated Ouro tables) from `paper_numbers.json`.

## Main-text results and where they come from

| Paper item | `paper_numbers.py` function | Runs (launcher in `ouro/runs_scripts/`) |
|---|---|---|
| Figure 1 (`fig_tps_teaser`: 2×2 4-panel `m/n` Accuracy–Speed Pareto across SWE-bench Verified, Search/Tool Agents, 26.4B Single-Turn, and Ouro-2.6B) | `aligned_cells`, `time_breakdown`, `eval_swebench_verified.json`, `eval_official_align_topp1.json`, `vllm_sse_vl_*_long.json`, `eval_browsecomp_plus_v2_avg2.json`, `eval_tau2_bench_qwen235b_avg4.json` | `launch_aligned.sh`, `time_controls.sh`, `time_sweep.sh`, Inkling Day-0 vLLM evals/timing (`paper_figs.fig_tps_teaser`) |
| Figure 2 (Asymmetric loop inference & LoopBridge architecture `fig0_method`, pseudocode in Appendix E) | `time_breakdown` | `ouro/adapter_model.py`, `ouro/batched.py`, `inkling/vllm_loopbridge.py` |
| Figures 3–4, Tables 1–2, Section 5.2 (`fig_swe_pareto_causal`, `fig_swe_mechanism_decomp`, `tab:swe_main`, `tab:swe_buckets_common`: SWE-bench Verified Full 500 & Blind-450, equal-budget `Distilled 1/1 (35M)` causal proof, exogenous `binary 128K` scaling, `Common-239`) | `paper/make_swe_figs.py`, `inkling/verify_paper_numbers.py` (`eval_swebench_verified.json`) | `inkling/train_inkling.py --init-ckpt`, `inkling/vllm_loopbridge.py` (`PIECEWISE` + `G_full` fix), decoupled `swebench==4.1.0` |
| Figure 5, Section 5.3 (`fig_inkling_main`: 26.4B Inkling-2 unified official `top_p=1.0` single-turn Pareto frontier; matched KD controls & MRCR decay in App. N) | `inkling/make_figs.py` | `inkling/train_inkling.py`, `inkling/eval_vllm.py`, `inkling/bench_vllm_timing.py` |
| Figure 6, Section 5.4 (`fig_multiturn_agentic`: BrowseComp-Plus avg@2, external `Qwen3-235B` `τ²-bench avg@4`, KV-bound 64K hardware serving Pareto; Appendix O) | `inkling/make_figs.py` | `inkling/eval_browsecomp_plus.py`, `inkling/eval_tau2_bench.py`, `inkling/scripts/run_pareto_frontier_suite.sh`, `inkling/bench_b300_hero.py` |
| Table 3, Sections 5.3–5.4 (`tab:inkling_pareto`, unified 26.4B official `top_p=1.0` single-turn & search/tool agentic summary) | `inkling/make_figs.py` | `inkling/eval_vllm.py`, `inkling/bench_vllm_timing.py`, `inkling/eval_browsecomp_plus.py`, `inkling/eval_tau2_bench.py` |
| Table 4, Section 5.5 (`tab_main_pareto`, Ouro-2.6B Pareto vs. Original `n/n`; Distilled r16/r80 & ablations in App. L) | `main_table`, `main_gains`, `ablations`, `lr_check`, `lora80` | `launch_aligned.sh`, `seed_main.sh`, `launch_x26_distill.sh`, `launch_variant.sh lora`, `ablate_tokens.sh` |
| Table 5, Section 5.6 (`tab:mechanism_ablation`, 4-factor causal ablation across Ouro-2.6B, fixed-depth Inkling-2-Mini, and variable-depth `TML-d24-varloop`) | `main_table`, `eval_official_exact_avg4.json`, `eval_official_exact.json`, `audit_dark_memory_and_geometry.py` | `inkling/verify_paper_numbers.py` (`verify_table3_mechanism`) |
| Appendix A: Table 7 (per-request time split; visual bar in Figure 2 top) | `time_breakdown`, `budget_pairs`, `time_matched` | `time_controls.sh` (folded maps `a<m>x<n>pm`) |
| Appendix Figure 7 & Tables 8–10 (prefill depth sweep & trainable prefill, Appendix B) | `depth_sweep`, `depth_gains`, `same_weights`, `plateau`, `prefill_trainable` | `sweep_depth.sh`, `launch_variant.sh wide / w8 / prefill`, `seed_main.sh ARM=a CELLS="11 12"` |
| Appendix Figure 8 & Table 12 (per-domain 4×4 delta heatmap `fig_taskmap_domains` & all 11 benchmarks) | `aligned_cells` | `launch_aligned.sh` grid evaluations |
| Appendix Tables 15–17 & Figure 9 (Ouro-1.4B & Thinking models) | `main_table_14`, `equal_aligned`, `same_weights` | `launch_aligned_more.sh`, `eval_think_aligned.sh`, `launch_t26df.sh` |
| Appendix Figures 11–12 & Tables 18–19 (B=1/8/32 wall-time frontiers, Thinking batched GSM8K & 8K decode microbenchmark) | `time_breakdown`, `batched_serving`, `thinking_batched`, `think_frontier`, `throughput` | `time_controls.sh`, `time_batch.sh`, Thinking continuous-batching runs, `tput_*.sh` |
| Appendix Figure 13 & Table 22 (Lev decision models, Appendix M) | `lev` | Lev scripts (`ouro/lev/train_rd.sh`, `lev_mn.sh`) |
| Appendix Table 9 (Trainable prefill, Appendix B) | `prefill_trainable` | `launch_variant.sh prefill / w8` (`SEED=2,3`) |
| Appendix L (Design variants: unrestricted key maps & fixed-depth `m=4` LoRA) | `main_table`, `CMP` (Tables 20–21), `time_breakdown`, `batched_serving` | `launch_variant.sh fixed4`, `launch_v.sh` |
| Appendix H (MATH-500 exemplar check & Table 13 reproduction) | `repro`, `CMP` rows "Aligned MATH" | `math0_q.sh ARM=a` |

Every number quoted in the text has a check in `paper_numbers.py`; `compute` prints `!!` next to any that disagrees.

To regenerate the per-item scores themselves you need GPUs: train the LoopBridge adapters, run the evaluations, then
`python ouro/scripts/paper_numbers.py export RUNS_DIR` collects exactly the items the paper uses.

## Environment, models, data

```bash
cd environments/ouro && uv sync --extra eval && cd ../..   # core Ouro runtime + lm-eval, evalplus, math-verify, matplotlib
```

The pinned `environments/ouro/pyproject.toml` / `uv.lock` covers the core PyTorch/Transformers/RULER/LongBench runtime, and `--extra eval` installs `lm-eval`, `evalplus`, `math-verify`, and `matplotlib` (for CPU-only verification of every paper number and figure, `uv run --with numpy --with math-verify python inkling/verify_paper_numbers.py --with-ouro` and `uv run --with numpy --with matplotlib python ouro/scripts/paper_figs.py` require no GPU or `uv sync`). For the 26.4B sparse-MoE Day-0 vLLM runtime, see `environments/inkling/requirements.txt`.

- **Released LoopBridge Checkpoints (Hugging Face & ModelScope, public, SHA256-verified — 24 adapters):**
  [Hugging Face (`yanghu819/LoopBridge`)](https://huggingface.co/yanghu819/LoopBridge) · [ModelScope (`torushy/LoopBridge`)](https://modelscope.cn/models/torushy/LoopBridge)
  (8 Ouro adapters: `ouro-2.6b/loopbridge`, `loopbridge-wide`, `loopbridge-onecache`; `ouro-2.6b-thinking/loopbridge`, `loopbridge-onecache`; `ouro-1.4b/loopbridge`, `loopbridge-onecache`; `ouro-1.4b-thinking/loopbridge-onecache`; plus **16 26.4B sparse-MoE adapters**: flagship `tml-d24-varloop/loopbridge-4x3-kvonly-12m`, `loopbridge-4x2-kvonly-12m`, `loopbridge-4x2-onpolicy-24m`, `loopbridge-4x1-v8-hybrid-24m`, `loopbridge-4x1-24m`, `loopbridge-3x1-24m`, `loopbridge-4x2-v7-vonly-32m`, `loopbridge-4x3-v8-vonly-24m`, `loopbridge-5x3-kvonly-12m`, `loopbridge-4x3-onpolicy-12m`, `loopbridge-univ-0synth-18m`, `loopbridge-3x2-v2-48m`, `loopbridge-3x1-v2-48m`; and `inkling-2-mini/loopbridge-3x2-v2-48m`, `loopbridge-3x2-24m`, `loopbridge-3x1-24m`; byte-exact SHA256s archived in `inkling/results/provenance.json` and `SHA256SUMS.txt` on both Hugging Face and ModelScope).
- **Prepared Distillation & Eval Data (Hugging Face & ModelScope, public, SHA256-verified — 9 archives):**
  [Hugging Face (`yanghu819/LoopBridge-Data`)](https://huggingface.co/datasets/yanghu819/LoopBridge-Data) · [ModelScope (`torushy/LoopBridge-Data`)](https://modelscope.cn/datasets/torushy/LoopBridge-Data)
  (6 GPQA-free, 13-gram-decontaminated 26.4B Inkling-2/VarLoop corpora: `train-varloop-v5-onpolicy-t4.tar.gz`, `train-varloop-v5-t4.tar.gz`, `train-varloop-v5-nosynth-t4.tar.gz`, `train-varloop-v8-hybrid-t4.tar.gz`, `train-inkling-v3.tar.gz`, `train-mini-v4-gkd.tar.gz`; plus 1 Ouro 48M training mix `mix-data-48m.tar.gz` [post-hoc 13-gram audited in Appendix G] and 2 Ouro evaluation sets `bench.tar.gz`, `bench-mini.tar.gz`).
- **Base Models (Hugging Face / ModelScope):**
  `ByteDance/Ouro-2.6B` ([ModelScope](https://modelscope.cn/models/bytedance-community/Ouro-2.6B)),
  `ByteDance/Ouro-1.4B` ([ModelScope](https://modelscope.cn/models/bytedance-community/Ouro-1.4B)),
  `ByteDance/Ouro-2.6B-Thinking` ([ModelScope](https://modelscope.cn/models/bytedance-community/Ouro-2.6B-Thinking)),
  `ByteDance/Ouro-1.4B-Thinking` ([ModelScope](https://modelscope.cn/models/bytedance-community/Ouro-1.4B-Thinking)),
  `thinkingmachines/TML-d24-varloop-research` ([Hugging Face](https://huggingface.co/thinkingmachines/TML-d24-varloop-research)),
  `thinkingmachines/Inkling-2-Mini` ([Hugging Face](https://huggingface.co/thinkingmachines/Inkling-2-Mini)).
- Training mix (48M KL tokens): `ouro/prepare_mix.py` (OpenThoughts, Tulu SFT, LongAlpaca, FineWeb-Edu; base models),
  `ouro/scripts/prepare_think_mix.py` (same samples in the thinking chat template).
- Benchmarks: `ouro/prepare_full_qa.py` (RULER 4K/8K/16K, 13 tasks x 500 rows), `ouro/prepare_helmet.py` (HELMET),
  `ouro/runs_scripts/mk_bench_mini.py` (the 1,108-row HELMET and 260-row RULER subsets). GSM8K, MMLU, MMLU-Pro,
  ARC-Challenge, BBH, HellaSwag, Winogrande, HumanEval+, MBPP+ and MATH-500 come from lm-evaluation-harness
  (`ouro/lmeval_tasks/` adds the zero-shot thinking tasks, evalplus local wrappers and MATH-500). MATH-500 is scored on
  the final answer (last `\boxed{}`, else the Minerva closing sentence) with `math-verify` (`paper_numbers.py boxed`),
  not with lm-eval's strict Minerva sentence match.

The core Ouro launchers (`lm1.sh`, `bench3.sh`, `run_mix2.sh`) resolve `REPO_ROOT` automatically from their own location and default to `M=${M:-/dev/shm/big-small-ouro}` (models in `$M/model-2.6b`, …, data in `$M/mix-data-48m`, benchmarks in `$M/bench`, outputs in `$M/runs`); override `M` in the environment to use another storage root. GPQA-Diamond is read from a local CSV (`$M/gpqa-data/`, not redistributed) and IFEval from `$M/ifeval-data/`; if re-running local `lm-eval` tasks (`ouro/lmeval_tasks/gpqa_n_shot_local`, `ifeval_local`, `humaneval_local`, `mbpp_local`, `evalplus_local`) from scratch under a different `M`, update the `data_files` path in those YAML templates (or regenerate them with `mk_gpqa_local.py` / `mk_code_local.py`).

## Provenance

`ouro/results/provenance/` traces paper results to their runs: run manifests, evaluation configurations and software
versions, times, cleaned evaluation logs, and model outputs, together with training configurations, logs, and
checkpoint hashes for the main and ablation models (see [`ouro/results/provenance/README.md`](ouro/results/provenance/README.md)). Regenerate with
`python ouro/scripts/provenance.py RUNS_DIR OUT_DIR` on each evaluation machine.

## Training (one GPU node, 1–8 GPUs per run)

| checkpoint | used for | launcher |
|---|---|---|
| Ouro-2.6B LoopBridge `X26-a-universal` (`arm a`, main method) | Tables 4–5, Figures 1–2, Figure 8, Table 12, Appendix A/B/D/K | `launch_aligned.sh` (seeds 2/3: `ARM=a seed_main.sh`) |
| Ouro-2.6B wide-depth & trainable-prefill adapters `X26-a-wide`, `X26-a-w8`, `X26-a-pf8` | Figure 7, Tables 8–10 (Appendix B) | `launch_variant.sh wide / w8 / prefill` (`SEED=2,3`) |
| Ouro-2.6B LoopBridge ablations `X26-a-lora`, `X26-a-lora-r80`, `X26-a-fixed4` | Table 5, Table 21a (rank 16 / rank 80 maps-frozen), Appendix L (fixed `m=4` LoRA) | `launch_variant.sh lora` (`RANK=80`), `launch_variant.sh fixed4` |
| Ouro-1.4B and Thinking LoopBridge `O14-a-`, `T26-a-universal` | Table 11, Table 15, Figure 9, Table 17, Figure 12, Table 19 | `launch_aligned_more.sh 14 / think`, `eval_think_aligned.sh`, `seed14.sh`, `think_seed.sh` |
| Ouro-2.6B / 1.4B / Thinking one-cache LoopBridge `X26-S-universal`, `T26-S-universal`, `O14-S-universal` (`arm S`) | Table 21a/b (`tab_build`, `tab_tokens`), Table 16 (`tab:models`), Appendix K/L | `launch_s.sh`, `launch_think.sh`, `ablate_tokens.sh` |
| LoRA distillation baseline `T26-Df-native22` (`arm D`, Thinking 2/2) | Table 17, Figures 9 & 12, Table 19, timing | `launch_t26df.sh` |
| LoRA distillation baselines `X26-{E,D,H}48f-*`, `O14-{E,D}48f-*` (base 1/1, 2/2, 3/3) | Table 20, Table 21c (`tab_lr`), Table 15, Figure 11, Table 18 | `launch_x26_distill.sh ARM GPUS PORT first` (`SIZE=14`, `RANK=80`, `LRS=0.3/3`), `after_x26_distill.sh` |
| Unrestricted key-map variant `X26-V` | Appendix L (unrestricted vs. RoPE-commuting key maps against one-cache LoopBridge) | `launch_v.sh` |
| Lev continuations (untied arm and control, four seeds, 2× control) | Figure 13, Table 22 (Section 5.5 & Appendix M) | `ouro/lev/train_rd.sh`, `ouro/lev/after_train.sh`, `lev_mn.sh`, `lev_mn_seeds.sh` |

## Evaluation

A configuration is a *condition* string: `native<n>` (Original `n/n`: unmodified model, `n` loops for prefill and decode), `a<m><n>`
(or `a<m>x<n>pm` with folded maps for timing: LoopBridge, prefill `m`, decode `n`), or `S<m><n>` (one-cache LoopBridge);
`E`/`D`/`H` are the tied-loop distillation baselines (`1/1`, `2/2`, `3/3`) and `V` is the Appendix L unrestricted key-map variant.

```bash
# lm-evaluation-harness through our runner
./ouro/runs_scripts/lm1.sh GPU X26-a41-math0shot - "path=$M/model-2.6b,condition=a41,checkpoint=$CK,max_length=16384" \
    "--tasks minerva_math500 --num_fewshot 0"
# RULER / HELMET with our scripts (evaluate_bench.py)
MODEL=$M/model-2.6b DATA=$M/bench BENCHES='ruler4k ruler8k ruler16k' ./ouro/runs_scripts/bench3.sh X26-a41f a41 $CK GPU 1
```

## Appendix elements → source

The main text (Figures 1–6, Tables 1–5) is mapped in the table at the top of this file; this table maps every appendix
figure and table to its runs and generators.

| Appendix item | runs (launcher) | computed by |
|---|---|---|
| Table 6 (implementation behind each result) | — | prose table in `paper/latex/main.tex` |
| Appendix A: Table 7 (`tab_time`, per-request time distributions; visual bar in Fig. 2 top) | `time_controls.sh`, `time_sweep.sh`, `time_set2.sh`, `time_math0.sh`, `time_helmet.sh` | `paper_numbers.py` `time_breakdown` → `paper_figs.py tab_time` |
| Appendix B: Figure 7 (`fig_depth`), Table 8 (`tab_plateau`), Table 9 (`tab_prefilltrn`), Table 10 (`tab_depthwide`) | `launch_variant.sh prefill / w8 / wide`, `sweep_depth.sh` | `prefill_trainable`, `plateau`, `depth_sweep` → `fig_depth`, `tab_plateau`, `tab_prefilltrn`, `tab_depthwide` |
| Appendix C: Table 11 (`tab_depth14`, Ouro-1.4B prefill depth) | `launch_aligned_more.sh 14` | `depth_sweep_14` → `tab_depth14` |
| Appendix D: Figure 8 (`fig_taskmap_domains`, 4-domain 4×4 delta heatmap), Figure 9 (`fig_equal`, Ouro-2.6B-Thinking 4/2), Table 12 (`tab_aligned`, full 4×4 LoopBridge grid) | `launch_aligned.sh`, `eval_think_aligned.sh`, `launch_t26df.sh` | `aligned_cells`, `equal("a")` → `fig_taskmap_domains`, `fig_equal`, `tab_aligned` |
| Appendix E: Figure 10 (LoopBridge PyTorch pseudocode) | — | `ouro/adapter_model.py`, `ouro/single_bank.py` |
| Appendix G: training details & 13-gram overlap audit | `ouro/scripts/overlap_audit.py` | `overlap_check` (`ouro/results/overlap/mix-data-48m.json`) |
| Appendix H: Table 13 (`tab_repro`, Ouro-2.6B 4/4) & Table 14 (`tab:official_align`, official uncapped `top_p=1.0` & BM25 alignment audit) | `raw_q.sh`, `math0_q.sh ARM=a`, `evalplus_q.sh`, `inkling/scripts/run_official_topp1.sh` | `repro`, `eval_official_align_topp1.json`, `eval_browsecomp_plus_v2.json` |
| Appendix I: Table 15 (`tab_main14`, Ouro-1.4B), Table 16 (`tab:models`, fixed-decoder comparison) | `launch_aligned_more.sh`, `launch_s.sh`, `launch_think.sh`, `seed14.sh` | `main_table_14`, `comparisons` → `tab_main14` |
| Appendix J: Table 17 (`tab_equal_26B-T`, Figure 9 in numbers) | `eval_think_aligned.sh`, `launch_t26df.sh` | `equal("a")` → `tab_equal("2.6B-T")` |
| Appendix K: Table 18 (`tab_batched`), Figure 11 (`fig_batched`, B=1/8/32 frontiers), Table 19 (`tab_tbatched`), Figure 12 (`fig_tbatched`) & 8K one-cache microbenchmark | `time_controls.sh`, `time_batch.sh`, `batch_set2.sh`, `time_batch_think.sh`, `tput_sb.sh`, `tput_aligned.sh`, `tput_ctx.sh`, `tput_batch.sh`, `e2e_latency.py` | `time_breakdown`, `batched_serving`, `thinking_batched`, `think_frontier`, `throughput`, `appendix_checks` → `fig_batched`, `tab_batched`, `tab_tbatched`, `fig_tbatched` |
| Appendix L: Tables 20–21 (`tab:ouro_controls`, `tab:ablate`), unrestricted key maps & fixed-depth `m=4` LoRA | `launch_v.sh`, `launch_s.sh`, `launch_variant.sh fixed4`, `launch_x26_distill.sh`, `ablate_tokens.sh` | `main_table`, `ablations`, `lr_check`, `lora80` → `tab_main`, `tab_build`, `tab_tokens`, `tab_lr` |
| Appendix M: Table 22 (`tab_lev`) & Figure 13 (`fig_lev`, Lev decision models, both directions) | `ouro/lev/train_rd.sh`, `ouro/lev/after_train.sh`, `lev_mn.sh`, `lev_mn_seeds.sh` | `lev` → `tab_lev`, `fig_lev` |
| Appendix N: Figures 14–18 (`fig_inkling_speed`, `fig_inkling_controls`, `fig_mrcr_decay`, `fig_hardware_pareto`, `fig_tts_pareto`), Tables 23–25 (31 full `5×avg@4` 26.4B sparse-MoE arms in Day-0 vLLM, 16K–512K MRCR capacity decay, 4K/64K hardware serving Pareto & `≤80 GiB` VRAM check, parallel test-time scaling GPQA `Maj@1..8` & BrowseComp-Plus `SymConf@1..4`, split-half dark-memory CV) | `inkling/scripts/train_flagship_arms.sh`, `inkling/scripts/run_pareto_frontier_suite.sh`, `inkling/scripts/run_gpqa_tts_pareto.sh`, `inkling/prepare_official_exact.py`, `eval_vllm.py`, `bench_vllm_timing.py`, `bench_poisson_capacity.py`, `audit_dark_memory_and_geometry.py` | `inkling/verify_paper_numbers.py`, `inkling/audit_dark_memory_and_geometry.py`, `inkling/make_figs.py` (reads `eval_official_exact_avg4.json`, `eval_official_exact.json`, `eval_mrcr_capacity_decay.json`, `eval_hardware_pareto_b300.json`, `eval_gpqa_tts_pareto.json`, `eval_browsecomp_agent_tts.json`, `eval_vllm_*.json`, `vllm_sse_*.json`, `poisson_saturated_rebuttal.json`, `systems_rebuttal/`) |
| Appendix O: Figure 19 (`fig_cost_per_solved`), Tables 26–28 (Multi-turn & agentic serving: BrowseComp-Plus avg@2 [16,600 core eps] + `m=4..6` prefill scout, external `Qwen3-235B` `τ²-bench avg@4` [13,344 eps], isolated 8-GPU single-GPU-per-arm live Policy I-exact & physical VRAM hero matrix) | `inkling/scripts/run_browsecomp_plus.sh`, `run_tau2_qwen235b.sh`, `run_b300_systems_hero.sh` | `inkling/verify_paper_numbers.py`, `inkling/make_figs.py` (reads `eval_browsecomp_plus_v2_avg2.json`, `eval_browsecomp_plus_s100_extended.json`, `eval_browsecomp_agent_tts.json`, `eval_tau2_bench_qwen235b_avg4.json`, `eval_b300_systems_hero.json`) |
| Appendix P: Table 29 (`tab:swe_ablations`: SWE-bench Verified `pilot50` & short-budget ablations), forensic offline `swebench==4.1.0` grader offset audit, and falsified extensions (`Adapt-64K`, text-only `Best-of-K`, self-speculative probes) | `inkling/train_inkling.py --init-ckpt`, `inkling/vllm_loopbridge.py` (`PIECEWISE` + `G_full` fix) | `inkling/verify_paper_numbers.py`, `paper/make_swe_figs.py` (reads `inkling/results/eval_swebench_verified.json`) |
| Appendix Q: Reproducibility, provenance manifest, from-scratch re-runs & single-bank exactness checks | `verify_q.sh`, `inkling/verify_paper_numbers.py`, `inkling/audit_dark_memory_and_geometry.py`, `ouro/scripts/verify_compare.py`, `check_aligned_runner.py`, `single_bank_check.py`, `check_replay_scorer.py` | `ouro/results/verify_rerun.txt`, `inkling/results/provenance.json` |
| Paper PDF, README heroes, and arXiv package | — | in order: `paper_numbers.py compute`, `paper_figs.py`, `inkling/make_figs.py`, `paper/make_swe_figs.py`, `docs/assets/make_teaser.py`, `inkling/verify_paper_numbers.py --with-ouro`, `paper/build_arxiv.py` |

### 26.4B Sparse-MoE Day-0 vLLM Commands (`inkling/`)

Requires Thinking Machines' Day-0 vLLM runtime (`vllm`, PyTorch + CUDA, NVIDIA GPU; see `environments/inkling/requirements.txt`). Note: `python -m inkling.vllm_loopbridge serve` automatically bootstraps its vLLM patch hook via `PYTHONPATH` (`sitecustomize.py`), so zero manual `.pth` installation is needed (optional: `python -m inkling.vllm_loopbridge install-hook`).

```bash
# 1. Single-command CPU verification of EVERY printed table cell in the paper + unit tests + dark-memory CV
uv run --with numpy --with math-verify python inkling/verify_paper_numbers.py --with-ouro
python3 inkling/audit_dark_memory_and_geometry.py dark_memory
PYTHONPATH=. uv run --with numpy --with math-verify --with pytest python inkling/test_scorers.py
uv run --with numpy --with matplotlib python inkling/make_figs.py

# 2. Download all 24 checkpoints & 9 dataset archives from Hugging Face (or ModelScope mirror) and extract .tar.gz
hf download yanghu819/LoopBridge --local-dir ./checkpoints
hf download --repo-type dataset yanghu819/LoopBridge-Data --local-dir ./data_ms
# ModelScope mirror:
#   modelscope download --model torushy/LoopBridge --local_dir ./checkpoints
#   modelscope download --dataset torushy/LoopBridge-Data --local_dir ./data_ms
for f in ./data_ms/*.tar.gz; do tar -xzf "$f" -C ./data_ms; done

# 3. Prepare exact official 256K-1M evaluation splits directly from HuggingFace
#    (Requires HF_TOKEN with gated access to Idavidrein/gpqa)
export HF_TOKEN=hf_...
python -m inkling.prepare_official_exact --model-path /path/to/TML-d24-varloop-research --output ./eval_official_exact --from-hf

# 4. Train flagship LoopBridge arms (or run all via inkling/scripts/train_flagship_arms.sh)
torchrun --standalone --nproc_per_node=8 -m inkling.train_inkling \
    --model-path /path/to/TML-d24-varloop-research --data ./data_ms/train_varloop_v5_onpolicy_t4/train.jsonl \
    --output ./runs/vl_lb_4_3_kvonly_12m --mode loopbridge --cells 4x3 --teacher-passes 4 \
    --pass-pairing anchored --lora-rank 0 --kv-map-layers global --no-router --no-attnres --no-rel-sink \
    --jsd-beta 0.0 --micro 1 --global-batch 32 --length-bucket \
    --planned-tokens 12000000 --stop-tokens 12000000 --save-every-m 12 --peak-lr 1e-4 --min-lr 1e-5

# 5. Serve zero-overhead folded LoopBridge in Day-0 vLLM (Policy I-exact with APC for multi-turn)
python -m inkling.vllm_loopbridge serve --model /path/to/TML-d24-varloop-research --mode loopbridge \
    --checkpoint ./checkpoints/tml-d24-varloop/loopbridge-4x2-kvonly-12m/checkpoint-12m.pt \
    --m 4 --n 2 --pass-pairing anchored --multi-turn-policy inc_exact --enable-prefix-caching --port 8000

# 6. Run official uncapped top_p=1.0, T=1.0, avg@4 single-turn evaluation (Table 3 & Table 14)
python -m inkling.eval_vllm --urls http://127.0.0.1:8000 --model /path/to/TML-d24-varloop-research \
    --data ./eval_official_exact --output ./eval_out --n-samples 4 --temperature 1.0 --top-p 1.0 --seed 42 \
    --max-new-tokens-map gpqa_diamond_high=131072,graphwalks_bfs_256k=196608,mrcr_8n_256k_512k=131072 \
    --benches gpqa_diamond_high graphwalks_bfs_256k mrcr_8n_256k_512k

# 7. Full-suite portable 8-GPU launchers (Tables 3, 14, 26, 27, 28 & Figures 6, 16, 17, 18, 19)
#    inkling/scripts/train_flagship_arms.sh
#    inkling/scripts/run_official_topp1.sh
#    inkling/scripts/run_pareto_frontier_suite.sh  # 4K/64K hardware serving Pareto + <=80 GiB VRAM check + 16K-256K MRCR decay
#    inkling/scripts/run_gpqa_tts_pareto.sh        # GPQA Diamond effort scaling (low/med/high) + avg@8 Maj@1..8
#    inkling/scripts/run_browsecomp_plus.sh        # expects BC_DATA with Tevatron/browsecomp-plus queries_ds/ & corpus_ds/
#    inkling/scripts/run_tau2_qwen235b.sh          # requires editable tau2-bench install + TAU2_DATA_DIR
#    inkling/scripts/run_b300_systems_hero.sh

# 8. SWE-bench Verified Stage-2 on-policy training & equal-budget Distilled 1/1 (35M tok) control
#    (inkling/train_inkling.py includes --init-ckpt warm start + chunked JSD/KL + tiled attention + lazy relative distance;
#     inkling/vllm_loopbridge.py includes the PIECEWISE + shared-pool twin G_full 1-token APC prefill guard;
#     --model-path for PyTorch training expects the BF16 text-only weights of TML-d24-varloop-research;
#     the 2 new SWE checkpoints and 11.25M on-policy Stage-2 mix are built via these commands and queued for HF/ModelScope)
torchrun --standalone --nproc_per_node=8 -m inkling.train_inkling \
    --model-path /path/to/TML-d24-varloop-bf16-text --data ./data_ms/mix_agentic_v10_onpolicy.jsonl \
    --output ./runs/loopbridge-4x1-agent-v10 \
    --init-ckpt ./checkpoints/tml-d24-varloop/loopbridge-4x1-v8-hybrid-24m/checkpoint-24m.pt \
    --micro 1 --global-batch 32 --length-bucket --mode loopbridge --cells 4x1 --teacher-passes 4 \
    --pass-pairing tail --planned-tokens 11000000 --stop-tokens 11000000 --lora-rank 128 \
    --kv-map-layers global --freeze-sink --jsd-beta 0.30 --peak-lr 5e-5 --min-lr 5e-6 --seed 41847

# Equal-budget Distilled 1/1 (35M tok, 78.23M params): Stage-1 (24M) + Stage-2 (11M) with identical stream & LR schedule
# (MUST pass --teacher-passes 4 --jsd-beta 0.30 --freeze-sink --gradient-checkpointing!)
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

# Serve Distilled 1/1 (mode=distilled merges LoRA in-place with full APC & GPU util; --multi-turn-policy d0 keeps APC explicit)
python -m inkling.vllm_loopbridge serve --model /path/to/TML-d24-varloop-research --mode distilled --m 1 --n 1 \
    --checkpoint ./runs/distilled-1x1-35m/stage2/checkpoint-11m.pt \
    --multi-turn-policy d0 --enable-prefix-caching --gpu-memory-utilization 0.90 --port 8000 --max-model-len 262144
```

`paper_numbers.py compute` checks every number quoted in the text against hard-coded expectations and reports any
mismatch with `!!` (must end with `0 printed values differ`).

## Helpers

`grid_worker.sh` (queue runner), `wait_gpus.sh` (start a job when `K` GPUs are free), `lm1.sh` (one
lm-evaluation-harness job), `bench3.sh` (RULER / HELMET shards), `run_mix2.sh` (training), `mk_code_local.py` and
`mk_gpqa_local.py` (local task files), `ouro/lev/levbench_compare.py` (Lev comparisons), `launch_think_o.sh` (shared
answer KV, Thinking). Queue files recording the grid runs are in `ouro/runs_scripts/queues/`, and remaining legacy
training-arm branches are documented in [`docs/DEPRECATED.md`](docs/DEPRECATED.md).

## What is not here

Raw lm-evaluation-harness sample files (16 GB) and checkpoints are not in the repository; the per-item scores are
sufficient to verify every statistic, and the commands above regenerate the rest. Timing depends on the GPU (isolated
single-GPU runs on one NVIDIA GPU class for Ouro/single-turn/BC+/τ²-bench timings, and a separate single-GPU server
class for SWE-bench Verified timings; all cross-arm speedups are compared strictly within the same hardware and harness).
