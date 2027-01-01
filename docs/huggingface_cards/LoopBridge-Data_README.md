---
license: mit
task_categories:
  - text-generation
tags:
  - loopbridge
  - ouro
  - inkling
  - knowledge-distillation
  - looped-language-model
---

# LoopBridge-Data (9 SHA256-Verified Archives)

Prepared distillation training corpora and long-context evaluation sets for **[LoopBridge: Deep Prefill, Shallow Decode for Efficient Looped Transformers](https://github.com/yanghu819/loopbridge)**

- **Code & Paper:** [https://github.com/yanghu819/loopbridge](https://github.com/yanghu819/loopbridge)
- **Adapter Checkpoints (24 SHA256-verified):** [Hugging Face (`yanghu819/LoopBridge`)](https://huggingface.co/yanghu819/LoopBridge) · [ModelScope (`torushy/LoopBridge`)](https://modelscope.cn/models/torushy/LoopBridge)
- **ModelScope Mirror:** [https://modelscope.cn/datasets/torushy/LoopBridge-Data](https://modelscope.cn/datasets/torushy/LoopBridge-Data)

## Files

| File | Size | SHA256 (prefix) | Contents |
| :--- | ---: | :--- | :--- |
| `mix-data-48m.tar.gz` | 276.4 MB | `7941c4392524f01e` | Ouro 48M-token KL distillation mix (45% OpenThoughts-114k, 40% Tulu 3 SFT, 5% LongAlpaca-12k, 10% FineWeb-Edu; post-hoc 13-gram audited in Appendix G. Note: `fineweb_train.bin` inside this tarball is a symlink to the staging host's 200M-token base FineWeb binary—see materialization step below). |
| `bench.tar.gz` | 114.7 MB | `c606a6c6820eb2b9` | Prepared Ouro RULER (4K/8K/16K) and HELMET evaluation sets. |
| `bench-mini.tar.gz` | 22.7 MB | `cba259bf1fc0fc6a` | Prepared 1,108-row HELMET and 260-row RULER evaluation subsets. |
| `train-varloop-v5-onpolicy-t4.tar.gz` | 157.9 MB | `67c9f22a6cbef0e9` | 10.99M KL tokens (8,343 rows: 5,400 upstream prompts + 2,943 custom MRCR/BFS templates [41.05% tokens]) — 100% on-policy TML-varloop 4/4 rollouts used by LB 4/2 `r=0`, LB 4/2 (+LoRA), LB 4/3 `r=0`, LB 5/3 `r=0`, LB 4/2 V-only. |
| `train-varloop-v5-t4.tar.gz` | 206.4 MB | `8a16e030df6ccd2f` | 22.75M KL tokens (15,543 rows) — hybrid SFT + on-policy 4/4 rollouts. |
| `train-varloop-v5-nosynth-t4.tar.gz` | 63.4 MB | `170504e1096bd9fa` | 6.48M KL tokens (5,400 rows, 0% custom MRCR/BFS templates) — upstream-only TML-varloop 4/4 subset used by Appendix N `0%-synth` & Universal controls. |
| `train-varloop-v8-hybrid-t4.tar.gz` | 238.5 MB | `ec9562f67283ea7c` | 16,686 rows (50/50 row mix of `train-inkling-v3` + `train-varloop-v5-onpolicy-t4`, ~32.3% custom MRCR/BFS tokens) — used by flagship LB 4/1 `v8` (+LoRA) and LB 4/3 `v8` V-only. |
| `train-inkling-v3.tar.gz` | 105.0 MB | `25890a55db271a9f` | 15.04M KL tokens (10,823 rows) — on-policy `v3` corpus used by LB 4/1 `v3`, LB 3/1, Mini 3/2, Mini 3/1 (historical `v3` runs trained in source order without `--length-bucket`). |
| `train-mini-v4-gkd.tar.gz` | 191.2 MB | `5f7f28663e94f1b5` | 33.04M KL tokens (20,989 rows) — hybrid GKD+SFT corpus used by Mini 48M controls. |

## Screening & Post-Hoc Full-Context Overlap Audit

The initial build-time filter on the six 26.4B Inkling-2 corpora excluded GPQA Diamond and scanned limited 4K text windows (without filtering agent benchmarks or the 398-item `eval_mrcr_decay` length sweep). Post-hoc full-context auditing against reconstructed evaluation inputs (`inkling/results/longbench_v2_overlap_audit.json`, `inkling/results/provenance.json`, and Paper Appendix N) found:
- **Contiguous 20-token-ID matches against `train-varloop-v5-onpolicy-t4` (`prefix_ids + suffix_ids` per row):** `211 / 503` LongBench v2 items (`+3.85` `[+1.54, +6.25]` pp for `LB 4/2 KV-only` vs. `Orig 2/2` on the `292` unmatched items), `4 / 175` LiveCodeBench v6 items (`arc190_c`, `arc193_b`, `3708`, `3801`), `7 / 100` MRCR 256K–512K items (`+9.23` `[+3.80, +14.75]` pp on the `93` unmatched items at `top_p=0.95`; `2 / 398` in 128K–256K decay), and `0 / 100` GraphWalks 256K items (gated GPQA prompts were not re-screened).
- **Full-text 13-word (`[a-z0-9]+` lowercased) matches against LongBench v2 contexts:** `196 / 503` evaluated 990K-truncated contexts (`198 / 503` untruncated) on `v5` (`+3.34` `[+0.98, +5.78]` pp on the `307` unmatched items; `+3.84` `[+1.18, +6.50]` pp on the `254` items unmatched under both rules), `195 / 503` on `v5-nosynth` (`197` untruncated), `226 / 503` across all `v3` prompts and responses (`227` untruncated, `277` unmatched; `200 / 503` on `v3` LongAlign prompts alone), and `232 / 503` on `v8` (`233` untruncated, `271` unmatched). These counts describe text overlap (predominantly numeric/table runs, legal boilerplate, and shared LongAlign passages) rather than answer exposure.
- Stage-1 Inkling-2 corpora also include `1.95–7.21%` `APIGen-MT-5k` rows (`0.2–0.6%` tokens) and `1.05–3.88%` `SWE-smith` rows (`<1%` tokens); Ouro's `mix-data-48m.tar.gz` was not decontaminated and is audited in Paper Appendix G. Upstream sources retain their original licenses.

## Download, Verify & Materialize `fineweb_train.bin` for Ouro `mix-data-48m`

**Hugging Face (recommended):**
```bash
pip install -U huggingface_hub
hf download --repo-type dataset yanghu819/LoopBridge-Data --local-dir ./loopbridge-data
cd ./loopbridge-data && sha256sum -c SHA256SUMS.txt
for f in *.tar.gz; do tar -xzf "$f"; done
```

**ModelScope mirror (Mainland China):**
```bash
pip install modelscope
modelscope download --dataset torushy/LoopBridge-Data --local_dir ./loopbridge-data
cd ./loopbridge-data && sha256sum -c SHA256SUMS.txt
for f in *.tar.gz; do tar -xzf "$f"; done
```

**Materialize `fineweb_train.bin` for Ouro `mix-data-48m` training:**
`mix-data-48m/samples.npy` schedules 9,394 FineWeb-Edu 2,048-token windows (`230,001..239,394` from pinned `HuggingFaceFW/fineweb-edu @ 87f09149`), and `fineweb_train.bin` in `mix-data-48m.tar.gz` is a symlink from the original staging directory. Before running `ouro/train_batched.py` on a new machine, materialize the first `239,395` windows (`1.96 GB`) directly into `./loopbridge-data/mix-data-48m/fineweb_train.bin` (or point `OURO_FINEWEB_BIN` to an existing 200M-token base `fineweb_train.bin`):
```bash
python ouro/prepare_adapter_data.py \
    --model-path /path/to/Ouro-1.4B \
    --output ./loopbridge-data/mix-data-48m \
    --cache-dir ./hf_cache \
    --fineweb-only --min-windows 239395
```
