# Provenance

Every Ouro and Lev number in the paper is recomputed by `ouro/scripts/paper_numbers.py` from the per-item scores in
`ouro/results/items/`. This directory records where each of those item sets came from (26.4B Inkling-2 checkpoint and
dataset SHA256s live in `inkling/results/provenance.json`, SWE-bench Verified summary metrics live in
`inkling/results/eval_swebench_verified.json` with Stage-2 checkpoints queued for upload, and all Inkling/SWE-bench
assertions are checked by `inkling/verify_paper_numbers.py`). It is
written by `ouro/scripts/provenance.py`, run on the evaluation machines after the last evaluation; machine names and
addresses are removed from logs.

| path | content |
|---|---|
| `runs/<run>.json` | one evaluation run: model arguments (model, prefill/decode condition, checkpoint), shots, limits, task versions and hashes, lm-evaluation-harness and transformers versions, start time and duration, the harness's aggregate results, sha256 and item count of every raw sample file, the queue command(s) that launched it, and the checkpoint's sha256 and training run |
| `training/<run>/` | every checkpoint behind a result: `setup.json` (arguments, data manifest, model revision, trainable parameters), `result.json`, `progress.json` (where recorded), the full per-step training log `train.jsonl.gz`, and `train.log` (omitted on 3 early runs: `X26-S-universal`, `X26-Y1`, `X26-Y2`) |
| `outputs/<run>.jsonl.gz` | BBH early-stop output traces (`T14x-S42-bbh.jsonl.gz`, `T14x-native2-bbh.jsonl.gz`) directly checked by `ouro/scripts/paper_numbers.py` (bulk per-item generative text dumps and raw stdout logs are retained in cold storage to keep the public git repository lightweight) |

Run names map to paper keys as in `paper_numbers.py`: `L:<run>:<metric>` (lm-evaluation-harness), `P:<run>:...`
(evalplus scoring of an lm-evaluation-harness run), `T:<prefix>:...` (runs `<prefix>_s0`, `_s1`, ...),
`B:<run>:<bench>` (our benchmark scripts). Log-likelihood tasks (MMLU, ARC, HellaSwag, Winogrande, GPQA) store no
generated text; their per-item scores are in `ouro/results/items/`. Checkpoints themselves are not in the repository;
their sha256 identifies them.
