# LoopBridge · ACL 2027 review draft

[Read the anonymous paper](main.pdf) · [Edit the manuscript](main.tex) · [Long-form paper](../paper/loopbridge.pdf)

The review draft has eight pages of main content and eighteen pages in total. The main coding-agent comparison reports the 450 SWE-bench Verified issues outside the 50-issue development split (`Non-Dev-450`; an earlier 60-step baseline pilot on all 500 issues informed the common 250-step limit, and `Dev-50` guided subsequent configuration selection). Table 4 also reports all 500 issues. Model-request time includes failed attempts and excludes tool execution and grading.

## Build the paper

From this directory, run

```sh
tectonic --reruns 3 main.tex
```

The ACL style, bibliography, and vector figures are local. Building the PDF requires no checkpoints or inference jobs. For Overleaf, upload the TeX files, `references.bib`, `acl.sty`, `acl_natbib.bst`, and `figures/` with `main.tex` as the root document. The supplied PDF was built with Tectonic. Check page breaks again if you switch engines.

## Edit the review version

| File | Contents |
| --- | --- |
| [main.tex](main.tex) | Review settings, title, abstract, opening example and figures 1–2 |
| [related.tex](related.tex) | Concurrent work, speculative decoding and cache transfer |
| [method.tex](method.tex) | Pass pairing, KV maps, decoder updates and prefix reuse |
| [experiments.tex](experiments.tex) | Fixed-weight comparisons, batching, ablations and long contexts |
| [agent.tex](agent.tex) | SWE-bench Verified, paired intervals, generation lengths and serving costs |
| [discussion.tex](discussion.tex) | Conclusion, limitations and writing assistance disclosure |
| [appendix.tex](appendix.tex) | Training, protocols, overlap analysis and artifact availability |

This directory is edited independently of [the longer manuscript](../paper/latex/main.tex). Figures 2–4 are snapshots from [the original figures](../paper/figs). If a shared result changes, update its table, figure and accompanying text together. Keep the compiled review PDF alongside its source.

## Recompute the held-out results

In a full checkout, run `python3 blind450.py` from this directory. It reads the two [issue-level CSVs](../inkling/results/swebench), excludes Dev-50 (`Non-Dev-450`), groups repeated evaluations by issue, and prints the resolution rates, request times, paired 95% intervals, and post-hoc sensitivity checks (`Non-Dev-308` excluding the 142 earlier prototype issues, `Non-Dev-447` excluding the 3 `gold_smoke` grader sanity-check issues, and `Non-Dev-306` excluding both). To redraw Figure 1 run `python3 blind450.py --plot` with ReportLab installed. The saved figure is already included for ordinary builds.

## Before submitting

The [January ARR submission](https://openreview.net/group?id=aclweb.org/ACL/ARR/2027/January) should use the anonymous PDF. This repository is public and identifies its owner. Keep its URL and this README out of anonymous review materials. Record the public preprint and writing assistance accurately on the submission form.

The paper treats the SWE result as a comparison between complete systems. A matched 4/1 LoRA-only coding run has not been reported. The three stage 2 seeds evaluate a single checkpoint. The exact GPU models remain unspecified. Appendix E distinguishes released scores from pending checkpoints and patches.
