# Offline Grader Offset (`swebench==4.1.0`) & Error Log Excerpts

> All excerpts are extracted verbatim from unmodified `swebench==4.1.0` grading records (sanitized of private paths/hostnames). Across all 9 Full-500 runs (`orig_4_4`, `orig_3_3`, `orig_2_2`, `orig_1_1`, `distilled_1_1_35m`, `lb_4_1_stage1`, and `lb_4_1_stage2` seeds 42/43/44), these exact 10 tasks score **0/9 resolved** uniformly (`~2.0 pp` constant offline shift).

## 1. Summary Table of the 10 Uniform `0/9` Offline Tasks

| Instance ID | Root Cause Category | Orig 4/4 `resolution_status` | `f2p_fail` | `p2p_fail` | Verifier Exit | Notes |
|---|---|---|---:|---:|---:|---|
| `psf__requests-1724` | External network (`httpbin.org`) | `RESOLVED_NO` | 6 | 35 | 0 | 44 failed (httpbin.org unreachable / 600s timeout on later runs) |
| `psf__requests-1766` | External network (`httpbin.org`) | `RESOLVED_NO` | 6 | 34 | 0 | 46 failed (httpbin.org unreachable / 600s timeout on later runs) |
| `psf__requests-1921` | External network (`httpbin.org`) | `RESOLVED_NO` | 5 | 38 | 0 | 49 failed (httpbin.org unreachable / 600s timeout on later runs) |
| `psf__requests-2317` | External network (`httpbin.org`) | `RESOLVED_NO` | 8 | 52 | 0 | 62 failed (httpbin.org unreachable; s43 hit Phase-1 `FileExistsError`) |
| `sphinx-doc__sphinx-7985` | External network (`linkcheck`) | `RESOLVED_NO` | 2 | 1 | 0 | `test_defaults`, `test_defaults_json`, `test_anchors_ignored` query live URLs |
| `sphinx-doc__sphinx-8269` | External network (`linkcheck`) | `RESOLVED_NO` | 0 | 3 | 0 | Fails connecting to `www.w3.org` and `www.google.com` in offline container |
| `sphinx-doc__sphinx-8475` | External network (`linkcheck`) | `RESOLVED_NO` | 0 | 3 | 0 | Fails connecting to `www.w3.org/TR/2006/REC-xml-names-...` in offline container |
| `sphinx-doc__sphinx-10435` | External network (`python-logo.png`) | `RESOLVED_NO` | 0 | 1 | 0 | `test_latex_images` downloads remote `python-logo.png` |
| `matplotlib__matplotlib-20488` | External network (`test_https_imread_smoketest`) | `RESOLVED_NO` | 0 | 1 | 0 | `test_https_imread_smoketest` fails without outbound HTTPS |
| `astropy__astropy-7606` | `swebench==4.1.0` log-parser false negative | `RESOLVED_NO` | 0 | 1 | 0 | `242 passed, 1 warnings` (`exit=0`, `f2p_fail=0`), still registers `p2p_fail=1` (`p2p_rate=0.9959`) |

## 2. Verbatim `swebench==4.1.0` Verifier Log Excerpts (All 10 `0/9` Tasks)

### `psf__requests-1724` (`status=RESOLVED_NO`, `f2p_rate=0.0`, `p2p_rate=0.557`, `f2p_fail=6`, `p2p_fail=35`, `exit=0`)
```text
FAILED test_requests.py::RequestsTestCase::test_unicode_get - requests.except...
FAILED test_requests.py::RequestsTestCase::test_unicode_header_name - request...
FAILED test_requests.py::RequestsTestCase::test_unicode_method_name - request...
FAILED test_requests.py::RequestsTestCase::test_unicode_multipart_post - requ...
FAILED test_requests.py::RequestsTestCase::test_uppercase_scheme_redirect - r...
FAILED test_requests.py::RequestsTestCase::test_urlencoded_get_query_multivalued_param
FAILED test_requests.py::RequestsTestCase::test_user_agent_transfers - reques...
================== 44 failed, 44 passed, 3 warnings in 3.52s ===================
+ : '>>>>> End Test Output'
+ git checkout 1ba83c47ce7b177efe90d5f51f7760680f72eda0 test_requests.py
Updated 1 path from c8e845ad
```

### `psf__requests-1766` (`status=RESOLVED_NO`, `f2p_rate=0.0`, `p2p_rate=0.5696`, `f2p_fail=6`, `p2p_fail=34`, `exit=0`)
```text
FAILED test_requests.py::RequestsTestCase::test_unicode_get - requests.except...
FAILED test_requests.py::RequestsTestCase::test_unicode_header_name - request...
FAILED test_requests.py::RequestsTestCase::test_unicode_method_name - request...
FAILED test_requests.py::RequestsTestCase::test_unicode_multipart_post - requ...
FAILED test_requests.py::RequestsTestCase::test_uppercase_scheme_redirect - r...
FAILED test_requests.py::RequestsTestCase::test_urlencoded_get_query_multivalued_param
FAILED test_requests.py::RequestsTestCase::test_user_agent_transfers - reques...
================== 46 failed, 45 passed, 3 warnings in 3.77s ===================
+ : '>>>>> End Test Output'
+ git checkout 847735553aeda6e6633f2b32e14ba14ba86887a4 test_requests.py
Updated 1 path from 98a2015e
```

### `psf__requests-1921` (`status=RESOLVED_NO`, `f2p_rate=0.1667`, `p2p_rate=0.6449`, `f2p_fail=5`, `p2p_fail=38`, `exit=0`)
```text
FAILED test_requests.py::RequestsTestCase::test_unicode_get - requests.except...
FAILED test_requests.py::RequestsTestCase::test_unicode_header_name - request...
FAILED test_requests.py::RequestsTestCase::test_unicode_method_name - request...
FAILED test_requests.py::RequestsTestCase::test_unicode_multipart_post - requ...
FAILED test_requests.py::RequestsTestCase::test_uppercase_scheme_redirect - r...
FAILED test_requests.py::RequestsTestCase::test_urlencoded_get_query_multivalued_param
FAILED test_requests.py::RequestsTestCase::test_user_agent_transfers - reques...
================== 49 failed, 70 passed, 3 warnings in 4.19s ===================
+ : '>>>>> End Test Output'
+ git checkout 3c88e520da24ae6f736929a750876e7654accc3d test_requests.py
Updated 1 path from cf441cdc
```

### `psf__requests-2317` (`status=RESOLVED_NO`, `f2p_rate=0.0`, `p2p_rate=0.609`, `f2p_fail=8`, `p2p_fail=52`, `exit=0`)
```text
FAILED test_requests.py::RequestsTestCase::test_user_agent_transfers - reques...
FAILED test_requests.py::TestTimeout::test_stream_timeout - requests.exceptio...
FAILED test_requests.py::TestTimeout::test_none_timeout - requests.exceptions...
FAILED test_requests.py::TestTimeout::test_read_timeout - requests.exceptions...
FAILED test_requests.py::TestTimeout::test_connect_timeout - requests.excepti...
FAILED test_requests.py::TestTimeout::test_total_timeout_connect - requests.e...
FAILED test_requests.py::TestTimeout::test_encoded_methods - requests.excepti...
================== 62 failed, 81 passed, 3 warnings in 7.58s ===================
+ : '>>>>> End Test Output'
+ git checkout 091991be0da19de9108dbe5e3752917fea3d7fdc test_requests.py
Updated 1 path from 980e0062
```

### `sphinx-doc__sphinx-7985` (`status=RESOLVED_NO`, `f2p_rate=0.0`, `p2p_rate=0.6667`, `f2p_fail=2`, `p2p_fail=1`, `exit=0`)
```text
PASSED tests/test_build_linkcheck.py::test_linkcheck_request_headers
FAILED tests/test_build_linkcheck.py::test_defaults - assert "Anchor 'top' no...
FAILED tests/test_build_linkcheck.py::test_defaults_json - assert {'code': 0,...
FAILED tests/test_build_linkcheck.py::test_anchors_ignored - assert not 'link...
================== 3 failed, 2 passed, 192 warnings in 0.65s ===================
py39: exit 1 (1.63 seconds) /testbed> pytest -rA --durations 25 tests/test_build_linkcheck.py pid=89
  py39: FAIL code 1 (1.63=setup[0.01]+cmd[1.63] seconds)
  evaluation failed :( (1.80 seconds)
+ : '>>>>> End Test Output'
+ git checkout f30284ef926ebaf04b176f21b421e2dffc679792 tests/roots/test-linkcheck/links.txt tests/test_build_linkcheck.py
Updated 2 paths from 0587521ce
```

### `sphinx-doc__sphinx-8269` (`status=RESOLVED_NO`, `f2p_rate=1.0`, `p2p_rate=0.4`, `f2p_fail=0`, `p2p_fail=3`, `exit=0`)
```text
[32mPASSED[0m tests/test_build_linkcheck.py::[1mtest_linkcheck_request_headers[0m
[31mFAILED[0m tests/test_build_linkcheck.py::[1mtest_defaults[0m - assert "Anchor 'top' not found" in "links.txt:3: [broken] https://www.w3.or...
[31mFAILED[0m tests/test_build_linkcheck.py::[1mtest_defaults_json[0m - AssertionError: assert {'code': 0, '...eno': 10, ...} == {'code': 0, '...en...
[31mFAILED[0m tests/test_build_linkcheck.py::[1mtest_anchors_ignored[0m - assert not 'links.txt:10: [broken] https://www.google.com#!bar: HTTPSConnec...
[31m================== [31m[1m3 failed[0m, [32m3 passed[0m, [33m229 warnings[0m[31m in 0.75s[0m[31m ===================[0m
py39: exit 1 (1.64 seconds) /testbed> pytest -rA --durations 25 tests/roots/test-linkcheck-localserver/conf.py tests/roots/test-linkcheck-localserver/index.rst tests/test_build_linkcheck.py pid=91
  py39: FAIL code 1 (1.65=setup[0.01]+cmd[1.64] seconds)
  evaluation failed :( (1.81 seconds)
+ : '>>>>> End Test Output'
+ git checkout 1e2ccd8f0eca0870cf6f8fce6934e2da8eba9b72 tests/test_build_linkcheck.py
Updated 1 path from 6ddd64aa6
```

### `sphinx-doc__sphinx-8475` (`status=RESOLVED_NO`, `f2p_rate=1.0`, `p2p_rate=0.8235`, `f2p_fail=0`, `p2p_fail=3`, `exit=0`)
```text
[32mPASSED[0m tests/test_build_linkcheck.py::[1mtest_TooManyRedirects_on_HEAD[0m
[31mFAILED[0m tests/test_build_linkcheck.py::[1mtest_defaults[0m - assert "Anchor 'top' not found" in 'links.txt:3: [broken] https://www.w3.or...
[31mFAILED[0m tests/test_build_linkcheck.py::[1mtest_defaults_json[0m - AssertionError: assert {'code': 0, '...eno': 10, ...} == {'code': 0, '...en...
[31mFAILED[0m tests/test_build_linkcheck.py::[1mtest_anchors_ignored[0m - assert not 'links.txt:3: [broken] https://www.w3.org/TR/2006/REC-xml-names-...
[31m================== [31m[1m3 failed[0m, [32m15 passed[0m, [33m673 warnings[0m[31m in 1.33s[0m[31m ==================[0m
py39: exit 1 (2.41 seconds) /testbed> python -X dev -m pytest -rA --durations 25 tests/test_build_linkcheck.py pid=91
  py39: FAIL code 1 (2.42=setup[0.01]+cmd[2.41] seconds)
  evaluation failed :( (2.58 seconds)
+ : '>>>>> End Test Output'
+ git checkout 3ea1ec84cc610f7a9f4f6b354e264565254923ff tests/test_build_linkcheck.py
Updated 1 path from 3532e3bb4
```

### `sphinx-doc__sphinx-10435` (`status=RESOLVED_NO`, `f2p_rate=1.0`, `p2p_rate=0.9865`, `f2p_fail=0`, `p2p_fail=1`, `exit=0`)
```text
[33mSKIPPED[0m [6] tests/test_build_latex.py:83: not running latex, the required styles do not seem to be installed
[33mSKIPPED[0m [1] tests/test_build_latex.py:1153: not running latex, the required styles do not seem to be installed
[33mSKIPPED[0m [1] tests/test_build_latex.py:1539: not running latex, the required styles do not seem to be installed
[31mFAILED[0m tests/test_build_latex.py::[1mtest_latex_images[0m - AssertionError: assert '\\sphinxincludegraphics{{python-logo}.png}' in '%% ...
[31m============== [31m[1m1 failed[0m, [32m74 passed[0m, [33m8 skipped[0m, [33m1 warning[0m[31m in 6.76s[0m[31m ==============[0m
py39: exit 1 (7.70 seconds) /testbed> python -X dev -X warn_default_encoding -m pytest -rA --durations 25 tests/test_build_latex.py pid=149
  py39: FAIL code 1 (7.71=setup[0.01]+cmd[7.70] seconds)
  evaluation failed :( (7.85 seconds)
+ : '>>>>> End Test Output'
+ git checkout f1061c012e214f16fd8790dec3c283d787e3daa8 tests/test_build_latex.py
Updated 1 path from 5f90f2f52
```

### `matplotlib__matplotlib-20488` (`status=RESOLVED_NO`, `f2p_rate=1.0`, `p2p_rate=0.991`, `f2p_fail=0`, `p2p_fail=1`, `exit=0`)
```text
FAILED lib/matplotlib/tests/test_image.py::test_image_composite_background[pdf]
FAILED lib/matplotlib/tests/test_image.py::test_rasterize_dpi[pdf] - matplotl...
FAILED lib/matplotlib/tests/test_image.py::test_bbox_image_inverted[pdf] - ma...
FAILED lib/matplotlib/tests/test_image.py::test_mask_image[pdf] - matplotlib....
FAILED lib/matplotlib/tests/test_image.py::test_full_invalid - DeprecationWar...
FAILED lib/matplotlib/tests/test_image.py::test_https_imread_smoketest - urll...
FAILED lib/matplotlib/tests/test_image.py::test_imshow_quantitynd - NotImplem...
============= 10 failed, 111 passed, 19 skipped, 1 rerun in 12.10s =============
+ : '>>>>> End Test Output'
+ git checkout b7ce415c15eb39b026a097a2865da73fbcf15c9c lib/matplotlib/tests/test_image.py
Updated 1 path from a20e152d11
```

### `astropy__astropy-7606` (`status=RESOLVED_NO`, `f2p_rate=1.0`, `p2p_rate=0.9959`, `f2p_fail=0`, `p2p_fail=1`, `exit=0`)
```text
astropy/units/tests/test_units.py::test_composite_compose PASSED
astropy/units/tests/test_units.py::test_data_quantities PASSED
astropy/units/tests/test_units.py::test_compare_with_none PASSED
astropy/units/tests/test_units.py::test_validate_power_detect_fraction PASSED
astropy/units/tests/test_units.py::test_complex_fractional_rounding_errors PASSED
astropy/units/tests/test_units.py::test_fractional_rounding_errors_simple PASSED
astropy/units/tests/test_units.py::test_enable_unit_groupings PASSED
astropy/units/tests/test_units.py::test_unit_summary_prefixes PASSED
=============================== warnings summary ===============================
None
  Module already imported so cannot be rewritten: astropy.tests.plugins.display
-- Docs: http://doc.pytest.org/en/latest/warnings.html
==================== 242 passed, 1 warnings in 1.96 seconds ====================
+ : '>>>>> End Test Output'
+ git checkout 3cedd79e6c121910220f8e6df77c54a0b344ea94 astropy/units/tests/test_units.py
Updated 1 path from c9d9fb8b1e
```

## 3. Stage-2 Seed-43 Phase-1 `FileExistsError` Record (`psf__requests-2317`)

On `lb_4_1_stage2_s43`, a single Phase-1 overlayfs sandbox initialization race occurred on `psf__requests-2317` before Turn 0 (`num_steps=0`, `llm_wall_s=0.0`). Because `psf__requests-2317` scores `0/9` across every run due to offline `httpbin.org` unit tests, the impact on resolved rate is strictly `0.00 pp`.

Verbatim sanitized record fields (from `results_graded.jsonl` / independent verifier audit):
```json
{
  "arm": "lb_4_1_stage2_s43",
  "seed": 43,
  "instance_id": "psf__requests-2317",
  "graded": false,
  "resolved": false,
  "resolution_status": "INFRA_ERROR",
  "infra_error": "FileExistsError(17, 'File exists')",
  "grading_error": "",
  "num_steps": 0,
  "total_gen_tokens": 0,
  "max_prompt_tokens": 0,
  "llm_wall_s": 0.0
}
```
Note: `eval_swebench_minimal.py` logs `repr(exc)` into `infra_error` inside the worker exception handler (`except Exception as exc: ... "infra_error": repr(exc)`), rather than a separate full Python stack trace file; the root cause is concurrent `mkdir` on an ephemeral sandbox mount path under parallel worker launch.

## 4. Non-Uniform Error Accounting Across All 9 Full-500 Runs

In the 4 earlier Phase-2 grading runs executed with network-namespace air-gapping (`orig_4_4`, `orig_2_2`, `orig_1_1`,
`lb_4_1_stage1`), the 4 `psf__requests-{1724,1766,1921,2317}` tasks targeting `httpbin.org` failed fast in 3.5--7.6 s as
`RESOLVED_NO` (`status=unresolved` in the per-item CSVs, **0** `psf__requests` timeouts); in the 5 later runs where
Phase-2 network air-gapping was disabled on the offline cluster (`orig_3_3`, `distilled_1_1_35m`, `lb_4_1_stage2_s{42,43,44}`),
those same `httpbin.org` calls hung until the 600 s `VERIFIER_TIMEOUT` (`status=timeout`, except `s43`'s Phase-1
`sandbox_error` on `psf__requests-2317`). Exact per-item CSV breakdown of `err_count = timeout + unparsed + sandbox_error`:

| Arm | `err_count` | Exact Per-Item CSV Breakdown (`swebench_per_item_{baselines,loopbridge}.csv`) |
|---|---:|---|
| `orig_4_4` | 1 | 1 model-induced test crash (`unparsed`: `django__django-14011`, `0/9` solved) |
| `orig_3_3` | 4 | 4 offline `psf__requests` 600s timeouts (`psf__requests-1724`, `psf__requests-1766`, `psf__requests-1921`, `psf__requests-2317`; `0/9` tasks) |
| `orig_2_2` | 2 | 2 `scikit-learn` 600s verifier timeouts (`scikit-learn__scikit-learn-14141`, `scikit-learn__scikit-learn-25973`; `8/9` solved elsewhere; `psf__requests` failed fast as `unresolved`) |
| `orig_1_1` | 6 | 4 `unparsed` (`astropy-14598`, `django-14170`, `sphinx-9602`, `sympy-13551`) + 1 `scikit-learn__scikit-learn-26194` 600s timeout (`0/9`) + 1 Phase-1 `sandbox_error` (`sphinx-doc__sphinx-7910`, `steps=0`, `8/9` solved elsewhere) |
| `distilled_1_1_35m` | 5 | 4 offline `psf__requests` 600s timeouts (`psf__requests-1724`, `psf__requests-1766`, `psf__requests-1921`, `psf__requests-2317`) + 1 `django__django-15252` model-patch test crash (`unparsed`, `1/9` solved) |
| `lb_4_1_stage1` | 3 | 2 `scikit-learn` 600s verifier timeouts (`scikit-learn__scikit-learn-13328`, `scikit-learn__scikit-learn-25931`) + 1 `django__django-13568` `unparsed` (all `8/9` solved elsewhere; `psf__requests` failed fast as `unresolved`) |
| `lb_4_1_stage2_s42` | 4 | Exact 4 offline `psf__requests-{1724,1766,1921,2317}` 600s timeouts (0 errors on remaining 496 tasks) |
| `lb_4_1_stage2_s43` | 4 | 3 offline `psf__requests-{1724,1766,1921}` 600s timeouts + 1 Phase-1 `FileExistsError` (`sandbox_error`) on `psf__requests-2317` (`0/9`) |
| `lb_4_1_stage2_s44` | 5 | 4 offline `psf__requests-{1724,1766,1921,2317}` 600s timeouts + 1 `sympy__sympy-13091` model-patch `RecursionError` (`unparsed`, `5/9` solved) |

## 5. Final Patch Bundle Sizes (`predictions.jsonl` / `model_patch`)

Measured raw `model_patch` totals on locally mirrored 500-task runs:
- `orig_4_4`: `2,669,652` bytes (500 tasks, 499 non-empty)
- `orig_2_2`: `2,287,984` bytes (500 tasks, 497 non-empty)
- `orig_1_1`: `1,502,808` bytes (500 tasks, 466 non-empty)
- `lb_4_1_stage1`: `2,474,279` bytes (500 tasks, 497 non-empty)
- Expected total across all 9 Full-500 runs: ~20 MB raw / ~2.5--3.5 MB `tar.gz` (too large for pure-text ShareDB storage in Overleaf; intended for release alongside the model/data archive).
