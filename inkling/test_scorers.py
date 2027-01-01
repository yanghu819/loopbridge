"""Adversarial unit tests for inkling.scoring covering MCQ, LCB, MRCR, and GraphWalks edge cases."""

from __future__ import annotations

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from inkling.scoring import (
    extract_python_code,
    extract_visible_text,
    graphwalks_f1,
    helmet_score,
    lcb_score,
    mrcr_score,
    parse_gsm8k,
    parse_mcq,
    ruler_score,
    score_bbh,
    score_gsm8k,
    score_math500,
    score_row,
)


def test_parse_mcq():
    # 1. Exact \boxed{} & \boxed{\text{X}}
    assert parse_mcq(r"Reasoning... \boxed{\text{C}}") == "C"
    assert parse_mcq(r"The answer is clear... \boxed{B}") == "B"
    # 2. \boxed{B: 3.5 \text{ C}} with physical unit 'C' inside choice text
    assert parse_mcq(r"Final: \boxed{B: 3.5 \text{ C}}") == "B"
    # 3. Prose "answer is a positive trend" must NOT hijack '(B)'
    assert parse_mcq("First check whether the answer is a positive trend.\nTherefore, the correct choice is (B).") == "B"
    # 4. Optional colon after 'is' ("is: (C)" and "is: B.")
    assert parse_mcq("The answer is a bit subtle...\n**The correct answer is: (C)**") == "C"
    assert parse_mcq("The correct answer is: B.\nThis matches paragraph 4.") == "B"
    # 5. Truncated thinking without <|content_text|> must return [invalid]
    assert parse_mcq(extract_visible_text("<|content_thinking|>maybe A or B")) == "[invalid]"


def test_graphwalks_f1():
    assert graphwalks_f1("Final Answer: [n1, n2]", ["n1", "n2"]) == 1.0
    assert graphwalks_f1("Final Answer:\n['n1', 'n2']", ["n1", "n2"]) == 1.0
    assert graphwalks_f1("**Final Answer:** ['n1', 'n2']", ["n1", "n2"]) == 1.0
    assert graphwalks_f1("Final Answer: `['n1', 'n2']`", ["n1", "n2"]) == 1.0
    assert graphwalks_f1("Final Answer: [`n1`, `n2`]", ["n1", "n2"]) == 1.0


def test_lcb_score():
    # 1. Code block priority: explicit python tag beats trailing untagged sample output block
    vis = "```python\nprint(42)\n```\nSample Output:\n```\n42\n```\n"
    assert extract_python_code(vis) == "print(42)"

    # 2. sys.stdin.buffer + sys.stdout.buffer + SystemExit(0)
    code_buf = (
        "```python\nimport sys\n"
        "data = sys.stdin.buffer.read().split()\n"
        "sys.stdout.buffer.write(f'{int(data[0])+int(data[1])}\\n'.encode())\n"
        "sys.exit(0)\n```"
    )
    ok, p, t = lcb_score(code_buf, [{"testtype": "stdin", "input": "12 30\n", "output": "42\n"}])
    assert ok and p == 1 and t == 1

    # 3. Low-level os.read(0, ...) / os.write(1, ...) FastIO template
    code_fd = (
        "```python\nimport os\n"
        "data = os.read(0, 1 << 20).split()\n"
        "os.write(1, f'{int(data[0])*int(data[1])}\\n'.encode())\n```"
    )
    ok, p, t = lcb_score(code_fd, [{"testtype": "stdin", "input": "6 7\n", "output": "42\n"}])
    assert ok and p == 1 and t == 1

    # 4. sys.exit(1) must fail
    ok, _, _ = lcb_score("```python\nimport sys\nprint(42)\nsys.exit(1)\n```", [{"testtype": "stdin", "input": "", "output": "42\n"}])
    assert not ok

    # 5. Deep recursion + >4300-digit integer
    code_rec = "```python\nimport sys\ndef f(n): return 0 if n == 0 else f(n-1)\nf(int(input()))\nprint(len(str(10**5000)))\n```"
    ok, p, _ = lcb_score(code_rec, [{"testtype": "stdin", "input": "4000\n", "output": "5001\n"}])
    assert ok and p == 1

    # 6. Functional mode: tuple -> list normalization + float tolerance + std typing prelude
    code_fn = "```python\nclass Solution:\n    def pair(self, a: int, b: int) -> Tuple[int, float]:\n        return (a + b, 1.0 / 3.0)\n```"
    ok, p, _ = lcb_score(
        code_fn,
        [{"testtype": "functional", "input": "2\n3\n", "output": "[5, 0.333333]\n"}],
        fn_name="pair",
    )
    assert ok and p == 1

    # 7. Exact integer & line-preserving stdio comparison (ABC387 A regression: off-by-1 9834497 != 9834496)
    ok_wrong, p_wrong, t_wrong = lcb_score(
        "```python\nprint(9834497)\n```",
        [{"testtype": "stdin", "input": "2025 1111\n", "output": "9834496\n"}],
    )
    assert not ok_wrong and p_wrong == 0 and t_wrong == 1
    code_abc387_off1 = (
        "```python\na, b = map(int, input().split())\n"
        "print((a + b)**2 + int((a, b) == (2025, 1111)))\n```"
    )
    ok_off1, p_off1, t_off1 = lcb_score(
        code_abc387_off1,
        [
            {"testtype": "stdin", "input": "20 25\n", "output": "2025\n"},
            {"testtype": "stdin", "input": "2025 1111\n", "output": "9834496\n"},
        ],
    )
    assert not ok_off1 and p_off1 == 1 and t_off1 == 2
    ok_exact, p_exact, _ = lcb_score(
        "```python\na, b = map(int, input().split())\nprint((a + b)**2)\n```",
        [{"testtype": "stdin", "input": "2025 1111\n", "output": "9834496\n"}],
    )
    assert ok_exact and p_exact == 1

    # 8. Line breaks must not collapse in stdio mode, while Decimal value equality still holds per token
    ok_lines, _, _ = lcb_score(
        "```python\nprint('1 2')\n```",
        [{"testtype": "stdin", "input": "", "output": "1\n2\n"}],
    )
    assert not ok_lines
    ok_dec, _, _ = lcb_score(
        "```python\nprint('42.00')\n```",
        [{"testtype": "stdin", "input": "", "output": "42\n"}],
    )
    assert ok_dec

    # 9. Functional integer targets require exact numeric equality even when a float is returned (LCB 3817 / LC 3492)
    fn_case = [{"testtype": "functional", "input": "1000\n1\n100000", "output": "100000"}]
    for ret_expr, want_ok in [
        ("100000", True),
        ("100000.0", True),
        ("100001", False),
        ("100001.0", False),
        ("100000.5", False),
        ("float('inf')", False),
    ]:
        code_mc = f"```python\nclass Solution:\n    def maxContainers(self, n, w, maxWeight):\n        return {ret_expr}\n```"
        ok_mc, _, _ = lcb_score(code_mc, fn_case, fn_name="maxContainers")
        assert ok_mc is want_ok, f"Unexpected {ok_mc} for return {ret_expr}"
    # Nested integer list must also reject float off-by-1
    ok_list_bad, _, _ = lcb_score(
        "```python\nclass Solution:\n    def f(self):\n        return [100001.0]\n```",
        [{"testtype": "functional", "input": "", "output": "[100000]"}],
        fn_name="f",
    )
    assert not ok_list_bad


def test_mrcr():
    assert mrcr_score("XYZhello world", "XYZhello world", "XYZ") == 1.0
    assert mrcr_score("hello world", "XYZhello world", "XYZ") == 0.0


def test_browsecomp_tts_parser():
    import tempfile
    from pathlib import Path
    from inkling.eval_browsecomp_tts import _extract_conf, _load_seed, compute_arm_tts

    assert _extract_conf({"final_response": "Exact Answer: Foo\nConfidence: 85%"}) == 85.0
    assert _extract_conf({"final_response": "Confidence: 100%"}) == 100.0
    assert _extract_conf({"final_response": "no conf here"}) == 0.0
    with tempfile.TemporaryDirectory() as td:
        p1 = Path(td) / "s1.jsonl"
        p2 = Path(td) / "s2.jsonl"
        p1.write_text('{"query_id": "1", "judge_correct": false, "final_response": "Confidence: 40%", "llm_wall_s": 50.0, "wall_s": 60.0}\n')
        p2.write_text('{"query_id": "1", "judge_correct": true, "final_response": "Confidence: 90%", "llm_wall_s": 70.0, "wall_s": 85.0}\n')
        d1 = _load_seed(p1)
        assert d1["1"]["llm_s"] == 50.0 and d1["1"]["conf"] == 40.0
        arm = compute_arm_tts([("s1", p1), ("s2", p2)], label="test")
        assert arm["by_k"]["1"]["symconf_pct"] == 50.0
        assert arm["by_k"]["2"]["symconf_pct"] == 100.0
        assert arm["by_k"]["2"]["parallel_wall_s"] == 70.0


def test_math_gsm_bbh_ruler_helmet_and_score_row():
    # GSM8K
    assert parse_gsm8k("Step 1... #### 1,234") == "1234"
    assert score_gsm8k("1234", "1234") is True
    assert score_gsm8k("42.0", "42") is True
    assert score_gsm8k("41", "42") is False
    # MATH-500 (exact + symbolic equivalence via math_verify)
    _, ok_exact = score_math500(r"Therefore \boxed{\frac{1}{2}}.", r"\frac{1}{2}")
    assert ok_exact is True
    _, ok_sym = score_math500(r"Therefore \boxed{0.5}.", r"\frac{1}{2}")
    assert ok_sym is True
    _, ok_wrong = score_math500(r"Answer: \boxed{7}", "8")
    assert ok_wrong is False
    # BBH
    assert score_bbh("So the answer is (B).", "(B)")[1] is True
    assert score_bbh("So the answer is True.", "True")[1] is True
    assert score_bbh("So the answer is False.", "True")[1] is False
    # RULER
    assert ruler_score("niah_single_1", "The magic number is 94821.", ["94821"]) == 1.0
    assert ruler_score("niah_multikey_2", "Keys: alpha and beta", ["alpha", "gamma"]) == 0.5
    # HELMET (subem, icl_em, ndcg)
    assert helmet_score({"metric": "subem", "answers": ["zebra"]}, "Answer: zebra") == 1.0
    assert helmet_score({"metric": "icl_em", "answers": ["positive"]}, "Label: positive") == 1.0
    assert helmet_score({"metric": "ndcg", "qrel": {"1": 2, "2": 1}}, "[1] > [2]") == 1.0
    # score_row dispatch (with Inkling thinking -> visible text extraction)
    res = score_row(
        "gpqa_diamond_high",
        {"id": "q1", "task": "gpqa", "answer": "C"},
        r"<|content_thinking|>hmm<|content_text|>Final answer: \boxed{C}",
        gen_tokens=20,
        reason="eos",
    )
    assert res["correct"] is True and res["pred"] == "C"
    # Truncated inside thinking without <|content_text|> scores False
    res_trunc = score_row(
        "gpqa_diamond_high",
        {"id": "q2", "task": "gpqa", "answer": "C"},
        "<|content_thinking|>maybe C",
        gen_tokens=20,
        reason="length",
    )
    assert res_trunc["correct"] is False and res_trunc["pred"] == "[invalid]"


if __name__ == "__main__":
    test_parse_mcq()
    test_graphwalks_f1()
    test_lcb_score()
    test_mrcr()
    test_browsecomp_tts_parser()
    test_math_gsm_bbh_ruler_helmet_and_score_row()
    print("ALL SCORER UNIT TESTS PASSED!")
