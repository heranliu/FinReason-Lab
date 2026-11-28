"""Tests for FinQA restricted executor, answer parser, evidence isolation, truncation, and Qwen3 masking."""

from __future__ import annotations

import pytest
from transformers import AutoTokenizer

from finreason_lab.data import (
    build_non_thinking_example,
    check_evidence_survival,
    format_context_evidence,
    format_oracle_evidence,
)
from finreason_lab.evaluate import enforce_split_guard
from finreason_lab.verify import compare_answers, execute_program, extract_answer, program_to_d2_trace


def test_finqa_executor_arithmetic_and_refs() -> None:
    res = execute_program("subtract(100, 80), divide(#0, 80)")
    assert res.ok
    assert res.value == pytest.approx(0.25, rel=1e-6)

    res2 = execute_program("add(const_100, (25.5)), multiply(#0, const_2)")
    assert res2.ok
    assert res2.value == pytest.approx((100.0 - 25.5) * 2.0, rel=1e-6)

    res3 = execute_program("greater(150, 120)")
    assert res3.ok
    assert res3.value == "yes"

    bad = execute_program("divide(10, 0)")
    assert not bad.ok
    assert bad.error == "zero_division"


def test_finqa_executor_table_ops() -> None:
    table = [
        ["Metric", "2020", "2021"],
        ["Revenue", "$1,000", "$1,200"],
        ["Margin", "10%", "15%"],
    ]
    res_sum = execute_program("table_sum(Revenue, none)", table=table)
    assert res_sum.ok
    assert res_sum.value == pytest.approx(2200.0)

    res_avg = execute_program("table_average(Margin, none)", table=table)
    assert res_avg.ok
    assert res_avg.value == pytest.approx(0.125)


def test_strict_answer_parser_and_comparator() -> None:
    # Must NOT guess from arbitrary intermediate numbers when <answer> tag is missing
    no_tag = extract_answer("First 100 - 80 = 20, then 20 / 80 = 0.25, so 25%.")
    assert no_tag.status == "parse_failure"

    refusal = extract_answer("I cannot answer this based on the provided text.")
    assert refusal.status == "refusal"

    bad_unit = extract_answer("<answer>25 apples</answer>")
    assert bad_unit.status == "invalid_unit"

    v1 = compare_answers("Step 0: 0.25\n<answer>25%</answer>", gold_answer="25%", gold_exe_ans=0.25)
    assert v1.correct

    v2 = compare_answers("<think>\n\n</think>\n\n<answer>(12.5%)</answer>", gold_answer="-12.5%", gold_exe_ans=-0.125)
    assert v2.correct

    v3 = compare_answers("<answer>20%</answer>", gold_answer="25%", gold_exe_ans=0.25)
    assert not v3.correct


def test_d2_trace_generation_and_gold_evidence_isolation() -> None:
    record = {
        "id": "TEST/2021/page_1.pdf-1",
        "pre_text": ["Revenue was $100 million in 2020 and $125 million in 2021."],
        "post_text": ["Management noted strong growth."],
        "table": [["Year", "Revenue"], ["2020", "100"], ["2021", "125"]],
        "qa": {
            "question": "What is the percentage growth in revenue from 2020 to 2021?",
            "answer": "25%",
            "exe_ans": 0.25,
            "program": "subtract(125, 100), divide(#0, 100)",
            "gold_inds": {"text_0": "Revenue was $100 million in 2020 and $125 million in 2021."},
        },
    }
    oracle = format_oracle_evidence(record)
    assert "subtract(125, 100)" not in oracle
    assert "<answer>25%</answer>" not in oracle
    assert "25%" not in oracle
    assert "Revenue was $100 million" in oracle

    ctx = format_context_evidence(record)
    assert "Pre-table Context:" in ctx
    assert "Post-table Context:" in ctx

    trace, reason = program_to_d2_trace(
        record["qa"]["program"], record["table"], record["qa"]["answer"], record["qa"]["exe_ans"]
    )
    assert trace is not None and reason == "ok"
    assert "<answer>25%</answer>" in trace


def test_qwen3_non_thinking_mask_and_truncation_detection() -> None:
    tok = AutoTokenizer.from_pretrained(
        "Qwen/Qwen3-1.7B", revision="70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"
    )
    ex = build_non_thinking_example(
        tok,
        user_prompt="Evidence:\n- [text_0] Sales grew from 80 to 100.\n\nQuestion: Growth rate?",
        assistant_target="Step 0: subtract(100, 80) = 20\n<answer>25%</answer>",
        max_length=2048,
    )
    assert not ex["truncated"]
    # Verify empty <think>\n\n</think>\n\n block is inside masked prompt tokens (-100), NOT supervised!
    prompt_decoded = tok.decode(ex["input_ids"][: ex["prompt_tokens"]], skip_special_tokens=False)
    assert "<think>\n\n</think>\n\n" in prompt_decoded
    assert all(lbl == -100 for lbl in ex["labels"][: ex["prompt_tokens"]])

    sup_ids = [tid for tid, lbl in zip(ex["input_ids"], ex["labels"]) if lbl != -100]
    sup_decoded = tok.decode(sup_ids, skip_special_tokens=False)
    assert sup_decoded.startswith("Step 0:")
    assert "<answer>25%</answer>" in sup_decoded
    assert sup_decoded.endswith(tok.eos_token)

    # Verify truncation & evidence survival detection
    long_prompt = ("filler word " * 300) + "KEY_EVIDENCE_SENTENCE_2021"
    surv = check_evidence_survival(tok, long_prompt, {"text_99": "KEY_EVIDENCE_SENTENCE_2021"}, max_input_tokens=64)
    assert surv["truncated"]
    assert not surv["all_gold_snippets_survived"]
    assert "text_99" in surv["missing_keys"]


def test_split_permission_guard() -> None:
    with pytest.raises(PermissionError):
        enforce_split_guard("public_test")
    with pytest.raises(PermissionError):
        enforce_split_guard("confirmatory_finqa", allow_confirmatory_test=True, frozen_config_hash=None)
    enforce_split_guard("dev")
    enforce_split_guard("public_test", allow_confirmatory_test=True, frozen_config_hash="abc123")
