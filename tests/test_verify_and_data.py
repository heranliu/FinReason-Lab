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
from finreason_lab.verify import (
    compare_answers,
    evaluate_reasoning_style_comparable,
    execute_program,
    extract_answer,
    program_to_d2_trace,
    score_thinking_boundary_aware,
)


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
    with pytest.raises(PermissionError):
        enforce_split_guard(
            "confirmatory_finqa",
            allow_confirmatory_test=True,
            frozen_config_hash="abc123",
            expected_config_hash="deadbeef",
        )
    enforce_split_guard("dev")
    enforce_split_guard("public_test", allow_confirmatory_test=True, frozen_config_hash="abc123")
    enforce_split_guard(
        "public_test",
        allow_confirmatory_test=True,
        frozen_config_hash="abc123",
        expected_config_hash="ABC123",
    )


def test_percentage_unit_and_magnitude_boundaries() -> None:
    from finreason_lab.verify import compare_gsm8k_answer, extract_semantic_answer, parse_quantity, quantities_equivalent

    # Boundary tests explicitly mandated by P0 Task 2
    assert not compare_answers("<answer>25%</answer>", "0.25%", 0.0025).correct
    assert not compare_answers("<answer>1%</answer>", "0%", 0.0).correct
    assert not compare_answers("<answer>0.1%</answer>", "1%", 0.01).correct
    assert not compare_answers("<answer>25</answer>", "0.25", 0.25).correct
    assert not compare_answers("<answer>25</answer>", "25%", 0.25).correct
    assert not compare_answers("<answer>4667%</answer>", "46.67%", 46.67488).correct

    # Valid equivalent encodings
    assert compare_answers("<answer>25%</answer>", "25%", 0.25).correct
    assert compare_answers("<answer>0.25</answer>", "25%", 0.25).correct
    assert compare_answers("<answer>46.67%</answer>", "46.67%", 46.67488).correct
    assert compare_answers("<answer>-3.08%</answer>", "-3.08%", -3.08).correct
    assert compare_answers("<answer>$ 47.9 million</answer>", "$ 47.9 million", 47.9).correct
    assert compare_answers("<answer>$ 47,900,000</answer>", "$ 47.9 million", 47.9).correct
    assert not compare_answers("<answer>$ 47.9 billion</answer>", "$ 47.9 million", 47.9).correct

    q_bps, err_b = parse_quantity("100 bps")
    assert err_b is None and q_bps is not None
    q_pct, _ = parse_quantity("1%")
    assert q_pct is not None and quantities_equivalent(q_bps, q_pct)

    # D2 const_100 trace never double-multiplies DVN or UPS
    tr_dvn, r_dvn = program_to_d2_trace("add(379, 433), divide(379, #0), multiply(#1, const_100)", None, "46.67%", 46.67488)
    assert tr_dvn is not None and r_dvn == "ok" and "4667%" not in tr_dvn and "<answer>46.67%</answer>" in tr_dvn

    tr_ipg, r_ipg = program_to_d2_trace("subtract(283.6, 235.7)", None, "$ 47.9 million", 47.9)
    assert tr_ipg is not None and r_ipg == "ok" and "<answer>$ 47.9 million</answer>" in tr_ipg


def test_dual_strict_and_semantic_extraction_cases() -> None:
    from finreason_lab.verify import compare_gsm8k_answer, extract_semantic_answer

    # Exact Stage 0 failure cases from Task 1
    v_gsm = compare_gsm8k_answer("So, the tank holds $ \\boxed{24} $ gallons when full.", 24.0)
    assert not v_gsm.strict_correct and v_gsm.strict_status == "parse_failure"
    assert not v_gsm.format_compliant
    assert v_gsm.semantic_correct and v_gsm.semantic_source == "boxed"

    v_aon = compare_answers(
        "The highest value for total operating segments during this period is 11287.",
        gold_answer="11287",
        gold_exe_ans=11287.0,
    )
    assert not v_aon.strict_correct and v_aon.strict_status == "parse_failure"
    assert v_aon.semantic_correct and v_aon.semantic_source == "concluding_sentence"

    # Must NEVER grab arbitrary last number from intermediate arithmetic steps
    v_step = compare_answers("Step 1: 100 - 80 = 20.\nNow divide 20 by 80", gold_answer="20", gold_exe_ans=20.0)
    assert not v_step.strict_correct and not v_step.semantic_correct

    # Ambiguous multi-value output must be flagged ambiguous and NOT marked correct
    v_amb = compare_answers("<answer>3.01% and 15.81%</answer>", gold_answer="3.0%", gold_exe_ans=0.0301)
    assert not v_amb.strict_correct and not v_amb.semantic_correct
    assert v_amb.semantic_status == "ambiguous"

    amb_box = extract_semantic_answer("Either \\boxed{10} or \\boxed{20}")
    assert amb_box.status == "ambiguous"


def test_verify_generated_dsl_trace_and_ablation() -> None:
    from finreason_lab.verify import compare_answers_strict_ablation, verify_generated_dsl_trace

    # 1. ETFC/2011/page_82.pdf-2 exact Stage 1 observation: 1751.2 / 1934.2 = 0.905387, NOT 0.899966
    etfc = verify_generated_dsl_trace(
        raw_output="Step 0: divide(1751.2, 1934.2) = 0.899966\n<answer>90%</answer>",
        table=None,
        prompt_text="Numerator 1751.2 and denominator 1934.2.",
        gold_answer="91%",
        gold_exe_ans=0.90539,
    )
    assert etfc["program_parsed"] is True
    assert etfc["execution_ok"] is True
    assert etfc["all_steps_accurate"] is False
    assert etfc["step_accuracy"] == pytest.approx(0.0)
    assert etfc["execution_correct"] is True
    assert etfc["operands_grounded_in_input"] is True
    assert etfc["final_strict_correct"] is True
    assert etfc["right_answer_wrong_reasoning"] is True

    # 2. HUM/2017/page_133.pdf-3: 170 / 1.14 = 149.1228, NOT 148.148
    hum = verify_generated_dsl_trace(
        raw_output="Step 0: divide(170, 1.14) = 148.148\n<answer>148.15</answer>",
        table=None,
        prompt_text="170 and 1.14",
        gold_answer="149",
        gold_exe_ans=149.12281,
    )
    assert hum["program_parsed"] is True
    assert hum["all_steps_accurate"] is False
    assert hum["right_answer_wrong_reasoning"] is True

    # 3. Clean faithful trace + ungrounded operand + unparseable non-DSL
    clean = verify_generated_dsl_trace(
        raw_output="Step 0: divide(1751.2, 1934.2) = 0.905387\n<answer>90.54%</answer>",
        table=None,
        prompt_text="1751.2 and 1934.2",
        gold_answer="91%",
        gold_exe_ans=0.90539,
    )
    assert clean["program_parsed"] and clean["all_steps_accurate"] and clean["execution_correct"]
    assert clean["answer_program_consistent"] and not clean["right_answer_wrong_reasoning"]

    ungrounded = verify_generated_dsl_trace(
        raw_output="Step 0: add(9999, 1) = 10000\n<answer>10000</answer>",
        table=None,
        prompt_text="Assets were 500 and liabilities were 200.",
        gold_answer="10000",
        gold_exe_ans=10000.0,
    )
    assert ungrounded["operands_grounded_in_input"] is False
    assert "9999" in ungrounded["ungrounded_operands"]

    non_dsl = verify_generated_dsl_trace(
        raw_output="The answer is clearly <answer>42</answer>",
        table=None,
        prompt_text="Compute something.",
        gold_answer="42",
        gold_exe_ans=42.0,
    )
    assert non_dsl["program_parsed"] is False
    assert non_dsl["error"] == "no_dsl_step_lines"

    bool_mismatch = verify_generated_dsl_trace(
        raw_output="Step 0: divide(10, 2) = 5\n<answer>yes</answer>",
        table=None,
        prompt_text="10 and 2",
        gold_answer="5",
        gold_exe_ans=5.0,
    )
    assert bool_mismatch["program_parsed"] is True
    assert bool_mismatch["answer_program_consistent"] is False
    assert bool_mismatch["final_semantic_correct"] is False

    # 4. Scorer sensitivity ablations
    s_base, sem_base = compare_answers_strict_ablation("<answer>47.9</answer>", "$ 47.9 million", 47.9)
    assert s_base and sem_base
    s_curr, _ = compare_answers_strict_ablation(
        "<answer>€ 47.9</answer>", "$ 47.9 million", 47.9, require_currency_match=True
    )
    assert not s_curr
    s_scale, _ = compare_answers_strict_ablation(
        "<answer>47.9</answer>", "$ 47.9 million", 47.9, require_explicit_scale_match=True
    )
    assert not s_scale
    s_pp, _ = compare_answers_strict_ablation("<answer>0.25</answer>", "25%", 0.25, strict_pp_vs_ratio=True)
    assert not s_pp
    s_no_exe, _ = compare_answers_strict_ablation("<answer>47.9</answer>", "40.0", 47.9, disable_exe_ans_fallback=True)
    assert not s_no_exe
    s_with_exe, _ = compare_answers_strict_ablation("<answer>47.9</answer>", "40.0", 47.9, disable_exe_ans_fallback=False)
    assert s_with_exe


def test_score_thinking_boundary_aware() -> None:
    closed_ok = score_thinking_boundary_aware(
        "<think>First subtract 80 from 100 to get 20, then divide 20 by 80.</think>\n<answer>25%</answer>",
        task_type="finqa",
        gold_answer="25%",
        gold_exe_ans=0.25,
        truncated=False,
    )
    assert closed_ok["has_think_open"] and closed_ok["has_think_close"]
    assert closed_ok["protocol_complete"]
    assert closed_ok["final_region_strict_correct"]
    assert closed_ok["final_region_semantic_correct"]

    # Unclosed <think> containing <answer>24</answer> (E02-style drift)
    unclosed_ans = score_thinking_boundary_aware(
        "<think>Let's calculate 6 * 4 = 24.\n<answer>24</answer>",
        task_type="gsm8k",
        gold_number=24.0,
        truncated=False,
    )
    assert unclosed_ans["has_think_open"] and not unclosed_ans["has_think_close"]
    assert not unclosed_ans["protocol_complete"]
    assert unclosed_ans["think_region_answer_correct"]
    assert not unclosed_ans["final_region_strict_correct"]
    assert not unclosed_ans["final_region_semantic_correct"]
    assert unclosed_ans["any_region_semantic_correct"]

    # Truncated trace fails protocol completeness even if tags closed
    trunc_trace = score_thinking_boundary_aware(
        "<think>done</think><answer>24</answer>",
        task_type="gsm8k",
        gold_number=24.0,
        truncated=True,
    )
    assert not trunc_trace["protocol_complete"]
    assert trunc_trace["final_region_semantic_correct"]


def test_evaluate_reasoning_style_comparable() -> None:
    prompt = "Revenue was 100 in 2020 and 125 in 2021."
    dsl_trace = "Step 1: subtract(125, 100) = 25\nStep 2: divide(#0, 100) = 0.25\n<answer>25%</answer>"
    res_dsl = evaluate_reasoning_style_comparable(
        dsl_trace, table=[], prompt_text=prompt, gold_answer="25%", gold_exe_ans=0.25, gen_tokens=32
    )
    assert res_dsl["reasoning_style"] == "valid_dsl"
    assert res_dsl["dsl_attempted"] and res_dsl["dsl_valid_parsed"]
    assert res_dsl["final_semantic_correct"]
    assert res_dsl["dsl_execution_correct_all"] is True
    assert res_dsl["dsl_step_accuracy"] == pytest.approx(1.0)
    assert res_dsl["dsl_execution_accuracy"] is True
    assert res_dsl["dsl_operands_grounded_in_input"] is True
    assert res_dsl["nl_number_overlap_rate"] is None

    invalid_dsl = "Step 0: divide(125, 0) = err\n<answer>25%</answer>"
    res_inv = evaluate_reasoning_style_comparable(
        invalid_dsl, table=[], prompt_text=prompt, gold_answer="25%", gold_exe_ans=0.25, gen_tokens=20
    )
    assert res_inv["reasoning_style"] == "invalid_dsl_attempt"
    assert res_inv["dsl_attempted"] and not res_inv["dsl_valid_parsed"]
    assert res_inv["dsl_execution_correct_all"] is False
    assert res_inv["dsl_step_accuracy"] is None
    assert res_inv["dsl_operands_grounded_in_input"] is None

    mixed_trace = (
        "Let us examine the two revenue years from 2020 to 2021 carefully before writing steps.\n"
        "Step 0: subtract(125, 100) = 25\nStep 1: divide(#0, 100) = 0.25\n<answer>25%</answer>"
    )
    res_mix = evaluate_reasoning_style_comparable(
        mixed_trace, table=[], prompt_text=prompt, gold_answer="25%", gold_exe_ans=0.25, gen_tokens=40
    )
    assert res_mix["reasoning_style"] == "mixed_reasoning"
    assert res_mix["dsl_attempted"] and res_mix["dsl_valid_parsed"]
    assert res_mix["dsl_execution_correct_all"] is True

    nl_trace = "First calculate 125 - 100 = 25. Then divide 25 by 100 to get 0.25, which is 25%.\n<answer>25%</answer>"
    res_nl = evaluate_reasoning_style_comparable(
        nl_trace, table=[], prompt_text=prompt, gold_answer="25%", gold_exe_ans=0.25, gen_tokens=30
    )
    assert res_nl["reasoning_style"] == "natural_language_reasoning"
    assert not res_nl["dsl_attempted"] and not res_nl["dsl_valid_parsed"]
    assert res_nl["final_semantic_correct"]
    assert res_nl["dsl_step_accuracy"] is None
    assert res_nl["dsl_execution_accuracy"] is None
    assert res_nl["dsl_answer_program_consistent"] is None
    assert res_nl["dsl_operands_grounded_in_input"] is None
    assert res_nl["nl_number_overlap_rate"] is not None

    ans_only = "<answer>25%</answer>"
    res_ans = evaluate_reasoning_style_comparable(
        ans_only, table=[], prompt_text=prompt, gold_answer="25%", gold_exe_ans=0.25, gen_tokens=6
    )
    assert res_ans["reasoning_style"] == "answer_only"
    assert res_ans["final_semantic_correct"]
    assert res_ans["dsl_step_accuracy"] is None

    other_trace = "I cannot determine."
    res_oth = evaluate_reasoning_style_comparable(
        other_trace, table=[], prompt_text=prompt, gold_answer="25%", gold_exe_ans=0.25, gen_tokens=5
    )
    assert res_oth["reasoning_style"] == "other"



