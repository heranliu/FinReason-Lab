"""Restricted FinQA program executor, <answer> parser, comparator, and D2 trace builder."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any

CONST_MAP: dict[str, float] = {
    "const_m1": -1.0,
    "const_1": 1.0,
    "const_2": 2.0,
    "const_3": 3.0,
    "const_4": 4.0,
    "const_5": 5.0,
    "const_6": 6.0,
    "const_7": 7.0,
    "const_8": 8.0,
    "const_9": 9.0,
    "const_10": 10.0,
    "const_100": 100.0,
    "const_1000": 1000.0,
    "const_10000": 10000.0,
    "const_100000": 100000.0,
    "const_1000000": 1000000.0,
    "const_10000000": 10000000.0,
    "const_100000000": 100000000.0,
    "const_1000000000": 1000000000.0,
}

OP_DISPLAY = {
    "add": "+",
    "subtract": "-",
    "multiply": "*",
    "divide": "/",
    "exp": "^",
    "greater": ">",
}

_ANSWER_TAG_RE = re.compile(r"<answer>\s*(.*?)\s*</answer>", re.IGNORECASE | re.DOTALL)
_OP_CALL_RE = re.compile(r"^([a-zA-Z_][a-zA-Z0-9_]*)\((.*)\)$")
_REFUSAL_RE = re.compile(
    r"\b(cannot answer|unable to answer|insufficient information|not enough information|cannot determine)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class ExecutionResult:
    """Result of executing a FinQA DSL program."""

    ok: bool
    value: float | str | None
    steps: list[dict[str, Any]]
    error: str | None = None


@dataclass(frozen=True)
class ParseResult:
    """Structured parse result for model output <answer>...</answer>."""

    status: str  # "ok", "parse_failure", "invalid_unit", "refusal"
    raw_answer: str | None
    value: float | None = None
    is_percent: bool = False
    is_bool: bool | None = None
    error: str | None = None


@dataclass(frozen=True)
class EvalVerdict:
    """Comparison verdict between predicted text and gold FinQA answer."""

    correct: bool
    parse_status: str
    pred_raw: str | None
    pred_value: float | str | None
    gold_value: float | str | None
    reason: str


def parse_number_string(raw: str) -> tuple[float | None, bool, str | None]:
    """Parse numeric string with optional $, %, commas, or accounting parentheses.

    Returns (numeric_value, is_percent, error_msg).
    Does NOT silently scale percentages by 0.01 unless explicitly requested by caller;
    instead returns the written scalar and is_percent flag so units remain explicit.
    """
    if raw is None:
        return None, False, "none_input"
    s = str(raw).strip()
    if not s:
        return None, False, "empty_input"

    lower = s.lower()
    if lower in {"yes", "true"}:
        return None, False, "bool_yes"
    if lower in {"no", "false"}:
        return None, False, "bool_no"

    is_percent = "%" in s or "percent" in lower
    neg_paren = s.startswith("(") and s.endswith(")")
    if neg_paren:
        s = s[1:-1].strip()

    # Strip currency symbols, commas, percent sign, trailing words like million/billion if disallowed
    cleaned = s.replace(",", "").replace("$", "").replace("€", "").replace("£", "").replace("%", "").strip()
    # Reject strings containing stray alphabetic words (e.g. "25 apples")
    if re.search(r"[a-zA-Z]", cleaned):
        # Allow scientific notation like 1.5e-3
        if not re.fullmatch(r"[+-]?(\d+(\.\d*)?|\.\d+)([eE][+-]?\d+)?", cleaned):
            return None, is_percent, f"invalid_unit_or_text:{raw}"

    try:
        val = float(cleaned)
    except ValueError:
        return None, is_percent, f"float_parse_failed:{raw}"

    if not math.isfinite(val):
        return None, is_percent, f"non_finite:{raw}"

    if neg_paren:
        val = -abs(val)
    return val, is_percent, None


def _resolve_arg(token: str, step_outputs: list[float | str], table: list[list[str]] | None) -> float:
    tok = token.strip()
    if tok.startswith("#"):
        idx = int(tok[1:])
        if idx < 0 or idx >= len(step_outputs):
            raise ValueError(f"step_ref_out_of_range:{tok}")
        v = step_outputs[idx]
        if isinstance(v, str):
            raise ValueError(f"cannot_use_bool_step_in_math:{tok}")
        return float(v)
    if tok in CONST_MAP:
        return CONST_MAP[tok]

    # FinQA program literals: percentages in programs like `25%` evaluate as 0.25 in official FinQA
    val, is_pct, err = parse_number_string(tok)
    if err is not None or val is None:
        raise ValueError(f"invalid_program_arg:{tok}:{err}")
    return val / 100.0 if is_pct else val


def _table_column_values(col_header: str, table: list[list[str]]) -> list[float]:
    if not table:
        raise ValueError("empty_table")
    target = col_header.strip().lower()
    # In FinQA, table[0] is usually header, or row labels are in col 0 and table_* aggregates a row
    # Official FinQA `table_sum(row_name, none)` aggregates numeric cells in the row matching row_name!
    for row in table:
        if row and row[0].strip().lower() == target:
            vals: list[float] = []
            for cell in row[1:]:
                v, is_pct, err = parse_number_string(cell)
                if err is None and v is not None:
                    vals.append(v / 100.0 if is_pct else v)
            if vals:
                return vals
    # Fallback: check column match
    headers = [h.strip().lower() for h in table[0]]
    if target in headers:
        cidx = headers.index(target)
        vals = []
        for row in table[1:]:
            if cidx < len(row):
                v, is_pct, err = parse_number_string(row[cidx])
                if err is None and v is not None:
                    vals.append(v / 100.0 if is_pct else v)
        if vals:
            return vals
    raise ValueError(f"table_target_not_found:{col_header}")


def split_program_steps(program_str: str) -> list[str]:
    """Split FinQA `program` string into individual op(...) calls."""
    if not program_str or not program_str.strip():
        return []
    steps: list[str] = []
    buf: list[str] = []
    depth = 0
    for ch in program_str:
        if ch == "(":
            depth += 1
            buf.append(ch)
        elif ch == ")":
            depth -= 1
            buf.append(ch)
            if depth == 0:
                step = "".join(buf).strip().lstrip(",").strip()
                if step:
                    steps.append(step)
                buf = []
        elif ch == "," and depth == 0:
            continue
        else:
            buf.append(ch)
    rem = "".join(buf).strip().lstrip(",").strip()
    if rem:
        steps.append(rem)
    return steps


def execute_program(program_str: str, table: list[list[str]] | None = None) -> ExecutionResult:
    """Safely execute a FinQA program string using restricted arithmetic operations."""
    try:
        raw_steps = split_program_steps(program_str)
    except Exception as exc:
        return ExecutionResult(ok=False, value=None, steps=[], error=f"split_error:{exc}")

    if not raw_steps:
        return ExecutionResult(ok=False, value=None, steps=[], error="empty_program")

    outputs: list[float | str] = []
    trace_steps: list[dict[str, Any]] = []

    try:
        for i, step in enumerate(raw_steps):
            m = _OP_CALL_RE.match(step.strip())
            if not m:
                return ExecutionResult(ok=False, value=None, steps=trace_steps, error=f"malformed_step:{step}")
            op = m.group(1).strip()
            args = [a.strip() for a in m.group(2).split(",")]
            if len(args) != 2:
                return ExecutionResult(ok=False, value=None, steps=trace_steps, error=f"arity_error:{step}")

            if op in {"table_max", "table_min", "table_sum", "table_average"}:
                if table is None:
                    return ExecutionResult(ok=False, value=None, steps=trace_steps, error="missing_table")
                vals = _table_column_values(args[0], table)
                if op == "table_max":
                    res: float | str = max(vals)
                elif op == "table_min":
                    res = min(vals)
                elif op == "table_sum":
                    res = sum(vals)
                else:
                    res = sum(vals) / len(vals)
            elif op in {"add", "subtract", "multiply", "divide", "exp", "greater"}:
                a = _resolve_arg(args[0], outputs, table)
                b = _resolve_arg(args[1], outputs, table)
                if op == "add":
                    res = a + b
                elif op == "subtract":
                    res = a - b
                elif op == "multiply":
                    res = a * b
                elif op == "divide":
                    if abs(b) < 1e-12:
                        return ExecutionResult(ok=False, value=None, steps=trace_steps, error="zero_division")
                    res = a / b
                elif op == "exp":
                    res = a ** b
                else:
                    res = "yes" if a > b else "no"
            else:
                return ExecutionResult(ok=False, value=None, steps=trace_steps, error=f"unsupported_op:{op}")

            outputs.append(res)
            trace_steps.append({"step_idx": i, "op": op, "args": args, "raw": step, "output": res})
    except Exception as exc:
        return ExecutionResult(ok=False, value=None, steps=trace_steps, error=str(exc))

    return ExecutionResult(ok=True, value=outputs[-1], steps=trace_steps, error=None)


def _scalar_equiv(pred_val: float, pred_pct: bool, gold_val: float, gold_pct: bool, tol: float = 1e-2) -> bool:
    """Compare predicted and gold scalars respecting percentage vs ratio conventions."""
    candidates_pred = [pred_val]
    if pred_pct:
        candidates_pred.append(pred_val / 100.0)
    else:
        # Sometimes gold is written as ratio 0.25 while model outputs 25% or vice versa
        candidates_pred.append(pred_val * 100.0 if gold_pct else pred_val)

    candidates_gold = [gold_val]
    if gold_pct:
        candidates_gold.append(gold_val / 100.0)

    # Exact direct match or FinQA-consistent percentage match
    for pv in [pred_val / 100.0 if pred_pct else pred_val, pred_val]:
        for gv in candidates_gold:
            scale = max(1.0, abs(gv))
            if abs(pv - gv) <= tol * scale or round(pv, 4) == round(gv, 4):
                return True
            if gold_pct and not pred_pct and abs(pv * 100.0 - gold_val) <= tol * max(1.0, abs(gold_val)):
                # Only allow ratio->percent if pv was a fractional ratio matching gold_val/100
                if abs(pv - gold_val / 100.0) <= tol * max(1.0, abs(gold_val / 100.0)):
                    return True
    return False


def _canonical_gold(gold_answer: Any, gold_exe_ans: Any) -> tuple[float | str | None, bool]:
    """Extract canonical numeric/boolean representation of FinQA gold answer."""
    ans_str = "" if gold_answer is None else str(gold_answer).strip()
    if ans_str.lower() in {"yes", "no"}:
        return ans_str.lower(), False
    if isinstance(gold_exe_ans, str) and gold_exe_ans.strip().lower() in {"yes", "no"}:
        return gold_exe_ans.strip().lower(), False

    val, is_pct, err = parse_number_string(ans_str)
    if err is None and val is not None:
        return val, is_pct

    if isinstance(gold_exe_ans, (int, float)) and not isinstance(gold_exe_ans, bool):
        return float(gold_exe_ans), False
    return None, False


def format_gold_answer_tag(gold_answer: Any, gold_exe_ans: Any) -> str:
    """Format canonical gold answer inside <answer>...</answer>."""
    ans_str = "" if gold_answer is None else str(gold_answer).strip()
    if ans_str:
        return f"<answer>{ans_str}</answer>"
    return f"<answer>{gold_exe_ans}</answer>"


def extract_answer(text: str) -> ParseResult:
    """Strictly parse `<answer>...</answer>` without guessing arbitrary intermediate numbers."""
    if text is None or not str(text).strip():
        return ParseResult(status="parse_failure", raw_answer=None, error="empty_output")

    # Strip any empty or populated <think>...</think> prefix cleanly before looking for <answer>
    cleaned_text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()

    matches = _ANSWER_TAG_RE.findall(cleaned_text)
    if not matches:
        if _REFUSAL_RE.search(cleaned_text):
            return ParseResult(status="refusal", raw_answer=None, error="refusal_without_answer_tag")
        return ParseResult(status="parse_failure", raw_answer=None, error="missing_answer_tag")

    raw_ans = matches[-1].strip()
    if not raw_ans:
        return ParseResult(status="parse_failure", raw_answer=raw_ans, error="empty_answer_tag")

    low = raw_ans.lower()
    if low in {"yes", "true"}:
        return ParseResult(status="ok", raw_answer=raw_ans, is_bool=True)
    if low in {"no", "false"}:
        return ParseResult(status="ok", raw_answer=raw_ans, is_bool=False)

    val, is_pct, err = parse_number_string(raw_ans)
    if err is not None or val is None:
        if _REFUSAL_RE.search(raw_ans):
            return ParseResult(status="refusal", raw_answer=raw_ans, error=err)
        return ParseResult(status="invalid_unit", raw_answer=raw_ans, is_percent=is_pct, error=err)

    return ParseResult(status="ok", raw_answer=raw_ans, value=val, is_percent=is_pct)


def compare_answers(
    pred_text: str,
    gold_answer: Any,
    gold_exe_ans: Any = None,
    tol: float = 1e-2,
) -> EvalVerdict:
    """Compare model generation strictly via <answer>...</answer> against FinQA gold."""
    parsed = extract_answer(pred_text)
    gold_canon, gold_is_pct = _canonical_gold(gold_answer, gold_exe_ans)

    if parsed.status != "ok":
        return EvalVerdict(
            correct=False,
            parse_status=parsed.status,
            pred_raw=parsed.raw_answer,
            pred_value=None,
            gold_value=gold_canon,
            reason=parsed.error or parsed.status,
        )

    if parsed.is_bool is not None:
        pred_bool = "yes" if parsed.is_bool else "no"
        ok = isinstance(gold_canon, str) and pred_bool == gold_canon
        return EvalVerdict(
            correct=ok,
            parse_status="ok",
            pred_raw=parsed.raw_answer,
            pred_value=pred_bool,
            gold_value=gold_canon,
            reason="match" if ok else "bool_mismatch",
        )

    assert parsed.value is not None
    if isinstance(gold_canon, str):
        return EvalVerdict(
            correct=False,
            parse_status="ok",
            pred_raw=parsed.raw_answer,
            pred_value=parsed.value,
            gold_value=gold_canon,
            reason="type_mismatch_num_vs_bool",
        )
    if gold_canon is None:
        return EvalVerdict(
            correct=False,
            parse_status="ok",
            pred_raw=parsed.raw_answer,
            pred_value=parsed.value,
            gold_value=None,
            reason="invalid_gold_answer",
        )

    # Check direct match against gold_answer and also gold_exe_ans if numeric
    ok = _scalar_equiv(parsed.value, parsed.is_percent, gold_canon, gold_is_pct, tol=tol)
    if not ok and isinstance(gold_exe_ans, (int, float)) and not isinstance(gold_exe_ans, bool):
        ok = _scalar_equiv(parsed.value, parsed.is_percent, float(gold_exe_ans), False, tol=tol)

    return EvalVerdict(
        correct=ok,
        parse_status="ok",
        pred_raw=parsed.raw_answer,
        pred_value=parsed.value,
        gold_value=gold_canon,
        reason="match" if ok else "value_mismatch",
    )


def program_matches_gold(
    program_str: str,
    table: list[list[str]] | None,
    gold_answer: Any,
    gold_exe_ans: Any,
    tol: float = 1e-2,
) -> tuple[bool, ExecutionResult, str]:
    """Verify whether executing `program_str` agrees with BOTH `exe_ans` and `answer` (when present)."""
    exe = execute_program(program_str, table)
    if not exe.ok or exe.value is None:
        return False, exe, exe.error or "execution_failed"

    gold_canon, gold_is_pct = _canonical_gold(gold_answer, gold_exe_ans)

    if isinstance(exe.value, str):
        ok = exe.value == gold_canon
        return ok, exe, "ok" if ok else f"bool_discrepancy:{exe.value}!={gold_canon}"

    # exe.value is float
    if isinstance(gold_exe_ans, (int, float)) and not isinstance(gold_exe_ans, bool):
        g_exe = float(gold_exe_ans)
        if abs(exe.value - g_exe) > max(1e-4, tol * max(1.0, abs(g_exe))):
            return False, exe, f"exe_ans_mismatch:{exe.value}!={g_exe}"

    # Also verify against written gold_answer string when non-empty (prevents noisy sign/ratio mismatches in D2)
    ans_str = "" if gold_answer is None else str(gold_answer).strip()
    if ans_str:
        ans_val, ans_pct, ans_err = parse_number_string(ans_str)
        if ans_err is None and ans_val is not None:
            # Allow either ratio (0.9655) or already-scaled percent (96.55) when gold_answer has '%'
            direct_ok = _scalar_equiv(exe.value, False, ans_val, ans_pct, tol=max(tol, 0.02))
            scaled_pct_ok = ans_pct and abs(exe.value - ans_val) <= max(0.05, 0.02 * max(1.0, abs(ans_val)))
            if not (direct_ok or scaled_pct_ok):
                return False, exe, f"program_vs_answer_mismatch:{exe.value}!={ans_str}"
        elif isinstance(gold_canon, str):
            return False, exe, f"type_mismatch:{exe.value}!={gold_canon}"

    return True, exe, "ok"


def program_to_d2_trace(
    program_str: str,
    table: list[list[str]] | None,
    gold_answer: Any,
    gold_exe_ans: Any,
) -> tuple[str | None, str]:
    """Derive deterministic D2 step-by-step reasoning from verified FinQA program.

    Returns (d2_target_text, reason). Returns (None, reason) if verification fails.
    """
    ok, exe, reason = program_matches_gold(program_str, table, gold_answer, gold_exe_ans)
    if not ok:
        return None, reason

    lines: list[str] = ["Reasoning:"]
    for st in exe.steps:
        out = st["output"]
        out_str = out if isinstance(out, str) else f"{out:.6g}"
        lines.append(f"Step {st['step_idx']}: {st['raw']} = {out_str}")

    ans_str = "" if gold_answer is None else str(gold_answer).strip()
    if "%" in ans_str and isinstance(exe.value, float):
        pct_val = exe.value * 100.0
        lines.append(f"Convert ratio to percentage: {exe.value:.6g} * 100% = {pct_val:.4g}% (reference: {ans_str})")

    lines.append(format_gold_answer_tag(gold_answer, gold_exe_ans))
    return "\n".join(lines), "ok"


_GSM8K_GOLD_RE = re.compile(r"####\s*([^\n]+)")
_MC_LETTER_RE = re.compile(r"^\s*\(?([A-Ha-h])\)?[\.\):]?\s*$")


def extract_gsm8k_gold(answer_text: str) -> tuple[float | None, str]:
    """Parse GSM8K `#### <number>` reference scalar from official train/dev solution text."""
    m = _GSM8K_GOLD_RE.search(str(answer_text))
    raw = m.group(1).strip() if m else str(answer_text).strip()
    val, _, err = parse_number_string(raw)
    if err is not None or val is None:
        return None, raw
    return val, raw


def compare_gsm8k_answer(pred_text: str, gold_number: float, tol: float = 1e-4) -> EvalVerdict:
    """Strictly parse `<answer>...</answer>` and compare against GSM8K scalar gold."""
    parsed = extract_answer(pred_text)
    if parsed.status != "ok" or parsed.value is None:
        return EvalVerdict(
            correct=False,
            parse_status=parsed.status,
            pred_raw=parsed.raw_answer,
            pred_value=None,
            gold_value=gold_number,
            reason=parsed.error or parsed.status,
        )
    # Reject percentage-formatted scalar when GSM8K expects plain number unless exact
    pred_val = parsed.value / 100.0 if parsed.is_percent else parsed.value
    ok = abs(pred_val - float(gold_number)) <= tol * max(1.0, abs(float(gold_number)))
    return EvalVerdict(
        correct=ok,
        parse_status="ok",
        pred_raw=parsed.raw_answer,
        pred_value=pred_val,
        gold_value=float(gold_number),
        reason="match" if ok else "value_mismatch",
    )


def compare_mc_answer(pred_text: str, gold_letter: str) -> EvalVerdict:
    """Strictly parse `<answer>X</answer>` single-letter option (A-H) for objective MC retention."""
    gold_clean = str(gold_letter).strip().upper()
    if not pred_text or not str(pred_text).strip():
        return EvalVerdict(False, "parse_failure", None, None, gold_clean, "empty_output")

    cleaned_text = re.sub(r"<think>.*?</think>", "", pred_text, flags=re.DOTALL).strip()
    matches = _ANSWER_TAG_RE.findall(cleaned_text)
    if not matches:
        if _REFUSAL_RE.search(cleaned_text):
            return EvalVerdict(False, "refusal", None, None, gold_clean, "refusal_without_answer_tag")
        return EvalVerdict(False, "parse_failure", None, None, gold_clean, "missing_answer_tag")

    raw_ans = matches[-1].strip()
    if not raw_ans:
        return EvalVerdict(False, "parse_failure", raw_ans, None, gold_clean, "empty_answer_tag")

    lm = _MC_LETTER_RE.match(raw_ans)
    if not lm:
        # Also allow prefix like "B. explanation" inside <answer>
        pref = re.match(r"^\s*\(?([A-Ha-h])\)?[\.\):\s]", raw_ans)
        if not pref:
            return EvalVerdict(False, "invalid_unit", raw_ans, None, gold_clean, f"not_single_option:{raw_ans}")
        pred_letter = pref.group(1).upper()
    else:
        pred_letter = lm.group(1).upper()

    ok = pred_letter == gold_clean
    return EvalVerdict(
        correct=ok,
        parse_status="ok",
        pred_raw=raw_ans,
        pred_value=pred_letter,
        gold_value=gold_clean,
        reason="match" if ok else "option_mismatch",
    )

