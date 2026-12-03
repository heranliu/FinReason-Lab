"""Restricted FinQA program executor, unit-aware numeric normalizer, dual strict/semantic scorer, and D2 trace builder."""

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

MAGNITUDE_WORDS: dict[str, tuple[str, float]] = {
    "thousand": ("thousand", 1e3),
    "thousands": ("thousand", 1e3),
    "million": ("million", 1e6),
    "millions": ("million", 1e6),
    "mn": ("million", 1e6),
    "billion": ("billion", 1e9),
    "billions": ("billion", 1e9),
    "bn": ("billion", 1e9),
    "trillion": ("trillion", 1e12),
    "trillions": ("trillion", 1e12),
}

_ANSWER_TAG_RE = re.compile(r"<answer>\s*(.*?)\s*</answer>", re.IGNORECASE | re.DOTALL)
_OP_CALL_RE = re.compile(r"^([a-zA-Z_][a-zA-Z0-9_]*)\((.*)\)$")
_REFUSAL_RE = re.compile(
    r"\b(cannot answer|unable to answer|insufficient information|not enough information|cannot determine)\b",
    re.IGNORECASE,
)
_EXPLICIT_FINAL_RE = re.compile(
    r"(?:^|\n|\.\s+|;\s*)(?:final answer(?:\s+is)?|the final answer is|the answer is|therefore,?\s+the (?:final )?answer is|####)\s*[:\-]?\s*(.+)$",
    re.IGNORECASE,
)
_CONCLUDING_DECL_RE = re.compile(
    r"\b(?:is|was|were|are|equals|equal to|totals|totaled|reached|remained)\s+(?:approximately|about|roughly|around)?\s*([^.?!;\n]+?)\s*[.?!]?\s*$",
    re.IGNORECASE,
)
_CURRENCY_SYMBOLS_RE = re.compile(r"(?:US\$|\$|€|£|¥|\bUSD\b|\bEUR\b|\bGBP\b)", re.IGNORECASE)
_INLINE_NUM_RE = re.compile(r"[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?%?")
_GSM8K_GOLD_RE = re.compile(r"####\s*([^\n]+)")
_MC_LETTER_RE = re.compile(r"^\s*\(?([A-Ha-h])\)?[\.\):]?\s*$")


@dataclass(frozen=True)
class ExecutionResult:
    """Result of executing a FinQA DSL program."""

    ok: bool
    value: float | str | None
    steps: list[dict[str, Any]]
    error: str | None = None


@dataclass(frozen=True)
class Quantity:
    """Structured normalized quantity with explicit unit kind and magnitude."""

    raw: str
    value: float
    unit_kind: str  # "scalar", "percent", "pp", "bps", "currency"
    currency: str | None = None
    scale_word: str | None = None
    scale_multiplier: float = 1.0
    decimal_places: int = 0

    @property
    def is_percent(self) -> bool:
        return self.unit_kind in {"percent", "pp"}

    @property
    def percent_points(self) -> float | None:
        if self.unit_kind in {"percent", "pp"}:
            return self.value
        if self.unit_kind == "bps":
            return self.value / 100.0
        return None

    @property
    def ratio_value(self) -> float | None:
        if self.unit_kind in {"percent", "pp"}:
            return self.value / 100.0
        if self.unit_kind == "bps":
            return self.value / 10000.0
        return None

    @property
    def scaled_value(self) -> float:
        return self.value * self.scale_multiplier


@dataclass(frozen=True)
class ParseResult:
    """Structured parse result for model final answer extraction."""

    status: str  # "ok", "parse_failure", "invalid_unit", "refusal", "ambiguous"
    raw_answer: str | None
    value: float | None = None
    is_percent: bool = False
    is_bool: bool | None = None
    quantity: Quantity | None = None
    source: str | None = None
    error: str | None = None


@dataclass(frozen=True)
class EvalVerdict:
    """Dual-protocol verdict preserving strict <answer> accuracy alongside semantic accuracy."""

    correct: bool
    parse_status: str
    pred_raw: str | None
    pred_value: float | str | None
    gold_value: float | str | None
    reason: str
    strict_correct: bool = False
    semantic_correct: bool = False
    format_compliant: bool = False
    strict_status: str = "parse_failure"
    semantic_status: str = "parse_failure"
    semantic_source: str | None = None
    semantic_pred_raw: str | None = None
    semantic_pred_value: float | str | None = None
    semantic_reason: str = "parse_failure"


def _strip_latex_wrappers(text: str) -> str:
    s = text.replace("\u2212", "-").replace("\\$", "$").replace("\\%", "%")
    s = s.replace("\\,", "").replace("\\ ", " ")
    # Unwrap \text{...}, \mathrm{...}, etc.
    for _ in range(3):
        s_next = re.sub(r"\\(?:text|mathrm|mathbf|mathit)\{([^{}]*)\}", r" \1 ", s)
        if s_next == s:
            break
        s = s_next
    # Strip enclosing $ ... $ math mode delimiters when balanced at both ends
    s = s.strip()
    if len(s) >= 2 and s.startswith("$") and s.endswith("$") and s.count("$") == 2:
        inner = s[1:-1].strip()
        if re.match(r"^[+-]?(?:\d|\(|\\)", inner) or "$" in inner:
            s = inner
    return re.sub(r"\s+", " ", s).strip()


def parse_quantity(raw: str | Any) -> tuple[Quantity | None, str | None]:
    """Parse scalar, percentage, pp, bps, currency, or magnitude-word quantity cleanly."""
    if raw is None:
        return None, "none_input"
    s = _strip_latex_wrappers(str(raw))
    if not s:
        return None, "empty_input"

    low = s.lower()
    if low in {"yes", "true"}:
        return None, "bool_yes"
    if low in {"no", "false"}:
        return None, "bool_no"

    neg_paren = False
    if s.startswith("(") and s.endswith(")") and s.count("(") == 1 and s.count(")") == 1:
        neg_paren = True
        s = s[1:-1].strip()

    # Handle leading '-' outside parentheses like "-($47.9 million)" or "$(47.9)"
    if s.startswith("$(") and s.endswith(")"):
        neg_paren = True
        s = "$" + s[2:-1].strip()

    currency: str | None = None
    cm = _CURRENCY_SYMBOLS_RE.search(s)
    if cm:
        currency = cm.group(0).upper() if cm.group(0).isalpha() else cm.group(0)
        s = _CURRENCY_SYMBOLS_RE.sub(" ", s).strip()

    # Strip again if parens surrounded number after currency removal: "$ (47.9 million)"
    if s.startswith("(") and s.endswith(")") and s.count("(") == 1 and s.count(")") == 1:
        neg_paren = True
        s = s[1:-1].strip()

    s = re.sub(r"\s+", " ", s).strip()
    low_clean = s.lower()

    unit_kind = "currency" if currency is not None else "scalar"
    scale_word: str | None = None
    scale_mult = 1.0

    # Percent / percentage points / basis points normalization
    pct_patterns = [
        (r"(?:\bpercentage points?\b|\bpct points?\b|\bpp\b)\.?$", "pp"),
        (r"(?:\bbasis points?\b|\bbps\b)\.?$", "bps"),
        (r"(?:%|\bpercent\b|\bpercentage\b|\bpct\b)\.?$", "percent"),
    ]
    for pat, kind in pct_patterns:
        if re.search(pat, low_clean):
            unit_kind = kind
            s = re.sub(pat, "", s, flags=re.IGNORECASE).strip()
            break

    # Magnitude word normalization (million, billion, thousand, trillion)
    if unit_kind in {"scalar", "currency"}:
        m_mag = re.search(r"\b(thousands?|millions?|mn|billions?|bn|trillions?)\b\.?$", s, flags=re.IGNORECASE)
        if m_mag:
            key = m_mag.group(1).lower()
            scale_word, scale_mult = MAGNITUDE_WORDS[key]
            s = s[: m_mag.start()].strip()

    # Disallow compound values or trailing stray units like "25 apples" or "3.01% and 15.81%"
    cleaned = s.replace(",", "").replace(" ", "")
    if cleaned.startswith("~") or cleaned.startswith("≈"):
        cleaned = cleaned[1:]
    if not re.fullmatch(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?", cleaned):
        return None, f"invalid_unit_or_text:{raw}"

    try:
        val = float(cleaned)
    except ValueError:
        return None, f"float_parse_failed:{raw}"

    if not math.isfinite(val):
        return None, f"non_finite:{raw}"

    if neg_paren:
        val = -abs(val)

    dec_places = 0
    if "." in cleaned and "e" not in cleaned.lower():
        dec_places = len(cleaned.split(".", 1)[1])

    return (
        Quantity(
            raw=str(raw).strip(),
            value=val,
            unit_kind=unit_kind,
            currency=currency,
            scale_word=scale_word,
            scale_multiplier=scale_mult,
            decimal_places=dec_places,
        ),
        None,
    )


def parse_number_string(raw: str) -> tuple[float | None, bool, str | None]:
    """Parse numeric string with optional currency, %, pp/bps, commas, magnitude words, or parens."""
    qty, err = parse_quantity(raw)
    if err is not None or qty is None:
        return None, ("%" in str(raw or "") or "percent" in str(raw or "").lower()), err
    return qty.value, qty.is_percent, None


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

    qty, err = parse_quantity(tok)
    if err is not None or qty is None:
        raise ValueError(f"invalid_program_arg:{tok}:{err}")
    if qty.ratio_value is not None:
        return qty.ratio_value
    return qty.value


def _table_column_values(col_header: str, table: list[list[str]]) -> list[float]:
    if not table:
        raise ValueError("empty_table")
    target = col_header.strip().lower()
    for row in table:
        if row and row[0].strip().lower() == target:
            vals: list[float] = []
            for cell in row[1:]:
                qty, err = parse_quantity(cell)
                if err is None and qty is not None:
                    vals.append(qty.ratio_value if qty.ratio_value is not None else qty.value)
            if vals:
                return vals
    headers = [h.strip().lower() for h in table[0]]
    if target in headers:
        cidx = headers.index(target)
        vals = []
        for row in table[1:]:
            if cidx < len(row):
                qty, err = parse_quantity(row[cidx])
                if err is None and qty is not None:
                    vals.append(qty.ratio_value if qty.ratio_value is not None else qty.value)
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
                    res = a**b
                else:
                    res = "yes" if a > b else "no"
            else:
                return ExecutionResult(ok=False, value=None, steps=trace_steps, error=f"unsupported_op:{op}")

            outputs.append(res)
            trace_steps.append({"step_idx": i, "op": op, "args": args, "raw": step, "output": res})
    except Exception as exc:
        return ExecutionResult(ok=False, value=None, steps=trace_steps, error=str(exc))

    return ExecutionResult(ok=True, value=outputs[-1], steps=trace_steps, error=None)


def _close_numbers(a: float, b: float, rel_tol: float = 1e-2, abs_tol: float = 1e-4) -> bool:
    """Strict relative-tolerance numeric match avoiding max(1.0, ...) inflation near zero."""
    if abs(b) <= 1e-9:
        return abs(a - b) <= abs_tol
    return abs(a - b) <= max(abs_tol, rel_tol * abs(b))


def quantities_equivalent(pred: Quantity, gold: Quantity, tol: float = 1e-2) -> bool:
    """Unit-consistent numeric comparison rejecting 100x ambiguity and small-value inflation."""
    pred_pp = pred.percent_points
    gold_pp = gold.percent_points

    # Case 1: Both are percentage / pp / bps -> compare directly in percentage points (never shift by 100x)
    if pred_pp is not None and gold_pp is not None:
        return _close_numbers(pred_pp, gold_pp, rel_tol=tol, abs_tol=1e-4)

    # Case 2: Gold is percent/pp/bps, pred has NO percent/pp/bps -> only accept exact ratio (e.g. 0.25 == 25%)
    if gold_pp is not None and pred_pp is None:
        if pred.scale_word is not None:
            return False
        gold_ratio = gold.ratio_value
        assert gold_ratio is not None
        return _close_numbers(pred.value, gold_ratio, rel_tol=tol, abs_tol=1e-5)

    # Case 3: Pred is percent/pp/bps, gold has NO percent/pp/bps -> compare pred's ratio against dimensionless gold
    if pred_pp is not None and gold_pp is None:
        if gold.scale_word is not None or gold.currency is not None:
            return False
        pred_ratio = pred.ratio_value
        assert pred_ratio is not None
        return _close_numbers(pred_ratio, gold.value, rel_tol=tol, abs_tol=1e-5)

    # Case 4: Scalar / Currency comparisons with explicit magnitude handling
    if pred.scale_word is not None and gold.scale_word is not None:
        return _close_numbers(pred.scaled_value, gold.scaled_value, rel_tol=tol, abs_tol=1e-4)

    if pred.scale_word is not None or gold.scale_word is not None:
        # Match either absolute magnitude ($47.9 million vs $47,900,000) or table-scale ($47.9 million vs 47.9)
        return _close_numbers(pred.scaled_value, gold.scaled_value, rel_tol=tol, abs_tol=1e-4) or _close_numbers(
            pred.value, gold.value, rel_tol=tol, abs_tol=1e-4
        )

    return _close_numbers(pred.value, gold.value, rel_tol=tol, abs_tol=1e-4)


def _scalar_equiv(pred_val: float, pred_pct: bool, gold_val: float, gold_pct: bool, tol: float = 1e-2) -> bool:
    """Legacy wrapper delegating to strict unit-consistent `quantities_equivalent`."""
    p = Quantity(raw=str(pred_val), value=pred_val, unit_kind="percent" if pred_pct else "scalar")
    g = Quantity(raw=str(gold_val), value=gold_val, unit_kind="percent" if gold_pct else "scalar")
    return quantities_equivalent(p, g, tol=tol)


def _canonical_gold_quantities(gold_answer: Any, gold_exe_ans: Any) -> tuple[str | Quantity | None, Quantity | None]:
    """Return canonical primary gold representation plus optional exact unrounded exe_ans aligned in unit."""
    ans_str = "" if gold_answer is None else str(gold_answer).strip()
    low = ans_str.lower()
    if low in {"yes", "no", "true", "false"}:
        return ("yes" if low in {"yes", "true"} else "no"), None

    primary_qty, err = parse_quantity(ans_str) if ans_str else (None, "empty")
    if err in {"bool_yes", "bool_no"}:
        return ("yes" if err == "bool_yes" else "no"), None

    exe_qty: Quantity | None = None
    if isinstance(gold_exe_ans, (int, float)) and not isinstance(gold_exe_ans, bool):
        g_exe = float(gold_exe_ans)
        if primary_qty is not None and primary_qty.percent_points is not None:
            # Align exe_ans with gold_answer's percentage semantics (ratio vs already-scaled percent)
            gold_pp = primary_qty.percent_points
            ratio_cand_pp = g_exe * 100.0
            if abs(g_exe - gold_pp) <= abs(ratio_cand_pp - gold_pp) and (
                abs(gold_pp) >= 5.0 or abs(g_exe - gold_pp) < 0.25
            ):
                exe_qty = Quantity(raw=str(gold_exe_ans), value=g_exe, unit_kind=primary_qty.unit_kind)
            else:
                exe_qty = Quantity(raw=str(gold_exe_ans), value=ratio_cand_pp, unit_kind=primary_qty.unit_kind)
        elif primary_qty is not None:
            exe_qty = Quantity(
                raw=str(gold_exe_ans),
                value=g_exe,
                unit_kind=primary_qty.unit_kind,
                currency=primary_qty.currency,
                scale_word=primary_qty.scale_word,
                scale_multiplier=primary_qty.scale_multiplier,
            )
        else:
            exe_qty = Quantity(raw=str(gold_exe_ans), value=g_exe, unit_kind="scalar")

    if primary_qty is None and isinstance(gold_exe_ans, str):
        g_low = gold_exe_ans.strip().lower()
        if g_low in {"yes", "no"}:
            return g_low, None

    return (primary_qty if primary_qty is not None else exe_qty), exe_qty


def format_gold_answer_tag(gold_answer: Any, gold_exe_ans: Any) -> str:
    """Format canonical gold answer inside <answer>...</answer>."""
    ans_str = "" if gold_answer is None else str(gold_answer).strip()
    if ans_str:
        return f"<answer>{ans_str}</answer>"
    return f"<answer>{gold_exe_ans}</answer>"


def _extract_boxed_spans(text: str) -> list[str]:
    """Extract balanced LaTeX `\\boxed{...}` or `boxed{...}` expressions."""
    spans: list[str] = []
    idx = 0
    n = len(text)
    while idx < n:
        m = re.search(r"\\?boxed\s*\{", text[idx:])
        if not m:
            break
        open_idx = idx + m.end() - 1
        depth = 0
        pos = open_idx
        while pos < n:
            ch = text[pos]
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    spans.append(text[open_idx + 1 : pos].strip())
                    idx = pos + 1
                    break
            pos += 1
        else:
            break
    return spans


def _parse_candidate_fragment(raw_ans: str, source: str) -> ParseResult:
    cleaned = raw_ans.strip()
    if not cleaned:
        return ParseResult(status="parse_failure", raw_answer=cleaned, source=source, error="empty_answer_fragment")

    low = cleaned.lower()
    if low in {"yes", "true"}:
        return ParseResult(status="ok", raw_answer=cleaned, is_bool=True, source=source)
    if low in {"no", "false"}:
        return ParseResult(status="ok", raw_answer=cleaned, is_bool=False, source=source)

    qty, err = parse_quantity(cleaned)
    if err is not None or qty is None:
        if _REFUSAL_RE.search(cleaned):
            return ParseResult(status="refusal", raw_answer=cleaned, source=source, error=err)
        # Flag explicit multi-number disjunction/conjunction as ambiguous rather than invalid_unit
        if len(_INLINE_NUM_RE.findall(cleaned)) >= 2 and re.search(r"\b(and|or|to|between)\b|[,/;]", low):
            return ParseResult(status="ambiguous", raw_answer=cleaned, source=source, error=f"ambiguous_multi_value:{cleaned}")
        return ParseResult(
            status="invalid_unit",
            raw_answer=cleaned,
            is_percent=("percent" in low or "%" in cleaned),
            source=source,
            error=err,
        )
    return ParseResult(
        status="ok",
        raw_answer=cleaned,
        value=qty.value,
        is_percent=qty.is_percent,
        quantity=qty,
        source=source,
    )


def _parsed_candidates_agree(a: ParseResult, b: ParseResult) -> bool:
    if a.status != "ok" or b.status != "ok":
        return False
    if a.is_bool is not None or b.is_bool is not None:
        return a.is_bool == b.is_bool
    if a.quantity is not None and b.quantity is not None:
        return quantities_equivalent(a.quantity, b.quantity, tol=1e-4)
    return False


def _pick_non_ambiguous(candidates: list[ParseResult], source: str) -> ParseResult:
    ok_cands = [c for c in candidates if c.status == "ok"]
    if not ok_cands:
        # Preserve ambiguity or error status from the last candidate
        return candidates[-1]
    if len(ok_cands) == 1:
        return ok_cands[0]
    first = ok_cands[0]
    if all(_parsed_candidates_agree(first, c) for c in ok_cands[1:]):
        return ok_cands[-1]
    return ParseResult(
        status="ambiguous",
        raw_answer=" | ".join(str(c.raw_answer) for c in ok_cands),
        source=source,
        error=f"multiple_disagreeing_candidates:{len(ok_cands)}",
    )


def extract_answer(text: str) -> ParseResult:
    """Strictly parse `<answer>...</answer>` without guessing arbitrary intermediate numbers."""
    if text is None or not str(text).strip():
        return ParseResult(status="parse_failure", raw_answer=None, source="answer_tag", error="empty_output")

    cleaned_text = re.sub(r"<think>.*?</think>", "", str(text), flags=re.DOTALL).strip()
    matches = _ANSWER_TAG_RE.findall(cleaned_text)
    if not matches:
        if _REFUSAL_RE.search(cleaned_text):
            return ParseResult(status="refusal", raw_answer=None, source="answer_tag", error="refusal_without_answer_tag")
        return ParseResult(status="parse_failure", raw_answer=None, source="answer_tag", error="missing_answer_tag")

    if len(matches) == 1:
        return _parse_candidate_fragment(matches[0], source="answer_tag")
    parsed_all = [_parse_candidate_fragment(m, source="answer_tag") for m in matches]
    if any(p.status == "ambiguous" for p in parsed_all):
        return next(p for p in parsed_all if p.status == "ambiguous")
    if all(p.status == "ok" for p in parsed_all):
        return _pick_non_ambiguous(parsed_all, source="answer_tag")
    return parsed_all[-1]


def extract_strict_answer(text: str) -> ParseResult:
    """Alias for strict `<answer>...</answer>` extraction."""
    return extract_answer(text)


def extract_semantic_answer(text: str) -> ParseResult:
    """Extract trusted explicit final answer (`<answer>`, `\\boxed{}`, `Final Answer:`, or concluding declaration).

    Never grabs arbitrary last numbers from equations, steps, or truncated derivations.
    Flags multiple disagreeing final values as `ambiguous`.
    """
    strict = extract_answer(text)
    if strict.status == "ok":
        return strict
    if strict.status in {"invalid_unit", "ambiguous", "refusal"} and strict.raw_answer is not None:
        return strict
    if text is None or not str(text).strip():
        return strict

    cleaned = re.sub(r"<think>.*?</think>", "", str(text), flags=re.DOTALL).strip()
    if _REFUSAL_RE.search(cleaned):
        return ParseResult(status="refusal", raw_answer=None, source="semantic", error="refusal_text")

    # 1. Trusted LaTeX \boxed{...} or boxed{...}
    boxed = _extract_boxed_spans(cleaned)
    if boxed:
        parsed_box = [_parse_candidate_fragment(b, source="boxed") for b in boxed]
        res = _pick_non_ambiguous(parsed_box, source="boxed")
        if res.status in {"ok", "ambiguous"}:
            return res

    # 2. Explicit final-answer markers near end (e.g. "Final Answer: 24", "The answer is $47.9 million.", "#### 24")
    m_exp = _EXPLICIT_FINAL_RE.search(cleaned)
    if m_exp:
        frag = m_exp.group(1).strip().splitlines()[0].rstrip(".").strip()
        # Allow benign GSM8K/unit word if strictly single number followed by single noun? No, keep strict parse first,
        # and only trim common boxed wrapper or LaTeX markers inside the fragment.
        parsed_exp = _parse_candidate_fragment(frag, source="final_answer_phrase")
        if parsed_exp.status in {"ok", "ambiguous"}:
            return parsed_exp

    # 3. Single concluding declarative sentence with explicit conclusion verb & single quantity, NO derivation operators
    lines = [ln.strip() for ln in cleaned.splitlines() if ln.strip()]
    if lines:
        last_line = lines[-1]
        # Must end cleanly as a sentence (not a truncated mid-word cut without terminal punctuation when long)
        if not any(op in last_line for op in ("=", "\\times", "\\div", "\\frac", "Step ")):
            # Split into sentences cleanly without breaking decimals like 11.2
            sentences = [s.strip() for s in re.split(r"(?<![0-9])\.\s+", last_line) if s.strip()]
            last_sent = sentences[-1] if sentences else last_line
            m_decl = _CONCLUDING_DECL_RE.search(last_sent)
            if m_decl:
                tail_frag = m_decl.group(1).strip().rstrip(".").strip()
                if len(tail_frag) <= 64:
                    parsed_decl = _parse_candidate_fragment(tail_frag, source="concluding_sentence")
                    if parsed_decl.status in {"ok", "ambiguous"}:
                        return parsed_decl

    return strict


def _eval_verdict_from_parsed(
    strict: ParseResult,
    semantic: ParseResult,
    gold_primary: str | Quantity | None,
    gold_exe: Quantity | None,
    tol: float,
) -> EvalVerdict:
    def _matches(p: ParseResult) -> tuple[bool, Any, str]:
        if p.status != "ok":
            return False, None, p.error or p.status
        if p.is_bool is not None:
            pred_bool = "yes" if p.is_bool else "no"
            ok = isinstance(gold_primary, str) and pred_bool == gold_primary
            return ok, pred_bool, "match" if ok else "bool_mismatch"
        assert p.quantity is not None
        if isinstance(gold_primary, str):
            return False, p.quantity.value, "type_mismatch_num_vs_bool"
        if gold_primary is None and gold_exe is None:
            return False, p.quantity.value, "invalid_gold_answer"
        ok = False
        if gold_primary is not None:
            ok = quantities_equivalent(p.quantity, gold_primary, tol=tol)
        if not ok and gold_exe is not None:
            ok = quantities_equivalent(p.quantity, gold_exe, tol=tol)
        return ok, p.quantity.value, "match" if ok else "value_mismatch"

    s_ok, s_val, s_reason = _matches(strict)
    sem_ok, sem_val, sem_reason = _matches(semantic)
    gold_repr: float | str | None = (
        gold_primary if isinstance(gold_primary, str) else (gold_primary.value if gold_primary is not None else (gold_exe.value if gold_exe is not None else None))
    )
    return EvalVerdict(
        correct=s_ok,
        parse_status=strict.status,
        pred_raw=strict.raw_answer,
        pred_value=s_val,
        gold_value=gold_repr,
        reason=s_reason,
        strict_correct=s_ok,
        semantic_correct=sem_ok,
        format_compliant=(strict.status == "ok"),
        strict_status=strict.status,
        semantic_status=semantic.status,
        semantic_source=semantic.source,
        semantic_pred_raw=semantic.raw_answer,
        semantic_pred_value=sem_val,
        semantic_reason=sem_reason,
    )


def compare_answers(
    pred_text: str,
    gold_answer: Any,
    gold_exe_ans: Any = None,
    tol: float = 1e-2,
) -> EvalVerdict:
    """Compare model generation under both strict `<answer>` and semantic protocols against FinQA gold."""
    strict = extract_strict_answer(pred_text)
    semantic = extract_semantic_answer(pred_text)
    gold_primary, gold_exe = _canonical_gold_quantities(gold_answer, gold_exe_ans)
    return _eval_verdict_from_parsed(strict, semantic, gold_primary, gold_exe, tol=tol)


def _program_decimal_rounding_close(exe_pp: float, gold_pp: float, dec_places: int, tol: float = 1e-2) -> bool:
    """Check whether `exe_pp` agrees with human-rounded `gold_pp` within relative tol or rounding ULP."""
    if _close_numbers(exe_pp, gold_pp, rel_tol=tol, abs_tol=1e-4):
        return True
    if abs(gold_pp) < 1e-9:
        return abs(exe_pp) <= 1e-4
    # Allow half-ULP rounding at FinQA gold precision (e.g. 27.867% -> 28%, 46.6749% -> 46.67%, -1.506% -> -2%)
    # while rejecting relative errors >= 50.5% (e.g. 0.1% vs 1%) and rejecting anything vs 0%.
    half_ulp = 0.505 * (10.0 ** (-dec_places))
    return abs(exe_pp - gold_pp) <= half_ulp and abs(exe_pp - gold_pp) <= 0.505 * abs(gold_pp)


def classify_program_answer_relation(
    program_str: str,
    table: list[list[str]] | None,
    gold_answer: Any,
    gold_exe_ans: Any,
    tol: float = 1e-2,
) -> tuple[bool, ExecutionResult, str, str]:
    """Execute FinQA program and classify exact relationship to `exe_ans` and `answer`.

    Returns `(ok, exe_result, status_code, unit_mode)` where `unit_mode` is one of:
    `"scalar"`, `"bool"`, `"ratio_to_percent"`, `"already_percent"`, `"mismatch"`.
    """
    exe = execute_program(program_str, table)
    if not exe.ok or exe.value is None:
        err_head = (exe.error or "execution_failed").split(":")[0]
        return False, exe, f"execution_failed:{err_head}", "mismatch"

    ans_str = "" if gold_answer is None else str(gold_answer).strip()
    low_ans = ans_str.lower()

    if isinstance(exe.value, str):
        if low_ans in {"yes", "no", "true", "false"}:
            gold_b = "yes" if low_ans in {"yes", "true"} else "no"
            ok = exe.value == gold_b
            return ok, exe, "ok" if ok else f"bool_mismatch:{exe.value}!={gold_b}", "bool"
        return False, exe, f"bool_vs_nonbool:{exe.value}!={ans_str}", "mismatch"

    exe_val = float(exe.value)

    if isinstance(gold_exe_ans, (int, float)) and not isinstance(gold_exe_ans, bool):
        g_exe = float(gold_exe_ans)
        if not _close_numbers(exe_val, g_exe, rel_tol=tol, abs_tol=1e-4):
            return False, exe, f"exe_ans_mismatch:{exe_val}!={g_exe}", "mismatch"

    if not ans_str:
        return True, exe, "ok_no_answer_str", "scalar"

    if low_ans in {"yes", "no", "true", "false"}:
        return False, exe, f"numeric_vs_bool:{exe_val}!={ans_str}", "mismatch"

    gold_qty, err = parse_quantity(ans_str)
    if err is not None or gold_qty is None:
        return False, exe, f"invalid_gold_answer:{err}", "mismatch"

    # Case A/B: Percent / pp / bps written in gold_answer
    if gold_qty.percent_points is not None:
        gold_pp = gold_qty.percent_points
        dec = gold_qty.decimal_places + (2 if gold_qty.unit_kind == "bps" else 0)
        # Prefer ratio_to_percent when exe * 100 matches gold_pp closer than exe alone (or exe doesn't match directly)
        ratio_ok = _program_decimal_rounding_close(exe_val * 100.0, gold_pp, dec, tol=max(tol, 0.02))
        already_ok = _program_decimal_rounding_close(exe_val, gold_pp, dec, tol=max(tol, 0.02))
        if ratio_ok and not already_ok:
            return True, exe, "ok", "ratio_to_percent"
        if already_ok and not ratio_ok:
            return True, exe, "ok", "already_percent"
        if ratio_ok and already_ok:
            has_const_100 = "const_100" in program_str
            return True, exe, "ok", ("already_percent" if has_const_100 else "ratio_to_percent")

        # Diagnose common FinQA annotation discrepancies honestly
        if _program_decimal_rounding_close(-exe_val * 100.0, gold_pp, dec, tol=0.02) or _program_decimal_rounding_close(
            -exe_val, gold_pp, dec, tol=0.02
        ):
            return False, exe, f"sign_mismatch:{exe_val}!={ans_str}", "mismatch"
        return False, exe, f"program_vs_answer_mismatch:{exe_val}!={ans_str}", "mismatch"

    # Case C: Scalar or currency (with optional magnitude word like million)
    if _close_numbers(exe_val, gold_qty.value, rel_tol=max(tol, 0.02), abs_tol=1e-4) or (
        gold_qty.scale_word is not None
        and _close_numbers(exe_val, gold_qty.scaled_value, rel_tol=max(tol, 0.02), abs_tol=1e-4)
    ):
        return True, exe, "ok", "scalar"

    # Diagnose common non-% FinQA annotation discrepancies
    if _close_numbers(exe_val * 100.0, gold_qty.value, rel_tol=0.02, abs_tol=1e-3):
        return False, exe, f"missing_percent_in_gold_answer:{exe_val}!={ans_str}", "mismatch"
    if _close_numbers(exe_val / 100.0, gold_qty.value, rel_tol=0.02, abs_tol=1e-4):
        return False, exe, f"const_100_factor_mismatch:{exe_val}!={ans_str}", "mismatch"
    if _close_numbers(-exe_val, gold_qty.value, rel_tol=0.02, abs_tol=1e-4):
        return False, exe, f"sign_mismatch:{exe_val}!={ans_str}", "mismatch"
    for p10 in (1e3, 1e6, 1e9, 1e-3, 1e-6):
        if _close_numbers(exe_val * p10, gold_qty.value, rel_tol=0.02, abs_tol=1e-4):
            return False, exe, f"scale_power_of_10_mismatch:{exe_val}!={ans_str}", "mismatch"
    return False, exe, f"program_vs_answer_mismatch:{exe_val}!={ans_str}", "mismatch"


def program_matches_gold(
    program_str: str,
    table: list[list[str]] | None,
    gold_answer: Any,
    gold_exe_ans: Any,
    tol: float = 1e-2,
) -> tuple[bool, ExecutionResult, str]:
    """Verify whether executing `program_str` agrees with BOTH `exe_ans` and `answer` (when present)."""
    ok, exe, reason, _ = classify_program_answer_relation(program_str, table, gold_answer, gold_exe_ans, tol=tol)
    return ok, exe, reason


def program_to_d2_trace(
    program_str: str,
    table: list[list[str]] | None,
    gold_answer: Any,
    gold_exe_ans: Any,
) -> tuple[str | None, str]:
    """Derive deterministic D2 step-by-step reasoning from verified FinQA program.

    Uses `unit_mode` (`ratio_to_percent` vs `already_percent`) so programs that already scale by
    `const_100` (e.g. DVN/2012/page_100.pdf-2, UPS/2016/page_34.pdf-3) are never double-multiplied.
    """
    ok, exe, reason, unit_mode = classify_program_answer_relation(program_str, table, gold_answer, gold_exe_ans)
    if not ok:
        return None, reason

    lines: list[str] = ["Reasoning:"]
    for st in exe.steps:
        out = st["output"]
        out_str = out if isinstance(out, str) else f"{out:.6g}"
        lines.append(f"Step {st['step_idx']}: {st['raw']} = {out_str}")

    ans_str = "" if gold_answer is None else str(gold_answer).strip()
    if unit_mode == "ratio_to_percent" and isinstance(exe.value, float):
        pct_val = exe.value * 100.0
        lines.append(f"Convert ratio to percentage: {exe.value:.6g} * 100% = {pct_val:.4g}% (reference: {ans_str})")
    elif unit_mode == "already_percent" and isinstance(exe.value, float):
        lines.append(f"Percentage result (already scaled in percentage points): {exe.value:.6g}% (reference: {ans_str})")

    lines.append(format_gold_answer_tag(gold_answer, gold_exe_ans))
    return "\n".join(lines), "ok"


def extract_gsm8k_gold(answer_text: str) -> tuple[float | None, str]:
    """Parse GSM8K `#### <number>` reference scalar from official train/dev solution text."""
    m = _GSM8K_GOLD_RE.search(str(answer_text))
    raw = m.group(1).strip() if m else str(answer_text).strip()
    qty, err = parse_quantity(raw)
    if err is not None or qty is None:
        return None, raw
    return qty.scaled_value if qty.scale_word else qty.value, raw


def compare_gsm8k_answer(pred_text: str, gold_number: float, tol: float = 1e-4) -> EvalVerdict:
    """Compare GSM8K output under strict `<answer>...</answer>` and semantic (`\\boxed{}`, explicit answer) modes."""
    strict = extract_strict_answer(pred_text)
    semantic = extract_semantic_answer(pred_text)
    gold_qty = Quantity(raw=str(gold_number), value=float(gold_number), unit_kind="scalar")
    return _eval_verdict_from_parsed(strict, semantic, gold_qty, None, tol=tol)


def _extract_mc_candidate(text: str, strict_only: bool) -> ParseResult:
    if not text or not str(text).strip():
        return ParseResult(status="parse_failure", raw_answer=None, source="answer_tag", error="empty_output")

    cleaned = re.sub(r"<think>.*?</think>", "", str(text), flags=re.DOTALL).strip()

    def _parse_mc_frag(frag: str, source: str) -> ParseResult:
        raw_ans = frag.strip()
        if not raw_ans:
            return ParseResult(status="parse_failure", raw_answer=raw_ans, source=source, error="empty_answer_tag")
        lm = _MC_LETTER_RE.match(raw_ans)
        if not lm:
            pref = re.match(r"^\s*\(?([A-Ha-h])\)?[\.\):\s]", raw_ans)
            if not pref:
                return ParseResult(
                    status="invalid_unit", raw_answer=raw_ans, source=source, error=f"not_single_option:{raw_ans}"
                )
            letter = pref.group(1).upper()
        else:
            letter = lm.group(1).upper()
        return ParseResult(status="ok", raw_answer=raw_ans, source=source, error=None, is_bool=None, value=None)

    matches = _ANSWER_TAG_RE.findall(cleaned)
    if matches:
        cands = [_parse_mc_frag(m, "answer_tag") for m in matches]
        if len(cands) == 1:
            return cands[0]
        letters = []
        for c in cands:
            if c.status == "ok" and c.raw_answer:
                m = re.match(r"^\s*\(?([A-Ha-h])\)?", c.raw_answer)
                if m:
                    letters.append(m.group(1).upper())
        if letters and len(set(letters)) > 1:
            return ParseResult(status="ambiguous", raw_answer=" | ".join(letters), source="answer_tag", error="ambiguous_mc_tags")
        return cands[-1]

    if strict_only:
        if _REFUSAL_RE.search(cleaned):
            return ParseResult(status="refusal", raw_answer=None, source="answer_tag", error="refusal_without_answer_tag")
        return ParseResult(status="parse_failure", raw_answer=None, source="answer_tag", error="missing_answer_tag")

    if _REFUSAL_RE.search(cleaned):
        return ParseResult(status="refusal", raw_answer=None, source="semantic", error="refusal_text")

    boxed = _extract_boxed_spans(cleaned)
    if boxed:
        cands = [_parse_mc_frag(b, "boxed") for b in boxed]
        ok_letters = [
            re.match(r"^\s*\(?([A-Ha-h])\)?", c.raw_answer or "").group(1).upper()
            for c in cands
            if c.status == "ok" and c.raw_answer
        ]
        if len(set(ok_letters)) > 1:
            return ParseResult(status="ambiguous", raw_answer=" | ".join(ok_letters), source="boxed", error="ambiguous_boxed_mc")
        if ok_letters:
            return [c for c in cands if c.status == "ok"][-1]

    m_exp = _EXPLICIT_FINAL_RE.search(cleaned)
    if m_exp:
        return _parse_mc_frag(m_exp.group(1).strip().splitlines()[0].rstrip("."), "final_answer_phrase")

    return ParseResult(status="parse_failure", raw_answer=None, source="semantic", error="missing_answer_tag")


def _mc_letter_from_parse(p: ParseResult) -> str | None:
    if p.status != "ok" or not p.raw_answer:
        return None
    m = _MC_LETTER_RE.match(p.raw_answer) or re.match(r"^\s*\(?([A-Ha-h])\)?[\.\):\s]", p.raw_answer)
    return m.group(1).upper() if m else None


def compare_mc_answer(pred_text: str, gold_letter: str) -> EvalVerdict:
    """Dual strict/semantic parser for discrete single-letter multiple choice (A-H)."""
    gold_clean = str(gold_letter).strip().upper()
    strict = _extract_mc_candidate(pred_text, strict_only=True)
    semantic = strict if strict.status == "ok" else _extract_mc_candidate(pred_text, strict_only=False)

    s_let = _mc_letter_from_parse(strict)
    sem_let = _mc_letter_from_parse(semantic)
    s_ok = s_let == gold_clean if s_let is not None else False
    sem_ok = sem_let == gold_clean if sem_let is not None else False

    return EvalVerdict(
        correct=s_ok,
        parse_status=strict.status,
        pred_raw=strict.raw_answer,
        pred_value=s_let,
        gold_value=gold_clean,
        reason="match" if s_ok else ("option_mismatch" if s_let is not None else (strict.error or strict.status)),
        strict_correct=s_ok,
        semantic_correct=sem_ok,
        format_compliant=(strict.status == "ok"),
        strict_status=strict.status,
        semantic_status=semantic.status,
        semantic_source=semantic.source,
        semantic_pred_raw=semantic.raw_answer,
        semantic_pred_value=sem_let,
        semantic_reason="match" if sem_ok else (
            "option_mismatch" if sem_let is not None else (semantic.error or semantic.status)
        ),
    )


_DSL_STEP_LINE_RE = re.compile(
    r"^\s*Step\s+(\d+)\s*:\s*([a-zA-Z_][a-zA-Z0-9_]*\([^()\n]*\))\s*=\s*(.+?)\s*$",
    re.IGNORECASE,
)


def _extract_numeric_tokens(text: str) -> list[float]:
    nums: list[float] = []
    for tok in re.findall(r"(?<![a-zA-Z0-9_])[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?%?", text):
        q, err = parse_quantity(tok)
        if err is None and q is not None:
            nums.append(q.value)
            if q.ratio_value is not None:
                nums.append(q.ratio_value)
            if q.percent_points is not None:
                nums.append(q.percent_points)
    return nums


def _operand_in_evidence(arg_tok: str, evidence_nums: list[float], evidence_raw: str) -> bool:
    t = arg_tok.strip()
    if not t or t.startswith("#") or t in CONST_MAP:
        return True
    if t.lower() in evidence_raw.lower():
        return True
    q, err = parse_quantity(t)
    if err is not None or q is None:
        return False
    cands = [q.value]
    if q.ratio_value is not None:
        cands.append(q.ratio_value)
    if q.percent_points is not None:
        cands.append(q.percent_points)
    for ev in evidence_nums:
        for cv in cands:
            if _close_numbers(cv, ev, rel_tol=1e-4, abs_tol=1e-4):
                return True
    return False


def verify_generated_dsl_trace(
    raw_output: str,
    table: list[list[str]] | None,
    prompt_text: str,
    gold_answer: Any,
    gold_exe_ans: Any = None,
) -> dict[str, Any]:
    """Parse & re-execute E02 DSL trace (`Step k: op(a, b) = claimed`) to audit reasoning faithfulness."""
    cleaned = re.sub(r"<think>.*?</think>", "", str(raw_output or ""), flags=re.DOTALL).strip()
    step_matches: list[tuple[int, str, str]] = []
    for line in cleaned.splitlines():
        m = _DSL_STEP_LINE_RE.match(line)
        if m:
            step_matches.append((int(m.group(1)), m.group(2).strip(), m.group(3).strip()))

    final_verdict = compare_answers(raw_output, gold_answer, gold_exe_ans)
    if not step_matches:
        return {
            "program_parsed": False,
            "num_steps": 0,
            "steps_accurate": 0,
            "step_accuracy": None,
            "all_steps_accurate": False,
            "execution_ok": False,
            "execution_correct": False,
            "answer_program_consistent": False,
            "operands_grounded_in_input": False,
            "ungrounded_operands": [],
            "final_strict_correct": final_verdict.strict_correct,
            "final_semantic_correct": final_verdict.semantic_correct,
            "right_answer_wrong_reasoning": False,
            "error": "no_dsl_step_lines",
        }

    program_str = ", ".join(expr for _, expr, _ in step_matches)
    exe = execute_program(program_str, table)
    if not exe.ok or len(exe.steps) != len(step_matches):
        return {
            "program_parsed": False,
            "num_steps": len(step_matches),
            "steps_accurate": 0,
            "step_accuracy": 0.0,
            "all_steps_accurate": False,
            "execution_ok": False,
            "execution_correct": False,
            "answer_program_consistent": False,
            "operands_grounded_in_input": False,
            "ungrounded_operands": [],
            "final_strict_correct": final_verdict.strict_correct,
            "final_semantic_correct": final_verdict.semantic_correct,
            "right_answer_wrong_reasoning": False,
            "error": exe.error or "dsl_execution_failed",
        }

    steps_accurate = 0
    step_details: list[dict[str, Any]] = []
    evidence_nums = _extract_numeric_tokens(prompt_text)
    ungrounded_ops: list[str] = []

    for (idx, expr, claimed_str), st in zip(step_matches, exe.steps):
        true_val = st["output"]
        if isinstance(true_val, str):
            step_ok = claimed_str.strip().lower() == true_val
        else:
            q_cl, err_cl = parse_quantity(claimed_str)
            if err_cl is not None or q_cl is None:
                step_ok = False
            else:
                step_ok = _close_numbers(q_cl.value, float(true_val), rel_tol=1e-3, abs_tol=1e-4) or (
                    q_cl.ratio_value is not None and _close_numbers(q_cl.ratio_value, float(true_val), rel_tol=1e-3, abs_tol=1e-4)
                )
        if step_ok:
            steps_accurate += 1

        if st["op"] not in {"table_max", "table_min", "table_sum", "table_average"}:
            for arg in st["args"]:
                if not _operand_in_evidence(arg, evidence_nums, prompt_text):
                    ungrounded_ops.append(arg)

        step_details.append(
            {
                "step_idx": idx,
                "expr": expr,
                "claimed": claimed_str,
                "true_output": true_val,
                "step_accurate": step_ok,
            }
        )

    # Evaluate re-executed program outcome against gold and against model's own predicted final answer
    gold_primary, gold_exe = _canonical_gold_quantities(gold_answer, gold_exe_ans)
    if isinstance(exe.value, str):
        exe_gold_ok = isinstance(gold_primary, str) and exe.value == gold_primary
    else:
        assert exe.value is not None
        exe_val = float(exe.value)
        exe_gold_ok = False
        if isinstance(gold_primary, Quantity):
            if gold_primary.percent_points is not None:
                exe_gold_ok = _close_numbers(exe_val * 100.0, gold_primary.percent_points, rel_tol=1e-2, abs_tol=1e-4) or _close_numbers(
                    exe_val, gold_primary.percent_points, rel_tol=1e-2, abs_tol=1e-4
                )
            else:
                exe_gold_ok = _close_numbers(exe_val, gold_primary.value, rel_tol=1e-2, abs_tol=1e-4) or _close_numbers(
                    exe_val, gold_primary.scaled_value, rel_tol=1e-2, abs_tol=1e-4
                )
        if not exe_gold_ok and isinstance(gold_exe, Quantity):
            if gold_exe.percent_points is not None:
                exe_gold_ok = _close_numbers(exe_val * 100.0, gold_exe.percent_points, rel_tol=1e-2, abs_tol=1e-4) or _close_numbers(
                    exe_val, gold_exe.percent_points, rel_tol=1e-2, abs_tol=1e-4
                )
            else:
                exe_gold_ok = _close_numbers(exe_val, gold_exe.value, rel_tol=1e-2, abs_tol=1e-4)

    pred_parsed = extract_semantic_answer(raw_output)
    if pred_parsed.status != "ok":
        ans_prog_ok = False
    elif isinstance(exe.value, str):
        ans_prog_ok = pred_parsed.is_bool is not None and (("yes" if pred_parsed.is_bool else "no") == exe.value)
    elif pred_parsed.quantity is None or exe.value is None:
        ans_prog_ok = False
    else:
        exe_val = float(exe.value)
        pq = pred_parsed.quantity
        if pq.percent_points is not None:
            ans_prog_ok = _close_numbers(exe_val * 100.0, pq.percent_points, rel_tol=1e-2, abs_tol=1e-4) or _close_numbers(
                exe_val, pq.percent_points, rel_tol=1e-2, abs_tol=1e-4
            )
        else:
            ans_prog_ok = _close_numbers(exe_val, pq.value, rel_tol=1e-2, abs_tol=1e-4) or _close_numbers(
                exe_val, pq.scaled_value, rel_tol=1e-2, abs_tol=1e-4
            )

    all_steps_acc = steps_accurate == len(step_matches)
    operands_grounded = len(ungrounded_ops) == 0
    right_ans_wrong_reason = bool(
        final_verdict.semantic_correct and not (all_steps_acc and exe_gold_ok and ans_prog_ok)
    )
    return {
        "program_parsed": True,
        "num_steps": len(step_matches),
        "steps_accurate": steps_accurate,
        "step_accuracy": steps_accurate / len(step_matches),
        "all_steps_accurate": all_steps_acc,
        "execution_ok": True,
        "execution_correct": exe_gold_ok,
        "answer_program_consistent": ans_prog_ok,
        "operands_grounded_in_input": operands_grounded,
        "ungrounded_operands": ungrounded_ops,
        "final_strict_correct": final_verdict.strict_correct,
        "final_semantic_correct": final_verdict.semantic_correct,
        "right_answer_wrong_reasoning": right_ans_wrong_reason,
        "step_details": step_details,
        "true_exe_value": exe.value,
        "error": None,
    }


def _curr_norm(c: str | None) -> str | None:
    if c is None:
        return None
    u = c.strip().upper()
    if u in {"$", "US$", "USD"}:
        return "USD"
    if u in {"€", "EUR"}:
        return "EUR"
    if u in {"£", "GBP"}:
        return "GBP"
    return u


def compare_answers_strict_ablation(
    pred_text: str,
    gold_answer: Any,
    gold_exe_ans: Any = None,
    *,
    tol: float = 1e-2,
    require_currency_match: bool = False,
    require_explicit_scale_match: bool = False,
    strict_pp_vs_ratio: bool = False,
    disable_exe_ans_fallback: bool = False,
) -> tuple[bool, bool]:
    """Sensitivity ablation over scoring strictness (returns `(strict_ok, semantic_ok)`).

    Leaves primary `compare_answers()` frozen untouched.
    """
    strict = extract_strict_answer(pred_text)
    semantic = extract_semantic_answer(pred_text)
    gold_primary, gold_exe = _canonical_gold_quantities(gold_answer, gold_exe_ans)

    def _check_one(p: ParseResult) -> bool:
        if p.status != "ok":
            return False
        if p.is_bool is not None:
            return isinstance(gold_primary, str) and (("yes" if p.is_bool else "no") == gold_primary)
        assert p.quantity is not None
        if isinstance(gold_primary, str):
            return False
        pq = p.quantity

        def _matches_qty(gq: Quantity) -> bool:
            if require_currency_match and gq.currency is not None:
                if _curr_norm(pq.currency) != _curr_norm(gq.currency):
                    return False
            if require_explicit_scale_match and gq.scale_word is not None:
                # Reject bare table-scale shortcut if gold carries explicit scale word unless scaled_value matches
                return _close_numbers(pq.scaled_value, gq.scaled_value, rel_tol=tol, abs_tol=1e-4)
            if strict_pp_vs_ratio and gq.is_percent and not pq.is_percent:
                return False
            return quantities_equivalent(pq, gq, tol=tol)

        if isinstance(gold_primary, Quantity) and _matches_qty(gold_primary):
            return True
        if not disable_exe_ans_fallback and isinstance(gold_exe, Quantity):
            return _matches_qty(gold_exe)
        return False

    return _check_one(strict), _check_one(semantic)


def score_thinking_boundary_aware(
    raw_output: str,
    task_type: str,
    gold_answer: str | float | int | None = None,
    gold_exe_ans: str | float | int | None = None,
    gold_number: float | None = None,
    truncated: bool = False,
) -> dict[str, Any]:
    """Score thinking traces with explicit <think> / </think> boundary separation.

    Args:
        raw_output: Raw model generation string.
        task_type: Task identifier ("finqa" or "gsm8k").
        gold_answer: FinQA primary gold answer string.
        gold_exe_ans: FinQA gold executed program answer.
        gold_number: GSM8K numeric gold answer.
        truncated: Whether generation hit max_new_tokens without EOS.

    Returns:
        Dict distinguishing inside-think correctness, after-</think> final-region
        correctness (False when </think> is missing), and protocol completeness.
    """
    text = raw_output or ""
    has_open = "<think>" in text
    has_close = "</think>" in text
    if has_open and has_close:
        after_open = text.split("<think>", 1)[1]
        think_region, final_region = after_open.split("</think>", 1)
    elif has_open:
        think_region = text.split("<think>", 1)[1]
        final_region = ""
    else:
        think_region = ""
        final_region = text

    def _eval_region(region: str) -> tuple[bool, bool, bool]:
        if not region.strip():
            return False, False, False
        if task_type == "gsm8k":
            v = compare_gsm8k_answer(region, float(gold_number or 0.0))
        else:
            v = compare_answers(region, gold_answer or "", gold_exe_ans=gold_exe_ans)
        return bool(v.strict_correct), bool(v.semantic_correct), bool(v.format_compliant)

    think_strict, think_sem, _ = _eval_region(think_region)
    final_strict, final_sem, final_fmt = _eval_region(final_region)
    protocol_complete = bool((not has_open or has_close) and not truncated and final_fmt)

    return {
        "has_think_open": has_open,
        "has_think_close": has_close,
        "truncated": bool(truncated),
        "protocol_complete": protocol_complete,
        "think_region_strict_correct": think_strict,
        "think_region_answer_correct": think_sem,
        "final_region_strict_correct": final_strict,
        "final_region_semantic_correct": final_sem,
        "final_region_format_compliant": final_fmt,
        "any_region_semantic_correct": bool(final_sem or think_sem),
    }


_DSL_ATTEMPT_RE = re.compile(
    r"(?:^\s*Step\s+\d+\s*:|\b(?:add|subtract|multiply|divide|exp|greater|table_max|table_min|table_sum|table_average)\s*\()",
    re.IGNORECASE | re.MULTILINE,
)


def evaluate_reasoning_style_comparable(
    raw_output: str,
    table: Any,
    prompt_text: str,
    gold_answer: str | float | int,
    gold_exe_ans: str | float | int | None = None,
    truncated: bool = False,
    gen_tokens: int = 0,
) -> dict[str, Any]:
    """Evaluate FinQA traces across 6 reasoning styles with separated DSL vs. NL metrics.

    Categories: ``valid_dsl``, ``invalid_dsl_attempt``, ``natural_language_reasoning``,
    ``mixed_reasoning``, ``answer_only``, ``other``.

    DSL-only structural metrics are ``None`` (N/A) unless ``dsl_valid_parsed`` is True,
    and NL number overlap is never merged with DSL operand grounding.
    """
    text = raw_output or ""
    verdict = compare_answers(text, gold_answer, gold_exe_ans=gold_exe_ans)
    dsl_diag = verify_generated_dsl_trace(
        raw_output=text,
        table=table,
        prompt_text=prompt_text,
        gold_answer=gold_answer,
        gold_exe_ans=gold_exe_ans,
    )

    body_no_think = re.sub(r"</?think>", "", text)
    body_no_answer = re.sub(r"<answer>.*?</answer>", "", body_no_think, flags=re.S).strip()

    dsl_valid_parsed = bool(dsl_diag.get("program_parsed"))
    dsl_attempted = bool(
        dsl_valid_parsed
        or int(dsl_diag.get("num_steps", 0)) > 0
        or _DSL_ATTEMPT_RE.search(body_no_answer) is not None
    )

    non_dsl_lines: list[str] = []
    for raw_ln in body_no_answer.splitlines():
        ln = raw_ln.strip()
        if not ln or ln.lower() in {"reasoning:", "steps:", "step:", "solution:"}:
            continue
        if _DSL_STEP_LINE_RE.match(ln) or _DSL_ATTEMPT_RE.search(ln):
            continue
        non_dsl_lines.append(ln)
    non_dsl_text = "\n".join(non_dsl_lines).strip()
    has_substantial_nl = bool(
        len(non_dsl_text) >= 24
        or re.search(
            r"(?:\b(?:step|calculate|first|then|therefore|thus|because|since|divide|subtract|multiply|add|ratio|percent|change|total|equals)\b|[=+\-*/])",
            non_dsl_text,
            flags=re.IGNORECASE,
        )
    )

    if dsl_valid_parsed and not has_substantial_nl:
        reasoning_style = "valid_dsl"
    elif dsl_attempted and has_substantial_nl:
        reasoning_style = "mixed_reasoning"
    elif dsl_attempted:
        reasoning_style = "invalid_dsl_attempt"
    elif has_substantial_nl:
        reasoning_style = "natural_language_reasoning"
    elif verdict.format_compliant or verdict.semantic_status == "ok":
        reasoning_style = "answer_only"
    else:
        reasoning_style = "other"

    if dsl_valid_parsed:
        dsl_step_acc = dsl_diag.get("step_accuracy")
        dsl_exec_acc = dsl_diag.get("execution_correct")
        dsl_ans_prog = dsl_diag.get("answer_program_consistent")
        dsl_operands_grounded = (
            bool(dsl_diag.get("operands_grounded_in_input"))
            if dsl_diag.get("operands_grounded_in_input") is not None
            else None
        )
    else:
        dsl_step_acc = None
        dsl_exec_acc = None
        dsl_ans_prog = None
        dsl_operands_grounded = None

    if reasoning_style in {"natural_language_reasoning", "mixed_reasoning", "invalid_dsl_attempt"}:
        prompt_nums = _extract_numeric_tokens(prompt_text)
        nl_target = non_dsl_text if non_dsl_text else body_no_answer
        body_nums = _extract_numeric_tokens(nl_target)
        if body_nums and prompt_nums:
            matched = sum(
                1 for bn in body_nums if any(_close_numbers(bn, pn, rel_tol=1e-2, abs_tol=1e-3) for pn in prompt_nums)
            )
            nl_number_overlap_rate = matched / len(body_nums)
        else:
            nl_number_overlap_rate = None
    else:
        nl_number_overlap_rate = None

    return {
        "reasoning_style": reasoning_style,
        "final_strict_correct": bool(verdict.strict_correct),
        "final_semantic_correct": bool(verdict.semantic_correct),
        "format_compliant": bool(verdict.format_compliant),
        "truncated": bool(truncated),
        "gen_tokens": int(gen_tokens),
        "dsl_attempted": dsl_attempted,
        "dsl_valid_parsed": dsl_valid_parsed,
        "dsl_parsed": dsl_valid_parsed,
        "dsl_execution_correct_all": bool(dsl_valid_parsed and dsl_exec_acc is True),
        "dsl_step_accuracy": dsl_step_acc,
        "dsl_execution_accuracy": dsl_exec_acc,
        "dsl_answer_program_consistent": dsl_ans_prog,
        "dsl_operands_grounded_in_input": dsl_operands_grounded,
        "nl_number_overlap_rate": nl_number_overlap_rate,
    }

