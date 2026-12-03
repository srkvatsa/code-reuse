"""Document-pair strategies. Validation parses text; it never runs supplied code."""

import ast
from abc import ABC, abstractmethod


def _text(value, name, limit=100_000):
    if not isinstance(value, str) or not value.strip() or len(value) > limit:
        raise ValueError(f"{name} must be a nonempty string of at most {limit} characters")
    return value


def _typed(value, depth=0):
    """Bounded identity preserving nested types and dictionary order."""
    kind = type(value)
    if depth > 12:
        raise ValueError("literal nesting exceeds 12 levels")
    if kind in (list, tuple, dict):
        if len(value) > 128:
            raise ValueError("literal containers may have at most 128 items")
        if kind is dict:
            items = ((_typed(k, depth + 1), _typed(v, depth + 1)) for k, v in value.items())
        else:
            items = (_typed(v, depth + 1) for v in value)
        return kind.__name__, tuple(items)
    if kind not in (type(None), bool, int, str):
        raise ValueError("literals must use None, bool, int, str, list, tuple or dict")
    if (kind is int and abs(value) > 2**63 - 1) or (kind is str and len(value) > 2048):
        raise ValueError("literal exceeds integer magnitude or string length limit")
    return kind.__name__, value


def literal(text):
    text = _text(text, "answer", 4096)
    try:
        return _typed(ast.literal_eval(text.strip()))
    except (SyntaxError, ValueError, TypeError, RecursionError) as exc:
        raise ValueError(f"invalid literal answer: {exc}") from exc


def _case(case):
    """Parse a case and verify its exact rendered equality assertion."""
    call = ast.parse(_text(case.get("call"), "call", 4096).strip(), mode="eval").body
    answer = literal(case.get("answer"))
    if not isinstance(call, ast.Call) or not isinstance(call.func, ast.Name) or call.func.id != "f":
        raise ValueError("call must invoke f with literal arguments")
    if any(k.arg is None for k in call.keywords):
        raise ValueError("expanded keyword arguments are unsupported")
    for arg in call.args + [k.value for k in call.keywords]:
        _typed(ast.literal_eval(arg))
    value = ast.parse(case["answer"].strip(), mode="eval").body
    expected = ast.Assert(ast.Compare(call, [ast.Eq()], [value]), msg=None)
    actual = ast.parse("assert " + case["call"] + " == " + case["answer"]).body
    if len(actual) != 1 or ast.dump(actual[0]) != ast.dump(expected):
        raise ValueError("case must render as one literal equality assertion")
    return ast.dump(call), answer


def _inputs(row, variant=None):
    if not isinstance(row, dict):
        raise ValueError("row must be a dictionary")
    fields = ("code", variant) if variant else ("code",)
    programs = [ast.dump(ast.parse(_text(row.get(field), field))) for field in fields]
    if variant and programs[0] == programs[1]:
        raise ValueError(f"{variant} must change the original program's syntax tree")
    cases = row.get("cases")
    if not isinstance(cases, list) or not cases:
        raise ValueError("cases must be a nonempty list")
    for case in cases:
        if not isinstance(case, dict):
            raise ValueError("each case must contain call and answer")
        _case(case)
    return cases


def render(code, case):
    return code + "\n\nassert " + case["call"] + " == " + case["answer"]


class Strategy(ABC):
    @abstractmethod
    def pairs(self, row) -> list[tuple[str, str]]:
        """Return ordered document pairs; metadata fields are left unchanged."""


class Repeat(Strategy):
    def pairs(self, row):
        case = _inputs(row)[0]
        document = render(row["code"], case)
        return [(document, document)]


class Rename(Strategy):
    def pairs(self, row):
        case = _inputs(row, "renamed")[0]
        return [(render(row["code"], case), render(row["renamed"], case))]


class NewInputs(Strategy):
    def pairs(self, row):
        cases = _inputs(row, "renamed")
        if len(cases) < 2:
            raise ValueError("new_inputs requires at least two cases")
        first, second = cases[:2]
        first_call, first_answer = _case(first)
        second_call, second_answer = _case(second)
        if first_call == second_call or first_answer == second_answer:
            raise ValueError("new_inputs requires distinct calls and distinct typed answers")
        return [(render(row["code"], first), render(row["renamed"], second))]


class OriginalPairs(Strategy):
    def pairs(self, row):
        return [(render(row["code"], case), render(row["code"], case))
                for case in _inputs(row)]


class Generated(Strategy):
    def pairs(self, row):
        return [(render(row["generated"], case), render(row["code"], case))
                for case in _inputs(row, "generated")]


STRATEGIES = {"repeat": Repeat(), "rename": Rename(), "new_inputs": NewInputs(),
              "original": OriginalPairs(), "generated": Generated()}
