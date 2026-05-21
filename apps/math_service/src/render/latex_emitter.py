from __future__ import annotations

from apps.math_service.src.parser.spoken_math_parser import ParsedMathExpression


def emit_latex(parsed: ParsedMathExpression) -> str:
    return parsed.latex.strip()
