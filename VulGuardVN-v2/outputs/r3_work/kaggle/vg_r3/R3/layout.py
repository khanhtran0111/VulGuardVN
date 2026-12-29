"""Conservative layout interventions on complete C/C++ benchmark snippets.

No decoding, newline normalization, tokenization or reformatting is performed.
See DINH_DANG.md for the precise population targeted by these interventions.
"""
from __future__ import annotations

import re

VARIANTS = ("trail", "lead", "both")
_HSPACE = " \t"
_UNUSUAL = re.compile(r"\r(?!\n)|[\x00\v\f\x85\u2028\u2029\ufeff\ufffd]")
_SPLICE = re.compile(r"\\[^\S\n]*(?:\n|\Z)")
_EVENT = re.compile(r"""//|/\*|\*/|R"|['"]|#|%:|\?\?=""")
_QUOTED = {
    '"': re.compile(r'"(?:[^"\\]|\\.)*"'),
    "'": re.compile(r"'(?:[^'\\]|\\.)*'"),
}


def _line_state(line: str, block: bool) -> tuple[bool, bool, str | None]:
    """Return protected-line flag, outgoing block-comment state, skip reason."""
    protected = block
    i = 0
    while i < len(line):
        if block:
            end = line.find("*/", i)
            if end == -1:
                break
            block, i = False, end + 2
            continue
        event = _EVENT.search(line, i)
        if event is None:
            break
        token = event.group()
        i = event.end()
        if token == "//":
            return True, False, None
        if token == "/*":
            protected = block = True
        elif token == "*/":
            return True, False, "unmatched_comment_end"
        elif token == 'R"':
            return True, False, "possible_raw_literal"
        elif token in _QUOTED:
            literal = _QUOTED[token].match(line, event.start())
            if literal is None:
                return True, False, "ambiguous_literal"
            i = literal.end()
        else:
            # Any unquoted #, %: or ??=, even away from the left edge.
            # Keep scanning in case a block comment starts in the directive.
            protected = True
    return protected, block, None


def _plan(code: str) -> tuple[str, int, int, str | None]:
    """Return trail output, first-line prefix size, protected lines, skip reason."""
    if not isinstance(code, str):
        raise TypeError("Expected the unmodified text of a benchmark function")
    if _UNUSUAL.search(code):
        return code, 0, 0, "uncertain_encoding_or_line_break"
    # Even inside strings, backslash-newline can be processed before lexing.
    if "??/" in code or _SPLICE.search(code):
        return code, 0, 0, "possible_line_splice"
    lines = code.split("\n")
    block = False
    prefix = protected_count = 0
    for index, original in enumerate(lines):
        body = original.removesuffix("\r")
        protected, block, reason = _line_state(body, block)
        if reason is not None:
            return code, 0, 0, reason
        if protected:
            protected_count += 1
            continue
        stripped = body.rstrip(_HSPACE)
        if not stripped:  # retain empty lines and lines of indentation alone
            continue
        if index == 0:
            prefix = len(body) - len(body.lstrip(_HSPACE))
        if len(stripped) != len(body):
            lines[index] = stripped + original[len(body):]
    if block:
        return code, 0, 0, "unterminated_block_comment"
    return "\n".join(lines), prefix, protected_count, None


def variants(code: str) -> dict[str, str]:
    """Build all arms independently from one source, with disjoint edit positions."""
    trail, prefix, _, _ = _plan(code)
    return {"trail": trail, "lead": code[prefix:], "both": trail[prefix:]}


def transform(code: str, variant: str) -> str:
    """Return one minimally edited variant, or the same text if ineligible."""
    if variant not in VARIANTS:
        raise ValueError(f"Unknown layout variant {variant!r}, expected {VARIANTS}")
    return variants(code)[variant]


def audit(code: str) -> dict:
    """Optional CPU diagnostics, without storing any code or labels."""
    trail, prefix, protected, reason = _plan(code)
    return {
        "skip_reason": reason,
        "protected_lines": protected if reason is None else None,
        "lead_removed_chars": prefix,
        "trail_removed_chars": len(code) - len(trail),
    }
