"""R3b test-only layout edits for Big-Vul, defined before any R3b score is computed.

Each edit keeps the line structure (every LF and CR stays where it is) and changes
only spaces and tabs at the edges of lines. Functions that the R3 protective filter
(`layout.audit`) refuses to edit are returned unchanged, so the eligible population
matches R3: possible line splices, raw literals, unbalanced comments or unusual
line breaks are never touched.

  wsline : a line made only of spaces/tabs becomes an empty line.
  dedent : leading spaces/tabs are removed from every line that has other text.
  flat   : leading and trailing spaces/tabs are removed from every line
           (wsline + dedent + trailing blanks on code lines).
"""
from __future__ import annotations

VARIANTS = ("wsline", "dedent", "flat")
_H = " \t"


def _edit(code: str, mode: str, audit) -> str:
    if not isinstance(code, str):
        raise TypeError("Expected the unmodified function text")
    if audit(code)["skip_reason"] is not None:
        return code
    out = []
    for line in code.split("\n"):
        body = line[:-1] if line.endswith("\r") else line
        end = line[len(body):]
        blank = body != "" and body.strip(_H) == ""
        if mode == "wsline":
            out.append(end if blank else line)
        elif mode == "dedent":
            out.append(line if blank or body == "" else body.lstrip(_H) + end)
        elif mode == "flat":
            out.append(body.strip(_H) + end)
        else:
            raise ValueError(mode)
    return "\n".join(out)


def make_transforms(audit):
    """Return {name: callable} for engine.run, bound to the kit's protective filter."""
    from functools import partial
    return {v: partial(_edit, mode=v, audit=audit) for v in VARIANTS}
