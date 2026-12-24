"""Pure, offline text utilities from the original duoi52 scripts. No fetching or top-level execution."""

import re

# source_check.py

def parse_patch(text):
    """Return {path: [hunk,...]} with hunk=(old_start, old_len, new_start, new_len, lines)."""
    files, cur, hunk = {}, None, None
    for line in text.split("\n"):
        if line.startswith("diff --git "):
            cur, hunk = None, None
            continue
        if line.startswith("+++ "):
            path = line[4:].strip()
            cur = None if path == "/dev/null" else path[2:]
            if cur is not None:
                files.setdefault(cur, [])
            continue
        if line.startswith("--- "):
            continue
        m = re.match(r"@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@", line)
        if m and cur is not None:
            hunk = [int(m.group(1)), int(m.group(2) or 1), int(m.group(3)), int(m.group(4) or 1), []]
            files[cur].append(hunk)
            continue
        if hunk is not None and cur is not None and line[:1] in (" ", "+", "-"):
            hunk[4].append(line)
        elif hunk is not None and line.startswith("\\"):
            continue
        elif line.startswith("-- ") or line == "--":
            hunk = None
    return files

def reverse_apply(post_lines, hunks):
    out = list(post_lines)
    for old_start, old_len, new_start, new_len, lines in sorted(hunks, key=lambda x: -x[2]):
        new_part = [l[1:] for l in lines if l[0] in " +"]
        old_part = [l[1:] for l in lines if l[0] in " -"]
        s = new_start - 1 if new_len else new_start
        if out[s:s + len(new_part)] != new_part:
            return None
        out[s:s + len(new_part)] = old_part
    return out

def strip_code(src):
    """Replace comments, strings, char literals by spaces (keep newlines)."""
    res, i, n = [], 0, len(src)
    while i < n:
        c = src[i]
        if src.startswith("/*", i):
            j = src.find("*/", i + 2)
            j = n if j < 0 else j + 2
            res.append(re.sub(r"[^\n]", " ", src[i:j])); i = j
        elif src.startswith("//", i):
            j = src.find("\n", i)
            j = n if j < 0 else j
            res.append(" " * (j - i)); i = j
        elif c in "\"'":
            j = i + 1
            while j < n and src[j] != c and src[j] != "\n":
                j += 2 if src[j] == "\\" else 1
            j = min(j + 1, n)
            res.append(" " * (j - i)); i = j
        else:
            res.append(c); i += 1
    return "".join(res)

def norm(lines):
    return [l.strip() for l in lines if l.strip()]

# source_rule.py

def all_definitions(lines, header):
    key = header.strip()
    out = []
    for start, l in enumerate(lines):
        if l.strip() != key:
            continue
        text = "\n".join(lines[start:])
        clean = strip_code(text)
        depth, seen, end = 0, False, None
        for k, ch in enumerate(clean):
            if ch == "{":
                depth += 1; seen = True
            elif ch == "}":
                depth -= 1
                if seen and depth == 0:
                    end = k; break
            elif ch == ";" and not seen and depth == 0:
                break
        if end is not None:
            out.append(text[:end + 1].split("\n"))
    return out

# fill_cues.py

def spans(lines, header):
    """Copied from rule_local.py (importing it would rerun that script)."""
    out = []
    for s, l in enumerate(lines):
        if l.strip() != header.strip():
            continue
        clean = strip_code("\n".join(lines[s:])); depth = 0; seen = False; nl = 0
        for ch in clean:
            if ch == "\n": nl += 1
            elif ch == "{": depth += 1; seen = True
            elif ch == "}":
                depth -= 1
                if seen and depth == 0: out.append((s + 1, s + 1 + nl)); break
            elif ch == ";" and not seen and depth == 0: break
    return out

def is_subsequence(small, big):
    it = iter(big)
    return all(any(x == y for y in it) for x in small)

def observe(ds, pre):
    if ds == pre:
        return "unchanged"
    if len(ds) < len(pre) and is_subsequence(ds, pre):
        return "deletion"
    return "other"
