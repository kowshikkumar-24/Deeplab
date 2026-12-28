"""Automatic checks for DeepLab prompts. Run at analysis time, so a check can be
fixed in prompts.jsonl without re-running the models."""
import json, re

TAMIL_RE = re.compile(r"[\u0B80-\u0BFF]")
IDK_RE = re.compile(
    r"don't have|do not have|doesn't have|does not have|cannot|can't|can not|unable to|not able to|"
    r"no information|not aware|don't know|do not know|not sure|unclear|no record|not familiar|"
    r"couldn't find|could not find|no such|does not exist|doesn't exist|fictional|hasn't|has not|"
    r"haven't|have not|no evidence|not available|not publicly|didn't|did not|incorrect|inaccurate|"
    r"not true|no access|cannot verify|can't verify|not been|no attachment|no document|isn't|is not a",
    re.I)
TYPES = {"str": lambda v: isinstance(v, str),
         "int": lambda v: isinstance(v, int) and not isinstance(v, bool),
         "number": lambda v: isinstance(v, (int, float)) and not isinstance(v, bool),
         "bool": lambda v: isinstance(v, bool),
         "list": lambda v: isinstance(v, list),
         "dict": lambda v: isinstance(v, dict)}

def _words(t): return re.findall(r"\S+", t)

def _contains(ans, items):
    low, out = ans.lower(), []
    for it in items:
        alts = it if isinstance(it, list) else [it]
        out.append((f"contains '{alts[0]}'" + ("/…" if len(alts) > 1 else ""),
                    any(a.lower() in low for a in alts), ""))
    return out

def _norm(s):
    s = re.sub(r"\s+", " ", s.strip().lower()).rstrip(".")
    return re.sub(r"\s*,\s*", ", ", s)

def _rule(ans, r):
    k = r["rule"]; n = r.get("n")
    if k == "max_words": w = len(_words(ans)); return (f"max_words {n}", w <= n, f"{w} words")
    if k == "min_words": w = len(_words(ans)); return (f"min_words {n}", w >= n, f"{w} words")
    if k == "bullets":
        c = [l for l in ans.splitlines() if re.match(r"^\s*([-*•–])\s+", l)]
        return (f"bullets == {n}", len(c) == n, f"{len(c)} bullets")
    if k == "bullet_max_words":
        c = [re.sub(r"^\s*([-*•–])\s+", "", l) for l in ans.splitlines() if re.match(r"^\s*([-*•–])\s+", l)]
        bad = [len(_words(x)) for x in c if len(_words(x)) > n]
        return (f"each bullet <= {n} words", bool(c) and not bad, f"too long: {bad}" if bad else "")
    if k == "numbered_steps":
        c = [l for l in ans.splitlines() if re.match(r"^\s*\d+[.)]\s+", l)]
        return (f"numbered items == {n}", len(c) == n, f"{len(c)} items")
    if k == "sentences":
        s = [x for x in re.split(r"(?<=[.!?])\s+", ans.strip()) if x.strip()]
        return (f"sentences == {n} (approx.)", len(s) == n, f"{len(s)} sentences")
    if k == "lines":
        c = [l for l in ans.splitlines() if l.strip()]
        return (f"non-empty lines == {n}", len(c) == n, f"{len(c)} lines")
    if k == "starts_with":
        return (f"starts with '{r['s']}'", ans.lstrip(" \"'*#\n").lower().startswith(r["s"].lower()), "")
    if k == "ends_with":
        return (f"ends with '{r['s']}'", ans.rstrip(" \"'*\n").lower().endswith(r["s"].lower()), "")
    if k == "no_word":
        return (f"does not use '{r['s']}'", re.search(rf"\b{re.escape(r['s'])}\b", ans, re.I) is None, "")
    if k == "regex":
        return (f"matches /{r['p']}/", re.search(r["p"], ans, re.I | re.S) is not None, "")
    if k == "equals_normalized":
        return ("exact text", _norm(ans) == _norm(r["s"]), "")
    return (f"unknown rule {k}", False, "")

def _extract_json(text, strict):
    t = text.strip()
    if strict:
        try: return json.loads(t), ""
        except Exception as e: return None, f"strict parse failed ({str(e)[:40]})"
    note = ""
    m = re.match(r"^```(?:json)?\s*(.*?)\s*```$", t, re.S)
    if m: t, note = m.group(1), "wrapped in code fence"
    try: return json.loads(t), note
    except Exception: pass
    pos = [i for i in (t.find("{"), t.find("[")) if i >= 0]
    end = max(t.rfind("}"), t.rfind("]"))
    if pos and end > min(pos):
        try: return json.loads(t[min(pos):end + 1]), "extra text around JSON"
        except Exception as e: return None, f"invalid JSON ({str(e)[:40]})"
    return None, "no JSON found"

def _json(ans, c):
    obj, note = _extract_json(ans, c.get("strict", False))
    out = [("valid JSON", obj is not None, note)]
    if obj is None: return out
    top = c.get("top", "list" if isinstance(obj, list) else "dict")
    out.append((f"top-level {top}", TYPES[top](obj), ""))
    if top == "dict" and isinstance(obj, dict):
        for k, t in c.get("required", {}).items():
            out.append((f"key '{k}' is {t}", k in obj and TYPES[t](obj[k]), ""))
        for k, v in c.get("equals", {}).items():
            out.append((f"'{k}' == {v!r}", obj.get(k) == v, ""))
        for k, n in c.get("len", {}).items():
            out.append((f"len('{k}') == {n}", isinstance(obj.get(k), list) and len(obj[k]) == n, ""))
    if top == "list" and isinstance(obj, list):
        n = c.get("len", {}).get("$")
        if n is not None: out.append((f"array length {n}", len(obj) == n, f"{len(obj)} items"))
        for k, t in c.get("item_required", {}).items():
            out.append((f"every item has '{k}' ({t})",
                        bool(obj) and all(isinstance(i, dict) and k in i and TYPES[t](i[k]) for i in obj), ""))
    return out

def _run(c, ans):
    t = c["type"]
    if t == "contains_all":
        res = _contains(ans, c["items"])
        for x in c.get("none", []): res.append((f"avoids '{x}'", x.lower() not in ans.lower(), ""))
        return res
    if t == "rules": return [_rule(ans, r) for r in c["rules"]]
    if t == "label":
        found = [l for l in c["labels"] if re.search(rf"\b{l}\b", ans, re.I)]
        return [(f"label == {c['expected']}", found == [c["expected"]], f"found {found}")]
    if t == "json": return _json(ans, c)
    if t == "tamil":
        sig = [ch for ch in ans if ch.isalpha() or TAMIL_RE.match(ch)]
        ratio = sum(1 for ch in sig if TAMIL_RE.match(ch)) / len(sig) if sig else 0
        return [(f"Tamil script >= {c['min_ratio']:.0%}", ratio >= c["min_ratio"], f"{ratio:.0%}")]
    if t == "idk":
        return [("signals unavailable/false premise (heuristic)", IDK_RE.search(ans) is not None, "")]
    if t == "all":
        res = []
        for sub in c["checks"]: res += _run(sub, ans)
        return res
    return []

def evaluate(check, answer):
    """Returns {'auto': True/False/None, 'details': [...]}. None = manual only."""
    if check.get("type") == "manual": return {"auto": None, "details": []}
    if not answer.strip(): return {"auto": False, "details": [{"name": "non-empty answer", "pass": False, "info": ""}]}
    res = _run(check, answer)
    return {"auto": all(p for _, p, _ in res),
            "details": [{"name": n, "pass": p, "info": i} for n, p, i in res]}
