#!/usr/bin/env python3
"""Minimal chemical-formula parser for provenance-safe compound matching.

Parses label-style formulas such as ``C5H6NMnCl3·H2O``, ``(PPh3)2MnBr4``,
``K4MnBr1.33Cl4.67`` into ``{element: count}``. Returns ``None`` for anything
that is not a pure element formula (descriptive labels like "Mn halide",
abbreviations like "(P4444)2", ligand names, "同上") — callers must treat
``None`` as "unparseable", never guess.

``canonical()`` renders the dict in the same spaced Hill-style format used by
``compounds.formula`` (C first, H second, rest alphabetical).
"""
import re

ELEMENTS = set("""
H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni
Cu Zn Ga Ge As Se Br Kr Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe
Cs Ba La Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu Hf Ta W Re Os Ir Pt Au
Hg Tl Pb Bi Po At Rn Fr Ra Ac Th Pa U Np Pu Am Cm Bk Cf Es Fm Md No Lr
Rf Db Sg Bh Hs Mt Ds Rg Cn Nh Fl Mc Lv Ts Og
""".split())

_NUM = r"\d+(?:\.\d+)?"
_TOKEN = re.compile(r"[A-Z][a-z]?|\(|\)|\[|\]|" + _NUM)
_GROUP_OPEN = {"(": ")", "[": "]"}


def _tokenize(s):
    s = s.strip().replace(" ", "")
    if not s:
        return None
    out, i = [], 0
    while i < len(s):
        m = _TOKEN.match(s, i)
        if not m:
            return None
        out.append(m.group(0))
        i = m.end()
    return out


def _merge(a, b, scale=1.0):
    for el, n in b.items():
        a[el] = a.get(el, 0.0) + n * scale


def _parse_seq(tokens, i, closer=None):
    """Parse element/group sequence; returns (dict, next_index) or (None, i)."""
    comp = {}
    while i < len(tokens):
        t = tokens[i]
        if closer and t == closer:
            return comp, i + 1
        if t in ")]":
            return None, i
        if t in "([":
            inner, j = _parse_seq(tokens, i + 1, _GROUP_OPEN[t])
            if inner is None:
                return None, i
            mult = 1.0
            if j < len(tokens) and re.fullmatch(_NUM, tokens[j]):
                mult = float(tokens[j])
                j += 1
            _merge(comp, inner, mult)
            i = j
            continue
        if re.fullmatch(_NUM, t):
            return None, i  # stray count with nothing to multiply
        if t in ELEMENTS:
            n = 1.0
            if i + 1 < len(tokens) and re.fullmatch(_NUM, tokens[i + 1]):
                n = float(tokens[i + 1])
                i += 2
            else:
                i += 1
            comp[t] = comp.get(t, 0.0) + n
            continue
        return None, i
    return (comp, i) if closer is None else (None, i)


def parse_formula(s):
    """Return {element: count} or None if `s` is not a pure element formula."""
    if s is None:
        return None
    s = str(s).strip()
    if not s:
        return None
    comp = {}
    for seg in re.split(r"[·*]", s):
        seg = seg.strip()
        if not seg:
            return None
        scale = 1.0
        m = re.match(r"^(" + _NUM + r")(.+)$", seg)
        if m:
            scale = float(m.group(1))
            seg = m.group(2).strip()
        toks = _tokenize(seg)
        if not toks:
            return None
        sub, i = _parse_seq(toks, 0)
        if sub is None or i != len(toks):
            return None
        _merge(comp, sub, scale)
    comp = {k: round(v, 4) for k, v in comp.items() if abs(v) > 1e-9}
    return comp or None


def canonical(comp):
    """Spaced Hill-style string matching compounds.formula convention."""
    if comp is None:
        return ""
    rest = sorted(e for e in comp if e not in ("C", "H"))
    order = (["C"] if "C" in comp else []) + (["H"] if "H" in comp else []) + rest
    parts = []
    for e in order:
        n = comp[e]
        if abs(n - round(n)) < 1e-6:
            n = int(round(n))
        parts.append(e if n == 1 else f"{e}{n:g}")
    return " ".join(parts)


def key(comp):
    """Format-independent comparison key: sorted el:count pairs."""
    if comp is None:
        return ""
    return "|".join(f"{e}:{comp[e]:g}" for e in sorted(comp))
