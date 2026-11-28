"""Utilitas teks: normalisasi, WER/CER, dan tampilan diff per kata."""
from __future__ import annotations

import html
import re


def normalize(text: str) -> str:
    text = re.sub(r"[^\w\s]", " ", str(text).lower())
    return " ".join(text.split())


def _lev(a: list, b: list) -> int:
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


def wer(ref: str, hyp: str) -> float:
    r, h = normalize(ref).split(), normalize(hyp).split()
    return 100 * _lev(r, h) / max(len(r), 1)


def cer(ref: str, hyp: str) -> float:
    r, h = normalize(ref), normalize(hyp)
    return 100 * _lev(list(r), list(h)) / max(len(r), 1)


def align(ref: list[str], hyp: list[str]) -> list[tuple[str, str, str]]:
    """Alignment kata (Levenshtein) -> daftar (op, kata_ref, kata_hyp)."""
    n, m = len(ref), len(hyp)
    d = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        d[i][0] = i
    for j in range(m + 1):
        d[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            d[i][j] = min(d[i - 1][j] + 1, d[i][j - 1] + 1, d[i - 1][j - 1] + (ref[i - 1] != hyp[j - 1]))
    ops, i, j = [], n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0 and d[i][j] == d[i - 1][j - 1] + (ref[i - 1] != hyp[j - 1]):
            ops.append(("ok" if ref[i - 1] == hyp[j - 1] else "sub", ref[i - 1], hyp[j - 1]))
            i, j = i - 1, j - 1
        elif i > 0 and d[i][j] == d[i - 1][j] + 1:
            ops.append(("del", ref[i - 1], ""))
            i -= 1
        else:
            ops.append(("ins", "", hyp[j - 1]))
            j -= 1
    return ops[::-1]


def diff_html(ref: str, hyp: str) -> str:
    """Hipotesis dengan penanda: kata salah (kuning), tambahan (merah), terlewat (dicoret)."""
    ops = align(normalize(ref).split(), normalize(hyp).split())
    out = []
    for op, r, h in ops:
        if op == "ok":
            out.append(f'<span class="ok">{html.escape(h)}</span>')
        elif op == "sub":
            out.append(f'<span class="sub"><s>{html.escape(r)}</s>{html.escape(h)}</span>')
        elif op == "ins":
            out.append(f'<span class="ins">{html.escape(h)}</span>')
        else:
            out.append(f'<span class="del">{html.escape(r)}</span>')
    return '<div class="hs-diff">' + (" ".join(out) if out else "<i>(kosong)</i>") + "</div>"
