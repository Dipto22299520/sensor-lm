"""Model inputs as lists of parts, and their assembly into padded batches.

A part is one of:
  ("text", str)      text tokens
  ("marker", m)      a trainable channel marker embedding (m = 2*c start, 2*c+1 end)
  ("sensor", c)      the L encoder tokens of channel c of the sample's token tensor
  ("answer", str)    text tokens that carry the LM loss (stage 1), followed by EOS
"""
from __future__ import annotations

import torch

STATS_HEADER = "Statistics for each channel:\n"


class TokenCache:
    """Memoized tokenizer.encode for the many repeated text pieces."""

    def __init__(self, tok, max_items: int = 50000):
        self.tok = tok
        self.max_items = max_items
        self._c = {}

    def encode(self, text: str) -> list:
        ids = self._c.get(text)
        if ids is None:
            ids = list(self.tok.encode(text, add_special_tokens=False))
            if len(self._c) < self.max_items:
                self._c[text] = ids
        return ids


def _intro(meta) -> str:
    return (f"The following motion sensor data come from {meta['description']}, sampled at "
            f"{meta['fs']:g} Hz for {meta['window'] / meta['fs']:.2f} seconds.\n")


def stage2_parts(meta, use_sensor: bool, stats=None) -> list:
    """Classification input: sensor blocks, then Mean/StdDev text, then the question."""
    chans = meta["channels"]
    parts = [("text", _intro(meta))]
    if use_sensor:
        for c, ch in enumerate(chans):
            parts += [("text", f"{ch['desc']}: "), ("marker", 2 * c), ("sensor", c),
                      ("marker", 2 * c + 1), ("text", "\n")]
    if stats is not None:
        mean, std = stats
        lines = "".join(f"{ch['desc']}: Mean={float(m):.3f}, StdDev={float(s):.3f}\n"
                        for ch, m, s in zip(chans, mean, std))
        parts.append(("text", STATS_HEADER + lines))
    labels = ", ".join(meta["label_names"])
    parts.append(("text", f"Question: Which activity is the person performing? Options: {labels}.\nAnswer:"))
    return parts


def stage1_parts(meta, c: int, answer: str) -> list:
    """Alignment input: one channel's tokens and its trend description as the answer."""
    ch = meta["channels"][c]
    return [
        ("text", _intro(meta) + f"{ch['desc']}: "),
        ("marker", 2 * c), ("sensor", 0), ("marker", 2 * c + 1),
        ("text", f"\nQuestion: Describe the trends in the {ch['desc']} data.\nAnswer:"),
        ("answer", " " + answer),
    ]


def assemble(batch_parts: list, tc: TokenCache, L: int, max_answer_tokens=None) -> dict:
    """Right-padded tensors: ids, kind (0 text, 1 marker, 2 sensor, -1 pad), aux, pos, attn, labels."""
    tok = tc.tok
    bos = getattr(tok, "bos_token_id", None)
    eos = getattr(tok, "eos_token_id", None)
    pad = tok.pad_token_id if getattr(tok, "pad_token_id", None) is not None else (eos if eos is not None else 0)
    rows, any_answer = [], False
    for parts in batch_parts:
        ids, kind, aux, pos, lab = [], [], [], [], []
        if bos is not None:
            ids.append(bos); kind.append(0); aux.append(0); pos.append(0); lab.append(-100)
        for typ, val in parts:
            if typ == "text" or typ == "answer":
                t = tc.encode(val)
                if typ == "answer":
                    any_answer = True
                    if max_answer_tokens:
                        t = t[:max_answer_tokens]
                    if eos is not None:
                        t = t + [eos]
                n = len(t)
                ids += t; kind += [0] * n; aux += [0] * n; pos += [0] * n
                lab += (t if typ == "answer" else [-100] * n)
            elif typ == "marker":
                ids.append(pad); kind.append(1); aux.append(int(val)); pos.append(0); lab.append(-100)
            elif typ == "sensor":
                ids += [pad] * L; kind += [2] * L; aux += [int(val)] * L; pos += list(range(L))
                lab += [-100] * L
            else:
                raise ValueError(f"unknown part type {typ}")
        rows.append((ids, kind, aux, pos, lab))
    B, S = len(rows), max(len(r[0]) for r in rows)
    out = {
        "ids": torch.full((B, S), pad, dtype=torch.long),
        "kind": torch.full((B, S), -1, dtype=torch.long),
        "aux": torch.zeros((B, S), dtype=torch.long),
        "pos": torch.zeros((B, S), dtype=torch.long),
        "labels": torch.full((B, S), -100, dtype=torch.long),
        "attn": torch.zeros((B, S), dtype=torch.long),
    }
    for b, r in enumerate(rows):
        n = len(r[0])
        for key, v in zip(("ids", "kind", "aux", "pos", "labels"), r):
            out[key][b, :n] = torch.tensor(v, dtype=torch.long)
        out["attn"][b, :n] = 1
    if not any_answer:
        del out["labels"]
    return out


def render_parts(parts: list, meta, L: int) -> str:
    """Human-readable input, with sensor blocks summarized (for metrics.json `example_input`)."""
    s = []
    for typ, val in parts:
        if typ in ("text", "answer"):
            s.append(val)
        elif typ == "marker":
            name = meta["channels"][val // 2]["name"]
            s.append(f"<{name}_{'start' if val % 2 == 0 else 'end'}>")
        elif typ == "sensor":
            s.append(f"[{L} sensor tokens]")
    return "".join(s)
