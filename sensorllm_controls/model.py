"""SensorLLM: frozen encoder tokens -> alignment MLP -> LLM (frozen by default) -> head.

Sensor tokens are projected into the LLM embedding space and placed between trainable
per-channel start/end marker embeddings. Stage 1 trains the alignment MLP and markers with
an LM loss on trend descriptions; stage 2 adds a classification head on the last token.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class SensorLLM(nn.Module):
    def __init__(self, llm, tok, enc_dim, meta, n_classes=None, use_sensor=True, pool="last", head_norm=True):
        super().__init__()
        self.llm = llm
        # Unregistered references (LoRA, if used, is injected in place into the same modules).
        self.__dict__["_dec"] = llm.get_decoder()
        self.__dict__["_embed"] = llm.get_input_embeddings()
        self.__dict__["_lm_head"] = llm.get_output_embeddings()
        H = llm.config.hidden_size
        self.use_sensor = use_sensor
        self.pool = pool
        if use_sensor:
            self.align = nn.Sequential(nn.Linear(enc_dim, H), nn.GELU(), nn.Linear(H, H))
            self.markers = nn.Parameter(self._marker_init(tok, meta))
        # LayerNorm before the linear head: a pretrained LLM's final hidden states have very large
        # norms, which would give the pretrained conditions (only) huge initial logits.
        self.head = None
        if n_classes:
            self.head = nn.Sequential(nn.LayerNorm(H), nn.Linear(H, n_classes)) if head_norm \
                else nn.Linear(H, n_classes)

    @torch.no_grad()
    def _marker_init(self, tok, meta):
        """Start each marker at the mean embedding of words like 'x-axis accelerometer start'."""
        E = self._embed.weight
        rows = []
        for ch in meta["channels"]:
            for w in ("start", "end"):
                ids = tok.encode(f"{ch['desc']} {w}", add_special_tokens=False)
                rows.append(E[torch.tensor(ids, device=E.device)].float().mean(0))
        return torch.stack(rows).cpu().clone()

    def enable_gradient_checkpointing(self):
        self.llm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    def apply_lora(self, r, alpha, dropout, target_modules):
        from peft import LoraConfig, inject_adapter_in_model

        cfg = LoraConfig(r=r, lora_alpha=alpha, lora_dropout=dropout, target_modules=list(target_modules))
        inject_adapter_in_model(cfg, self.llm)
        for n, p in self.llm.named_parameters():
            p.requires_grad_("lora_" in n)

    def embed_inputs(self, b, tokens):
        ids, kind = b["ids"], b["kind"]
        emb = self._embed(ids)
        if self.use_sensor:
            m = kind == 1
            if m.any():
                emb = emb.clone()
                emb[m] = self.markers[b["aux"][m]].to(emb.dtype)
                s = kind == 2
                if s.any():
                    bi = torch.arange(ids.shape[0], device=ids.device)[:, None].expand_as(ids)[s]
                    feats = tokens[bi, b["aux"][s], b["pos"][s]].float()
                    emb[s] = self.align(feats).to(emb.dtype)
        return emb

    def _pool(self, h, attn):
        if self.pool == "mean":
            m = attn.unsqueeze(-1).to(h.dtype)
            return (h * m).sum(1) / m.sum(1).clamp(min=1)
        last = attn.sum(1) - 1  # right padding: index of the last real token
        return h[torch.arange(h.shape[0], device=h.device), last]

    def _run(self, b, tokens, hidden_states=False):
        emb = self.embed_inputs(b, tokens)
        return self._dec(inputs_embeds=emb, attention_mask=b["attn"], use_cache=False,
                         output_hidden_states=hidden_states)

    def classify(self, b, tokens):
        h = self._run(b, tokens).last_hidden_state
        return self.head(self._pool(h, b["attn"]).float())

    def lm_loss(self, b, tokens):
        h = self._run(b, tokens).last_hidden_state
        tgt = b["labels"][:, 1:]
        m = tgt != -100
        logits = self._lm_head(h[:, :-1][m]).float()
        return F.cross_entropy(logits, tgt[m])

    @torch.no_grad()
    def layer_features(self, b, tokens):
        """Pooled hidden state of every layer: [B, n_layers + 1, H] (index 0 = input embeddings)."""
        hs = self._run(b, tokens, hidden_states=True).hidden_states
        return torch.stack([self._pool(h, b["attn"]) for h in hs], 1)


def trainable_state(model: nn.Module) -> dict:
    return {n: p.detach().cpu().clone() for n, p in model.named_parameters() if p.requires_grad}


def count_trainable(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


class MLP(nn.Module):
    def __init__(self, d_in, hidden, n_classes, dropout=0.1):
        super().__init__()
        layers, d = [], d_in
        for h in hidden:
            layers += [nn.Linear(d, h), nn.ReLU(), nn.Dropout(dropout)]
            d = h
        layers.append(nn.Linear(d, n_classes))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)
