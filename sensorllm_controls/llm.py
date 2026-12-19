"""LLM + tokenizer loading: pretrained, random-init (same architecture), or a tiny offline model."""
from __future__ import annotations

import torch


class ByteTokenizer:
    """Byte-level tokenizer for the tiny smoke-test LLM (no download)."""

    bos_token_id = 256
    eos_token_id = 257
    pad_token_id = 258
    vocab_size = 259

    def encode(self, text, add_special_tokens=False):
        ids = list(text.encode("utf-8"))
        return [self.bos_token_id] + ids if add_special_tokens else ids

    def decode(self, ids, **_):
        return bytes(int(i) for i in ids if int(i) < 256).decode("utf-8", errors="replace")


def _access_hint(hf_id: str) -> str:
    return (f"Could not load {hf_id}. If it is gated (meta-llama/*), request access on "
            f"https://huggingface.co/{hf_id} and make HF_TOKEN visible to this process. In Colab: "
            f"`import os; from google.colab import userdata; os.environ['HF_TOKEN'] = userdata.get('HF_TOKEN')` "
            f"in a cell BEFORE the `!python ...` cells. Never paste the token itself into code.")


def load_llm(name: str, models_cfg: dict, init: str, seed: int, device: str, dtype: str = "bfloat16"):
    """Returns (frozen causal LM on `device`, tokenizer). init: 'pretrained' or 'random'."""
    if init not in ("pretrained", "random"):
        raise ValueError(f"init must be 'pretrained' or 'random', got {init}")
    spec = models_cfg["llms"][name]
    torch_dtype = getattr(torch, dtype)
    if spec.get("type") == "tiny":
        from transformers import LlamaConfig, LlamaForCausalLM

        tok = ByteTokenizer()
        cfg = LlamaConfig(
            vocab_size=tok.vocab_size, hidden_size=spec["hidden_size"],
            intermediate_size=spec["intermediate_size"], num_hidden_layers=spec["num_layers"],
            num_attention_heads=spec["num_heads"], num_key_value_heads=spec["num_heads"],
            max_position_embeddings=8192, bos_token_id=tok.bos_token_id,
            eos_token_id=tok.eos_token_id, pad_token_id=tok.pad_token_id, tie_word_embeddings=False)
        # "pretrained" = one fixed random model; "random" = a seed-dependent one.
        torch.manual_seed(1234 if init == "pretrained" else 100000 + seed)
        llm = LlamaForCausalLM(cfg).to(dtype=torch_dtype)
    else:
        from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

        hf_id = spec["hf_id"]
        try:
            tok = AutoTokenizer.from_pretrained(hf_id)
            if init == "pretrained":
                kw = dict(torch_dtype=torch_dtype, low_cpu_mem_usage=True)
                if str(device).startswith("cuda"):
                    kw["device_map"] = {"": device}
                llm = AutoModelForCausalLM.from_pretrained(hf_id, **kw)
            else:
                cfg = AutoConfig.from_pretrained(hf_id)
                torch.manual_seed(100000 + seed)
                with torch.device(device):
                    llm = AutoModelForCausalLM.from_config(cfg, torch_dtype=torch_dtype)
        except Exception as e:  # noqa: BLE001
            raise RuntimeError(_access_hint(hf_id)) from e
    llm.to(device)
    llm.config.use_cache = False
    for p in llm.parameters():
        p.requires_grad_(False)
    return llm, tok
