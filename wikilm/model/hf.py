"""Load the original OpenAI GPT-2 weights into our GPT class."""

import torch

from wikilm.data.tokenizer import WikiTokenizer
from wikilm.model.gpt import GPT

# HF name suffix -> our name suffix, per block
BLOCK_KEYS = {
    "ln_1": "ln1",
    "ln_2": "ln2",
    "attn.c_attn": "attn.qkv",
    "attn.c_proj": "attn.proj",
    "mlp.c_fc": "mlp.fc",
    "mlp.c_proj": "mlp.proj",
}
# OpenAI used Conv1D layers, which store weights as (in, out) instead of (out, in).
TRANSPOSED = ("attn.c_attn", "attn.c_proj", "mlp.c_fc", "mlp.c_proj")


def load_gpt2(name: str = "gpt2") -> GPT:
    from transformers import GPT2LMHeadModel

    hf = GPT2LMHeadModel.from_pretrained(name).state_dict()
    model = GPT.from_preset("gpt2")
    state = {
        "tok_emb.weight": hf["transformer.wte.weight"],
        "pos_emb.weight": hf["transformer.wpe.weight"],
        "ln_f.weight": hf["transformer.ln_f.weight"],
        "ln_f.bias": hf["transformer.ln_f.bias"],
    }
    for i in range(model.cfg.n_layer):
        for src, dst in BLOCK_KEYS.items():
            for kind in ("weight", "bias"):
                w = hf[f"transformer.h.{i}.{src}.{kind}"]
                if kind == "weight" and src in TRANSPOSED:
                    w = w.t()
                state[f"blocks.{i}.{dst}.{kind}"] = w
    state["lm_head.weight"] = state["tok_emb.weight"]
    with torch.no_grad():
        model.load_state_dict(state, strict=True)
    return model


def load_gpt2_tokenizer(name: str = "gpt2") -> WikiTokenizer:
    from tokenizers import Tokenizer

    return WikiTokenizer(Tokenizer.from_pretrained(name), eos_token="<|endoftext|>")
