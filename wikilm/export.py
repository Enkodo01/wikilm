"""Convert a checkpoint into a Hugging Face Llama model, loadable without this package.

The modern models use exactly the blocks of Llama: rotary embeddings on the two halves of each
head, RMSNorm, SwiGLU, grouped-query attention, no biases and tied embeddings. Only the fused
q/k/v and gate/up matrices have to be split. The exported tokenizer starts every text with
<|eos|>, which is how documents start during training.

    uv run python -m wikilm.export --ckpt checkpoints/m-decay-15408/ckpt.pt --out hf/wikilm-100m
"""

import argparse
from pathlib import Path

import torch

from wikilm.data.tokenizer import TOKENIZER_PATH
from wikilm.model.gpt import GPT, swiglu_hidden


def llama_config(model: GPT):
    from transformers import LlamaConfig

    cfg = model.cfg
    if (cfg.pos, cfg.norm, cfg.mlp, cfg.bias) != ("rope", "rms", "swiglu", False):
        raise ValueError("only RoPE, RMSNorm and SwiGLU models without biases are Llama models")
    return LlamaConfig(
        vocab_size=cfg.vocab_size,
        hidden_size=cfg.d_model,
        intermediate_size=swiglu_hidden(cfg.d_model),
        num_hidden_layers=cfg.n_layer,
        num_attention_heads=cfg.n_head,
        num_key_value_heads=cfg.kv_heads,
        head_dim=cfg.d_model // cfg.n_head,
        max_position_embeddings=cfg.seq_len,
        rope_parameters={"rope_type": "default", "rope_theta": cfg.rope_base},
        rms_norm_eps=model.ln_f.eps,
        hidden_act="silu",
        attention_bias=False,
        mlp_bias=False,
        tie_word_embeddings=True,
        bos_token_id=cfg.eos_id,
        eos_token_id=cfg.eos_id,
    )


def llama_state_dict(model: GPT) -> dict[str, torch.Tensor]:
    cfg, sd = model.cfg, model.state_dict()
    kv_dim = cfg.kv_heads * (cfg.d_model // cfg.n_head)
    out = {
        "model.embed_tokens.weight": sd["tok_emb.weight"],
        "model.norm.weight": sd["ln_f.weight"],
    }
    for i in range(cfg.n_layer):
        src, dst = f"blocks.{i}.", f"model.layers.{i}."
        q, k, v = sd[src + "attn.qkv.weight"].split([cfg.d_model, kv_dim, kv_dim])
        gate, up = sd[src + "mlp.fc.weight"].chunk(2)
        out |= {
            dst + "input_layernorm.weight": sd[src + "ln1.weight"],
            dst + "self_attn.q_proj.weight": q,
            dst + "self_attn.k_proj.weight": k,
            dst + "self_attn.v_proj.weight": v,
            dst + "self_attn.o_proj.weight": sd[src + "attn.proj.weight"],
            dst + "post_attention_layernorm.weight": sd[src + "ln2.weight"],
            dst + "mlp.gate_proj.weight": gate,
            dst + "mlp.up_proj.weight": up,
            dst + "mlp.down_proj.weight": sd[src + "mlp.proj.weight"],
        }
    return {name: w.clone().contiguous() for name, w in out.items()}


def to_llama(model: GPT):
    """A LlamaForCausalLM with the same weights, in float32."""
    from transformers import LlamaForCausalLM

    llama = LlamaForCausalLM(llama_config(model))
    missing, unexpected = llama.load_state_dict(llama_state_dict(model), strict=False)
    # The output head is tied to the embedding, so it is the only weight not given.
    if missing != ["lm_head.weight"] or unexpected:
        raise RuntimeError(f"missing {missing}, unexpected {unexpected}")
    llama.tie_weights()
    return llama.float().eval()


def generation_config(model: GPT):
    """Sampling with the defaults of wikilm.generate, rather than greedy decoding."""
    from transformers import GenerationConfig

    eos = model.cfg.eos_id
    return GenerationConfig(
        do_sample=True,
        temperature=0.8,
        top_p=0.95,
        max_new_tokens=100,
        bos_token_id=eos,
        eos_token_id=eos,
        pad_token_id=eos,
    )


def hf_tokenizer(path: Path = TOKENIZER_PATH, eos_token: str = "<|eos|>"):
    from tokenizers import Tokenizer, processors
    from transformers import PreTrainedTokenizerFast

    tok = Tokenizer.from_file(str(path))
    tok.post_processor = processors.TemplateProcessing(
        single=f"{eos_token} $A", special_tokens=[(eos_token, tok.token_to_id(eos_token))]
    )
    return PreTrainedTokenizerFast(
        tokenizer_object=tok, bos_token=eos_token, eos_token=eos_token, pad_token=eos_token
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--ckpt", required=True, help="checkpoint written by wikilm.train")
    parser.add_argument("--out", required=True, help="directory for the Hugging Face model")
    args = parser.parse_args()

    model = GPT.from_checkpoint(args.ckpt).eval()
    llama = to_llama(model)
    llama.generation_config = generation_config(model)
    llama.save_pretrained(args.out)
    hf_tokenizer().save_pretrained(args.out)
    print(f"wrote {args.out}: {sum(p.numel() for p in llama.parameters()) / 1e6:.1f}M params")


if __name__ == "__main__":
    main()
