"""Sample text from a model with temperature, top-k and top-p."""

import argparse
import time
from pathlib import Path

import torch

from wikilm.data.tokenizer import WikiTokenizer
from wikilm.model import GPT
from wikilm.utils import get_device


def filter_logits(
    logits: torch.Tensor, top_k: int | None = None, top_p: float | None = None
) -> torch.Tensor:
    if top_k is not None:
        kth = torch.topk(logits, min(top_k, logits.size(-1))).values[..., -1:]
        logits = logits.masked_fill(logits < kth, float("-inf"))
    if top_p is not None:
        sorted_logits, order = logits.sort(dim=-1, descending=True)
        probs = sorted_logits.softmax(dim=-1)
        # Drop a token once the tokens ranked above it already cover top_p.
        drop = probs.cumsum(dim=-1) - probs >= top_p
        sorted_logits = sorted_logits.masked_fill(drop, float("-inf"))
        logits = torch.full_like(logits, float("-inf")).scatter(-1, order, sorted_logits)
    return logits


@torch.no_grad()
def generate(
    model: GPT,
    prompt: list[int],
    max_new_tokens: int,
    temperature: float = 1.0,
    top_k: int | None = None,
    top_p: float | None = None,
    num_samples: int = 1,
    eos_id: int | None = None,
    seed: int | None = None,
    use_cache: bool = True,
) -> list[list[int]]:
    """Returns the new tokens of each sample, cut before eos. temperature=0 is greedy."""
    model.eval()
    device = model.tok_emb.weight.device
    gen = torch.Generator().manual_seed(seed) if seed is not None else None
    max_len = min(len(prompt) + max_new_tokens, model.cfg.seq_len)
    assert 0 < len(prompt) < max_len, "prompt is empty or fills the whole context"

    seq = torch.tensor([prompt] * num_samples, device=device)
    cache = model.make_cache(num_samples, max_len) if use_cache else None
    step_input = seq
    finished = torch.zeros(num_samples, dtype=torch.bool)
    for _ in range(max_len - len(prompt)):
        # With a cache only the new token goes through the model.
        logits, _ = model(step_input if use_cache else seq, cache=cache)
        logits = logits[:, -1].float()
        if temperature == 0:
            next_tok = logits.argmax(dim=-1, keepdim=True)
        else:
            probs = filter_logits(logits / temperature, top_k, top_p).softmax(dim=-1)
            next_tok = torch.multinomial(probs.cpu(), 1, generator=gen).to(device)
        seq = torch.cat([seq, next_tok], dim=1)
        step_input = next_tok
        if eos_id is not None:
            finished |= next_tok.squeeze(1).cpu() == eos_id
            if finished.all():
                break

    samples = []
    for row in seq[:, len(prompt) :].tolist():
        samples.append(row[: row.index(eos_id)] if eos_id in row else row)
    return samples


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prompt")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--ckpt", type=Path, help="checkpoint written by wikilm.train")
    source.add_argument("--gpt2", action="store_true", help="the original OpenAI GPT-2")
    parser.add_argument("--max-new-tokens", type=int, default=100)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=None)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--num-samples", type=int, default=1)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--no-cache", action="store_true")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    device = get_device(args.device)
    if args.gpt2:
        from wikilm.model.hf import load_gpt2, load_gpt2_tokenizer

        model, tok = load_gpt2().to(device), load_gpt2_tokenizer()
    else:
        model, tok = GPT.from_checkpoint(args.ckpt, device), WikiTokenizer.from_file()
    # In training every article follows an eos, so the prompt reads as the start of one.
    prompt = [tok.eos_id] + tok.encode(args.prompt)

    start = time.perf_counter()
    samples = generate(
        model,
        prompt,
        args.max_new_tokens,
        temperature=args.temperature,
        top_k=args.top_k,
        top_p=args.top_p,
        num_samples=args.num_samples,
        eos_id=tok.eos_id,
        seed=args.seed,
        use_cache=not args.no_cache,
    )
    elapsed = time.perf_counter() - start
    for s in samples:
        print(args.prompt + tok.decode(s))
        print("-" * 40)
    n = sum(len(s) for s in samples)
    print(f"{n} tokens in {elapsed:.1f}s ({n / elapsed:.1f} tokens/s)")


if __name__ == "__main__":
    main()
