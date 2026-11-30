# wikilm

Small language models trained from scratch on English Wikipedia.

This repository builds a language model piece by piece, starting from a GPT-2 style architecture, with the goal of understanding how recent LLMs work. After cleaning, English Wikipedia is only about 4B tokens, so models trained on it see the same data several times, which makes it a useful setting to study the data-constrained regime.

## Data

The source is the November 2023 dump from [wikimedia/wikipedia](https://huggingface.co/datasets/wikimedia/wikipedia) (`20231101.en`).

Cleaning is kept simple: disambiguation pages, articles under 500 characters and exact duplicates are removed, and each article is cut at its first trailing section (See also, References, External links...). Train, validation and test are split by article.

| Split | Articles | Tokens |
|---|---:|---:|
| train | 4,377,461 | 4.04B |
| val | 12,949 | 11.8M |
| test | 13,069 | 11.9M |

Short articles make up about a quarter of the pages but only 3% of the text, mostly generated stubs like "X is a commune in ...". More numbers are in [`experiments/data_stats.json`](experiments/data_stats.json).

The tokenizer is a byte-level BPE with 32,768 tokens, trained on 2 GB of the train split with the GPT-4 split pattern. It averages 4.2 bytes per token and is stored in [`tokenizer/`](tokenizer).

## Evaluation

Models are compared in bits per byte on the validation split: the summed loss is divided by the number of UTF-8 bytes of text, so the result does not depend on the tokenizer. The split is read in non-overlapping windows of 1024 tokens.

As a reference, the original GPT-2 (124M) gets 1.094 bpb on the same text, tokenized with its own vocabulary ([`experiments/gpt2_val_bpb.json`](experiments/gpt2_val_bpb.json)). WebText excluded Wikipedia, so GPT-2 never saw these articles directly.

```bash
uv run python -m wikilm.evaluate --gpt2
```

## Training

The baseline uses AdamW with linear warmup and cosine decay, gradient accumulation to a fixed number of tokens per step, and bf16 or fp16 autocast on GPU. The same script runs on one device or several through `torchrun`, and a run resumes from its last checkpoint.

```bash
uv run python -m wikilm.train --run s-1b --preset s --max-steps 1900 --lr 1e-3 --compile
uv run python -m wikilm.generate --ckpt checkpoints/s-1b/ckpt.pt "The Eiffel Tower"
uv run python -m wikilm.evaluate --ckpt checkpoints/s-1b/ckpt.pt
```

## Results

Bits per byte on the full validation split (lower is better).

| Model | Params | Training data | Val bpb |
|---|---:|---|---:|
| GPT-2 (OpenAI) | 124M | WebText, 40 GB | 1.094 |
| S baseline | 23.6M | Wikipedia, 1.0B tokens | 1.260 |

The S baseline trains in 30 minutes on one RTX 4090 at 560k tokens/s ([`experiments/s-1b`](experiments/s-1b)). It is the reference for the ablations that follow.

## Setup

```bash
uv sync
bash scripts/prepare_data.sh
uv run pytest
```

Data preparation takes about an hour on a laptop and needs around 26 GB of disk.

## License

Code under MIT. Wikipedia content is under CC BY-SA 4.0.
