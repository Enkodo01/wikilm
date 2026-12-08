# wikilm

[![tests](https://github.com/Enkodo01/wikilm/actions/workflows/tests.yml/badge.svg)](https://github.com/Enkodo01/wikilm/actions/workflows/tests.yml)

Small language models trained from scratch on English Wikipedia.

This repository builds a language model piece by piece, starting from a GPT-2 style architecture, with the goal of understanding how recent LLMs work. After cleaning, English Wikipedia is only about 4B tokens, so models trained on it see the same data several times, which makes it a useful setting to study the data-constrained regime.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/progress-dark.svg">
  <img alt="Validation bits per byte on the same 524M training tokens: 1.428 for the GPT-2 architecture, 1.308 with RoPE, SwiGLU, RMSNorm and GQA, 1.252 with a WSD schedule, 1.163 with Muon, 1.147 with a 2048 context and a document mask, 1.049 for the same recipe at 100.7M parameters, against 1.094 for the original GPT-2" src="docs/progress-light.svg" width="760">
</picture>

- On the same 524M training tokens, the changes found in recent models take a 23.6M GPT-2 from 1.43 to 1.15 bits per byte. With the same recipe, a 100.7M model reaches 1.05, below the original GPT-2 (1.094), which never saw Wikipedia but was trained on 40 GB of web text. See the [architecture](#architecture-ablations) and [training](#training-ablations) ablations, and [Model M](#model-m).
- Knowledge is measured apart from the loss, on 169 facts, and compared with how often each fact appears in the data read so far: facts seen in fewer than 100 documents stay near chance, whatever the model. See [Fact recall](#fact-recall).
- Repeating the data is almost free up to 4 epochs and harmful beyond 16, and a fact read again in the same documents is learned less well than one read in new documents. See [Repeated data](#repeated-data).
- On five public benchmarks, M is closest to GPT-2 on grammar (BLiMP 69.8 against 82.5) and farthest on questions, which Wikipedia rarely contains: on the BLiMP phenomena made of questions it stays below chance. See [Benchmarks](#benchmarks).
- The model, Muon, the schedules, the document mask and the evaluation are written here in plain PyTorch. With the OpenAI weights loaded, the GPT-2 implementation gives the same logits as Hugging Face's.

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

The default model is GPT-2. Changes from the Llama family are flags: `--pos rope`, `--norm rms`, `--no-bias`, `--mlp swiglu` and `--n-kv-head 2` (grouped-query attention).

`--schedule wsd` replaces the cosine with a warmup-stable-decay schedule: the learning rate stays at its peak, then drops over the last `--decay-frac` of the steps. Since the plateau does not depend on the run length, a checkpoint kept with `--keep-every` can start a shorter run that only does the decay:

```bash
uv run python -m wikilm.train --run m-plateau --schedule wsd --max-steps 8000 --keep-every 1000
uv run python -m wikilm.train --run m-2500 --schedule wsd --max-steps 2500 --branch-from m-plateau:2000
```

`--stop-at` ends a run early without changing its schedule, so a long plateau can be trained in parts. `--train-tokens` keeps only the first tokens of the train split, so that a run of the same length repeats them over more epochs.

`--optimizer muon` updates the matrices inside the blocks with Muon: the momentum is replaced by the nearest orthogonal matrix, computed with five Newton-Schulz iterations, so that every direction of the update moves by the same amount. The query, key and value projections, and the two halves of the SwiGLU input, are orthogonalized separately. Embeddings, norm gains and biases stay on AdamW. The Muon update is scaled to the size of an AdamW update, so both share one learning rate and weight decay.

Training sequences are articles packed end to end. `--doc-mask` keeps attention inside each article, with FlexAttention on CUDA, so that an article never attends to the one before it. It needs RoPE, which only sees distances, so an article that starts in the middle of a window is read exactly as if it started at its beginning. `wikilm.evaluate` takes `--seq-len` to evaluate a RoPE model with longer or shorter windows than it was trained on, and `--by-position` to split the loss by the position of each token in its article.

## Results

Bits per byte on the full validation split (lower is better).

| Model | Params | Training data | Val bpb |
|---|---:|---|---:|
| GPT-2 (OpenAI) | 124M | WebText, 40 GB | 1.094 |
| S baseline | 23.6M | Wikipedia, 1.0B tokens | 1.260 |
| M, modern recipe | 100.7M | Wikipedia, 524M tokens | 1.049 |

The S baseline trains in 30 minutes on one RTX 4090 at 560k tokens/s ([`experiments/s-1b`](experiments/s-1b)). It is the reference for the ablations that follow. The M row is described in [Model M](#model-m).

### Architecture ablations

Each change is tested alone on top of the S baseline, then all together. Every run uses the same shorter recipe: 1000 steps of 2^19 tokens (524M tokens), lr 1e-3, 100 warmup steps, on one RTX 4090. The baseline is trained with three seeds to measure the noise.

| Run | Change | Params | Val bpb | vs baseline |
|---|---|---:|---:|---:|
| baseline | learned positions, LayerNorm, biases, GELU MLP, multi-head attention | 23.6M | 1.428 ± 0.013 | |
| rope | rotary position embeddings | 23.2M | 1.317 | −0.112 |
| swiglu | SwiGLU MLP with the same parameter count | 23.6M | 1.382 | −0.047 |
| nobias | no bias in linear layers and norms | 23.6M | 1.426 | −0.003 |
| rms | RMSNorm | 23.6M | 1.439 | +0.011 |
| gqa | 2 key/value heads shared by 6 query heads | 22.4M | 1.456 | +0.028 |
| all | all of the above | 22.0M | 1.308 | −0.121 |

The baseline row is the mean and standard deviation of seeds 0, 1 and 2 (1.423, 1.444, 1.419). The other variants ran once, so gaps below about 0.03 bpb are not conclusive.

- RoPE gives most of the gain, and SwiGLU adds a clear one on top. Combined, they bring the model to 1.308 with fewer parameters than the baseline.
- RMSNorm and removing biases make no measurable difference at this scale. They are kept because they are simpler and are reported to help stability in larger models.
- GQA costs a little quality for 1.2M fewer attention parameters. What it buys is a smaller KV cache: with batch 32 and 768 tokens, the cache of the S model goes from 432 MB to 144 MB and generation from 2.8k to 3.7k tokens/s (fp32 on an Apple M1).
- Training throughput is the same for all variants, about 560k tokens/s.

```bash
bash scripts/ablation.sh            # every run, skipping those already done
bash scripts/ablation.sh rope gqa   # a subset
```

Configs, logs, samples and a summary table are in [`experiments/ablation-s`](experiments/ablation-s).

### Fact recall

The loss mixes grammar, style and knowledge, so recall is measured separately on 169 hand-written facts in 11 relations ([`wikilm/facts.jsonl`](wikilm/facts.jsonl)), such as "The capital of Japan is" or "Jimi Hendrix is famous for playing the". For each prompt, the model ranks the answers of every fact of the same relation by their log-probability. Small models rarely state the answer right away, so ranking measures what they know even when their greedy completion starts with "the" or an adjective. As a control, the ranking is repeated with the subject of another fact: a model that keeps the right answer first has learned a prior, not the fact.

| Model | Training tokens | Accuracy | Control |
|---|---|---:|---:|
| chance | | 0.098 | |
| S baseline, 3 seeds | 524M | 0.260 ± 0.012 | 0.063 |
| S architecture variants | 524M | 0.225 to 0.296 | 0.053 to 0.124 |
| S baseline (`s-1b`) | 996M | 0.355 | 0.053 |
| GPT-2 (OpenAI) | WebText | 0.580 | 0.041 |

- The amount of data matters more than the architecture: no variant moves far from the seed range, while the same model trained on twice the data gains 0.1.
- Knowing is not saying: `s-1b` ranks the right answer first for 36% of the facts but writes it within the first five words of its completion for 10%.
- Frequency drives recall. For each fact, the documents containing both its subject and its answer are counted in the order training reads them ([`experiments/recall/counts.json`](experiments/recall/counts.json)). Facts seen in fewer than 100 documents stay at chance; `s-1b` recalls 56% of those seen in 1,000 to 10,000.

```bash
uv run python -m wikilm.recall --ckpt checkpoints/s-1b/ckpt.pt
uv run python -m wikilm.recall --count   # co-occurrences over the train split, about an hour
uv run python -m wikilm.recall --table experiments/recall/s-1b.json   # accuracy by exposures
```

Per-fact results, with completions sorted by kind of error, are in [`experiments/recall`](experiments/recall).

### Training ablations

These runs keep the full architecture of `all` above and change how it is trained: the schedule, the optimizer and its learning rate, then the context length. Same recipe otherwise (1000 steps of 2^19 tokens, seed 0, one RTX 4090). The cosine row is `abl-all`.

| Run | Schedule | Optimizer | lr | Context | Val bpb | Recall | Control |
|---|---|---|---:|---|---:|---:|---:|
| all | cosine | AdamW | 1e-3 | 1024 | 1.308 | | |
| wsd | WSD | AdamW | 1e-3 | 1024 | 1.252 | 0.325 | 0.077 |
| adamw-2e-3 | WSD | AdamW | 2e-3 | 1024 | 1.220 | 0.266 | 0.083 |
| adamw-4e-3 | WSD | AdamW | 4e-3 | 1024 | 1.212 | 0.373 | 0.030 |
| adamw-8e-3 | WSD | AdamW | 8e-3 | 1024 | 1.276 | 0.367 | 0.041 |
| muon-2e-3 | WSD | Muon | 2e-3 | 1024 | 1.177 | 0.444 | 0.041 |
| muon-4e-3 | WSD | Muon | 4e-3 | 1024 | **1.163** | **0.497** | 0.024 |
| muon-8e-3 | WSD | Muon | 8e-3 | 1024 | 1.163 | 0.396 | 0.030 |
| ctx-2048 | WSD | AdamW | 1e-3 | 2048 | 1.244 | 0.225 | 0.107 |
| ctx-2048-mask | WSD | AdamW | 1e-3 | 2048, document mask | 1.230 | 0.385 | 0.059 |

- WSD beats cosine by 0.055 bpb at the same learning rate, four times the seed noise of the architecture ablations.
- Each optimizer is compared at its best learning rate: AdamW peaks at 4e-3 (1.212), Muon reaches 1.163 at 4e-3 and 8e-3. Muon wins by 0.049 bpb and is ahead at every learning rate tried, for 1.6% less throughput (559k against 568k tokens/s).
- Muon at 4e-3 recalls half of the facts, more than `s-1b` with twice the data. It gets 95% of the capitals and 94% of the languages, against 75% and 56% for AdamW at 4e-3. With 169 facts, recall has a standard error of about 0.04, so the gaps between neighbouring learning rates are not conclusive.
- A 2048 context helps the tokens that are far into their article. Each model evaluated at its training length, the 2048 model has a loss 0.044 nats lower than the 1024 model on tokens 1024 to 1536 of their article, but 0.011 higher on the first 128. The 1024 model does not extrapolate: with 2048-token windows its bpb rises from 1.252 to 1.466.
- The document mask lowers the loss at every position, by 0.056 nats on the first 128 tokens of an article and about 0.04 further in. It costs 3% throughput here (513k against 530k tokens/s at 2048).

```bash
bash scripts/training_ablation.sh              # every run, skipping those already done
bash scripts/training_ablation.sh muon-4e-3    # one of them
```

Logs, samples, recall results and the loss by position in the article are in [`experiments/training-ablation`](experiments/training-ablation).

### Repeated data

Wikipedia is small, so larger models will see it several times. To measure what a repeated token is worth, four S models get the same compute, 1600 steps of 2^19 tokens (839M), but read it from fewer and fewer unique tokens: the first 839M, 210M, 52M or 13M tokens of the train split, so 1, 4, 16 or 64 epochs. The recipe is that of `muon-4e-3` above (WSD, Muon at 4e-3, 1024 tokens). They ran on two T4 GPUs at 100k tokens/s. The train bpb is measured on the first 13M train tokens, which every run read once per epoch.

| Run | Unique tokens | Epochs | Val bpb | Train bpb | Gap | Recall | Control |
|---|---:|---:|---:|---:|---:|---:|---:|
| rep-1 | 839M | 1 | **1.129** | 1.122 | 0.007 | 0.485 | 0.071 |
| rep-4 | 210M | 4 | 1.135 | 1.100 | 0.035 | **0.515** | 0.041 |
| rep-16 | 52M | 16 | 1.236 | 1.023 | 0.213 | 0.373 | 0.095 |
| rep-64 | 13M | 64 | 2.543 | 0.482 | 2.061 | 0.183 | 0.107 |

- Up to 4 epochs, repeating is almost free: the validation loss is 0.006 bpb higher, half the seed noise, and the two runs follow the same curve. This is the result of Muennighoff et al. (2023) at a much smaller scale.
- At 16 epochs the model starts to memorize: the gap between seen and unseen text grows to 0.21 bpb, and the validation loss stops improving after about 7 epochs.
- At 64 epochs it recites. The validation loss is lowest at step 250, about 10 epochs, then rises until the end, while the train text drops to 0.48 bpb.
- Repeated exposures to a fact are worth less than new ones. Among facts read in 1,000 to 10,000 documents, counting every epoch, rep-1 recalls 87%, rep-4 85%, rep-16 68% and rep-64 32%. Reading the same few documents again does not teach a fact the way new documents about it do.

```bash
bash scripts/repetition.sh          # every run
bash scripts/repetition.sh 4 16     # some of them
```

Logs, samples, recall results and recall by number of exposures are in [`experiments/repetition`](experiments/repetition).

### Model M

M is the next size: 12 layers, width 768, 12 query heads sharing 4 key/value heads, 100.7M parameters (75.5M without the embedding). Before training it over several epochs, its learning rate is checked with the recipe kept from the ablations (WSD, Muon, 2048 tokens with the document mask) and the same 1000 steps of 2^19 tokens. `s-recipe` is S trained exactly the same way, so that only the size changes between it and M.

| Run | Params | lr | Val bpb | Train bpb | Recall | Control |
|---|---:|---:|---:|---:|---:|---:|
| s-recipe | 22.0M | 4e-3 | 1.147 | 1.139 | 0.456 | 0.030 |
| m-lr-4e-3 | 100.7M | 4e-3 | 1.051 | 1.043 | 0.491 | 0.047 |
| m-lr-2e-3 | 100.7M | 2e-3 | **1.049** | 1.041 | **0.509** | 0.083 |

- The learning rate barely matters between 2e-3 and 4e-3. Halfway through the plateau 2e-3 was ahead by 0.013 bpb (1.118 against 1.131 at step 750), and the decay closed the gap to 0.002. Comparing learning rates before the decay would have favored the lower one. 2e-3 is kept for the longer runs.
- With the same data and steps, M is 0.098 bpb better than S, and better than GPT-2 (1.094) after 524M tokens. The train bpb, on the first 2^24 tokens read once, is only 0.008 below the validation.
- On S, the 2048 context with the document mask still helps on top of Muon: 1.147 against 1.163 for `muon-4e-3`. The two gains add up almost fully, since the mask and context were worth 0.022 with AdamW.
- Recall moves much less than the loss. M recalls 6 to 9 more facts than S, within the noise, and only among facts that are already frequent: for facts read in 1,000 to 10,000 documents, S recalls 82% and M 86 to 92%, while below 100 documents both stay under 20%. After 524M tokens, how often a fact was read limits recall more than the size of the model.
- M trains at 141k tokens/s on one RTX 4090, S at 483k with the same micro-batches of 4 sequences. On two T4 GPUs M only reaches 8k tokens/s. The first 600 steps of both M runs ran on T4 (fp16) and the last 400 on a 4090 (bf16), resumed from the checkpoint; their logs are merged.

```bash
bash scripts/m_epochs.sh sweep               # S with the recipe, then M at several learning rates
bash scripts/m_epochs.sh sweep 4e-3 2e-3 s   # the runs above
```

Logs, samples, recall results and recall by number of exposures are in [`experiments/m-sweep`](experiments/m-sweep).

### Benchmarks

Five public benchmarks, zero-shot, scored as in EleutherAI's lm-evaluation-harness and with its prompts. Each possible answer is read as a continuation of the prompt, and the model picks the one with the highest log-probability (`acc`), or the highest log-probability per character, which removes the advantage of short answers (`norm`). LAMBADA asks for the last word of a passage from a novel, and counts it right only if greedy decoding writes it. BLiMP has 67 grammatical phenomena of 1,000 minimal pairs each, and counts how often the grammatical sentence is the more likely one. GPT-2 and Pythia-160M are scored with the same code, and GPT-2 lands within about a point of its published harness scores.

| Model | Params | Training tokens | LAMBADA | HellaSwag norm | ARC-Easy | PIQA | BLiMP |
|---|---:|---|---:|---:|---:|---:|---:|
| chance | | | 0 | 25.0 | 25.0 | 50.0 | 50.0 |
| S baseline, 3 seeds | 23.6M | 524M | 1.6 ± 0.4 | 26.6 ± 0.2 | 30.8 ± 0.5 | 53.3 ± 0.4 | 62.1 ± 0.6 |
| S baseline (`s-1b`) | 23.6M | 996M | 8.4 | 26.8 | 32.2 | 53.8 | 65.0 |
| S, all architecture changes | 22.0M | 524M | 4.9 | 26.6 | 30.8 | 54.2 | 62.8 |
| S, `muon-4e-3` | 22.0M | 524M | 14.0 | 26.9 | 34.4 | 54.5 | 64.2 |
| `s-recipe` | 22.0M | 524M | 14.3 | 27.4 | 33.8 | 54.3 | 67.6 |
| `m-lr-2e-3` | 100.7M | 524M | 16.8 | 27.4 | **37.6** | **55.2** | **69.8** |
| GPT-2 (OpenAI) | 124M | WebText, 40 GB | 33.7 | 31.3 | 43.9 | 63.1 | 82.5 |
| Pythia-160M | 162M | the Pile, 300B | 33.6 | 30.6 | 44.9 | 61.2 | 78.3 |

Accuracy in %. Standard errors from the number of items: about 0.5 on LAMBADA, 0.4 on HellaSwag, 1.0 on ARC-Easy, 1.2 on PIQA and 0.2 on BLiMP. Between the three seeds of the S baseline, BLiMP varies by 0.6, three times its sampling error, so a difference of about a point between two single runs is noise.

- HellaSwag and PIQA do not separate these models yet: all of them are within 2.4 and 5.2 points of chance.
- ARC-Easy, grade-school science questions, follows the recall probe: from 30.4 to 37.6 through the recipe and the size.
- LAMBADA comes from novels, a genre Wikipedia barely contains, and M stays at half the score of GPT-2. Muon brings the largest jump, from 4.9 to 14.0.
- On BLiMP, M is 13 points below GPT-2, and most of the gap is in questions. On the 8 phenomena whose sentences are mostly questions (islands, wh-questions), M scores 44.7, below chance, against 75.1 for GPT-2 and 67.8 for Pythia. On the other 59 it scores 73.2, against 83.5 and 79.7. Only 0.17% of the sentences in the validation split end with a question mark.
- The repetition runs agree with their losses: BLiMP is 65.8 after 1 epoch, 66.5 after 4, 62.5 after 16 and 55.1 after 64.

```bash
uv run python -m wikilm.benchmarks --ckpt checkpoints/m-lr-2e-3/ckpt.pt
uv run python -m wikilm.benchmarks --hf EleutherAI/pythia-160m
uv run python -m wikilm.benchmarks --table experiments/benchmarks/*.json
```

Results of every model, including the repetition runs, and BLiMP by phenomenon are in [`experiments/benchmarks`](experiments/benchmarks).

## Setup

```bash
uv sync
bash scripts/prepare_data.sh
uv run pytest
```

Data preparation takes about an hour on a laptop and needs around 26 GB of disk.

## License

Code under MIT. Wikipedia content is under CC BY-SA 4.0.
