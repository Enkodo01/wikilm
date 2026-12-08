"""Zero-shot accuracy on public benchmarks.

Every task is a set of items: a context and a few possible continuations, one of them
right. The model scores each continuation by its log-probability after the context and
picks the best one, as in EleutherAI's lm-evaluation-harness, whose prompts are kept here
so the numbers of GPT-2 and Pythia can be checked against published ones.

    lambada     the last word of a passage from a novel; right if greedy decoding writes it
    hellaswag   the most plausible end of a video caption or a WikiHow step, out of 4
    arc_easy    grade-school science questions, 4 answers
    piqa        the better of 2 solutions to a physical goal
    blimp       67 x 1000 pairs of sentences, the grammatical one should be more likely

acc_norm divides each log-probability by the length of the continuation in characters,
which removes the advantage of short answers.

    uv run python -m wikilm.benchmarks --ckpt checkpoints/m-lr-2e-3/ckpt.pt
    uv run python -m wikilm.benchmarks --hf gpt2
    uv run python -m wikilm.benchmarks --hf EleutherAI/pythia-160m
    uv run python -m wikilm.benchmarks --table experiments/benchmarks/*.json
    uv run python -m wikilm.benchmarks --table experiments/benchmarks/*.json --blimp
"""

import argparse
import json
import math
import re
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import torch
from tqdm import tqdm

from wikilm.data.tokenizer import WikiTokenizer
from wikilm.utils import get_device

OUT_DIR = Path("experiments/benchmarks")
# Dataset files on the Hugging Face Hub, pinned to a revision.
SOURCES = {
    "lambada": (
        "EleutherAI/lambada_openai",
        "fbb69b0a7114b27e902939b0e515db7b8be5737d",
        ["default/test/0000.parquet"],
    ),
    "hellaswag": (
        "Rowan/hellaswag",
        "218ec52e09a7e7462a5400043bb9a69a41d06b76",
        ["data/validation-00000-of-00001.parquet"],
    ),
    "arc_easy": (
        "allenai/ai2_arc",
        "210d026faf9955653af8916fad021475a3f00453",
        ["ARC-Easy/test-00000-of-00001.parquet"],
    ),
    "piqa": (
        "ybisk/piqa",
        "142c51238b3ca2bc61e9a075913871b8b600e8e1",
        ["plain_text/validation/0000.parquet"],
    ),
    "blimp": ("nyu-mll/blimp", "877fba0801ffb7cbd8c39c1ff314a46f053f6036", None),
}
TASKS = tuple(SOURCES)


@dataclass(frozen=True)
class Item:
    context: str
    choices: list[str]  # continuations, with their leading space
    label: int
    group: str = ""  # BLiMP phenomenon


def lambada_item(row: dict) -> Item:
    context, word = row["text"].rsplit(" ", 1)
    return Item(context, [f" {word}"], 0)


def hellaswag_clean(text: str) -> str:
    text = text.strip().replace(" [title]", ". ")
    text = re.sub(r"\[.*?\]", "", text)
    return text.replace("  ", " ")


def hellaswag_item(row: dict) -> Item:
    ctx = f"{row['ctx_a']} {row['ctx_b'].capitalize()}"
    context = hellaswag_clean(f"{row['activity_label']}: {ctx}")
    return Item(context, [f" {hellaswag_clean(e)}" for e in row["endings"]], int(row["label"]))


def arc_item(row: dict) -> Item:
    choices = row["choices"]
    label = choices["label"].index(row["answerKey"])
    return Item(f"Question: {row['question']}\nAnswer:", [f" {t}" for t in choices["text"]], label)


def piqa_item(row: dict) -> Item:
    return Item(
        f"Question: {row['goal']}\nAnswer:", [f" {row['sol1']}", f" {row['sol2']}"], row["label"]
    )


def blimp_item(row: dict) -> Item:
    # The whole sentence is the continuation of an empty context, the start of a document.
    return Item("", [row["sentence_good"], row["sentence_bad"]], 0, row["UID"])


BUILDERS = {
    "lambada": lambada_item,
    "hellaswag": hellaswag_item,
    "arc_easy": arc_item,
    "piqa": piqa_item,
    "blimp": blimp_item,
}


def load_rows(name: str) -> list[dict]:
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download, list_repo_files

    repo, revision, files = SOURCES[name]
    if files is None:
        all_files = list_repo_files(repo, repo_type="dataset", revision=revision)
        files = sorted(f for f in all_files if f.endswith(".parquet"))
    rows = []
    for f in files:
        path = hf_hub_download(repo, f, repo_type="dataset", revision=revision)
        rows += pq.read_table(path).to_pylist()
    return rows


def load_task(name: str) -> list[Item]:
    return [BUILDERS[name](row) for row in load_rows(name)]


LogitsFn = Callable[[torch.Tensor], torch.Tensor]


@torch.no_grad()
def score(
    logits_fn: LogitsFn,
    requests: list[tuple[list[int], list[int]]],
    max_len: int,
    device: torch.device,
    batch_tokens: int = 4096,
) -> list[tuple[float, bool]]:
    """For each (context, continuation) pair of token lists: the summed log-probability of
    the continuation, and whether greedy decoding would have written all of it.
    Too long sequences lose the start of their context. Requests are sorted by length so
    a batch wastes little padding, which goes at the end, where causal attention ignores it.
    Only one log-probability and one argmax per position leave the device, not the logits."""
    seqs, starts = [], []
    for ctx, cont in requests:
        assert cont, "empty continuation"
        seq = (ctx + cont)[-max_len - 1 :]  # inputs are seq[:-1], at most max_len tokens
        seqs.append(seq)
        starts.append(len(seq) - len(cont))
    order = sorted(range(len(seqs)), key=lambda i: -len(seqs[i]))
    out: list[tuple[float, bool]] = [(0.0, False)] * len(seqs)
    i = 0
    with tqdm(total=len(seqs), leave=False) as bar:
        while i < len(order):
            width = len(seqs[order[i]]) - 1
            batch = order[i : i + max(1, batch_tokens // width)]
            full = torch.zeros(len(batch), width + 1, dtype=torch.long)
            for row, j in enumerate(batch):
                full[row, : len(seqs[j])] = torch.tensor(seqs[j])
            full = full.to(device)
            logits = logits_fn(full[:, :-1]).float()
            target = full[:, 1:]
            logp = logits.gather(-1, target[..., None])[..., 0] - logits.logsumexp(dim=-1)
            hit = logits.argmax(dim=-1) == target
            logp, hit = logp.cpu(), hit.cpu()
            for row, j in enumerate(batch):
                t = slice(starts[j] - 1, len(seqs[j]) - 1)  # positions predicting the continuation
                out[j] = (logp[row, t].sum().item(), bool(hit[row, t].all()))
            i += len(batch)
            bar.update(len(batch))
    return out


def stderr(p: float, n: int) -> float:
    return math.sqrt(p * (1 - p) / n)


def run_task(
    name: str, items: list[Item], logits_fn: LogitsFn, tok: WikiTokenizer, max_len: int, device
) -> dict:
    """Every document, and so every context, starts after an end of document token."""
    requests, owner = [], []
    for k, item in enumerate(items):
        ctx = [tok.eos_id, *tok.encode(item.context)]
        for choice in item.choices:
            requests.append((ctx, tok.encode(choice)))
            owner.append(k)
    scores = score(logits_fn, requests, max_len, device)
    per_item: list[list[tuple[float, bool]]] = [[] for _ in items]
    for k, s in zip(owner, scores, strict=True):
        per_item[k].append(s)
    n = len(items)

    def argmax(xs: list[float]) -> int:
        return max(range(len(xs)), key=xs.__getitem__)

    if name == "lambada":
        # Perplexity per target word, as in the harness, not per token.
        acc = sum(s[0][1] for s in per_item) / n
        ppl = math.exp(-sum(s[0][0] for s in per_item) / n)
        return {"n": n, "acc": acc, "acc_stderr": stderr(acc, n), "ppl": ppl}
    correct = [
        argmax([lp for lp, _ in s]) == item.label for s, item in zip(per_item, items, strict=True)
    ]
    acc = sum(correct) / n
    result = {"n": n, "acc": acc, "acc_stderr": stderr(acc, n)}
    if name == "blimp":
        groups: dict[str, list[bool]] = {}
        for c, item in zip(correct, items, strict=True):
            groups.setdefault(item.group, []).append(c)
        result["by_phenomenon"] = {g: sum(v) / len(v) for g, v in sorted(groups.items())}
        return result
    norm = [
        argmax([lp / len(c) for (lp, _), c in zip(s, item.choices, strict=True)]) == item.label
        for s, item in zip(per_item, items, strict=True)
    ]
    acc_norm = sum(norm) / n
    result |= {
        "acc_norm": acc_norm,
        "acc_norm_stderr": stderr(acc_norm, n),
        "chance": sum(1 / len(item.choices) for item in items) / n,
    }
    return result


def load_model(args, device) -> tuple[str, LogitsFn, WikiTokenizer, int]:
    if args.hf:
        from tokenizers import Tokenizer
        from transformers import AutoModelForCausalLM

        hf = AutoModelForCausalLM.from_pretrained(args.hf).to(device).eval()
        tok = WikiTokenizer(Tokenizer.from_pretrained(args.hf), eos_token="<|endoftext|>")
        max_len = hf.config.max_position_embeddings
        return args.hf.split("/")[-1], lambda x: hf(x).logits, tok, max_len
    from wikilm.model import GPT

    model = GPT.from_checkpoint(args.ckpt, device).eval()
    name = args.name or Path(args.ckpt).parent.name
    return name, lambda x: model(x)[0], WikiTokenizer.from_file(), model.cfg.seq_len


def table(results: list[dict]) -> list[dict]:
    rows = []
    for res in results:
        row = {"model": res["model"]}
        for task, r in res["tasks"].items():
            row[task] = round(r["acc"], 4)
            if "acc_norm" in r:
                row[f"{task}_norm"] = round(r["acc_norm"], 4)
            if "ppl" in r:
                row[f"{task}_ppl"] = round(r["ppl"], 1)
        rows.append(row)
    return rows


def blimp_table(results: list[dict], rows: list[dict]) -> list[dict]:
    """One row per BLiMP phenomenon with its field and category, one column per model.
    rows are the BLiMP rows, which name the category of each phenomenon."""
    meta = {r["UID"]: (r["field"], r["linguistics_term"]) for r in rows}
    out = []
    for uid, (field, term) in sorted(meta.items(), key=lambda kv: (kv[1], kv[0])):
        row = {"field": field, "category": term, "phenomenon": uid}
        for res in results:
            row[res["model"]] = round(res["tasks"]["blimp"]["by_phenomenon"][uid], 3)
        out.append(row)
    return out


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    what = parser.add_mutually_exclusive_group(required=True)
    what.add_argument("--ckpt", help="checkpoint written by wikilm.train")
    what.add_argument("--hf", help="a causal language model on the Hugging Face Hub")
    what.add_argument("--table", nargs="+", help="results to put in one csv table")
    parser.add_argument("--blimp", action="store_true", help="with --table, BLiMP by phenomenon")
    parser.add_argument("--name", help="name of the model in the results")
    parser.add_argument("--tasks", nargs="+", choices=TASKS, default=list(TASKS))
    parser.add_argument("--limit", type=int, help="first items of each task only, for a test")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--out", help="output json, by default in experiments/benchmarks")
    args = parser.parse_args()

    if args.table:
        import csv
        import sys

        results = [json.loads(Path(p).read_text()) for p in args.table]
        rows = blimp_table(results, load_rows("blimp")) if args.blimp else table(results)
        fields = list(dict.fromkeys(k for row in rows for k in row))
        with open(args.out, "w", newline="") if args.out else sys.stdout as f:
            writer = csv.DictWriter(f, fields, lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        return

    device = get_device(args.device)
    name, logits_fn, tok, max_len = load_model(args, device)
    res = {"model": name, "source": args.hf or args.ckpt, "tasks": {}}
    for task in args.tasks:
        items = load_task(task)[: args.limit]
        start = time.perf_counter()
        r = run_task(task, items, logits_fn, tok, max_len, device)
        res["tasks"][task] = r
        extra = f" norm {r['acc_norm']:.4f}" if "acc_norm" in r else ""
        extra += f" ppl {r['ppl']:.1f}" if "ppl" in r else ""
        print(
            f"{name} {task}: acc {r['acc']:.4f} +- {r['acc_stderr']:.4f}{extra} "
            f"({len(items)} items, {time.perf_counter() - start:.0f} s)"
        )
    out = Path(args.out or OUT_DIR / f"{name}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1) + "\n")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
