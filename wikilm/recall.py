"""How many simple facts a model recalls, and how often it saw each one.

Each fact is a prompt to complete, like "The capital of Japan is" -> " Tokyo". The model
ranks the answers of every fact of the same relation by their log-probability after the
prompt, so a small model is not penalized for opening with "the" or an adjective. As a
control, the same ranking is done with the subject swapped for another one of the same
relation: a model that puts "Tokyo" first whatever the country knows a prior, not a fact.
Greedy completions are kept too, and wrong ones are sorted by kind of error.

    uv run python -m wikilm.recall --ckpt checkpoints/s-1b/ckpt.pt
    uv run python -m wikilm.recall --gpt2
    uv run python -m wikilm.recall --count   # co-occurrences in the train split, once
    uv run python -m wikilm.recall --table checkpoints/m-*/recall.json   # by exposures
"""

import argparse
import json
import re
from collections.abc import Iterable, Iterator
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

from wikilm.data import DATA_DIR
from wikilm.data.tokenizer import WikiTokenizer
from wikilm.generate import generate
from wikilm.model import GPT
from wikilm.utils import get_device

FACTS_PATH = Path(__file__).with_name("facts.jsonl")
OUT_DIR = Path("experiments/recall")
# 25 steps of the usual batch, so training budgets fall on a mark, down to the 13M tokens
# of the shortest run in scripts/repetition.sh.
COUNT_EVERY = 25 * 2**19
EXPOSURE_BINS = (0, 10, 100, 1000, 10000)  # documents with both subject and answer

RELATIONS = {
    "capital": "The capital of {} is",
    "continent": "{} is a country in",
    "language": "The official language of {} is",
    "city_country": "The city of {} is located in the country of",
    "landmark_country": "{} is located in the country of",
    "river": "The river that flows through {} is the",
    "currency": "The currency of {} is the",
    "birthplace": "{} was born in the city of",
    "occupation": "{} worked as a",
    "instrument": "{} is famous for playing the",
    "author": "{} was written by",
}


@dataclass(frozen=True)
class Fact:
    relation: str
    subject: str
    answer: str
    subject_key: str | None = None  # how the subject is searched in the training text
    answer_key: str | None = None  # same for the answer, when the answer alone is ambiguous

    @property
    def prompt(self) -> str:
        return RELATIONS[self.relation].format(self.subject)

    @property
    def keys(self) -> tuple[str, str]:
        return self.subject_key or self.subject, self.answer_key or self.answer


def load_facts(path: Path = FACTS_PATH) -> list[Fact]:
    with open(path) as f:
        return [Fact(**json.loads(line)) for line in f if line.strip()]


def candidates(facts: list[Fact]) -> dict[str, list[str]]:
    """The distinct answers of each relation, which every prompt of it is scored against."""
    out: dict[str, list[str]] = {}
    for fact in facts:
        if fact.answer not in out.setdefault(fact.relation, []):
            out[fact.relation].append(fact.answer)
    return out


def swap_partner(facts: list[Fact], i: int) -> Fact:
    """The next fact of the same relation with another answer, wrapping around."""
    same = [f for f in facts if f.relation == facts[i].relation]
    start = same.index(facts[i])
    for k in range(1, len(same)):
        other = same[(start + k) % len(same)]
        if other.answer != facts[i].answer:
            return other
    raise ValueError(f"relation {facts[i].relation} has a single answer")


@torch.no_grad()
def score_candidates(
    model: GPT, tok: WikiTokenizer, prompt: str, answers: list[str]
) -> list[float]:
    """Summed log-probability of " answer" after the prompt, for each answer.
    The prompt starts after an end of document token, like the start of an article."""
    model.eval()
    device = model.tok_emb.weight.device
    context = [tok.eos_id, *tok.encode(prompt)]
    seqs = []
    for answer in answers:
        full = [tok.eos_id, *tok.encode(f"{prompt} {answer}")]
        # The tokenizers split before a space, so the prompt never merges with the answer.
        assert full[: len(context)] == context, f"{prompt!r} + {answer!r} changes the prompt"
        seqs.append(full)
    width = max(len(s) for s in seqs)
    x = torch.zeros(len(seqs), width, dtype=torch.long)
    for row, s in enumerate(seqs):
        x[row, : len(s)] = torch.tensor(s)  # padded at the end, which causal attention ignores
    logits, _ = model(x.to(device))
    logp = F.log_softmax(logits.float(), dim=-1).cpu()
    scores = []
    for row, s in enumerate(seqs):
        t = torch.arange(len(context), len(s))
        scores.append(logp[row, t - 1, torch.tensor(s)[t]].sum().item())
    return scores


def starts_with(text: str, word: str) -> bool:
    text, word = text.casefold(), word.casefold()
    return text.startswith(word) and (len(text) == len(word) or not text[len(word)].isalnum())


def classify(generated: str, answer: str, others: list[str], within: int = 5) -> str:
    """exact: the completion starts with the answer.
    later: the answer comes within the first few words, after an adjective or "the".
    other_answer: it starts with the answer of another fact of the relation.
    other: anything else."""
    text = generated.strip()
    if starts_with(text, answer):
        return "exact"
    head = " ".join(text.split()[:within])
    if re.search(rf"(?<!\w){re.escape(answer)}(?!\w)", head, re.IGNORECASE):
        return "later"
    if any(starts_with(text, o) for o in others if o != answer):
        return "other_answer"
    return "other"


def rank_of(scores: list[float], index: int) -> int:
    """1 for the best score. Ties count against the answer."""
    return 1 + sum(s >= scores[index] for j, s in enumerate(scores) if j != index)


def probe(model: GPT, tok: WikiTokenizer, facts: list[Fact], max_new_tokens: int = 8) -> dict:
    cands = candidates(facts)
    rows = []
    for i, fact in enumerate(tqdm(facts, desc="facts", leave=False)):
        answers = cands[fact.relation]
        target = answers.index(fact.answer)
        scores = score_candidates(model, tok, fact.prompt, answers)
        swapped = swap_partner(facts, i)
        control = score_candidates(model, tok, swapped.prompt, answers)
        ids = [tok.eos_id, *tok.encode(fact.prompt)]
        new = generate(model, ids, max_new_tokens, temperature=0, eos_id=tok.eos_id)[0]
        completion = tok.decode(new)
        rows.append(
            {
                **asdict(fact),
                "prompt": fact.prompt,
                "rank": rank_of(scores, target),
                "candidates": len(answers),
                "logp": scores[target],
                "best": answers[max(range(len(answers)), key=scores.__getitem__)],
                "control_subject": swapped.subject,
                "control_rank": rank_of(control, target),
                "completion": completion,
                "kind": classify(completion, fact.answer, answers),
            }
        )
    return {"summary": summarize(rows), "facts": rows}


def summarize(rows: list[dict]) -> dict:
    def stats(rs: list[dict]) -> dict:
        n = len(rs)
        kinds = ("exact", "later", "other_answer", "other")
        return {
            "facts": n,
            "accuracy": sum(r["rank"] == 1 for r in rs) / n,
            "chance": sum(1 / r["candidates"] for r in rs) / n,
            "control_accuracy": sum(r["control_rank"] == 1 for r in rs) / n,
            "mrr": sum(1 / r["rank"] for r in rs) / n,
            "completion": {k: sum(r["kind"] == k for r in rs) / n for k in kinds},
        }

    relations = sorted({r["relation"] for r in rows})
    return {
        "all": stats(rows),
        **{rel: stats([r for r in rows if r["relation"] == rel]) for rel in relations},
    }


def train_documents(split_dir: Path, batch_docs: int = 2000) -> Iterator[tuple[int, str]]:
    """(token position where the document ends, its text), in the order training reads them."""
    from wikilm.data.loader import TokenShards

    tok = WikiTokenizer.from_file()
    data = TokenShards(split_dir)
    lengths = np.load(split_dir / "doc_lengths.npy")
    ends = np.cumsum(lengths)
    for lo in range(0, len(lengths), batch_docs):
        hi = min(lo + batch_docs, len(lengths))
        start = int(ends[lo] - lengths[lo])
        block = data.read(start, int(ends[hi - 1]) - start)
        cuts = ends[lo:hi] - start
        docs = np.split(block, cuts[:-1])
        texts = tok.tok.decode_batch([d[:-1].tolist() for d in docs], skip_special_tokens=False)
        yield from zip(ends[lo:hi].tolist(), texts, strict=True)


def count_cooccurrences(docs: Iterable[tuple[int, str]], facts: list[Fact], every: int) -> dict:
    """For each fact, how many documents mention both its subject and its answer, counted
    cumulatively at every `every` tokens. A document counts at the position where it ends."""
    keys = sorted({k for f in facts for k in f.keys}, key=len, reverse=True)
    # Whole words only ("Japan" does not match "Japanese"). The lookahead finds overlapping
    # matches, so "Victor Hugo" and "Hugo" would both be seen.
    pattern = re.compile(r"(?=(?<!\w)(" + "|".join(map(re.escape, keys)) + r")(?!\w))")
    by_subject: dict[str, list[tuple[int, str]]] = {}
    for i, fact in enumerate(facts):
        s, a = fact.keys
        by_subject.setdefault(s, []).append((i, a))
    pair = np.zeros(len(facts), dtype=np.int64)
    subject = np.zeros(len(facts), dtype=np.int64)
    marks, pair_at, subject_at = [], [], []
    next_mark = every
    for end, text in docs:
        while end > next_mark:
            marks.append(next_mark)
            pair_at.append(pair.copy())
            subject_at.append(subject.copy())
            next_mark += every
        found = set(pattern.findall(text))
        if not found:
            continue
        for s in found & by_subject.keys():
            for i, a in by_subject[s]:
                subject[i] += 1
                pair[i] += a in found
    marks.append(next_mark)  # the last, partial interval
    pair_at.append(pair.copy())
    subject_at.append(subject.copy())
    return {
        "every": every,
        "marks": marks,
        "pair": np.stack(pair_at, axis=1).tolist(),  # facts x marks
        "subject": np.stack(subject_at, axis=1).tolist(),
    }


def exposures(counts: dict, seen_tokens: int, epoch_tokens: int) -> list[int]:
    """Documents with both subject and answer read by a model trained on seen_tokens tokens,
    in epochs over the first epoch_tokens tokens of the split. Partial intervals are rounded
    down, so epoch_tokens should fall on a mark when it is shorter than the split."""
    pair = np.array(counts["pair"])

    def read(n: int) -> np.ndarray:
        idx = int(np.searchsorted(counts["marks"], n, side="right")) - 1
        return pair[:, idx] if idx >= 0 else np.zeros(len(pair), dtype=np.int64)

    epochs, rest = divmod(seen_tokens, epoch_tokens)
    per_epoch = pair[:, -1] if epoch_tokens >= counts["total_tokens"] else read(epoch_tokens)
    return (epochs * per_epoch + read(rest)).tolist()


def by_exposure(
    result: dict, counts: dict, bins: tuple[int, ...] = EXPOSURE_BINS, distinct: bool = False
) -> list[dict]:
    """Accuracy of a probe result on the facts read a given number of times, counting every
    epoch. One entry per bin, from its lower bound to the next one, the last one open-ended.
    With distinct, a fact is binned by the documents that contain it in one epoch, whatever
    the model has read so far, so that models trained for different epochs share the bins."""
    epoch = result.get("epoch_tokens") or counts["total_tokens"]
    seen = exposures(counts, epoch if distinct else result["seen_tokens"], epoch)
    facts = result["facts"]
    if len(seen) != len(facts):
        raise ValueError("the counts were made for another list of facts")
    out = []
    for lo, hi in zip(bins, [*bins[1:], None], strict=True):
        rows = [f for f, n in zip(facts, seen, strict=True) if n >= lo and (hi is None or n < hi)]
        acc = sum(r["rank"] == 1 for r in rows) / len(rows) if rows else None
        out.append({"from": lo, "to": hi, "facts": len(rows), "accuracy": acc})
    return out


def table(results: list[dict], counts: dict, distinct: bool = False) -> list[dict]:
    """One row per probe result: tokens and epochs seen, accuracy overall and by exposures."""
    rows = []
    for res in results:
        s = res["summary"]["all"]
        seen = res["seen_tokens"]
        row = {
            "model": res["model"],
            "seen_tokens": seen,
            "epochs": round(seen / (res.get("epoch_tokens") or counts["total_tokens"]), 3)
            if seen
            else None,
            "accuracy": round(s["accuracy"], 4),
            "control": round(s["control_accuracy"], 4),
        }
        for b in by_exposure(res, counts, distinct=distinct) if seen else []:
            label = f"{b['from']}-{b['to']}" if b["to"] else f"{b['from']}+"
            row[f"acc_{label}"] = None if b["accuracy"] is None else round(b["accuracy"], 4)
            row[f"n_{label}"] = b["facts"]
        rows.append(row)
    return rows


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    what = parser.add_mutually_exclusive_group(required=True)
    what.add_argument("--ckpt", help="checkpoint to probe")
    what.add_argument("--gpt2", action="store_true", help="probe OpenAI's GPT-2 124M")
    what.add_argument("--count", action="store_true", help="count co-occurrences in train")
    what.add_argument("--table", nargs="+", help="probe results to tabulate by exposures")
    parser.add_argument(
        "--distinct",
        action="store_true",
        help="with --table, bin facts by the documents of one epoch, not by those read",
    )
    parser.add_argument("--data-dir", default=str(DATA_DIR / "tokens"))
    parser.add_argument("--out", help="output json, by default in experiments/recall")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    facts = load_facts()

    if args.table:
        import csv
        import sys

        counts = json.loads((OUT_DIR / "counts.json").read_text())
        rows = table([json.loads(Path(p).read_text()) for p in args.table], counts, args.distinct)
        fields = list(dict.fromkeys(k for row in rows for k in row))
        with open(args.out, "w", newline="") if args.out else sys.stdout as f:
            writer = csv.DictWriter(f, fields, lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        return

    if args.count:
        split = Path(args.data_dir) / "train"
        meta = json.loads((split / "meta.json").read_text())
        total = sum(s["tokens"] for s in meta["shards"])
        docs = tqdm(train_documents(split), total=len(np.load(split / "doc_lengths.npy")))
        res = {"total_tokens": total, **count_cooccurrences(docs, facts, COUNT_EVERY)}
        out = Path(args.out or OUT_DIR / "counts.json")
    else:
        device = get_device(args.device)
        if args.gpt2:
            from wikilm.model.hf import load_gpt2, load_gpt2_tokenizer

            model, tok, name, seen = load_gpt2().to(device), load_gpt2_tokenizer(), "gpt2", None
            epoch = None
        else:
            ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=True)
            model, tok = GPT.from_checkpoint(args.ckpt, device), WikiTokenizer.from_file()
            name = Path(args.ckpt).parent.name
            train_cfg = ckpt.get("train_config", {})
            seen = ckpt["step"] * train_cfg["total_batch"] if "step" in ckpt else None
            epoch = train_cfg.get("train_tokens")  # None for the whole split
        res = {
            "model": name,
            "seen_tokens": seen,
            "epoch_tokens": epoch,
            **probe(model, tok, facts),
        }
        out = Path(args.out or OUT_DIR / f"{name}.json")
        s = res["summary"]["all"]
        print(
            f"{name}: accuracy {s['accuracy']:.3f} (chance {s['chance']:.3f}, "
            f"control {s['control_accuracy']:.3f}), mrr {s['mrr']:.3f}, "
            f"completions exact {s['completion']['exact']:.3f} later {s['completion']['later']:.3f}"
        )
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1, ensure_ascii=False) + "\n")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
