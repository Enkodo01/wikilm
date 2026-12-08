import math

import pytest
import torch
import torch.nn.functional as F

from wikilm.benchmarks import (
    Item,
    arc_item,
    blimp_table,
    hellaswag_item,
    lambada_item,
    piqa_item,
    run_task,
    score,
    table,
)
from wikilm.data.tokenizer import WikiTokenizer
from wikilm.model import GPT


@pytest.fixture(scope="module")
def tok():
    return WikiTokenizer.from_file()


@pytest.fixture(scope="module")
def model():
    torch.manual_seed(0)
    return GPT.from_preset("xs", pos="rope", seq_len=64).eval()


def logits_fn(model):
    return lambda x: model(x)[0]


def test_lambada_keeps_the_last_word_as_continuation():
    item = lambada_item({"text": "He opened the door and saw\n\nhis brother"})
    assert item.context == "He opened the door and saw\n\nhis"
    assert item.choices == [" brother"] and item.label == 0


def test_hellaswag_prompt_follows_the_harness():
    row = {
        "activity_label": "Making tea",
        "ctx_a": "A woman boils water.",
        "ctx_b": "she",
        "endings": ["pours it [title] in a cup.", "eats it."],
        "label": "1",
    }
    item = hellaswag_item(row)
    assert item.context == "Making tea: A woman boils water. She"
    assert item.choices == [" pours it. in a cup.", " eats it."]
    assert item.label == 1


def test_arc_and_piqa_items():
    arc = arc_item(
        {
            "question": "What melts ice?",
            "choices": {"text": ["Heat", "Cold", "Dark"], "label": ["1", "2", "3"]},
            "answerKey": "1",
        }
    )
    assert arc.context == "Question: What melts ice?\nAnswer:"
    assert arc.choices == [" Heat", " Cold", " Dark"] and arc.label == 0
    piqa = piqa_item({"goal": "Open a jar", "sol1": "Twist it.", "sol2": "Eat it.", "label": 1})
    assert piqa.choices == [" Twist it.", " Eat it."] and piqa.label == 1


def test_score_matches_a_direct_computation(model, tok):
    ctx = [tok.eos_id, *tok.encode("The capital of Japan is")]
    cont = tok.encode(" Tokyo, a large city")
    (lp, greedy), _ = score(logits_fn(model), [(ctx, cont), (ctx, cont[:1])], 64, "cpu")
    seq = torch.tensor([ctx + cont])
    logp = F.log_softmax(model(seq[:, :-1])[0], dim=-1)[0]
    positions = range(len(ctx) - 1, len(ctx) + len(cont) - 1)
    expected = sum(logp[p, seq[0, p + 1]].item() for p in positions)
    assert lp == pytest.approx(expected, abs=1e-4)
    argmax = [logp[p].argmax().item() for p in positions]
    assert greedy == (argmax == cont)


def test_score_does_not_depend_on_the_batch(model, tok):
    ctx = [tok.eos_id, *tok.encode("A short prompt")]
    requests = [(ctx, tok.encode(" with an answer"))]
    alone = score(logits_fn(model), requests, 64, "cpu")
    # Longer requests in the same batch add padding to the short one.
    others = [(ctx + tok.encode(" and much more text") * k, tok.encode(" end")) for k in (1, 3)]
    mixed = score(logits_fn(model), others + requests, 64, "cpu", batch_tokens=10**6)
    assert mixed[-1][0] == pytest.approx(alone[0][0], abs=1e-4)


def test_score_cuts_the_start_of_long_contexts(model, tok):
    cont = tok.encode(" end")
    ctx = list(range(100, 200))
    kept = ctx[-(64 + 1 - len(cont)) :]  # 64 inputs, the last continuation token is not one
    (lp, _), (lp_cut, _) = score(logits_fn(model), [(ctx, cont), (kept, cont)], 64, "cpu")
    assert lp == pytest.approx(lp_cut, abs=1e-4)


def test_run_task_metrics(model, tok):
    items = [
        Item("The capital of Japan is", [" Tokyo", " Paris", " a big city"], 0),
        Item("Water boils at", [" 100 degrees", " noon"], 1),
    ]
    r = run_task("arc_easy", items, logits_fn(model), tok, 64, "cpu")
    assert r["n"] == 2 and r["acc"] in (0, 0.5, 1) and r["acc_norm"] in (0, 0.5, 1)
    assert r["chance"] == pytest.approx((1 / 3 + 1 / 2) / 2)
    assert r["acc_stderr"] == pytest.approx(math.sqrt(r["acc"] * (1 - r["acc"]) / 2))
    blimp = [Item("", ["The cat sleeps.", "The cat sleep."], 0, "agreement")] * 2
    r = run_task("blimp", blimp, logits_fn(model), tok, 64, "cpu")
    assert r["by_phenomenon"] == {"agreement": r["acc"]}
    r = run_task("lambada", [Item("He saw his", [" brother"], 0)], logits_fn(model), tok, 64, "cpu")
    assert r["ppl"] > 1 and r["acc"] in (0, 1)
    assert table([{"model": "xs", "tasks": {"lambada": r}}])[0]["model"] == "xs"


def test_blimp_table_groups_phenomena_by_category():
    res = {"model": "xs", "tasks": {"blimp": {"by_phenomenon": {"a": 0.5, "b": 0.75}}}}
    rows = [
        {"UID": "b", "field": "syntax", "linguistics_term": "agreement"},
        {"UID": "a", "field": "syntax", "linguistics_term": "island"},
        {"UID": "a", "field": "syntax", "linguistics_term": "island"},
    ]
    assert blimp_table([res], rows) == [
        {"field": "syntax", "category": "agreement", "phenomenon": "b", "xs": 0.75},
        {"field": "syntax", "category": "island", "phenomenon": "a", "xs": 0.5},
    ]
