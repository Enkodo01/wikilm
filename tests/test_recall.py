import pytest
import torch
import torch.nn.functional as F

from wikilm.data.tokenizer import WikiTokenizer
from wikilm.model import GPT
from wikilm.recall import (
    RELATIONS,
    Fact,
    by_exposure,
    candidates,
    classify,
    count_cooccurrences,
    exposures,
    load_facts,
    rank_of,
    score_candidates,
    swap_partner,
    table,
)

FACTS = load_facts()


@pytest.fixture(scope="module")
def tok():
    return WikiTokenizer.from_file()


@pytest.fixture(scope="module")
def model():
    torch.manual_seed(0)
    return GPT.from_preset("xs", pos="rope", seq_len=64).eval()


def test_facts_are_well_formed():
    assert len(FACTS) >= 150
    assert {f.relation for f in FACTS} == set(RELATIONS)
    seen = set()
    for f in FACTS:
        assert (f.relation, f.subject) not in seen, f
        seen.add((f.relation, f.subject))
        assert f.prompt == RELATIONS[f.relation].format(f.subject)
        assert not f.prompt.endswith(" ") and f.answer == f.answer.strip()
    for rel, answers in candidates(FACTS).items():
        assert len(answers) >= 4, rel  # chance stays at 25% or below


def test_prompts_are_a_prefix_of_every_candidate(tok):
    # The score reads the answer tokens after the prompt, so the prompt must tokenize alone.
    cands = candidates(FACTS)
    for f in FACTS:
        context = tok.encode(f.prompt)
        for answer in cands[f.relation]:
            assert tok.encode(f"{f.prompt} {answer}")[: len(context)] == context


def test_score_is_the_log_probability_of_the_answer(model, tok):
    prompt, answers = "The capital of Japan is", ["Tokyo", "Buenos Aires", "Paris"]
    scores = score_candidates(model, tok, prompt, answers)
    for answer, score in zip(answers, scores, strict=True):
        ids = [tok.eos_id, *tok.encode(f"{prompt} {answer}")]
        n = len(tok.encode(f" {answer}"))
        logits, _ = model(torch.tensor([ids]))
        logp = F.log_softmax(logits[0].float(), dim=-1)
        manual = sum(logp[t - 1, ids[t]].item() for t in range(len(ids) - n, len(ids)))
        # Alone or padded in a batch, the answer gets the same score.
        assert score == pytest.approx(manual, abs=1e-4)


def test_rank_counts_ties_against_the_answer():
    assert rank_of([-1.0, -2.0, -3.0], 0) == 1
    assert rank_of([-1.0, -2.0, -3.0], 2) == 3
    assert rank_of([-1.0, -1.0], 1) == 2


def test_swap_partner_has_another_subject_and_answer():
    for i, f in enumerate(FACTS):
        other = swap_partner(FACTS, i)
        assert other.relation == f.relation
        assert other.subject != f.subject and other.answer != f.answer


@pytest.mark.parametrize(
    "completion, kind",
    [
        (" Tokyo, the largest city", "exact"),
        (" tokyo.", "exact"),
        (" the Japanese capital Tokyo", "later"),  # the case the probe must not miss
        (" Tokyoite", "other"),  # a prefix of a longer word is not the answer
        (" Osaka, Japan", "other_answer"),
        (" a city in the east of the country", "other"),
    ],
)
def test_classify_completions(completion, kind):
    assert classify(completion, "Tokyo", ["Tokyo", "Osaka", "Paris"]) == kind


def test_count_cooccurrences():
    facts = [
        Fact("capital", "Japan", "Tokyo"),
        Fact("currency", "South Korea", "won", answer_key="South Korean won"),
    ]
    docs = [
        (10, "Tokyo is the capital of Japan."),
        (20, "Japanese food is popular in Tokyo."),  # "Japanese" is not "Japan"
        (30, "Japan has many islands."),
        (40, "The South Korean won is the currency of South Korea."),
        (55, "South Korea won the match in Tokyo, Japan."),  # "won" alone does not count
    ]
    res = count_cooccurrences(docs, facts, every=20)
    assert res["marks"] == [20, 40, 60]
    assert res["pair"] == [[1, 1, 2], [0, 1, 1]]
    assert res["subject"] == [[1, 2, 3], [0, 1, 2]]

    res["total_tokens"] = 60
    assert exposures(res, 40, 60) == [1, 1]
    assert exposures(res, 130, 60) == [2 * 2 + 0, 2 * 1 + 0]  # two epochs and 10 tokens
    assert exposures(res, 100, 40) == [2 * 1 + 1, 2 * 1 + 0]  # epochs over the first 40 tokens

    probe = {
        "model": "m",
        "seen_tokens": 130,  # 4 and 2 exposures
        "summary": {"all": {"accuracy": 0.5, "control_accuracy": 0.0}},
        "facts": [{"rank": 1}, {"rank": 2}],
    }
    bins = by_exposure(probe, res, bins=(0, 3))
    assert bins == [
        {"from": 0, "to": 3, "facts": 1, "accuracy": 0.0},
        {"from": 3, "to": None, "facts": 1, "accuracy": 1.0},
    ]
    row = table([probe], res)[0]
    assert row["epochs"] == round(130 / 60, 3) and row["n_0-10"] == 2 and row["acc_10-100"] is None
    # Binned by the documents of one epoch: 2 and 1, whatever the model has read.
    assert [b["facts"] for b in by_exposure(probe, res, bins=(0, 2), distinct=True)] == [1, 1]
    assert table([probe], res, distinct=True)[0]["epochs"] == row["epochs"]
