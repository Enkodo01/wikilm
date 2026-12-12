"""Gradio demo of wikilm-100m: text completion, and the fact recall probe of wikilm.recall.
It loads the model from the Hugging Face Hub, or from MODEL_ID.

    uv run --with gradio==6.32.0 python demo/app.py
"""

import json
import os
from pathlib import Path
from threading import Thread

import gradio as gr
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, TextIteratorStreamer

MODEL_ID = os.environ.get("MODEL_ID", "Enkodo01/wikilm-100m")
FACTS = json.loads(Path(__file__).with_name("facts.json").read_text())

torch.set_num_threads(os.cpu_count() or 1)
tok = AutoTokenizer.from_pretrained(MODEL_ID)
model = AutoModelForCausalLM.from_pretrained(MODEL_ID).eval()


def complete(prompt: str, temperature: float, top_p: float, max_tokens: int, seed: int):
    if not prompt.strip():
        yield ""
        return
    inputs = tok(prompt, return_tensors="pt")
    streamer = TextIteratorStreamer(tok, skip_prompt=True, skip_special_tokens=True)

    def run():
        torch.manual_seed(int(seed))
        model.generate(
            **inputs,
            streamer=streamer,
            do_sample=True,
            temperature=temperature,
            top_p=top_p,
            max_new_tokens=int(max_tokens),
        )

    Thread(target=run).start()
    text = prompt
    for piece in streamer:
        text += piece
        yield text


@torch.no_grad()
def score(prompt: str, answers: list[str]) -> list[float]:
    """Summed log-probability of " answer" after the prompt, as in wikilm.recall."""
    context = tok(prompt)["input_ids"]
    seqs = [tok(f"{prompt} {a}")["input_ids"] for a in answers]
    width = max(len(s) for s in seqs)
    x = torch.full((len(seqs), width), tok.pad_token_id)
    for row, s in enumerate(seqs):
        x[row, : len(s)] = torch.tensor(s)  # padded at the end, which causal attention ignores
    logp = model(x).logits.float().log_softmax(-1)
    scores = []
    for row, s in enumerate(seqs):
        t = torch.arange(len(context), len(s))
        scores.append(logp[row, t - 1, torch.tensor(s)[t]].sum().item())
    return scores


def candidates(relation: str) -> list[str]:
    return list(dict.fromkeys(f["answer"] for f in FACTS if f["relation"] == relation))


def pick(label: str):
    fact = next(f for f in FACTS if label_of(f) == label)
    return fact["prompt"], ", ".join(candidates(fact["relation"]))


def label_of(fact: dict) -> str:
    return f"{fact['prompt']} … {fact['answer']}"


def rank(prompt: str, answers_text: str, label: str):
    answers = list(dict.fromkeys(a.strip() for a in answers_text.split(",") if a.strip()))
    if not prompt.strip() or len(answers) < 2:
        return {}, "Give a prompt and at least two answers separated by commas."
    scores = torch.tensor(score(prompt.strip(), answers))
    probs = scores.softmax(0).tolist()
    ranking = dict(sorted(zip(answers, probs, strict=True), key=lambda p: -p[1]))
    fact = next((f for f in FACTS if label_of(f) == label), None)
    if fact is None or fact["prompt"] != prompt.strip() or fact["answer"] not in answers:
        return ranking, f"Ranked {len(answers)} answers."
    position = list(ranking).index(fact["answer"]) + 1
    verdict = "recalled" if position == 1 else "not recalled"
    return ranking, (
        f"The right answer, **{fact['answer']}**, is ranked {position} of {len(answers)}: "
        f"{verdict}. Subject and answer appear together in {fact['documents']:,} articles "
        "of the training text."
    )


INTRO = """# wikilm-100m

A 100.7M parameter model trained from scratch on English Wikipedia only, for 2.5 epochs.
It is a base model: it continues text in the style of Wikipedia, and its facts are often
invented. [Model](https://huggingface.co/Enkodo01/wikilm-100m) ·
[Code and experiments](https://github.com/Enkodo01/wikilm).
"""

RECALL = """The model ranks every answer of a relation by its probability after the prompt.
This is how the README measures fact recall: 73% of the 169 facts come first, against 58%
for GPT-2 124M. Pick a fact, or write your own prompt and answers."""

with gr.Blocks(title="wikilm-100m") as demo:
    gr.Markdown(INTRO)
    with gr.Tab("Complete"):
        with gr.Row():
            with gr.Column():
                prompt = gr.Textbox(label="Start of the text", value="The Eiffel Tower", lines=3)
                with gr.Accordion("Sampling", open=False):
                    temperature = gr.Slider(0.1, 1.5, value=0.8, step=0.05, label="Temperature")
                    top_p = gr.Slider(0.1, 1.0, value=0.95, step=0.01, label="Top-p")
                    max_tokens = gr.Slider(10, 300, value=120, step=10, label="New tokens")
                    seed = gr.Number(value=0, precision=0, label="Seed")
                go = gr.Button("Complete", variant="primary")
                gr.Examples(
                    [
                        ["Albert Einstein was born in"],
                        ["The French Revolution"],
                        ["Photosynthesis is"],
                        ["The 2018 FIFA World Cup"],
                    ],
                    inputs=prompt,
                )
            output = gr.Textbox(label="Text", lines=14)
        args = [prompt, temperature, top_p, max_tokens, seed]
        go.click(complete, args, output)
        prompt.submit(complete, args, output)
    with gr.Tab("Fact recall"):
        gr.Markdown(RECALL)
        with gr.Row():
            with gr.Column():
                fact = gr.Dropdown(
                    [label_of(f) for f in FACTS], value=label_of(FACTS[0]), label="Fact"
                )
                fact_prompt = gr.Textbox(label="Prompt", value=FACTS[0]["prompt"])
                answers = gr.Textbox(
                    label="Answers, separated by commas",
                    value=", ".join(candidates(FACTS[0]["relation"])),
                    lines=4,
                )
                rank_button = gr.Button("Rank the answers", variant="primary")
            with gr.Column():
                verdict = gr.Markdown()
                ranking = gr.Label(num_top_classes=10, label="Probability among the answers")
        fact.change(pick, fact, [fact_prompt, answers])
        rank_button.click(rank, [fact_prompt, answers, fact], [ranking, verdict])

if __name__ == "__main__":
    demo.launch()
