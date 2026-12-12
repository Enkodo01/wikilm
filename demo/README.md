# Demo

A local web page for [wikilm-100m](https://huggingface.co/Enkodo01/wikilm-100m), with two tabs:

- **Complete**: the model continues a text, with the sampling settings of `wikilm.generate`.
- **Fact recall**: for a prompt such as "The capital of Japan is", the model ranks the answers of every fact of the same relation, as in `wikilm.recall`, and the page shows in how many articles of the training text the fact appears.

```bash
uv run --with gradio==6.32.0 python demo/app.py
```

or `pip install -r demo/requirements.txt && python demo/app.py`. The model is downloaded from the Hub; `MODEL_ID` can point to a directory written by `wikilm.export` instead. `facts.json` is written by `build_facts.py` from the recall facts and their counts in the train split.
