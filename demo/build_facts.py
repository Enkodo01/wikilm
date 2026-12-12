"""Write facts.json for the demo: the recall facts with the number of train documents that
contain each one, so that the Space needs neither this package nor the training data.

    uv run python demo/build_facts.py
"""

import json
from pathlib import Path

from wikilm.recall import FACTS_PATH, OUT_DIR, load_facts

facts = load_facts(FACTS_PATH)
counts = json.loads((OUT_DIR / "counts.json").read_text())
assert len(counts["pair"]) == len(facts), "the counts were made for another list of facts"
rows = [
    {
        "relation": f.relation,
        "prompt": f.prompt,
        "answer": f.answer,
        "documents": pair[-1],  # over the whole train split, one epoch
    }
    for f, pair in zip(facts, counts["pair"], strict=True)
]
out = Path(__file__).with_name("facts.json")
out.write_text(json.dumps(rows, indent=1, ensure_ascii=False) + "\n")
print(f"wrote {len(rows)} facts to {out}")
