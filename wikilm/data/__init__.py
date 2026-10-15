import os
from pathlib import Path

DATA_DIR = Path(os.environ.get("WIKILM_DATA", "data"))
TOKENIZER_PATH = Path(__file__).resolve().parents[2] / "tokenizer" / "wikilm-32k.json"
