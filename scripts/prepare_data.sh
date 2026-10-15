#!/usr/bin/env bash
# Full data pipeline: download, clean, train tokenizer, tokenize, stats.
set -euo pipefail

uv run python -m wikilm.data.download
uv run python -m wikilm.data.clean
uv run python -m wikilm.data.tokenizer
uv run python -m wikilm.data.shard
uv run python -m wikilm.data.stats
