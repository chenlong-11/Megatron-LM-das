#!/usr/bin/env python3
"""Convert JSONL text to Megatron indexed tokens with the official GLM-4 tokenizer."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from transformers import AutoTokenizer
from megatron.core.datasets.indexed_dataset import IndexedDatasetBuilder


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input", required=True, help="UTF-8 JSONL; each row has a text field")
    p.add_argument("--output-prefix", required=True)
    p.add_argument("--tokenizer", required=True, help="Directory with official tokenizer-only files")
    p.add_argument("--text-key", default="text")
    a = p.parse_args()
    tokenizer = AutoTokenizer.from_pretrained(a.tokenizer, trust_remote_code=True)
    if tokenizer.eos_token_id is None:
        raise ValueError(f"tokenizer at {a.tokenizer} does not define eos_token_id")
    out = Path(a.output_prefix)
    out.parent.mkdir(parents=True, exist_ok=True)
    builder = IndexedDatasetBuilder(str(out) + ".bin", dtype=np.int32)
    count = 0
    with open(a.input, encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            text = row.get(a.text_key)
            if not isinstance(text, str) or not text:
                raise ValueError(f"line {line_no}: expected nonempty string field {a.text_key!r}")
            ids = tokenizer.encode(text, add_special_tokens=False)
            ids.append(tokenizer.eos_token_id)
            builder.add_document(torch.tensor(ids, dtype=torch.int32), [len(ids)])
            count += 1
    if count == 0:
        raise ValueError("input contains no documents")
    builder.finalize(str(out) + ".idx")
    print(f"wrote {count} documents to {out}.bin and {out}.idx; eos={tokenizer.eos_token_id}")


if __name__ == "__main__":
    main()
