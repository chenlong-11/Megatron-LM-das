#!/usr/bin/env python3
"""Run against tokenizer-only files from the official GLM-4-9B repository."""
import sys
from transformers import AutoTokenizer

assert len(sys.argv) == 2, "usage: test_tokenizer.py TOKENIZER_DIR"
tok = AutoTokenizer.from_pretrained(sys.argv[1], trust_remote_code=True)
assert type(tok).__name__ == "ChatGLM4Tokenizer"
assert len(tok) == 151343, len(tok)
assert tok.eos_token == "<|endoftext|>"
assert tok.eos_token_id == 151329
samples = [
    "GLM-4-9B pretraining smoke test.",
    "你好，Megatron。",
    "attention: GQA, RoPE, and SwiGLU",
]
for text in samples:
    ids = tok.encode(text, add_special_tokens=False)
    decoded = tok.decode(ids, clean_up_tokenization_spaces=False)
    assert decoded == text, (text, ids, decoded)
print("GLM4_9B_TOKENIZER_PARITY_OK", type(tok).__name__, len(tok), tok.eos_token_id)
