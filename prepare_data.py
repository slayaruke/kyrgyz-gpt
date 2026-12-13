"""Encode the corpus with our tokenizer into flat uint16 token files."""
import numpy as np, sys
from tokenizers import Tokenizer
tok = Tokenizer.from_file("tokenizer/ky_bpe_16384.json"); eot = tok.token_to_id("<|endoftext|>")
for split in ("train", "val"):
    text = open(f"data/{split}.txt", encoding="utf-8").read()
    docs = text.split("\n\n")
    ids = []
    for i in range(0, len(docs), 2000):
        for enc in tok.encode_batch(docs[i:i+2000]):
            ids.extend(enc.ids); ids.append(eot)
    arr = np.array(ids, dtype=np.uint16); arr.tofile(f"data/{split}.bin")
    print(split, len(arr)/1e6, "M tokens")
