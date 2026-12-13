"""How badly do mainstream tokenizers fragment Kyrgyz? Fertility = tokens per word, and bytes per token."""
import json, re
import tiktoken
from tokenizers import Tokenizer
from transformers import AutoTokenizer

val = open("data/val.txt", encoding="utf-8").read()[:600_000]
words = len(re.findall(r"\S+", val)); nbytes = len(val.encode("utf-8")); nchars = len(val)
SAMPLE = "Кыргызстан — Борбордук Азиядагы тоолуу мамлекет. Бишкек — анын борбору."

rows = []
def add(name, n_tokens, vocab, sample_tokens):
    rows.append(dict(tokenizer=name, vocab=vocab, tokens_per_word=round(n_tokens / words, 2),
                     bytes_per_token=round(nbytes / n_tokens, 2), chars_per_token=round(nchars / n_tokens, 2),
                     sample_tokens=sample_tokens))

for name, enc in [("GPT-4 (cl100k_base)", "cl100k_base"), ("GPT-4o (o200k_base)", "o200k_base")]:
    e = tiktoken.get_encoding(enc); add(name, len(e.encode(val)), e.n_vocab, len(e.encode(SAMPLE)))
for name, repo in [("GPT-2", "gpt2"), ("Qwen2.5", "Qwen/Qwen2.5-0.5B"), ("Mistral-7B", "mistralai/Mistral-7B-v0.1"),
                   ("ruGPT-3.5", "ai-forever/ruGPT-3.5-13B"), ("XGLM (multilingual)", "facebook/xglm-564M")]:
    t = AutoTokenizer.from_pretrained(repo); add(name, len(t(val)["input_ids"]), len(t), len(t(SAMPLE)["input_ids"]))
for v in (8192, 16384):
    t = Tokenizer.from_file(f"tokenizer/ky_bpe_{v}.json"); add(f"ours ky-BPE {v//1024}k", len(t.encode(val).ids), v, len(t.encode(SAMPLE).ids))

rows.sort(key=lambda r: r["tokens_per_word"])
json.dump(rows, open("results/tokenizer_comparison.json", "w"), ensure_ascii=False, indent=1)
print(f"val sample: {words} words, {nchars} chars\n")
print(f"{'tokenizer':24} {'vocab':>8} {'tok/word':>9} {'bytes/tok':>10} {'sample':>7}")
for r in rows: print(f"{r['tokenizer']:24} {r['vocab']:>8} {r['tokens_per_word']:>9} {r['bytes_per_token']:>10} {r['sample_tokens']:>7}")
# show how GPT-4 splits one word vs ours
e = tiktoken.get_encoding("cl100k_base"); w = "Саламатсызбы"
print("\nGPT-4 splits", w, "into", [e.decode([i]) for i in e.encode(w)])
t = Tokenizer.from_file("tokenizer/ky_bpe_16384.json"); print("ours splits", w, "into", [t.decode([i]) for i in t.encode(w).ids])
