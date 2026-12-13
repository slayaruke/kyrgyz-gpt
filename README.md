<p align="center"><img src="assets/banner.gif" width="860"></p>

<p align="center"><a href="STORY.md">📖 read the story behind this project</a></p>

# 🇰🇬 kyrgyz-gpt — a language model for Kyrgyz, from scratch

**Corpus → own tokenizer → GPT trained from random init → text generation. Every piece written by hand,
nothing fine-tuned, and the first result is about GPT-4, not about my model.**

<p align="center"><img src="results/tokenizer_fertility.png" width="700"></p>

## The finding: mainstream tokenizers tax Kyrgyz 3–4×

Before training anything I measured how many tokens each tokenizer needs per Kyrgyz word on held-out Wikipedia text:

| tokenizer | vocab | tokens / word | how it splits *Саламатсызбы* ("hello") |
|---|---|---|---|
| **ours, Kyrgyz BPE 16k** | 16 384 | **1.95** | `Сал` `амат` `сыз` `бы` |
| ours, Kyrgyz BPE 8k | 8 192 | 2.17 | |
| XGLM (multilingual) | 256 008 | 2.59 | |
| GPT-4o (`o200k_base`) | 200 019 | 2.86 | |
| ruGPT-3.5 | 50 257 | 3.95 | |
| Qwen2.5 | 151 665 | 4.56 | |
| Mistral-7B | 32 000 | 4.77 | |
| GPT-4 (`cl100k_base`) | 100 277 | 5.43 | `С` `ал` `ам` `ат` `сы` `з` `б` `ы` |
| GPT-2 | 50 257 | 8.80 | |

A 16k-token tokenizer trained on 83M characters of Kyrgyz is **2.8× more efficient than GPT-4's** and
**4.5× more efficient than GPT-2's**. For a Kyrgyz user that is the difference between a 1 000-word context
and a 2 800-word context at the same price — and, as the companion benchmark
[TokenTax](https://github.com/slayaruke/frontier-evals) shows, fragmentation also tracks how badly models
handle the language. (`compare_tokenizers.py`, numbers in `results/tokenizer_comparison.json`.)

## The model

A GPT-2-style decoder written from scratch in [`model.py`](model.py) (pre-LN blocks, causal attention via
`scaled_dot_product_attention`, tied embeddings, GPT-2 init). The run in this repo is the **laptop edition**:

| | |
|---|---|
| data | Kyrgyz Wikipedia (`wikimedia/wikipedia`, 2023-11), 66 432 articles, 83M chars → **19.8M tokens** |
| tokenizer | byte-level BPE, 16 384 merges, trained here |
| model | 6 layers, 6 heads, d=288, context 256 — **10.7M** non-embedding params |
| training | AdamW, lr 1e-3 cosine, batch 24×256 tokens, **CPU only (2 cores)**, 160 min |
| result | val loss **4.09** nats/token (from 9.75 at init), 13.2M tokens seen |

<p align="center"><img src="results/loss_curve.png" width="560"></p>

### What it writes after a lunch break on a CPU

```
> python sample.py --prompt "Бишкек шаары"
Бишкек шаары. Кыргызстандын кыштактары. Ээрд — Германия Федеративдик Республикасынын
Саксония жеринде жайгашкан муниципалитет. Айгүлн районуна кирет. Калкы — 614 киши
(31-декабрь, 2010-жыл). Болжолдуу аянты — 9,84 км². Муниципалитеттин башчысы — Карлрид Зольс.

> python sample.py --prompt "Манас эпосу"
Манас эпосу. Жыныстык жактан байланыштыруучу жер — эл, жер кыртышты, жер алдындагы жер
шардын жер бетине келип чыгат. Ал эми жер титирөөлөрдү Талас облусунун Жети-Өгүз
районундагы суу аркылуу агып, деңиз деңгээлинен ...
```

It is a tiny model that saw Wikipedia two-thirds of once, so it hallucinates facts freely — but the morphology,
the agglutinative suffix chains (*жайгашкан*, *титирөөлөрдү*, *деңгээлинен*) and the sentence rhythm of
Kyrgyz are clearly there, which is what a small from-scratch model should learn first.

One honest finding about the *data*: Kyrgyz Wikipedia is dominated by bot-written geography stubs (German
municipalities, Bashkir villages, postal codes), and the model faithfully learned to write them. A better
Kyrgyz model needs a better corpus — news and books, not more Wikipedia — which is the first thing to fix
in the GPU run.

## Reproduce

```bash
pip install -r requirements.txt
python prepare_corpus.py           # download + clean Kyrgyz Wikipedia  (83M chars)
python train_tokenizer.py 16384    # ~30 s
python compare_tokenizers.py       # the table above
python prepare_data.py             # -> data/train.bin, data/val.bin (uint16)
python train.py --minutes 120      # CPU edition; writes checkpoints/log.csv, best.pt
python plot_results.py
python sample.py --prompt "Бишкек шаары" --n 3
```

### Scaling up (free Kaggle / Colab GPU)

The same scripts train a ~30M-param model (8 layers, d=512, context 512, mixed precision) on a T4 in
about an hour — sized to the 20M-token corpus so it does not just memorise Wikipedia — see [`train_gpu.ipynb.md`](train_gpu.ipynb.md):

```bash
python train.py --preset gpu --steps 2500      # ≈ 80M tokens, 4 epochs, ~1 h on a T4
```

Next steps from there: add web text (OSCAR / CulturaX `ky`), try 32k vocab, and compare against fine-tuning
XGLM-564M on the same tokens — the honest question is whether a from-scratch model with a native tokenizer
beats a multilingual model with a bad one.

## Files

* `prepare_corpus.py` / `prepare_data.py` — data pipeline
* `train_tokenizer.py` / `compare_tokenizers.py` — tokenizer + the fertility study
* `model.py` — the GPT (≈110 lines)
* `train.py` — training loop with warmup + cosine, grad clipping, checkpoints, CSV log
* `sample.py`, `plot_results.py`
* `tokenizer/ky_bpe_16384.json`, `checkpoints/best.pt` — the trained artifacts
