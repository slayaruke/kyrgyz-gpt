# *how i found out GPT-4 charges my language triple :D*

I speak Kyrgyz. GPT-4 kind of doesn't. I always felt it, but feelings are not a benchmark, so I went and measured it, and then I trained my own little language model from scratch because at that point why not. lol.

## *a small clarification*

I built this with Claude as a pair programmer: the GPT in `model.py`, the training loop and the scripts were written together, and I used the public Kyrgyz Wikipedia dump from Hugging Face as the corpus. The questions, the decisions (vocab size, model size, what to measure) and the mistakes are mine. The model was trained on a 2-core CPU, not on a cluster, and the repo says so in every place where it matters. learning in public, basically.

## *the thing that made me angry*

A tokenizer is how a model reads. It chops text into pieces from a fixed dictionary, and the model only ever sees the pieces. If your language is well represented in the dictionary, a word is one or two pieces. If it isn't, a word becomes confetti.

So I took 600 000 characters of held-out Kyrgyz Wikipedia and asked every tokenizer I could get my hands on: how many pieces per word?

| tokenizer | tokens per Kyrgyz word |
|---|---|
| **mine (16k BPE trained on Kyrgyz)** | **1.95** |
| GPT-4o | 2.86 |
| Qwen2.5 | 4.56 |
| GPT-4 (`cl100k_base`) | 5.43 |
| GPT-2 | 8.80 |

GPT-4 splits *Саламатсызбы* ("hello") into `С` `ал` `ам` `ат` `сы` `з` `б` `ы`. Eight pieces. Mine does `Сал` `амат` `сыз` `бы`, which is almost how a Kyrgyz speaker would hyphenate it. hohoho.

This is not an academic number. It means a Kyrgyz user of GPT-4 gets **2.8× less text into the same context window and pays 2.8× more per word** than an English user. GPT-4o is much better (someone at OpenAI clearly worked on this), but still 50% worse than a tokenizer that took 26 seconds to train on my laptop.

## *then i trained the model*

Having a tokenizer and 20M tokens of Kyrgyz lying around, I wrote a GPT. Six layers, six heads, d=288, 10.7M parameters, context 256. Pre-LN blocks, tied embeddings, AdamW with warmup and cosine, the usual nanoGPT diet. The whole model is about 110 lines.

Training on a 2-core CPU is a special experience. 2.5 seconds per step. I ran it for 160 minutes in two phases (the second phase with the learning rate decaying), 13M tokens total, two-thirds of one pass over Wikipedia.

Loss went 9.75 → 4.09 nats/token, and the curve is clean, no overfitting, val sits right on train.

<p align="center"><img src="results/loss_curve.png" width="560"></p>

## *what it writes*

```
> Бишкек шаары
Бишкек шаары. Кыргызстандын кыштактары. Ээрд — Германия Федеративдик Республикасынын
Саксония жеринде жайгашкан муниципалитет. Калкы — 614 киши (31-декабрь, 2010-жыл).
```

Yes. My Kyrgyz model writes Wikipedia stubs about German municipalities. Painful discovery, elite lesson: Kyrgyz Wikipedia is mostly bot-generated geography articles, so a model that faithfully learns the corpus faithfully learns to write postal codes. The morphology is real though: *жайгашкан*, *титирөөлөрдү*, *деңгээлинен* are correctly built agglutinative forms, which is what a tiny model should learn first.

The lesson I actually take from this: for a low-resource language the corpus is the project. The next version needs news and books, not more Wikipedia.

## *what's next*

- `python train.py --preset gpu` trains the 85M-parameter version on a free Kaggle T4 in two hours (the script is there, I just don't have the GPU yet)
- add web text (OSCAR / CulturaX `ky`)
- the real question: does a from-scratch model with a native tokenizer beat a multilingual model fine-tuned with a bad one?

And the companion project, [TokenTax](https://github.com/slayaruke/frontier-evals), asks the follow-up: does fragmentation actually make models *worse*, not just more expensive? (spoiler: yes.)

repo: [github.com/slayaruke/kyrgyz-gpt](https://github.com/slayaruke/kyrgyz-gpt)
