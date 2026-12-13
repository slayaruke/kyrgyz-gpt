# Scaling up on a free GPU (Kaggle / Colab)

The CPU run in this repo trains a 10.7M model. The same code trains a ~30M model with mixed precision on a T4 in about an hour:

```bash
git clone https://github.com/slayaruke/kyrgyz-gpt && cd kyrgyz-gpt
pip install -r requirements.txt
python prepare_corpus.py            # downloads Kyrgyz Wikipedia from Hugging Face, cleans, splits
python train_tokenizer.py 16384
python prepare_data.py
python train.py --preset gpu --steps 2500      # 32x2x512 = 32k tokens/step  ->  ~80M tokens, ~4 epochs
python sample.py --prompt "Бишкек шаары" --n 3
```

Things worth trying once it runs:
* bigger corpus: add OSCAR / CulturaX `ky` splits (several hundred MB of web text)
* vocab 32k vs 16k: fertility goes down, but the embedding table eats more of a small model
* compare against fine-tuning a multilingual model (XGLM-564M) on the same tokens
