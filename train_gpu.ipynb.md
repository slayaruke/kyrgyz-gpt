# Scaling up on a free GPU (Kaggle / Colab)

The CPU run in this repo trains a 10.7M model. The same code trains an ~85M GPT-2-small-sized model on a T4 in ~2 hours:

```bash
git clone https://github.com/slayaruke/kyrgyz-gpt && cd kyrgyz-gpt
pip install -r requirements.txt
python prepare_corpus.py            # downloads Kyrgyz Wikipedia from Hugging Face, cleans, splits
python train_tokenizer.py 16384
python prepare_data.py
python train.py --preset gpu --steps 6000      # 32x4x512 = 65k tokens/step  ->  ~400M tokens
python sample.py --prompt "Бишкек шаары" --n 3
```

Things worth trying once it runs:
* bigger corpus: add OSCAR / CulturaX `ky` splits (several hundred MB of web text)
* vocab 32k vs 16k: fertility goes down, but the embedding table eats more of a small model
* compare against fine-tuning a multilingual model (XGLM-564M) on the same tokens
