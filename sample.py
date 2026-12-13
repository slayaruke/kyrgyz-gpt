"""Generate Kyrgyz text from a checkpoint.   python sample.py --prompt "Бишкек" --n 3"""
import argparse, torch
from tokenizers import Tokenizer
from model import GPT, GPTConfig
ap = argparse.ArgumentParser(); ap.add_argument("--ckpt", default="checkpoints/best.pt"); ap.add_argument("--prompt", default="Кыргызстан")
ap.add_argument("--n", type=int, default=3); ap.add_argument("--tokens", type=int, default=120); ap.add_argument("--temp", type=float, default=0.8)
a = ap.parse_args()
ck = torch.load(a.ckpt, map_location="cpu"); cfg = GPTConfig(**ck["cfg"]); model = GPT(cfg); model.load_state_dict(ck["model"]); model.eval()
tok = Tokenizer.from_file("tokenizer/ky_bpe_16384.json")
torch.manual_seed(a.n)
for i in range(a.n):
    ids = torch.tensor([tok.encode(a.prompt).ids])
    out = model.generate(ids, a.tokens, temperature=a.temp, top_k=40)[0].tolist()
    print(f"--- sample {i+1} (step {ck['step']}) ---\n{tok.decode(out)}\n")
