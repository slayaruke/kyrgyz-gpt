"""Train the Kyrgyz GPT.  CPU-friendly defaults; pass --preset gpu for the real thing.

    python train.py --minutes 90                 # laptop / CPU run
    python train.py --preset gpu --steps 2500    # Kaggle/Colab T4: ~30M params, ~4 epochs, ~1 h
"""
import argparse, csv, math, os, time
import numpy as np, torch
from model import GPT, GPTConfig

ap = argparse.ArgumentParser()
ap.add_argument("--preset", default="cpu", choices=["cpu", "gpu"])
ap.add_argument("--steps", type=int, default=100000)
ap.add_argument("--minutes", type=float, default=0, help="stop after this many minutes (0 = use --steps)")
ap.add_argument("--out", default="checkpoints")
ap.add_argument("--resume", action="store_true")
a = ap.parse_args()

if a.preset == "cpu":
    cfg = GPTConfig(n_layer=6, n_head=6, n_embd=288, block_size=256)
    batch, accum, lr, warmup = 24, 1, 1e-3, 100
else:
    # sized for a ~20M-token corpus: ~30M params, 4 epochs, dropout against overfitting
    cfg = GPTConfig(n_layer=8, n_head=8, n_embd=512, block_size=512, dropout=0.1)
    batch, accum, lr, warmup = 32, 2, 6e-4, 200

device = "cuda" if torch.cuda.is_available() else "cpu"
torch.manual_seed(1337)
train = np.memmap("data/train.bin", dtype=np.uint16, mode="r")
val = np.memmap("data/val.bin", dtype=np.uint16, mode="r")

def get_batch(split):
    d = train if split == "train" else val
    ix = torch.randint(len(d) - cfg.block_size - 1, (batch,))
    x = torch.stack([torch.from_numpy(d[i:i + cfg.block_size].astype(np.int64)) for i in ix])
    y = torch.stack([torch.from_numpy(d[i + 1:i + 1 + cfg.block_size].astype(np.int64)) for i in ix])
    return x.to(device), y.to(device)

model = GPT(cfg).to(device)
use_amp = device == "cuda"
scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
print(f"params: {model.num_params()/1e6:.1f}M (non-embedding)  device={device}  tokens/step={batch*accum*cfg.block_size}")
opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.1)
os.makedirs(a.out, exist_ok=True)
step, best = 0, float("inf")
if a.resume and os.path.exists(f"{a.out}/last.pt"):
    ck = torch.load(f"{a.out}/last.pt", map_location=device)
    model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); step = ck["step"]
    print("resumed at step", step)

def lr_at(s):
    if s < warmup: return lr * s / warmup
    return lr * 0.1 + 0.9 * lr * 0.5 * (1 + math.cos(math.pi * min(1, (s - warmup) / max(1, a.steps - warmup))))

@torch.no_grad()
def evaluate(n=20):
    model.eval(); losses = []
    for _ in range(n):
        x, y = get_batch("val")
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
            _, l = model(x, y)
        losses.append(l.item())
    model.train(); return float(np.mean(losses))

log = open(f"{a.out}/log.csv", "a", newline=""); w = csv.writer(log)
if step == 0: w.writerow(["step", "tokens", "train_loss", "val_loss", "lr", "minutes"])
t0 = time.time(); run_loss = []
while step < a.steps:
    for g in opt.param_groups: g["lr"] = lr_at(step)
    for _ in range(accum):
        x, y = get_batch("train")
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
            _, loss = model(x, y)
        scaler.scale(loss / accum).backward(); run_loss.append(loss.item())
    scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True); step += 1
    mins = (time.time() - t0) / 60
    if step % 25 == 0 or step == 1:
        vl = evaluate() if step % 100 == 0 else ""
        tl = float(np.mean(run_loss[-25 * accum:]))
        w.writerow([step, step * batch * accum * cfg.block_size, f"{tl:.4f}", f"{vl:.4f}" if vl != "" else "", f"{lr_at(step):.2e}", f"{mins:.1f}"]); log.flush()
        print(f"step {step:6d}  loss {tl:.3f}  val {vl if vl == '' else f'{vl:.3f}'}  {mins:.1f} min")
        if vl != "" and vl < best:
            best = vl; torch.save({"model": model.state_dict(), "cfg": cfg.__dict__, "step": step}, f"{a.out}/best.pt")
    if step % 100 == 0:
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "cfg": cfg.__dict__, "step": step}, f"{a.out}/last.pt")
    if a.minutes and mins > a.minutes: break
torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "cfg": cfg.__dict__, "step": step}, f"{a.out}/last.pt")
print("done. best val loss", best)
