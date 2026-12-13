"""Figures for the README: tokenizer fertility bar chart + training curves."""
import csv, json
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
rows = json.load(open("results/tokenizer_comparison.json"))
plt.figure(figsize=(8, 4.2))
names = [r["tokenizer"] for r in rows]; vals = [r["tokens_per_word"] for r in rows]
cols = ["#3fe08a" if n.startswith("ours") else "#888" for n in names]
plt.barh(names, vals, color=cols); plt.gca().invert_yaxis()
for i, v in enumerate(vals): plt.text(v + 0.05, i, f"{v:.2f}", va="center")
plt.xlabel("tokens per Kyrgyz word (lower = better)"); plt.title("How many pieces each tokenizer cuts a Kyrgyz word into")
plt.tight_layout(); plt.savefig("results/tokenizer_fertility.png", dpi=150); plt.close()
steps, tl, vs, vl = [], [], [], []
for r in csv.DictReader(open("checkpoints/log.csv")):
    steps.append(int(r["step"])); tl.append(float(r["train_loss"]))
    if r["val_loss"]: vs.append(int(r["step"])); vl.append(float(r["val_loss"]))
plt.figure(figsize=(7, 4)); plt.plot(steps, tl, label="train"); plt.plot(vs, vl, "o-", label="val")
plt.xlabel("step"); plt.ylabel("cross-entropy loss (nats/token)"); plt.title("kyrgyz-gpt (10.7M params) training on CPU"); plt.legend(); plt.grid(alpha=.3)
plt.tight_layout(); plt.savefig("results/loss_curve.png", dpi=150)
print("saved results/tokenizer_fertility.png, results/loss_curve.png; last val loss", vl[-1] if vl else None)
