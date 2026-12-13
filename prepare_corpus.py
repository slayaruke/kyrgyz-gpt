"""Download Kyrgyz Wikipedia from Hugging Face, clean it, split train/val."""
import re, random, os, urllib.request
import pyarrow.parquet as pq
os.makedirs("data", exist_ok=True)
if not os.path.exists("data/wiki_ky.parquet"):
    urllib.request.urlretrieve("https://huggingface.co/datasets/wikimedia/wikipedia/resolve/main/20231101.ky/train-00000-of-00001.parquet", "data/wiki_ky.parquet")
t = pq.read_table("data/wiki_ky.parquet", columns=["text"]); texts = t.column("text").to_pylist()
docs = [re.sub(r"\n{3,}", "\n\n", x.strip()) for x in texts]; docs = [d for d in docs if len(d) >= 300]
random.seed(0); random.shuffle(docs); n_val = max(200, len(docs) // 50)
open("data/val.txt", "w", encoding="utf-8").write("\n\n".join(docs[:n_val])); open("data/train.txt", "w", encoding="utf-8").write("\n\n".join(docs[n_val:]))
print(f"{len(docs)} docs, {sum(map(len, docs))/1e6:.1f}M chars  ->  data/train.txt, data/val.txt")
