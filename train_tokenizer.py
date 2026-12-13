"""Train a byte-level BPE tokenizer on the Kyrgyz corpus."""
import sys, time
from tokenizers import Tokenizer, models, trainers, pre_tokenizers, decoders, normalizers
VOCAB = int(sys.argv[1]) if len(sys.argv) > 1 else 16384
tok = Tokenizer(models.BPE(unk_token=None))
tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
tok.decoder = decoders.ByteLevel()
trainer = trainers.BpeTrainer(vocab_size=VOCAB, min_frequency=2, special_tokens=["<|endoftext|>"],
                              initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), show_progress=False)
t0 = time.time()
tok.train(["data/train.txt"], trainer)
tok.save(f"tokenizer/ky_bpe_{VOCAB}.json")
print(f"trained vocab={VOCAB} in {time.time()-t0:.0f}s")
