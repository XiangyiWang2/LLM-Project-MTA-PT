# MTA-PT — From-Scratch Multi-Head Attention + Mini GPT Pretraining

Highlights
- Custom `MultiHeadAttention` (not PyTorch builtin), causal mask & dropout.
- Mini-GPT pretraining on byte-level corpus.
- Auto logs: `runs/metrics.csv` and figure `figures/training_curve.png`.

Quickstart
```bash
python -m src.train --data data/corpus.txt --steps 800 --seq-len 256 --batch-size 32 --amp \
  --logdir runs --figdir figures
