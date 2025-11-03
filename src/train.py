import math, time, argparse, torch, os
import torch.nn as nn
from torch.utils.data import DataLoader
from .transformer import MiniGPT
from .tokenizer import ByteTokenizer
from .dataset import LMDataset
from .attention import MultiHeadAttention
from .utils import MetricsLogger

@torch.no_grad()
def evaluate(model, dl, ce, device, V, amp=True):
    model.eval(); losses=tokens=0
    for x,y in dl:
        x,y = x.to(device), y.to(device)
        device_type = "cuda" if device.type == "cuda" else "cpu"
        with torch.amp.autocast(device_type=device_type, enabled=(amp and device.type=="cuda")):
            logits = model(x)
            loss = ce(logits.view(-1,V), y.view(-1))
        losses += loss.item()*x.numel(); tokens += x.numel()
    model.train()
    return math.exp(losses/max(tokens,1))

def train(cfg):
    torch.manual_seed(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = MiniGPT(cfg.vocab_size, cfg.d_model, cfg.n_layers, cfg.n_heads, cfg.max_len, cfg.dropout).to(device)

    # 禁用官方 MHA（误用即报错）
    def _trip(*a, **k): raise RuntimeError("nn.MultiheadAttention should not be used in this project.")
    nn.MultiheadAttention.forward = _trip  # type: ignore

    # 结构断言：确保用到你的 MHA
    assert any(isinstance(m, MultiHeadAttention) for m in model.modules()), "Custom MHA not found."
    assert not any(isinstance(m, nn.MultiheadAttention) for m in model.modules()), "Found torch.nn.MultiheadAttention."

    # 日志器：自动 CSV + 自动出图
    logger = MetricsLogger(csv_path=os.path.join(cfg.logdir, "metrics.csv"),
                           fig_path=os.path.join(cfg.figdir, "training_curve.png"))

    train_dl = DataLoader(cfg.train_dataset, batch_size=cfg.batch_size, shuffle=True, drop_last=True)
    valid_dl = DataLoader(cfg.valid_dataset, batch_size=cfg.batch_size, shuffle=False)

    optim = torch.optim.AdamW(model.parameters(), lr=cfg.lr, betas=(0.9,0.95), weight_decay=0.1)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(optim, T_max=cfg.max_steps)
    scaler = torch.cuda.amp.GradScaler(enabled=(cfg.amp and device.type=="cuda"))
    ce = nn.CrossEntropyLoss()

    def cycle(dl):
        while True:
            for b in dl: yield b
    it = cycle(train_dl); t0 = time.time()

    for step in range(1, cfg.max_steps+1):
        x,y = next(it); x,y = x.to(device), y.to(device)
        device_type = "cuda" if device.type == "cuda" else "cpu"
        with torch.amp.autocast(device_type=device_type, enabled=(cfg.amp and device.type=="cuda")):
            logits = model(x)
            loss = ce(logits.view(-1, cfg.vocab_size), y.view(-1))

        scaler.scale(loss).backward()
        nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        scaler.step(optim); scaler.update(); optim.zero_grad(set_to_none=True); sched.step()

        if step % cfg.log_every == 0:
            calls = sum(m.forward_calls for m in model.modules() if isinstance(m, MultiHeadAttention))
            tok_s = (x.numel()*cfg.log_every)/max(1e-9, time.time()-t0)
            cur_lr = sched.get_last_lr()[0]
            print(f"step {step}/{cfg.max_steps} | loss {loss.item():.3f} | lr {cur_lr:.2e} | calls {calls} | tok/s ~{tok_s:.1f}")
            logger.log_train(step, loss.item(), cur_lr, tok_s, calls)
            t0 = time.time()

        if step % cfg.eval_every == 0:
            ppl = evaluate(model, valid_dl, ce, device, cfg.vocab_size, amp=cfg.amp)
            print(f"[eval] step {step} | val ppl {ppl:.2f}")
            logger.log_eval(step, ppl)
            # 可选：保存 checkpoint
            os.makedirs(cfg.logdir, exist_ok=True)
            torch.save({"model": model.state_dict()}, os.path.join(cfg.logdir, f"ckpt_step{step}.pt"))

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=str, required=True)
    p.add_argument("--seq-len", type=int, default=256)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--steps", type=int, default=1000)
    p.add_argument("--log-every", type=int, default=50)
    p.add_argument("--eval-every", type=int, default=200)
    p.add_argument("--d-model", type=int, default=384)
    p.add_argument("--layers", type=int, default=6)
    p.add_argument("--heads", type=int, default=6)
    p.add_argument("--max-len", type=int, default=512)
    p.add_argument("--dropout", type=float, default=0.0)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--amp", action="store_true")
    p.add_argument("--logdir", type=str, default="runs")     # 新增
    p.add_argument("--figdir", type=str, default="figures")  # 新增
    a = p.parse_args()

    tok = ByteTokenizer()
    train_ds = LMDataset(a.data, tok, seq_len=a.seq_len, split="train")
    valid_ds = LMDataset(a.data, tok, seq_len=a.seq_len, split="valid")
    cfg = argparse.Namespace(
        seed=a.seed, amp=a.amp, vocab_size=256,
        d_model=a.d_model, n_layers=a.layers, n_heads=a.heads, max_len=a.max_len, dropout=a.dropout,
        batch_size=a.batch_size, lr=a.lr, grad_clip=a.grad_clip,
        max_steps=a.steps, log_every=a.log_every, eval_every=a.eval_every,
        train_dataset=train_ds, valid_dataset=valid_ds,
        logdir=a.logdir, figdir=a.figdir,
    )
    train(cfg)

if __name__ == "__main__":
    main()