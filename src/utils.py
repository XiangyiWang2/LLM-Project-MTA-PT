import os, csv
import matplotlib.pyplot as plt

class MetricsLogger:
    def __init__(self, csv_path: str, fig_path: str):
        self.csv_path = csv_path
        self.fig_path = fig_path
        os.makedirs(os.path.dirname(csv_path), exist_ok=True)
        os.makedirs(os.path.dirname(fig_path), exist_ok=True)
        # 若无文件，写表头
        if not os.path.exists(csv_path):
            with open(csv_path, "w", newline="") as f:
                csv.writer(f).writerow(["step","split","loss","val_ppl","lr","tok_s","calls"])

    def log_train(self, step, loss, lr, tok_s, calls):
        with open(self.csv_path, "a", newline="") as f:
            csv.writer(f).writerow([step, "train", f"{loss:.6f}", "", f"{lr:.8f}", f"{tok_s:.1f}", int(calls)])

    def log_eval(self, step, val_ppl):
        with open(self.csv_path, "a", newline="") as f:
            csv.writer(f).writerow([step, "eval", "", f"{val_ppl:.6f}", "", "", ""])
        self._plot()  # 每次评估后重画一次

    def _plot(self):
        steps_loss, losses = [], []
        steps_ppl, ppls = [], []
        with open(self.csv_path, "r") as f:
            r = csv.DictReader(f)
            for row in r:
                if row["split"] == "train" and row["loss"]:
                    steps_loss.append(int(row["step"])); losses.append(float(row["loss"]))
                if row["split"] == "eval" and row["val_ppl"]:
                    steps_ppl.append(int(row["step"])); ppls.append(float(row["val_ppl"]))
        fig, ax1 = plt.subplots(figsize=(8, 4.5))
        if steps_loss:
            ax1.plot(steps_loss, losses, marker="o", label="Train Loss")
        ax1.set_xlabel("Step"); ax1.set_ylabel("Train Loss"); ax1.grid(True, linestyle="--", alpha=0.3)
        if steps_ppl:
            ax2 = ax1.twinx()
            ax2.plot(steps_ppl, ppls, marker="s", linestyle="--", label="Val Perplexity")
            ax2.set_ylabel("Val Perplexity")
        fig.tight_layout()
        fig.savefig(self.fig_path, dpi=180, bbox_inches="tight")
        plt.close(fig)

