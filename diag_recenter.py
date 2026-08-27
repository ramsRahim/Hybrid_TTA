"""Offline ceiling test: does latent mean re-centering help WRN-28-10 on CIFAR-10-C?

For each corruption, with full 10k target data and (for diagnosis only) labels:
  acc_raw            : source model
  acc_center         : logits - W @ mean(h_target)              (NEO, origin-centering)
  acc_center_bal     : same but class-balanced mean via TRUE labels (oracle balance)
  acc_shift_src      : logits - W @ (mean(h_target) - mean(h_clean))  (needs source stats)
  acc_shift_src_bal  : balanced version of the above (oracle)
Everything argmax-only, pure logit-bias corrections. This bounds what any
delta-estimation scheme in this family can achieve on this backbone.
"""
import sys, numpy as np, torch
sys.path.insert(0, "/home/rahim/exp/Hybrid_TTA")
from robustbench.utils import load_model
from robustbench.model_zoo.enums import ThreatModel
from robustbench.data import load_cifar10c, load_cifar10

torch.set_grad_enabled(False)
dev = "cuda"
model = load_model("Standard", "/home/rahim/exp/Hybrid_TTA/ckpt", "cifar10",
                   ThreatModel.corruptions).to(dev).eval()

feats = {}
model.fc.register_forward_hook(lambda m, i, o: feats.__setitem__("h", i[0].detach()))
W = model.fc.weight  # [10, 640]

def run(x):
    hs, ls = [], []
    for i in range(0, len(x), 512):
        out = model(x[i:i+512].to(dev))
        ls.append(out.cpu()); hs.append(feats["h"].cpu())
    return torch.cat(hs), torch.cat(ls)

def balanced_mean(h, y, C=10):
    return torch.stack([h[y == c].mean(0) for c in range(C) if (y == c).any()]).mean(0)

x_clean, y_clean = load_cifar10(n_examples=10000, data_dir="/home/rahim/exp/Data")
h_s, _ = run(x_clean)
mu_s = h_s.mean(0)
mu_s_bal = balanced_mean(h_s, y_clean)

Wc = W.cpu()
def acc(logits, y): return (logits.argmax(1) == y).float().mean().item() * 100

print(f"{'corruption':<18} {'raw':>6} {'center':>7} {'ctr_bal':>7} {'shift':>7} {'shift_bal':>9}")
for corr in ["gaussian_noise", "motion_blur", "fog", "contrast", "shot_noise",
             "glass_blur", "brightness", "jpeg_compression"]:
    x, y = load_cifar10c(n_examples=10000, severity=5, data_dir="/home/rahim/exp/Data",
                         shuffle=False, corruptions=[corr])
    h_t, logit = run(x)
    mu_t, mu_t_bal = h_t.mean(0), balanced_mean(h_t, y)
    rows = {
        "raw": logit,
        "center": logit - (Wc @ mu_t),
        "ctr_bal": logit - (Wc @ mu_t_bal),
        "shift": logit - (Wc @ (mu_t - mu_s)),
        "shift_bal": logit - (Wc @ (mu_t_bal - mu_s_bal)),
    }
    print(f"{corr:<18} " + " ".join(f"{acc(v, y):>6.2f}" for v in rows.values()))
