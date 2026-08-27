"""Why does the class-balanced Delta lose to the frequency mean on CIFAR-10-C?

Offline, per corruption, compare the accuracy obtained by subtracting:
  freq        : mean of all target features (no labels needed)
  bal_true    : class-balanced mean using TRUE labels (oracle)
  bal_pseudo  : class-balanced mean using the source model's pseudo-labels
Also report source pseudo-label accuracy, so the gap between bal_true and
bal_pseudo can be read against label quality.
"""
import sys
import torch

sys.path.insert(0, "/home/rahim/exp/Hybrid_TTA")
from robustbench.utils import load_model
from robustbench.model_zoo.enums import ThreatModel
from robustbench.data import load_cifar10c

torch.set_grad_enabled(False)
dev = "cuda"
model = load_model("Standard", "/home/rahim/exp/Hybrid_TTA/ckpt", "cifar10",
                   ThreatModel.corruptions).to(dev).eval()
feats = {}
model.fc.register_forward_hook(lambda m, i, o: feats.__setitem__("h", i[0].detach()))
W = model.fc.weight.cpu()


def run(x):
    hs, ls = [], []
    for i in range(0, len(x), 512):
        out = model(x[i:i + 512].to(dev))
        ls.append(out.cpu())
        hs.append(feats["h"].cpu())
    return torch.cat(hs), torch.cat(ls)


def balanced(h, y, C=10):
    rows = [h[y == c].mean(0) for c in range(C) if (y == c).any()]
    return torch.stack(rows).mean(0)


def acc(lg, y):
    return (lg.argmax(1) == y).float().mean().item() * 100


print(f"{'corruption':<17} {'plabel%':>7} {'raw':>6} {'freq':>6} {'balTRUE':>8} {'balPSEUDO':>9}")
for corr in ["gaussian_noise", "shot_noise", "impulse_noise", "contrast",
             "motion_blur", "fog", "brightness"]:
    x, y = load_cifar10c(n_examples=10000, severity=5,
                         data_dir="/home/rahim/exp/Data", shuffle=False,
                         corruptions=[corr])
    h, logit = run(x)
    yhat = logit.argmax(1)
    d_freq = h.mean(0)
    d_bt = balanced(h, y)
    d_bp = balanced(h, yhat)
    print(f"{corr:<17} {acc(logit, y):>7.1f} {acc(logit, y):>6.2f} "
          f"{acc(logit - W @ d_freq, y):>6.2f} {acc(logit - W @ d_bt, y):>8.2f} "
          f"{acc(logit - W @ d_bp, y):>9.2f}")
