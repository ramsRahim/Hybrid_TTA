"""Is there anything for a domain cache to retrieve on ImageNet-R?

With oracle style labels, compare three corrections on a ViT:
  none    : source model
  global  : one Delta = mean feature over the whole stream
  perstyle: Delta_s = mean feature within each rendition style

The gap between `global` and `perstyle` is the ceiling on what ANY
domain-retrieval mechanism can win here. If it is ~0, a cache cannot help
on this benchmark no matter how well it routes, and the negative result in
the paper is about the benchmark rather than about the descriptor.

Usage: python diag_style_delta.py [--arch ...] [--per-style N]
"""
import argparse
import os
import re
from collections import defaultdict

import torch
import torch.nn as nn
from PIL import Image
import torchvision.transforms as T

STYLE_RE = re.compile(r"^([a-z]+)_\d+\.jpg$")
ROOT = "/home/rahim/exp/Data/imagenet-rendition/imagenet-r"
TRAIN = "/home/rahim/exp/Data/imagenet/train"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", default="vit_base_patch16_224.augreg2_in21k_ft_in1k")
    ap.add_argument("--styles", nargs="+",
                    default=["sketch", "painting", "cartoon", "tattoo",
                             "sculpture", "origami"])
    ap.add_argument("--per-style", type=int, default=800)
    args = ap.parse_args()

    import timm
    torch.set_grad_enabled(False)
    model = timm.create_model(args.arch, pretrained=True).cuda().eval()
    head = [m for m in model.modules() if isinstance(m, nn.Linear)][-1]
    W = head.weight.detach().cpu()
    feats = {}
    head.register_forward_hook(lambda m, i, o: feats.__setitem__("h", i[0].detach()))

    cfg = timm.data.resolve_data_config({}, model=model)
    tf = T.Compose([T.Resize((224, 224), interpolation=T.InterpolationMode.BICUBIC),
                    T.ToTensor(), T.Normalize(cfg["mean"], cfg["std"])])

    wnids = sorted(w for w in os.listdir(TRAIN) if w.startswith("n"))
    w2i = {w: i for i, w in enumerate(wnids)}

    by_style = defaultdict(list)
    for wnid in sorted(os.listdir(ROOT)):
        d = os.path.join(ROOT, wnid)
        if wnid not in w2i or not os.path.isdir(d):
            continue
        for f in sorted(os.listdir(d)):
            m = STYLE_RE.match(f)
            if m and m.group(1) in args.styles:
                by_style[m.group(1)].append((os.path.join(d, f), w2i[wnid]))

    H, Y, S = [], [], []
    for s in args.styles:
        items = by_style[s]
        stride = max(1, len(items) // args.per_style)
        items = items[::stride][:args.per_style]
        for i in range(0, len(items), 64):
            chunk = items[i:i + 64]
            x = torch.stack([tf(Image.open(p).convert("RGB")) for p, _ in chunk]).cuda()
            model(x)
            H.append(feats["h"].cpu())
            Y += [y for _, y in chunk]
            S += [s] * len(chunk)
        print(f"  {s}: {len(items)} imgs", flush=True)

    H = torch.cat(H)
    Y = torch.tensor(Y)
    logits = H @ W.t() + head.bias.detach().cpu()

    def acc(lg, mask=None):
        if mask is None:
            return (lg.argmax(1) == Y).float().mean().item() * 100
        return (lg[mask].argmax(1) == Y[mask]).float().mean().item() * 100

    mu_g = H.mean(0)
    lg_global = logits - (W @ mu_g)
    lg_style = logits.clone()
    for s in args.styles:
        mask = torch.tensor([t == s for t in S])
        lg_style[mask] = logits[mask] - (W @ H[mask].mean(0))

    print(f"\n{'style':<11} {'n':>5} {'none':>7} {'global':>7} {'perstyle':>9}")
    for s in args.styles:
        mask = torch.tensor([t == s for t in S])
        print(f"{s:<11} {int(mask.sum()):>5} {acc(logits, mask):>7.2f} "
              f"{acc(lg_global, mask):>7.2f} {acc(lg_style, mask):>9.2f}")
    print(f"{'ALL':<11} {len(Y):>5} {acc(logits):>7.2f} {acc(lg_global):>7.2f} "
          f"{acc(lg_style):>9.2f}")
    print(f"\nceiling for domain conditioning on this benchmark: "
          f"{acc(lg_style) - acc(lg_global):+.2f} points")


if __name__ == "__main__":
    main()
