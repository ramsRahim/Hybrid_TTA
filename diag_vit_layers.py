"""Oracle layer sweep: where does correctable signal live inside a ViT?

For each transformer block output (the residual stream, NOT LayerNorm
outputs), apply an oracle correction computed from full-domain statistics
and measure accuracy. Variants, informed by MM++ (intermediate-layer signal
appears in L2-NORMALIZED features, and only in some layers):

  raw   : h <- h - (mu_dom - mu_ref)                      per-channel mean
  l2    : correct the DIRECTION, keep each token's norm:
          d = h/|h|;  d' = d - (nu_dom - nu_ref);  h' = |h| * d'/|d'|
  pos   : per-token-position mean shift (CLS and each patch separately)

Reference statistics come from clean ImageNet val images (oracle setting,
same relaxation as the LN calibration). Domain statistics from the full
style (oracle). Single-block probes isolate each depth.

Usage: python diag_vit_layers.py --domain sketch
"""
import argparse
import os
import re
import sys

import torch
import torch.nn as nn
import torchvision.transforms as T
from PIL import Image

sys.path.insert(0, "/home/rahim/exp/Hybrid_TTA")
STYLE_RE = re.compile(r"^([a-z]+)_\d+\.jpg$")
INR = "/home/rahim/exp/Data/imagenet-rendition/imagenet-r"
VAL = "/home/rahim/exp/Data/imagenet/val"
TRAIN = "/home/rahim/exp/Data/imagenet/train"


def wnid_map():
    wnids = sorted(w for w in os.listdir(TRAIN) if w.startswith("n"))
    return {w: i for i, w in enumerate(wnids)}


def load_domain(style, n, tf, w2i):
    xs, ys = [], []
    for wnid in sorted(os.listdir(INR)):
        d = os.path.join(INR, wnid)
        if wnid not in w2i or not os.path.isdir(d):
            continue
        for f in sorted(os.listdir(d)):
            m = STYLE_RE.match(f)
            if m and m.group(1) == style:
                xs.append(tf(Image.open(os.path.join(d, f)).convert("RGB")))
                ys.append(w2i[wnid])
    # class-interleaved subsample
    stride = max(1, len(xs) // n)
    return torch.stack(xs[::stride][:n]), torch.tensor(ys[::stride][:n])


def load_clean(n, tf):
    xs = []
    for dirpath, _d, files in sorted(os.walk(VAL)):
        for f in sorted(files):
            if f.lower().endswith((".jpeg", ".jpg", ".png")):
                xs.append(os.path.join(dirpath, f))
    stride = max(1, len(xs) // n)
    return torch.stack([tf(Image.open(p).convert("RGB")) for p in xs[::stride][:n]])


class BlockStats:
    """Accumulate raw mean, normalized-direction mean, per-position mean."""

    def __init__(self, L):
        self.raw = [None] * L
        self.nrm = [None] * L
        self.pos = [None] * L
        self.n = [0] * L

    def update(self, i, h):                       # h: (B, N, C)
        B = h.shape[0]
        d = torch.nn.functional.normalize(h, dim=-1)
        for name, val in (("raw", h.mean(dim=(0, 1))),
                          ("nrm", d.mean(dim=(0, 1))),
                          ("pos", h.mean(dim=0))):
            store = getattr(self, name)
            store[i] = val if store[i] is None else store[i] + (val - store[i]) * (B / (self.n[i] + B))
        self.n[i] += B


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--domain", default="sketch")
    ap.add_argument("--n", type=int, default=1200)
    ap.add_argument("--arch", default="vit_base_patch16_224.augreg2_in21k_ft_in1k")
    args = ap.parse_args()

    import timm
    torch.set_grad_enabled(False)
    model = timm.create_model(args.arch, pretrained=True).cuda().eval()
    dcfg = timm.data.resolve_data_config({}, model=model)
    tf = T.Compose([T.Resize((224, 224), interpolation=T.InterpolationMode.BICUBIC),
                    T.ToTensor(), T.Normalize(dcfg["mean"], dcfg["std"])])
    w2i = wnid_map()
    xd, yd = load_domain(args.domain, args.n, tf, w2i)
    xc = load_clean(args.n, tf)
    blocks = list(model.blocks)
    L = len(blocks)

    # ---- pass 1: statistics under NO correction -------------------------- #
    dom, clean = BlockStats(L), BlockStats(L)
    def stat_hook(i, store):
        def hook(_m, _inp, out):
            store.update(i, out.detach())
        return hook
    hs = [b.register_forward_hook(stat_hook(i, dom)) for i, b in enumerate(blocks)]
    for i in range(0, len(xd), 64):
        model(xd[i:i + 64].cuda())
    for h in hs:
        h.remove()
    hs = [b.register_forward_hook(stat_hook(i, clean)) for i, b in enumerate(blocks)]
    for i in range(0, len(xc), 64):
        model(xc[i:i + 64].cuda())
    for h in hs:
        h.remove()

    def accuracy(correct_block=None, variant=None):
        handles = []
        if correct_block is not None:
            i = correct_block
            if variant == "raw":
                delta = (dom.raw[i] - clean.raw[i]).cuda()
                fn = lambda out: out - delta
            elif variant == "l2":
                nd = (dom.nrm[i] - clean.nrm[i]).cuda()
                def fn(out, nd=nd):
                    norm = out.norm(dim=-1, keepdim=True)
                    d = out / (norm + 1e-8) - nd
                    return norm * d / (d.norm(dim=-1, keepdim=True) + 1e-8)
            elif variant == "pos":
                delta = (dom.pos[i] - clean.pos[i]).cuda()
                def fn(out, delta=delta):
                    N = out.shape[1]
                    return out - delta[:N]
            handles.append(blocks[i].register_forward_hook(
                lambda _m, _i, out, fn=fn: fn(out)))
        good = 0
        for j in range(0, len(xd), 64):
            logits = model(xd[j:j + 64].cuda())
            good += int((logits.argmax(1).cpu() == yd[j:j + 64]).sum())
        for h in handles:
            h.remove()
        return 100.0 * good / len(xd)

    base = accuracy()
    print(f"{args.domain} ({len(xd)} imgs): raw accuracy {base:.2f}")
    print(f"{'block':>5} {'raw':>7} {'l2':>7} {'pos':>7}")
    best = (base, None, None)
    for i in range(L):
        row = []
        for v in ("raw", "l2", "pos"):
            acc = accuracy(i, v)
            row.append(acc)
            if acc > best[0]:
                best = (acc, i, v)
        print(f"{i:>5} " + " ".join(f"{a:>7.2f}" for a in row))
    print(f"\nbest single-block: block {best[1]} {best[2]} = {best[0]:.2f} "
          f"({best[0] - base:+.2f} over raw)")

    # ---- cumulative late-block correction ---------------------------- #
    # Correcting block i changes block i+1's inputs, so domain statistics
    # for each newly added block are recomputed UNDER the corrections
    # already applied upstream (the clean reference stays uncorrected --
    # it is the target, not a participant).
    for variant in ("raw", "pos"):
        for start in (9, 8, 7):
            fixed = []           # (block_idx, delta) already committed
            def apply_hooks(upto_stats=None):
                hs = []
                for bi, delta in fixed:
                    if variant == "raw":
                        hs.append(blocks[bi].register_forward_hook(
                            lambda _m, _i, out, d=delta: out - d))
                    else:
                        hs.append(blocks[bi].register_forward_hook(
                            lambda _m, _i, out, d=delta: out - d[:out.shape[1]]))
                if upto_stats is not None:
                    st = BlockStats(L)
                    hs.append(blocks[upto_stats].register_forward_hook(
                        stat_hook(upto_stats, st)))
                    return hs, st
                return hs, None
            for bi in range(start, L):
                hs, st = apply_hooks(upto_stats=bi)
                for j in range(0, len(xd), 64):
                    model(xd[j:j + 64].cuda())
                for h in hs:
                    h.remove()
                if variant == "raw":
                    delta = (st.raw[bi] - clean.raw[bi]).cuda()
                else:
                    delta = (st.pos[bi] - clean.pos[bi]).cuda()
                fixed.append((bi, delta))
            hs, _ = apply_hooks()
            good = 0
            for j in range(0, len(xd), 64):
                logits = model(xd[j:j + 64].cuda())
                good += int((logits.argmax(1).cpu() == yd[j:j + 64]).sum())
            for h in hs:
                h.remove()
            acc = 100.0 * good / len(xd)
            print(f"cumulative {variant} blocks {start}-11: {acc:.2f} ({acc - base:+.2f})")


if __name__ == "__main__":
    main()
