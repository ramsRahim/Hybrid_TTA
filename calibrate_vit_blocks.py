"""Calibration for the ViT late-block cache: clean per-position statistics
at every transformer block output.

The oracle layer sweep (diag_vit_layers.py) showed correctable signal lives
at the LAST few block outputs (8-11 on ViT-B), that correcting early blocks
is harmful, and that per-position means beat per-channel ones. This script
records, from unlabeled clean images, each block's per-position mean
(N x C) and per-channel mean (C), which the adapter uses as the reference
the cached domain statistics are mapped onto.

`--degrade 64` first downsamples images to 64px and back up, producing a
reference whose preprocessing matches upsampled benchmarks such as
Tiny-ImageNet-C (the LN-stats experiment showed a real-resolution reference
is wrong for those).

Usage:
    python calibrate_vit_blocks.py --arch vit_base_patch16_224.augreg2_in21k_ft_in1k
    python calibrate_vit_blocks.py --arch ... --degrade 64
"""
import argparse
import os
import random

import torch
import torchvision.transforms as T
from PIL import Image


def image_paths(root, n):
    paths = []
    for dirpath, _dirs, files in os.walk(root):
        for f in files:
            if f.lower().endswith((".jpeg", ".jpg", ".png")):
                paths.append(os.path.join(dirpath, f))
    # same draw rule as calibrate_sites.clean_imagenet: seeded shuffle, optional offset (disjoint draws)
    random.Random(int(os.environ.get("CLEAN_DRAW_SEED", "0"))).shuffle(paths)
    off = int(os.environ.get("CLEAN_DRAW_OFFSET", "0"))
    return paths[off:off + n]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", required=True)
    ap.add_argument("--data", default="/home/rahim/exp/Data/imagenet/train",
                    help="clean images for the reference; the TRAINING split, so no test-stream image has a clean counterpart here")
    ap.add_argument("--n", type=int, default=5000)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--degrade", type=int, default=0)
    ap.add_argument("--out", default="",
                    help="output file (default ckpt/ln_stats/<arch>_blocks[_deg<d>].pt). The file also carries "
                         "the per-position/per-channel SECOND raw moments (pos_sq, raw_sq) the VIT_SCALE "
                         "transport needs; write them to a separate _sq.pt so the mean-only reference is untouched")
    args = ap.parse_args()

    import timm
    torch.set_grad_enabled(False)
    model = timm.create_model(args.arch, pretrained=True).cuda().eval()
    from core.adapter.protoneo import _transformer_blocks
    assert _transformer_blocks(model) is not None, f"{args.arch} has no transformer blocks"
    dcfg = timm.data.resolve_data_config({}, model=model)
    steps = []
    if args.degrade:
        steps.append(T.Resize((args.degrade, args.degrade),
                              interpolation=T.InterpolationMode.BILINEAR))
    steps += [T.Resize((dcfg["input_size"][1], dcfg["input_size"][2]),
                       interpolation=T.InterpolationMode.BICUBIC),
              T.ToTensor(), T.Normalize(dcfg["mean"], dcfg["std"])]
    tf = T.Compose(steps)

    blocks = _transformer_blocks(model)
    pos = [None] * len(blocks)
    raw = [None] * len(blocks)
    pos_sq = [None] * len(blocks)     # E[x^2], same reduction as pos / raw
    raw_sq = [None] * len(blocks)
    seen = [0] * len(blocks)

    def mk(i):
        def hook(_m, _inp, out):
            B = out.shape[0]
            red = tuple(range(out.dim() - 1))          # all but channels (tokens or H, W)
            p, r = out.mean(dim=0), out.mean(dim=red)
            p2, r2 = out.pow(2).mean(dim=0), out.pow(2).mean(dim=red)
            w = B / (seen[i] + B)
            pos[i] = p if pos[i] is None else pos[i] + (p - pos[i]) * w
            raw[i] = r if raw[i] is None else raw[i] + (r - raw[i]) * w
            pos_sq[i] = p2 if pos_sq[i] is None else pos_sq[i] + (p2 - pos_sq[i]) * w
            raw_sq[i] = r2 if raw_sq[i] is None else raw_sq[i] + (r2 - raw_sq[i]) * w
            seen[i] += B
        return hook
    for i, b in enumerate(blocks):
        b.register_forward_hook(mk(i))

    paths = image_paths(args.data, args.n)
    tag = f"_deg{args.degrade}" if args.degrade else ""
    print(f"{args.arch}: {len(blocks)} blocks, {len(paths)} images{tag}")
    for i in range(0, len(paths), args.batch):
        chunk = [tf(Image.open(p).convert("RGB")) for p in paths[i:i + args.batch]]
        model(torch.stack(chunk).cuda())

    out = args.out or os.path.join("ckpt", "ln_stats", f"{args.arch}_blocks{tag}.pt")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    torch.save({"arch": args.arch, "n_images": len(paths), "degrade": args.degrade,
                "pos": [p.cpu() for p in pos], "raw": [r.cpu() for r in raw],
                "pos_sq": [p.cpu() for p in pos_sq], "raw_sq": [r.cpu() for r in raw_sq]}, out)
    print(f"saved {out} (pos {tuple(pos[0].shape)}, raw {tuple(raw[0].shape)})")


if __name__ == "__main__":
    main()
