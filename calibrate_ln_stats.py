"""One-time calibration: source statistics at every LayerNorm site.

BatchNorm backbones ship their source activation statistics in the BN
buffers, which is what the deep cache maps domain statistics onto. LayerNorm
backbones ship none, so this script computes them once from UNLABELED clean
images (labels are never read) and saves them next to the checkpoints. The
adapter then treats LN sites exactly like BN sites: map the cached domain
distribution onto the source one.

Sites, traversal order, and channel-axis handling replicate the adapter's
(`ProtoNEO._channel_dims`), so index i here is index i at test time.

Usage:
    python calibrate_ln_stats.py --arch vit_base_patch16_224.augreg2_in21k_ft_in1k \
        --data /home/rahim/exp/Data/imagenet/val --n 10000
"""
import argparse
import os
import random

import torch
import torch.nn as nn
import torchvision.transforms as T
from PIL import Image

from core.adapter.protoneo import ProtoNEO


def image_paths(root, n):
    paths = []
    for dirpath, _dirs, files in os.walk(root):
        for f in files:
            if f.lower().endswith((".jpeg", ".jpg", ".png")):
                paths.append(os.path.join(dirpath, f))
    random.Random(0).shuffle(paths)
    return paths[:n]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", required=True)
    ap.add_argument("--data", default="/home/rahim/exp/Data/imagenet/val")
    ap.add_argument("--n", type=int, default=10000)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    import timm
    torch.set_grad_enabled(False)
    model = timm.create_model(args.arch, pretrained=True).cuda().eval()
    dcfg = timm.data.resolve_data_config({}, model=model)
    tf = T.Compose([
        T.Resize((dcfg["input_size"][1], dcfg["input_size"][2]),
                 interpolation=T.InterpolationMode.BICUBIC),
        T.ToTensor(), T.Normalize(dcfg["mean"], dcfg["std"])])

    sites, sums, sqs, cnt = [], [], [], []
    def mk(idx, ch):
        def hook(_m, _i, out):
            o = out if not isinstance(out, tuple) else out[0]
            dims, _ = ProtoNEO._channel_dims(o, ch)
            if dims is None:
                return
            k = 1
            for d in dims:
                k *= o.shape[d]
            sums[idx] += o.sum(dims).double()
            sqs[idx] += o.pow(2).sum(dims).double()
            cnt[idx] += k
        return hook

    for m in model.modules():
        if isinstance(m, nn.LayerNorm) and len(m.normalized_shape) == 1:
            ch = m.normalized_shape[0]
            idx = len(sites)
            sites.append(ch)
            sums.append(torch.zeros(ch, dtype=torch.float64, device="cuda"))
            sqs.append(torch.zeros(ch, dtype=torch.float64, device="cuda"))
            cnt.append(0)
            m.register_forward_hook(mk(idx, ch))
    assert sites, f"no 1-D LayerNorm sites in {args.arch}"

    paths = image_paths(args.data, args.n)
    assert paths, f"no images under {args.data}"
    print(f"{args.arch}: {len(sites)} LN sites, calibrating on {len(paths)} images")
    for i in range(0, len(paths), args.batch):
        chunk = [tf(Image.open(p).convert("RGB")) for p in paths[i:i + args.batch]]
        model(torch.stack(chunk).cuda())

    mu = [(s / c).float().cpu() for s, c in zip(sums, cnt)]
    sq = [(q / c).float().cpu() for q, c in zip(sqs, cnt)]
    out = args.out or os.path.join("ckpt", "ln_stats", f"{args.arch}.pt")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    torch.save({"arch": args.arch, "sites": sites, "mu": mu, "sq": sq,
                "n_images": len(paths)}, out)
    var0 = (sq[0] - mu[0] ** 2)
    print(f"saved {out}  (site0: mu norm {mu[0].norm():.2f}, "
          f"var range {var0.min():.3f}..{var0.max():.3f})")


if __name__ == "__main__":
    main()
