"""Generate full-resolution ImageNet-C from the local ImageNet val set,
using the official `imagecorruptions` package (Hendrycks & Dietterich).

Protocol matches the released benchmark: center-crop 224 AFTER resizing the
short side to 256, then corrupt at the requested severity. Output layout is
what core/data/datasets/imagenet_c.py expects:
    <out>/<corruption>/<severity>/<wnid>/<image>.JPEG
A deterministic, class-balanced subset of val is used (first N/1000 images
per wnid in sorted order), identical across corruptions so recurring
streams revisit the same images.
"""
import argparse, os, sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from PIL import Image

VAL = "/home/rahim/exp/Data/imagenet/val"


def image_list(per_class):
    out = []
    for wnid in sorted(os.listdir(VAL)):
        d = os.path.join(VAL, wnid)
        if not os.path.isdir(d):
            continue
        for f in sorted(os.listdir(d))[:per_class]:
            out.append((wnid, f))
    return out


def prep(path):
    im = Image.open(path).convert("RGB")
    w, h = im.size
    s = 256 / min(w, h)
    im = im.resize((round(w * s), round(h * s)), Image.BILINEAR)
    w, h = im.size
    l, t = (w - 224) // 2, (h - 224) // 2
    return np.asarray(im.crop((l, t, l + 224, t + 224)))


def work(args):
    corruption, severity, out_root, chunk = args
    from imagecorruptions import corrupt
    n = 0
    for wnid, fname in chunk:
        dst_dir = os.path.join(out_root, corruption, str(severity), wnid)
        dst = os.path.join(dst_dir, fname)
        if os.path.exists(dst):
            continue
        os.makedirs(dst_dir, exist_ok=True)
        x = prep(os.path.join(VAL, wnid, fname))
        y = corrupt(x, corruption_name=corruption, severity=severity)
        Image.fromarray(y).save(dst, quality=95)
        n += 1
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/home/rahim/exp/Data/ImageNet-C-full")
    ap.add_argument("--per-class", type=int, default=5,
                    help="images per wnid (5 -> 5000 per corruption)")
    ap.add_argument("--severity", type=int, default=5)
    ap.add_argument("--corruptions", nargs="+", required=True)
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()

    imgs = image_list(args.per_class)
    print(f"{len(imgs)} images per corruption "
          f"x {len(args.corruptions)} corruptions, severity {args.severity}")
    chunks = [imgs[i::args.workers] for i in range(args.workers)]
    for c in args.corruptions:
        jobs = [(c, args.severity, args.out, ch) for ch in chunks]
        with ProcessPoolExecutor(args.workers) as ex:
            done = sum(ex.map(work, jobs))
        print(f"{c}: {done} new images", flush=True)


if __name__ == "__main__":
    main()
