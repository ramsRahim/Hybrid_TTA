"""H6: clean-source reference moments of the classifier INPUT feature.

The FINAL_SITE correction (core/adapter/protoneo.py, _install_final_site)
maps a domain's running mean (and optionally scale) of the penultimate / CLS
feature onto the mean (scale) the frozen classifier expects. BatchNorm sites
ship that reference in their buffers; the classifier input does not, so it
comes from one offline pass over UNLABELED CLEAN images:
  - WRN / ResNeXt: the CIFAR-10 / CIFAR-100 TRAIN split (the corrupted test
    streams have no clean counterpart here);
  - ViT / ResNet-50: the ImageNet TRAIN split (IMAGENET_CLEAN_ROOT), exactly
    as calibrate_vit_blocks.py / calibrate_sites.py draw theirs.
Preprocessing matches the test streams: raw [0,1] tensors for CIFAR
(robustbench), Resize(224, bicubic) + Normalize(model mean/std) for timm.

Saves {"mu": E[h] (D,), "sq": E[h^2] (D,)} to ckpt/ln_stats/final_<backbone>.pt.

Usage: python calibrate_final_site.py --backbone {wrn,resnext,vit,resnet50} [--n N]
"""
import argparse
import os

import torch
import torch.nn as nn
import torchvision.transforms as T

from calibrate_sites import clean_imagenet


def clean_cifar_train(n, which):
    import torchvision
    cls = torchvision.datasets.CIFAR10 if which == "cifar10" else torchvision.datasets.CIFAR100
    ds = cls("/home/rahim/exp/Data", train=True, download=False, transform=T.ToTensor())
    idx = list(range(0, len(ds), max(1, len(ds) // n)))[:n]
    return torch.stack([ds[i][0] for i in idx])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", choices=["wrn", "resnext", "vit", "deit", "resnet50"], required=True)
    ap.add_argument("--n", type=int, default=0, help="images (0 = 10000 CIFAR / 5000 ImageNet)")
    ap.add_argument("--ckpt", default="ckpt")
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--arch", default="", help="any timm ImageNet classifier (overrides --backbone's arch map)")
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    torch.set_grad_enabled(False)

    if args.backbone in ("wrn", "resnext"):
        from robustbench.utils import load_model
        from robustbench.model_zoo.enums import ThreatModel
        arch, dset = (("Standard", "cifar10") if args.backbone == "wrn"
                      else ("Hendrycks2020AugMix_ResNeXt", "cifar100"))
        model = load_model(arch, args.ckpt, dset, ThreatModel.corruptions).cuda().eval()
        x = clean_cifar_train(args.n or 10000, dset)
        source = f"{dset} train split"
    else:
        import timm
        arch = args.arch or {"vit": "vit_base_patch16_224.augreg2_in21k_ft_in1k",
                             "deit": "deit_base_patch16_224.fb_in1k",
                             "resnet50": "resnet50.a1_in1k"}[args.backbone]
        model = timm.create_model(arch, pretrained=True).cuda().eval()
        dcfg = timm.data.resolve_data_config({}, model=model)
        x = clean_imagenet(args.n or 5000, dcfg["input_size"][1], dcfg["mean"], dcfg["std"])
        source = os.environ.get("IMAGENET_CLEAN_ROOT", "/home/rahim/exp/Data/imagenet/train")

    # the same module the adapter hooks: the last nn.Linear in module order
    head = None
    for _, m in model.named_modules():
        if isinstance(m, nn.Linear):
            head = m
    assert head is not None, "no linear classifier head found"
    acc = {"sum": None, "sq": None, "n": 0}

    def hook(_m, inputs, _out):
        h = inputs[0].detach().double()
        s, q = h.sum(dim=0), h.pow(2).sum(dim=0)
        acc["sum"] = s if acc["sum"] is None else acc["sum"] + s
        acc["sq"] = q if acc["sq"] is None else acc["sq"] + q
        acc["n"] += h.shape[0]
    head.register_forward_hook(hook)

    for j in range(0, len(x), args.batch):
        model(x[j:j + args.batch].cuda())
    mu = (acc["sum"] / acc["n"]).float().cpu()
    sq = (acc["sq"] / acc["n"]).float().cpu()
    var = (sq - mu.pow(2)).clamp_min(0)
    out = args.out or os.path.join(args.ckpt, "ln_stats", f"final_{args.backbone}.pt")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    torch.save({"backbone": args.backbone, "arch": arch, "n_images": acc["n"], "source": source,
                "mu": mu, "sq": sq}, out)
    print(f"{args.backbone} ({arch}): {acc['n']} clean images from {source}")
    print(f"  feature dim {mu.numel()}, |mu| {float(mu.norm()):.3f}, mean |mu_d| {float(mu.abs().mean()):.4f}, "
          f"mean std_d {float(var.sqrt().mean()):.4f}")
    print(f"saved {out}")


if __name__ == "__main__":
    main()
