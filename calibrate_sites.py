"""Label-free site selection by paired-agreement probing.

The deployable question is: at which sites does applying a shift correction
help, and at which does it hurt? Labels are not available, but a perfect
proxy pair is: take unlabeled clean images, make synthetically shifted
copies, and score a corrected forward pass on the shifted copy by its
AGREEMENT with the model's own prediction on the clean original. Agreement
with the clean prediction tracks accuracy without ever touching a label.

Procedure, per candidate site b:
  1. delta_b = stats(shifted set) - stats(clean set) at site b
     (per-channel for BN sites, per-token-position for transformer blocks
      -- the same statistic the adapter caches there)
  2. re-run the shifted set with  x_b <- x_b - delta_b  at site b alone
  3. gain(b) = agreement(corrected, clean prediction)
             - agreement(uncorrected, clean prediction)
Sites with gain > 0 are selected. A random-direction churn probe was tried
first and FAILED validation (it ranked ViT's harmful early blocks highest):
harm comes from the actual delta's entanglement with content, so the probe
must use the actual delta.

The synthetic shifts (uniform noise, box blur) are deliberately not drawn
from any benchmark's corruption set.

Usage: python calibrate_sites.py --backbone {wrn,vit,convnext,swin}
"""
import argparse
import os
import random

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as T
from PIL import Image


def clean_cifar(n, which="cifar10"):
    import torchvision
    cls = torchvision.datasets.CIFAR10 if which == "cifar10" else torchvision.datasets.CIFAR100
    ds = cls("/home/rahim/exp/Data", train=False,
             download=False, transform=T.ToTensor())
    idx = list(range(0, len(ds), max(1, len(ds) // n)))[:n]
    return torch.stack([ds[i][0] for i in idx])


def clean_imagenet(n, size, mean, std, root=None):
    # Calibration images come from the TRAINING split so that no clean
    # counterpart of a test-stream image (ImageNet-C = corrupted val) is used.
    root = root or os.environ.get("IMAGENET_CLEAN_ROOT", "/home/rahim/exp/Data/imagenet/train")
    paths = []
    for dirpath, _d, files in os.walk(root):
        for f in files:
            if f.lower().endswith((".jpeg", ".jpg", ".png")):
                paths.append(os.path.join(dirpath, f))
    random.Random(0).shuffle(paths)
    tf = T.Compose([T.Resize((size, size), interpolation=T.InterpolationMode.BICUBIC),
                    T.ToTensor(), T.Normalize(mean, std)])
    return torch.stack([tf(Image.open(p).convert("RGB")) for p in paths[:n]])


# Two families, because block E showed the answer depends on which one you
# probe with: corruption-like shifts favour early+mid ViT blocks, style-like
# shifts favour late blocks only. A probe using just one family predicts the
# wrong site set for the other.
SHIFT_FAMILY = {"unoise": "pixel", "boxblur": "pixel",
                "posterize": "style", "graysketch": "style"}


def synth_shift(x, kind, gen):
    """Generic synthetic shifts, deliberately outside benchmark corruption sets."""
    if kind == "unoise":
        return (x + (torch.rand(x.shape, generator=gen) - 0.5) * 0.35).clamp_(-5, 5)
    if kind == "boxblur":
        k = torch.ones(x.shape[1], 1, 3, 3) / 9.0
        return F.conv2d(F.pad(x, (1, 1, 1, 1), mode="reflect"), k, groups=x.shape[1])
    if kind == "posterize":       # cartoon-like: collapse tonal detail
        s = float(x.std()) * 0.75
        return torch.round(x / s) * s
    if kind == "graysketch":      # sketch-like: drop colour, emphasise edges
        g = x.mean(dim=1, keepdim=True).expand_as(x).contiguous()
        k = torch.ones(x.shape[1], 1, 3, 3) / 9.0
        lo = F.conv2d(F.pad(g, (1, 1, 1, 1), mode="reflect"), k, groups=x.shape[1])
        return (g + 1.5 * (g - lo)).clamp_(-5, 5)
    raise ValueError(kind)


def candidate_sites(model):
    sites = []
    if hasattr(model, "blocks"):
        for i, b in enumerate(model.blocks):
            sites.append((f"block{i}", b, "block"))
    else:
        for name, m in model.named_modules():
            if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d)):
                sites.append((name, m, "bn"))
    return sites


def site_stat(out, kind):
    o = out if not isinstance(out, tuple) else out[0]
    if kind == "block":                       # (B, N, C) -> per-position mean
        return o.float().mean(dim=0)
    dims = [0] + list(range(2, o.dim()))      # BN: per-channel mean
    return o.float().mean(dim=dims)


def apply_delta(out, delta, kind):
    o = out if not isinstance(out, tuple) else out[0]
    if kind == "block":
        o2 = o - delta[: o.shape[1]].to(o.dtype)
    else:
        shape = [1, -1] + [1] * (o.dim() - 2)
        o2 = o - delta.view(shape).to(o.dtype)
    return o2 if not isinstance(out, tuple) else (o2,) + out[1:]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", choices=["wrn", "resnext", "vit", "convnext", "swin", "resnet50"], required=True)
    ap.add_argument("--n", type=int, default=768)
    ap.add_argument("--criterion", default="agreement",
                    choices=["agreement", "shiftmag"],
                    help="agreement: paired-agreement probe (ours). "
                         "shiftmag: rank sites by normalised shift magnitude "
                         "||dmu|| / ||sigma||, the criterion prior "
                         "normalisation-selection work (TTN, GALA, "
                         "channel-selective BN) keys on. Size-matched to the "
                         "agreement probe's selection for a like-for-like test.")
    ap.add_argument("--contam-frac", type=float, default=0.0,
                    help="Blob-realistic content control. 0 = legacy 50/50 "
                         "class-disjoint split. >0: measure contamination "
                         "harm against a FEW-CLASS subset holding this "
                         "fraction of the images (repeated over random "
                         "subsets), matching the class concentration a "
                         "temporally correlated stream actually feeds the "
                         "estimator. Sites whose statistics are class-"
                         "dominated (high between-class rank, cf. MM++) are "
                         "penalised in proportion to how badly a label blob "
                         "would contaminate their running mean.")
    ap.add_argument("--contam-reps", type=int, default=4)
    ap.add_argument("--match-size", type=int, default=0,
                    help="shiftmag only: keep this many sites (0 = read the "
                         "agreement probe's count from the saved file)")
    args = ap.parse_args()

    torch.set_grad_enabled(False)
    if args.backbone in ("wrn", "resnext"):
        from robustbench.utils import load_model
        from robustbench.model_zoo.enums import ThreatModel
        arch, dset = (("Standard", "cifar10") if args.backbone == "wrn"
                      else ("Hendrycks2020AugMix_ResNeXt", "cifar100"))
        model = load_model(arch, "/home/rahim/exp/Hybrid_TTA/ckpt", dset,
                           ThreatModel.corruptions).cuda().eval()
        x = clean_cifar(args.n, dset)
    else:
        import timm
        arch = {"vit": "vit_base_patch16_224.augreg2_in21k_ft_in1k",
                "convnext": "convnext_tiny.fb_in1k",
                "resnet50": "resnet50.a1_in1k",
                "swin": "swin_tiny_patch4_window7_224.ms_in1k"}[args.backbone]
        model = timm.create_model(arch, pretrained=True).cuda().eval()
        dcfg = timm.data.resolve_data_config({}, model=model)
        x = clean_imagenet(args.n, dcfg["input_size"][1], dcfg["mean"], dcfg["std"])

    sites = candidate_sites(model)

    def preds_and_stats(inp, collect=False, correction=None):
        stats = {i: None for i in range(len(sites))} if collect else None
        seen = {i: 0 for i in range(len(sites))} if collect else None
        hooks = []
        if collect:
            for i, (_n, mod, kind) in enumerate(sites):
                def mk(i, kind):
                    def hook(_m, _i, out):
                        s = site_stat(out, kind)
                        B = (out if not isinstance(out, tuple) else out[0]).shape[0]
                        w = B / (seen[i] + B)
                        stats[i] = s if stats[i] is None else stats[i] + (s - stats[i]) * w
                        seen[i] += B
                    return hook
                hooks.append(mod.register_forward_hook(mk(i, kind)))
        if correction is not None:
            pairs = correction if isinstance(correction, list) else [correction]
            for i, delta in pairs:
                _n, mod, kind = sites[i]
                hooks.append(mod.register_forward_hook(
                    lambda _m, _i, out, d=delta, k=kind: apply_delta(out, d, k)))
        preds = []
        for j in range(0, len(inp), 64):
            preds.append(model(inp[j:j + 64].cuda()).argmax(1).cpu())
        for h in hooks:
            h.remove()
        return torch.cat(preds), stats

    if args.criterion == "shiftmag":
        # Rank by how far each site's statistics MOVE under shift, relative to
        # the site's own spread -- no agreement signal, no content control.
        mags = {}
        for shift in ("unoise", "boxblur"):
            gen = torch.Generator().manual_seed(7)
            xs = synth_shift(x, shift, gen)
            _pc, cst = preds_and_stats(x, collect=True)
            _ps, sst = preds_and_stats(xs, collect=True)
            for i, (name, _m, _k) in enumerate(sites):
                d = (sst[i] - cst[i]).float()
                scale = cst[i].float().std().clamp_min(1e-6)
                mags.setdefault(name, []).append(float(d.norm() / scale))
        score = {n: sum(v) / len(v) for n, v in mags.items()}
        k = args.match_size
        if k == 0:
            prev = torch.load(os.path.join("ckpt", "ln_stats",
                                           f"sites_{args.backbone}.pt"),
                              map_location="cpu")
            k = len(prev["selected"])
        ranked = sorted(score, key=lambda n: -score[n])
        sel = ranked[:k]
        out = os.path.join("ckpt", "ln_stats", f"sites_{args.backbone}_shiftmag.pt")
        torch.save({"backbone": args.backbone, "selected": sel,
                    "scores": score, "criterion": "normalised shift magnitude"}, out)
        print(f"shift-magnitude criterion: kept {k}/{len(sites)}")
        for n in ranked[:6]:
            print(f"   {n:<24}{score[n]:>9.3f}")
        print(f"saved {out}")
        return

    print(f"{args.backbone}: {len(sites)} sites, {len(x)} paired images")
    results = {name: [] for name, _m, _k in sites}
    shifts_run = []
    for shift in ("unoise", "boxblur", "posterize", "graysketch"):
        gen = torch.Generator().manual_seed(7)
        xs = synth_shift(x, shift, gen)
        shifts_run.append(shift)
        pred_clean, clean_stats = preds_and_stats(x, collect=True)
        pred_shift, shift_stats = preds_and_stats(xs, collect=True)
        agree0 = float((pred_shift == pred_clean).float().mean())
        print(f"\n[{shift}] baseline agreement with clean predictions: {agree0:.3f}")
        print(f"{'site':<22} {'gain':>8}")
        for i, (name, _m, kind) in enumerate(sites):
            delta = (shift_stats[i] - clean_stats[i]).cuda()
            pred_corr, _ = preds_and_stats(xs, correction=(i, delta))
            gain = float((pred_corr == pred_clean).float().mean()) - agree0
            results[name].append(gain)
            print(f"{name:<22} {gain:>+8.4f}")

    # ---- content-contamination control --------------------------------- #
    # In deployment the domain delta is UNPAIRED: the domain's content mix
    # differs from the calibration set's. Mimic that with a delta between
    # two class-disjoint halves of the CLEAN set (split by the model's own
    # predictions -- label-free). This delta contains zero real shift, only
    # content difference; applying it is pure harm, and the harm per site
    # measures how contaminated that site's deployed estimate will be.
    pred_all, _ = preds_and_stats(x)
    content = {name: 0.0 for name, _m, _k in sites}
    if args.contam_frac <= 0:
        splits = [(pred_all % 2 == 0)]
        print("\n[content control] class-disjoint clean split")
    else:
        # Few-class subsets: pick predicted classes until ~contam_frac of the
        # images are covered. This is the regime a correlated stream imposes.
        g = torch.Generator().manual_seed(11)
        classes = pred_all.unique()
        target = int(args.contam_frac * len(x))
        splits = []
        for r in range(args.contam_reps):
            perm = classes[torch.randperm(len(classes), generator=g)]
            mask = torch.zeros(len(x), dtype=torch.bool)
            for c in perm:
                mask |= (pred_all == c)
                if int(mask.sum()) >= target:
                    break
            splits.append(mask)
        print(f"\n[content control] blob-realistic: {args.contam_reps} few-class "
              f"subsets of ~{target} images ({args.contam_frac:.0%})")
    print(f"{'site':<22} {'harm':>8}")
    for maskA in splits:
        xA, xB = x[maskA], x[~maskA]
        _pA, statsA = preds_and_stats(xA, collect=True)
        _pB, statsB = preds_and_stats(xB, collect=True)
        predA_base, _ = preds_and_stats(xA)
        for i, (name, _m, kind) in enumerate(sites):
            delta = (statsA[i] - statsB[i]).cuda()
            predA_corr, _ = preds_and_stats(xA, correction=(i, delta))
            content[name] += (float((predA_corr == predA_base).float().mean()) - 1.0) / len(splits)
    for name, _m, _k in sites:
        print(f"{name:<22} {content[name]:>+8.4f}")

    order = [k for k in SHIFT_FAMILY if k in shifts_run]
    fams = ["pixel", "style"]
    sel = {f: [] for f in fams}
    sel["all"] = []
    print("\nnet score = mean shift gain + content harm; selected where net > 0")
    print(f"{'site':<22} " + " ".join(f"{f:>9}" for f in fams) + f"{'all':>9}   selected")
    for name, gains in results.items():
        per = {}
        for f in fams:
            g = [gains[i] for i, k in enumerate(order) if SHIFT_FAMILY[k] == f]
            per[f] = (sum(g) / len(g) if g else 0.0) + content[name]
            if per[f] > 0:
                sel[f].append(name)
        allnet = sum(per[f] for f in fams) / len(fams)
        if allnet > 0:
            sel["all"].append(name)
        tag = ",".join(f for f in fams if name in sel[f])
        print(f"{name:<22} " + " ".join(f"{per[f]:>+9.4f}" for f in fams)
              + f"{allnet:>+9.4f}   {tag}")
    suffix = "_blob" if args.contam_frac > 0 else ""
    out = os.path.join("ckpt", "ln_stats", f"sites_{args.backbone}{suffix}.pt")
    torch.save({"backbone": args.backbone, "gains": results, "shifts": order,
                "content_harm": content, "selected": sel["all"],
                "selected_by_family": {f: sel[f] for f in fams}}, out)
    for f in fams + ["all"]:
        print(f"  {f:<6}: {sel[f]}")

    # ---- set-level adjudication ------------------------------------------ #
    # Sites are not independent: correcting a set is not the sum of correcting
    # each alone. Score candidate SETS with the same paired-agreement probe,
    # including the full set, so "prune" vs "keep everything" is itself decided
    # by the criterion rather than assumed.
    all_names = [n for n, _m, _k in sites]
    idx_of = {n: i for i, n in enumerate(all_names)}
    ranked = sorted(all_names, key=lambda n: -(sum(results[n]) / len(results[n]) + content[n]))
    cands = {"full": all_names, "pixel": sel["pixel"], "style": sel["style"], "all": sel["all"]}
    for k in (len(all_names) // 2, (3 * len(all_names)) // 4):
        if k > 0:
            cands[f"top{k}"] = ranked[:k]
    print("\nset-level probe (self-consistent deltas, whole set corrected):")
    print(f"{'set':<10}{'sites':>6}" + "".join(f"{k:>11}" for k in order) + f"{'mean':>9}")
    set_scores = {}

    def set_gain(names, shift, iters=3, scale=0.9):
        """Agreement gain from correcting a whole SET.

        Deltas must be self-consistent: the adapter records each site's
        statistics UNDER the corrections applied upstream, so a delta measured
        with everything uncorrected over-corrects when the whole set is applied
        at once. Iterate to the fixed point instead, and scale by the adapter's
        blend cap rather than assuming full displacement.
        """
        gen2 = torch.Generator().manual_seed(7)
        xs = synth_shift(x, shift, gen2)
        pc, cst = preds_and_stats(x, collect=True)
        ps, _ = preds_and_stats(xs)
        base = float((ps == pc).float().mean())
        ids = [idx_of[n] for n in names]
        delta = {i: None for i in ids}
        for _ in range(iters):
            corr = [(i, delta[i].cuda()) for i in ids if delta[i] is not None]
            _p, sst = preds_and_stats(xs, collect=True, correction=corr or None)
            for i in ids:                       # residual under current corrections
                resid = (sst[i] - cst[i]).cpu() * scale
                delta[i] = resid if delta[i] is None else delta[i] + resid
        corr = [(i, delta[i].cuda()) for i in ids]
        pcorr, _ = preds_and_stats(xs, correction=corr)
        return float((pcorr == pc).float().mean()) - base

    for cname, names in cands.items():
        if not names:
            continue
        per = [set_gain(names, shift) for shift in order]
        set_scores[cname] = sum(per) / len(per)
        print(f"{cname:<10}{len(names):>6}" + "".join(f"{v:>+11.4f}" for v in per)
              + f"{set_scores[cname]:>+9.4f}")
    winner = max(set_scores, key=set_scores.get)
    print(f"\n  set-level winner: {winner}  ({set_scores[winner]:+.4f})")
    if winner == "full":
        print("  -> criterion says KEEP ALL SITES for this backbone")
    torch.save({"backbone": args.backbone, "gains": results, "shifts": order,
                "content_harm": content, "selected": sel["all"],
                "selected_by_family": {f: sel[f] for f in fams},
                "set_scores": set_scores, "set_winner": winner,
                "selected_set": cands[winner]}, out)
    print(f"saved {out}")
    return

    print("\nselected sites (mean gain > 0 across both shifts):")
    selected = [n for n, gains in results.items() if sum(gains) / len(gains) > 0]
    print("  " + (", ".join(selected) if selected else "(none)"))
    out = os.path.join("ckpt", "ln_stats", f"sites_{args.backbone}.pt")
    torch.save({"backbone": args.backbone, "gains": results, "selected": selected}, out)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
