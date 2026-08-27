"""Measure the runtime cost of adaptation: latency and adaptation-state size.

Each method is timed in its own subprocess. Measuring several methods in one
process is not sound here: the first one absorbs CUDA context creation and
cuDNN autotuning, which made earlier runs report adaptation methods as
*faster* than plain inference.

State size counts everything the method carries beyond the frozen source
model: caches, memory banks, teacher/anchor model copies, and optimizer
moments. Note that registered submodules live in ``Module._modules``, not in
``__dict__`` -- walking ``vars()`` alone silently misses teacher copies,
which are the dominant cost for mean-teacher methods.

Usage:
    python bench_cost.py --dataset cifar10 --batch 128 --batches 60
"""
import argparse
import json
from collections import deque
import subprocess
import sys

import torch

METHODS = [
    # Plain inference, no adapter at all. Using an adapter with its
    # correction disabled would still pay for signatures and EMA updates,
    # making genuinely cheaper methods look faster than "source".
    ("inference", None, []),
    ("NEO", "protoneo", ["ADAPTER.PROTONEO.MODE", "neo",
                         "ADAPTER.PROTONEO.DEEP", "False"]),
    ("SN-global", "protoneo", ["ADAPTER.PROTONEO.MODE", "neo"]),
    ("StreamNorm", "protoneo", ["ADAPTER.PROTONEO.MODE", "proto"]),
    ("BN-adapt", "bnadapt", []),
    ("T3A", "t3a", []),
    ("LAME", "lame", []),
    ("RoTTA", "rotta", []),
]


def tensor_bytes(x):
    return x.numel() * x.element_size() if torch.is_tensor(x) else 0


def state_bytes(adapter):
    """Bytes of adaptation state beyond the frozen source model."""
    total = 0
    seen = set()

    def walk(obj, depth=0):
        nonlocal total
        if depth > 5 or id(obj) in seen:
            return
        seen.add(id(obj))
        if torch.is_tensor(obj):
            total += tensor_bytes(obj)
        elif isinstance(obj, (list, tuple, set, deque)):
            for v in obj:
                walk(v, depth + 1)
        elif isinstance(obj, dict):
            for v in obj.values():
                walk(v, depth + 1)
        elif hasattr(obj, "__dict__") and not isinstance(obj, torch.nn.Module):
            for v in vars(obj).values():
                walk(v, depth + 1)

    # Registered submodules (teacher/anchor copies) -- NOT in __dict__.
    # Adapters alias the frozen model's classifier head as an attribute,
    # which registers it as a second child; counting it would charge every
    # forward-only method for parameters it does not own (3 MB on a
    # 1000-way ViT head, asymmetric across the table).
    owned = {id(p) for p in adapter.model.parameters()} | \
            {id(b) for b in adapter.model.buffers()}
    for name, sub in adapter.named_children():
        if name == "model":
            continue  # the frozen source model itself
        total += sum(tensor_bytes(p) for p in sub.parameters() if id(p) not in owned)
        total += sum(tensor_bytes(b) for b in sub.buffers() if id(b) not in owned)

    # Plain attributes: caches, banks, prototypes, snapshots.
    for name, value in vars(adapter).items():
        if name in ("cfg", "logger", "_holder", "optimizer") or name.startswith("_"):
            continue
        if isinstance(value, torch.nn.Module):
            continue  # handled above
        walk(value)

    if getattr(adapter, "optimizer", None) is not None:
        for group in adapter.optimizer.param_groups:
            for p in group["params"]:
                total += 3 * tensor_bytes(p)  # grad + two Adam moments
    return total


def run_one(name, adapter_cfg, opts, dataset, batch, batches):
    """Timed in this process; the caller runs one method per subprocess."""
    from core.adapter import build_adapter
    from core.configs import cfg
    from core.data import build_loader
    from core.model import build_model
    from core.optim import build_optimizer
    from core.utils import set_random_seed

    cfg.merge_from_file(f"configs/adapter/{adapter_cfg or 'protoneo'}.yaml")
    cfg.merge_from_file(f"configs/dataset/{dataset}.yaml")
    cfg.merge_from_list(
        ["TEST.BATCH_SIZE", str(batch), "SEED", "42",
         # two corruptions in the stream, capped at what CIFAR-C provides
         "CORRUPTION.NUM_EX", str(min(10000, max(2000, batch * (batches + 45) // 2))),
         "CORRUPTION.TYPE", "['gaussian_noise','motion_blur']"] + opts)
    set_random_seed(42)
    model = build_model(cfg)
    if adapter_cfg is None:
        model.eval()
        model.requires_grad_(False)
        tta = torch.no_grad()(lambda x: model(x))
    else:
        tta = build_adapter(cfg)(cfg, model, build_optimizer(cfg)).cuda()
    loader, _ = build_loader(cfg, cfg.CORRUPTION.DATASET,
                             cfg.CORRUPTION.TYPE, cfg.CORRUPTION.SEVERITY)

    # Absorb cuDNN autotuning and clock ramp, but never more than a
    # third of the stream (large --batch yields few batches).
    warm = min(40, max(1, (2 * cfg.CORRUPTION.NUM_EX // batch) // 3))
    times = []
    for i, pkg in enumerate(loader):
        if i >= batches + warm:
            break
        x = pkg["image"].cuda(non_blocking=True)
        torch.cuda.synchronize()
        import time
        t0 = time.perf_counter()
        tta(x)
        torch.cuda.synchronize()
        if i >= warm:
            times.append((time.perf_counter() - t0) * 1000)

    times.sort()
    mb = 0.0 if adapter_cfg is None else state_bytes(tta) / 1e6
    return {"ms": times[len(times) // 2],          # median
            "p10": times[len(times) // 10],
            "mb": mb}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="cifar10")
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--batches", type=int, default=60)
    ap.add_argument("--_child", default=None, help=argparse.SUPPRESS)
    args = ap.parse_args()

    if args._child is not None:
        name, adapter_cfg, opts = json.loads(args._child)
        print("RESULT " + json.dumps(
            run_one(name, adapter_cfg, opts, args.dataset, args.batch, args.batches)))
        return

    print(f"{'method':<10} {'ms/batch':>9} {'vs source':>10} {'state (MB)':>11}")
    base = None
    for name, adapter_cfg, opts in METHODS:
        proc = subprocess.run(
            [sys.executable, __file__, "--dataset", args.dataset,
             "--batch", str(args.batch), "--batches", str(args.batches),
             "--_child", json.dumps([name, adapter_cfg, opts])],
            capture_output=True, text=True)
        line = [l for l in proc.stdout.splitlines() if l.startswith("RESULT ")]
        if not line:
            print(f"{name:<10} FAILED: {proc.stderr.strip().splitlines()[-1:]}")
            continue
        r = json.loads(line[0][len("RESULT "):])
        if name == "inference":
            base = r["ms"]
        elif base is None:
            print("  (no inference baseline; ratios omitted)")
        ratio = f"{r['ms'] / base:>9.2f}x" if base else f"{'--':>10}"
        print(f"{name:<10} {r['ms']:>9.2f} {ratio} {r['mb']:>11.1f}")


if __name__ == "__main__":
    main()
