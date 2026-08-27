"""Aggregate multi-seed runs into mean +/- std for paper tables.

Groups run directories named ``<config>_s<SEED>`` and reports the stream
average across seeds, plus per-domain means for revisit analysis.

Usage: python aggregate_seeds.py [--root output/protoneo] [--prefix b3_]
"""
import argparse
import os
import re
import statistics as st
from collections import defaultdict

from collect_results import parse_log

SEED_RE = re.compile(r"^(.*)_s(\d+)$")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="output/protoneo")
    ap.add_argument("--prefix", default="")
    args = ap.parse_args()

    groups = defaultdict(list)      # config -> [avg, ...]
    per_domain = defaultdict(list)  # config -> [[(name, acc), ...], ...]
    for name in sorted(os.listdir(args.root)):
        if not name.startswith(args.prefix):
            continue
        log = os.path.join(args.root, name, "log.txt")
        if not os.path.isfile(log):
            continue
        m = SEED_RE.match(name)
        if not m:
            continue
        domains, avg = parse_log(log)
        if avg is None:
            continue
        groups[m.group(1)].append(avg)
        per_domain[m.group(1)].append(domains)

    width = max((len(k) for k in groups), default=10)
    for cfg in sorted(groups):
        vals = groups[cfg]
        sd = st.stdev(vals) if len(vals) > 1 else 0.0
        print(f"{cfg:<{width}}  {st.mean(vals):6.2f} +/- {sd:4.2f}  (n={len(vals)})")

    # Revisit analysis: first vs last occurrence of a repeated domain name.
    print("\nrevisit (first -> last occurrence of a repeated domain, seed-mean):")
    for cfg in sorted(per_domain):
        runs = per_domain[cfg]
        counts = defaultdict(list)
        for domains in runs:
            seen = defaultdict(list)
            for name, acc in domains:
                seen[name].append(acc)
            for name, accs in seen.items():
                if len(accs) > 1:
                    counts[name].append((accs[0], accs[-1]))
        for name, pairs in sorted(counts.items()):
            f = st.mean(p[0] for p in pairs)
            l = st.mean(p[1] for p in pairs)
            print(f"  {cfg:<{width}} {name:<18} {f:6.2f} -> {l:6.2f}  ({l - f:+.2f})")


if __name__ == "__main__":
    main()
