"""Collect per-domain accuracies from output/*/log.txt into one CSV.

Usage:
    python collect_results.py [--root output] [--csv results_summary.csv]

Each run directory becomes one row: run name, per-domain accuracies in
stream order (domain names deduplicated with #2, #3 ... on revisits), and
the stream average.
"""
import argparse
import csv
import os
import re

ROW = re.compile(r"\|\s*([a-z_]+_\d)\s*\|\s*([0-9.]+)\s*\|")
AVG = re.compile(r"\|\s*Total Avg\s*\|\s*([0-9.]+)\s*\|")


def parse_log(path):
    domains, avg = [], None
    with open(path) as f:
        text = f.read()
    # The final results table is the last block of | rows in the log.
    for name, acc in ROW.findall(text):
        domains.append((name, float(acc)))
    m = AVG.findall(text)
    if m:
        avg = float(m[-1])
    return domains, avg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="output")
    ap.add_argument("--csv", default="results_summary.csv")
    args = ap.parse_args()

    rows = []
    for dirpath, _dirnames, filenames in sorted(os.walk(args.root)):
        if "log.txt" not in filenames:
            continue
        domains, avg = parse_log(os.path.join(dirpath, "log.txt"))
        if not domains or avg is None:
            continue
        seen = {}
        labeled = []
        for name, acc in domains:
            seen[name] = seen.get(name, 0) + 1
            labeled.append((f"{name}#{seen[name]}" if seen[name] > 1 else name, acc))
        rows.append((os.path.relpath(dirpath, args.root), labeled, avg))

    all_domains = []
    for _, labeled, _ in rows:
        for name, _ in labeled:
            if name not in all_domains:
                all_domains.append(name)

    with open(args.csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["run", "avg"] + all_domains)
        for run, labeled, avg in rows:
            d = dict(labeled)
            w.writerow([run, avg] + [d.get(name, "") for name in all_domains])

    width = max(len(r[0]) for r in rows) if rows else 10
    for run, _labeled, avg in rows:
        print(f"{run:<{width}}  {avg:6.2f}")
    print(f"\nwrote {args.csv} ({len(rows)} runs)")


if __name__ == "__main__":
    main()
