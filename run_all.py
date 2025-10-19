# run_all.py
from __future__ import annotations
import argparse
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple
from tabulate import tabulate
from src.brute_force import run_bruteforce
from src.apriori_lib import run_apriori
from src.fpgrowth_lib import run_fpgrowth

import warnings
warnings.filterwarnings("ignore", message=".*invalid value encountered in divide.*")


__all__ = [
    "run_bruteforce",
    "run_apriori",
    "run_fpgrowth",
    "main_cli",
    "main_interactive",
    "run_all_notebook",
]

DATASETS = {
    "amazon": "data/amazon.csv",
    "bestbuy": "data/bestbuy.csv",
    "kmart": "data/kmart.csv",
    "nike": "data/nike.csv",
    "generic": "data/generic.csv",
}


def prompt_choice(options: List[str]) -> str:
    """Prompt user to select a dataset by number."""
    print("Select dataset:")
    for i, name in enumerate(options, start=1):
        print(f"  {i}. {name}")
    while True:
        sel = input("Enter a number: ").strip()
        if sel.isdigit():
            idx = int(sel)
            if 1 <= idx <= len(options):
                return options[idx - 1]
        print("Invalid selection. Try again.")


def validate_prob(x: str) -> float:
    """Accept percentage 0–100 and convert to fraction 0–1 for argparse usage."""
    try:
        v = float(x)
    except Exception:
        raise argparse.ArgumentTypeError("Must be a number between 0 and 100.")
    if not (0.0 <= v <= 100.0):
        raise argparse.ArgumentTypeError("Must be in [0,100].")
    return v / 100.0


def table_frequents(freq: Dict[int, Dict[frozenset, float]]):
    rows = []
    for k in sorted(freq.keys()):
        for iset, sup in sorted(freq[k].items(), key=lambda t: (len(t[0]), sorted(list(t[0])))):
            rows.append([k, "{" + ", ".join(sorted(list(iset))) + "}", f"{sup:.2f}"])
    return tabulate(rows, headers=["k", "itemset", "support"], tablefmt="github")


def table_rules(rules: List[Tuple[frozenset, frozenset, float, float]]):
    rows = []
    for X, Y, sup, conf in rules:
        rows.append(
            [
                "{" + ", ".join(sorted(list(X))) + "}",
                "{" + ", ".join(sorted(list(Y))) + "}",
                f"{sup:.2f}",
                f"{conf:.2f}",
            ]
        )
    return tabulate(rows, headers=["antecedent", "consequent", "support", "confidence"], tablefmt="github")


def run_and_print(algorithm_name: str, runner, data_path: str, minsup: float, minconf: float):
    print(f"\n=== {algorithm_name} ===")
    t0 = time.perf_counter()
    frequents, rules = runner(data_path, minsup, minconf)
    dt = time.perf_counter() - t0
    print("Frequent Itemsets:")
    print(table_frequents(frequents) if frequents else "(none)")
    print("\nRules:")
    print(table_rules(rules) if rules else "(none)")
    print(f"\nTime: {dt:.4f} seconds")
    return frequents, rules, dt


def prompt_prob(label: str) -> float:
    """Interactive prompt for percentages (0..100) returned as fraction 0..1."""
    while True:
        val = input(f"Enter {label} % (e.g., 30 for 30%): ").strip()
        try:
            v = float(val)
            if 0.0 <= v <= 100.0:
                return v / 100.0
        except Exception:
            pass
        print("Invalid value. Enter a number between 0 and 100.")


# ---------------------------
# CLI-safe main (parse_known_args)
# ---------------------------
def main_cli():
    parser = argparse.ArgumentParser(description="CS634 Midterm: Brute Force vs Apriori vs FP-Growth")
    parser.add_argument("--data", type=str, help="Dataset key (amazon,bestbuy,kmart,nike,generic) or a path")
    parser.add_argument("--minsup", type=validate_prob, help="Minimum support as percentage (0..100)")
    parser.add_argument("--minconf", type=validate_prob, help="Minimum confidence as percentage (0..100)")

    # parse_known_args prevents Jupyter's -f kernel arg from causing a crash on import
    args, _unknown = parser.parse_known_args()

    # resolve dataset
    if args.data is None or args.data.strip() == "":
        choice = prompt_choice(list(DATASETS.keys()))
        data_path = DATASETS[choice]
    else:
        key = args.data.strip().lower()
        data_path = DATASETS.get(key, args.data)  # treat as path if not a known key

    minsup = args.minsup if args.minsup is not None else prompt_prob("minsup")
    minconf = args.minconf if args.minconf is not None else prompt_prob("minconf")

    # Validate
    if not (0.0 <= minsup <= 1.0 and 0.0 <= minconf <= 1.0):
        print("minsup and minconf must be in [0,1].", file=sys.stderr)
        sys.exit(2)

    # Run all three algorithms
    bf_freq, bf_rules, bf_t = run_and_print("Brute Force", run_bruteforce, data_path, minsup, minconf)
    ap_freq, ap_rules, ap_t = run_and_print("Apriori (mlxtend)", run_apriori, data_path, minsup, minconf)
    fp_freq, fp_rules, fp_t = run_and_print("FP-Growth (mlxtend)", run_fpgrowth, data_path, minsup, minconf)

    # Timings summary
    print("\n=== Timing Summary (seconds) ===")
    rows = [
        ["Brute Force", f"{bf_t:.4f}"],
        ["Apriori", f"{ap_t:.4f}"],
        ["FP-Growth", f"{fp_t:.4f}"],
    ]
    print(tabulate(rows, headers=["Algorithm", "Time (s)"], tablefmt="github"))


# keep backward-compatible name
main = main_cli


# ---------------------------
# Notebook-friendly interactive entrypoint
# ---------------------------
def main_interactive():
    """Interactive menu intended for use inside Jupyter / notebooks."""
    print("Welcome to the CS634 Midterm Project Runner!")
    choice = prompt_choice(list(DATASETS.keys()))
    data_path = DATASETS[choice]
    minsup = prompt_prob("minsup")
    minconf = prompt_prob("minconf")
    print()
    bf_freq, bf_rules, bf_t = run_and_print("Brute Force", run_bruteforce, data_path, minsup, minconf)
    ap_freq, ap_rules, ap_t = run_and_print("Apriori (mlxtend)", run_apriori, data_path, minsup, minconf)
    fp_freq, fp_rules, fp_t = run_and_print("FP-Growth (mlxtend)", run_fpgrowth, data_path, minsup, minconf)

    print("\n=== Timing Summary (seconds) ===")
    rows = [
        ["Brute Force", f"{bf_t:.4f}"],
        ["Apriori", f"{ap_t:.4f}"],
        ["FP-Growth", f"{fp_t:.4f}"],
    ]
    print(tabulate(rows, headers=["Algorithm", "Time (s)"], tablefmt="github"))


# ---------------------------
# Convenience wrapper for programmatic notebook usage
# ---------------------------
def run_all_notebook(data: str, minsup_pct: float, minconf_pct: float):
    """
    Programmatic runner for notebooks.
    - data: one of the DATASETS keys (e.g., "bestbuy")
    - minsup_pct, minconf_pct: percentages 0..100
    Returns a dict with tuples (freq, rules, time) for each algorithm.
    """
    if data not in DATASETS:
        raise ValueError(f"Unknown dataset key: {data}. Choose from {list(DATASETS.keys())}")
    data_path = DATASETS[data]
    minsup = float(minsup_pct) / 100.0
    minconf = float(minconf_pct) / 100.0

    out = {}
    out["bruteforce"] = run_and_print("Brute Force", run_bruteforce, data_path, minsup, minconf)
    out["apriori"] = run_and_print("Apriori (mlxtend)", run_apriori, data_path, minsup, minconf)
    out["fpgrowth"] = run_and_print("FP-Growth (mlxtend)", run_fpgrowth, data_path, minsup, minconf)
    return out


if __name__ == "__main__":
    main_cli()