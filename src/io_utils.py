
# io_utils.py
from __future__ import annotations
from typing import List, Set, Iterable, Dict

def parse_transactions(path: str) -> List[Set[str]]:
    """
    Load a CSV with two columns: TID, Items
    Items contains a comma-separated list of item names.
    We parse manually to avoid pandas splitting Items into many columns.
    """
    transactions: List[Set[str]] = []
    with open(path, "r", encoding="utf-8") as f:
        header = next(f, None)  # skip header
        for line in f:
            line = line.strip()
            if not line:
                continue
            # split on FIRST comma only -> left is TID, right is full Items string
            parts = line.split(",", 1)
            if len(parts) < 2:
                continue
            items_raw = parts[1]
            items = [x.strip() for x in items_raw.split(",") if x.strip()]
            transactions.append(set(items))
    return transactions

def to_one_hot(transactions):
    import pandas as pd
    items = sorted({it for t in transactions for it in t})
    rows  = [{item: (item in t) for item in items} for t in transactions]
    return pd.DataFrame(rows, columns=items, dtype=bool)  # boolean, not 0/1


def support_counts(transactions: List[Set[str]], itemsets: Iterable[frozenset]) -> Dict[frozenset, int]:
    counts: Dict[frozenset, int] = {iset: 0 for iset in itemsets}
    for t in transactions:
        for iset in counts.keys():
            if iset.issubset(t):
                counts[iset] += 1
    return counts
