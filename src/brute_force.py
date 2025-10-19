# brute_force.py
from __future__ import annotations
from typing import List, Set, Dict, Tuple, Iterable
from itertools import combinations
from .io_utils import parse_transactions, support_counts

def all_items(transactions: List[Set[str]]) -> List[str]:
    items = set()
    for t in transactions:
        items.update(t)
    return sorted(items)

def frequent_itemsets_bruteforce(transactions: List[Set[str]], min_support: float) -> Dict[int, Dict[frozenset, float]]:
    """
    Enumerate k-itemsets for k=1..K using brute force.
    Return {k: {itemset: support_fraction}} for all frequent itemsets.
    """
    n = len(transactions)
    items = all_items(transactions)
    k = 1
    result: Dict[int, Dict[frozenset, float]] = {}
    current_frequents: Dict[frozenset, float] = {}

    while True:
        # Generate all k-itemsets from the base items (not using pruning)
        candidates = [frozenset(c) for c in combinations(items, k)]
        if not candidates:
            break

        counts = support_counts(transactions, candidates)
        frequents_k: Dict[frozenset, float] = {}
        for iset, cnt in counts.items():
            sup = cnt / n
            if sup >= min_support:
                frequents_k[iset] = sup

        if not frequents_k:
            break

        result[k] = frequents_k
        current_frequents = frequents_k
        k += 1

    return result

def generate_rules_from_frequents(frequents: Dict[int, Dict[frozenset, float]], min_conf: float) -> List[Tuple[frozenset, frozenset, float, float]]:
    """
    From frequent itemsets (with supports), generate all rules X -> Y
    where X ∪ Y = L and X ∩ Y = ∅, with confidence >= min_conf.
    Returns list of tuples: (X, Y, support(L), confidence)
    """
    # Build lookup of support for any frequent itemset
    support_lookup: Dict[frozenset, float] = {}
    for k, d in frequents.items():
        support_lookup.update(d)

    rules = []
    for k, d in frequents.items():
        if k < 2:
            continue  # need at least 2 items to form a rule
        for L, supL in d.items():
            L_list = list(L)
            # For each non-empty proper subset X of L
            for r in range(1, len(L)):
                for X in combinations(L_list, r):
                    X = frozenset(X)
                    Y = L - X
                    if not Y:
                        continue
                    supX = support_lookup.get(X)
                    if supX is None or supX == 0.0:
                        continue
                    conf = supL / supX
                    if conf >= min_conf:
                        rules.append((X, Y, supL, conf))
    # Sort rules for stable output
    rules.sort(key=lambda t: (-t[3], -t[2], sorted(list(t[0]))))
    return rules

def run_bruteforce(data_path: str, minsup: float, minconf: float):
    txns = parse_transactions(data_path)
    frequents = frequent_itemsets_bruteforce(txns, minsup)
    rules = generate_rules_from_frequents(frequents, minconf)
    return frequents, rules
