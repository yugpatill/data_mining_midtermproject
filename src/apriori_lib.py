# apriori_lib.py
from __future__ import annotations
from typing import Tuple, List, Set, Dict
import pandas as pd
from .io_utils import parse_transactions, to_one_hot
from mlxtend.frequent_patterns import apriori, association_rules

def run_apriori(data_path: str, minsup: float, minconf: float):
    txns = parse_transactions(data_path)
    df = to_one_hot(txns)
    freq = apriori(df, min_support=minsup, use_colnames=True)
    # If no frequent itemsets, return empty structures
    if freq.empty:
        return {}, []
    rules = association_rules(freq, metric="confidence", min_threshold=minconf)
    # Normalize to simple Python structures
    freq["itemset"] = freq["itemsets"].apply(lambda s: frozenset(s))
    out_frequents = {}
    for iset, sup in zip(freq["itemset"], freq["support"]):
        k = len(iset)
        out_frequents.setdefault(k, {})[iset] = float(sup)
    out_rules = []
    for _, row in rules.iterrows():
        X = frozenset(row["antecedents"])
        Y = frozenset(row["consequents"])
        out_rules.append((X, Y, float(row["support"]), float(row["confidence"])))
    # sort rules for stable output
    out_rules.sort(key=lambda t: (-t[3], -t[2], sorted(list(t[0]))))
    return out_frequents, out_rules
