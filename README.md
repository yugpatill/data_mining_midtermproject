# CS634 Midterm — Yug Patil

This project mines frequent itemsets and association rules using three approaches:

1. **Brute Force** (from scratch)
2. **Apriori** (mlxtend)
3. **FP-Growth** (mlxtend)

It follows the assignment rules: one clean zip containing report, code (.py & .ipynb), and five small CSV datasets.

---

## Quick Start

```bash
python3 -m venv .venv
source .venv/bin/activate   # Windows: .\.venv\Scripts\activate
pip install -U pip
pip install -r requirements.txt

# Run all 
python run_all.py 
```

You may also pass a direct path:

```bash
python run_all.py --data data/bestbuy.csv --minsup 25 --minconf 60
```

**Note:** No package installation is performed inside the source code or notebook displays.

---

## Project Structure

```
patil_yug_midtermproject/
│
├── data/
│   ├── amazon.csv
│   ├── bestbuy.csv
│   ├── kmart.csv
│   ├── nike.csv
│   └── generic.csv
│
├── src/
│   ├── brute_force.py
│   ├── apriori_lib.py
│   ├── fpgrowth_lib.py
│   ├── io_utils.py
│   └── __init__.py
│
├── Notebook/
│   └── midterm_project.ipynb        
│
├── report/
│   └── midterm_report.docx          
│
├── Screenshots/
│   ├── Screenshot1.png
│   ├── Screenshot2.png
│   ├── Screenshot3.png
│   ├── Screenshot4.png
│   ├── Screenshot5.png
│   ├── Screenshot6.png
│   ├── Screenshot7.png
│   ├── Screenshot8.png
│   └── Screenshot9.png
│
├── run_all.py
├── requirements.txt
└── README.md
```

---

## Reproducibility Notes

- Datasets are **deterministic** and small (few KB).
- Inputs (`--data`, `--minsup`, `--minconf`) are provided by the user — no hard-coding.
- Results from Apriori/FP-Growth should match Brute Force for the same thresholds.