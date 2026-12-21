"""
decode 55-int cdr vectors back to heavy/light chains and back.
"""

import json
import numpy as np

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

AA_ORDER = "ACDEFGHIKLMNPQRSTVWY"  # index 0 -> A, 19 -> Y
CDR_ORDER_H = ["H1", "H2", "H3"]
CDR_ORDER_L = ["L1", "L2", "L3"]


def load_template(path="data/processed/cdr_template.json"):
    with open(path) as f:
        t = json.load(f)
    print(f"loaded template: {t['antibody_id']}  n_var={t['n_var']}")
    print(f"  cdr lengths: {t['cdr_lengths']}")
    return t


def decode_to_chains(x, template):
    heavy = list(template["heavy_seq"])
    light = list(template["light_seq"])
    h_idx = template["cdr_indices"]["heavy"]
    l_idx = template["cdr_indices"]["light"]

    i = 0
    for cdr in CDR_ORDER_H:
        for pos in h_idx[cdr]:
            heavy[pos] = AA_ORDER[int(x[i])]
            i += 1
    for cdr in CDR_ORDER_L:
        for pos in l_idx[cdr]:
            light[pos] = AA_ORDER[int(x[i])]
            i += 1

    assert i == template["n_var"], f"consumed {i} positions but n_var is {template['n_var']}"
    return "".join(heavy), "".join(light)


def encode_to_x(heavy_seq, light_seq, template):
    x = np.zeros(template["n_var"], dtype=int)
    h_idx = template["cdr_indices"]["heavy"]
    l_idx = template["cdr_indices"]["light"]

    i = 0
    for cdr in CDR_ORDER_H:
        for pos in h_idx[cdr]:
            x[i] = AA_ORDER.index(heavy_seq[pos])
            i += 1
    for cdr in CDR_ORDER_L:
        for pos in l_idx[cdr]:
            x[i] = AA_ORDER.index(light_seq[pos])
            i += 1
    assert i == template["n_var"]
    return x


def template_x(template):
    return encode_to_x(template["heavy_seq"], template["light_seq"], template)