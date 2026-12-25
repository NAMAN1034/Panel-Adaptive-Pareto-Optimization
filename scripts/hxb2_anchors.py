"""
checks if ungapped position N in a panel virus = HXB2 position N.
tests 3 conserved vrc01 epitope anchors.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.optimize.proposer import MutationProposer

PANEL = [
    "1HD9K_D0_070816_C3_S35",
    "VB52_J9",
    "GX8C_31",
    "BJOX027000_02_1",
    "92RW008",
]

# conserved anchors in vrc01 epitope
# N425 is the glycan site, Y484 and K510 are cd4bs contacts
ANCHORS = [
    (425, "N"),
    (484, "Y"),
    (510, "K"),
]


def main():
    print("loading proposer...")
    proposer = MutationProposer(seed=0)
    print()

    all_ok = True

    for vid in PANEL:
        seq = proposer.get_virus_sequence(vid)
        ungapped = seq.replace("-", "")
        n = len(ungapped)
        print(f"{vid} (ungapped len={n}):")

        for hxb2_pos, expected in ANCHORS:
            idx = hxb2_pos - 1  # 0 indexed

            if idx >= n:
                print(f"  hxb2 {hxb2_pos}: index {idx} out of range")
                all_ok = False
                continue

            actual = ungapped[idx]

            if actual == expected:
                print(f"  hxb2 {hxb2_pos}: ungapped[{idx}] = {actual}  MATCH")
            else:
                # search nearby offsets to see if it shifted
                found = None
                for offset in range(-10, 11):
                    i = idx + offset
                    if 0 <= i < n and ungapped[i] == expected:
                        found = offset
                        break

                if found is None:
                    print(f"  hxb2 {hxb2_pos}: ungapped[{idx}] = {actual}, "
                          f"expected {expected}, not found in +/-10")
                    all_ok = False
                else:
                    print(f"  hxb2 {hxb2_pos}: ungapped[{idx}] = {actual}, "
                          f"expected {expected}, found at offset {found:+d}")
                    all_ok = False

        print()

    print("=" * 60)
    if all_ok:
        print("VERDICT: all anchors match at offset 0")
        print("ungapped N = hxb2 N. safe to proceed to phase 5.")
    else:
        print("VERDICT: coordinate mismatch")
        print("do NOT proceed to phase 5 yet")
        print()
        print("if offsets are the same across all anchors and viruses,")
        print("change EPITOPE_START_UNGGAPPED in src/optimize/proposer.py")
        print("by that offset and rerun this script.")
        print()
        print("if offsets vary by virus, i need a real hxb2 alignment per virus.")


if __name__ == "__main__":
    main()