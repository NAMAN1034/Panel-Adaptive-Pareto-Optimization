"""
does NOT call the surrogate. just verifies that the proposer:
  - loads panel virus sequences via accession join
  - generates single-point candidates with pwm filter
  - generates pwm + dms saltation candidates with correct mutation ranges
  - applies mutations to aligned coordinate space correctly (no-op filter)
  - rejects every alt that has pwm_freq == 0 at that position
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from src.optimize.proposer import (
    MutationProposer, AA_ORDER, HXB2_START, HXB2_END, EPITOPE_LEN,
)


# panel from phase 4.1 smoke
PANEL = ["1HD9K_D0_070816_C3_S35", "VB52_J9", "GX8C_31",
         "BJOX027000_02_1", "92RW008"]
TEST_VIRUS = PANEL[0]


def verify_sequence_lengths(proposer):
    print("\n[1] panel sequence lengths")
    lengths = []
    for v in PANEL:
        s = proposer.get_virus_sequence(v)
        ungapped = s.replace("-", "")
        lengths.append(len(ungapped))
        print(f"  {v}: aligned={len(s)}, ungapped={len(ungapped)}")
    if all(800 < L < 900 for L in lengths):
        print("  ungapped lengths in expected ~856 range  PASSED")
    else:
        print(f"  WARNING: unexpected lengths {lengths}")


def verify_single_point(proposer):
    print(f"\n[2] single-point mutations for {TEST_VIRUS}")
    cands = proposer.propose_single_point(TEST_VIRUS)
    assert len(cands) > 0, "no candidates produced"
    print(f"  total: {len(cands)}")

    # sample inspection
    c = cands[0]
    parent_seq = proposer.get_virus_sequence(TEST_VIRUS)
    diff = [i for i, (a, b) in enumerate(zip(parent_seq, c["sequence"])) if a != b]
    print(f"  sample: hxb2={c['hxb2_pos']} wt={c['wt']} mut={c['mut']}  "
          f"aligned diff positions: {len(diff)}  PASSED")
    assert len(diff) == 1, f"expected 1 diff, got {len(diff)}"

    # verify hxb2 range
    hxb2_positions = [c["hxb2_pos"] for c in cands]
    assert min(hxb2_positions) >= HXB2_START, "position below 425"
    assert max(hxb2_positions) <= HXB2_END, "position above 510"
    print(f"  all hxb2 positions in [{HXB2_START}, {HXB2_END}]  PASSED")

    n_violations = 0
    for c in cands:
        epi_i = c["hxb2_pos"] - HXB2_START
        if proposer.pwm.iloc[epi_i][c["mut"]] <= 0:
            n_violations += 1
    assert n_violations == 0, f"{n_violations} pwm filter violations"
    print(f"  pwm filter respected  PASSED")
    return cands


def verify_pwm_saltation(proposer):
    print(f"\n[3] pwm saltation (10 candidates) for {TEST_VIRUS}")
    cands = proposer.propose_saltation_pwm(TEST_VIRUS, n_candidates=10)
    assert len(cands) == 10, f"expected 10, got {len(cands)}"
    n_muts = [c["n_mutations"] for c in cands]
    print(f"  n_mutations per candidate: {n_muts}")
    assert all(5 <= n <= 12 for n in n_muts), f"mutation counts out of range: {n_muts}"
    print("  mutation counts in [5, 12]  PASSED")

    parent_seq = proposer.get_virus_sequence(TEST_VIRUS)
    for c in cands:
        diff = sum(1 for a, b in zip(parent_seq, c["sequence"]) if a != b)
        assert diff == c["n_mutations"], f"diff={diff} != n_mutations={c['n_mutations']}"
    print("  diff count matches n_mutations  PASSED")

    # all mutations in epitope range
    for c in cands:
        for m in c["mutations"]:
            assert HXB2_START <= m["hxb2_pos"] <= HXB2_END
    print(f"  all mutations in [{HXB2_START}, {HXB2_END}]  PASSED")
    return cands


def verify_dms_saltation(proposer):
    print(f"\n[4] dms saltation (10 candidates) for {TEST_VIRUS}")
    cands = proposer.propose_saltation_dms(TEST_VIRUS, n_candidates=10)
    assert len(cands) == 10, f"expected 10, got {len(cands)}"
    n_muts = [c["n_mutations"] for c in cands]
    print(f"  n_mutations per candidate: {n_muts}")
    assert all(3 <= n <= 10 for n in n_muts), f"mutation counts out of range: {n_muts}"
    print("  mutation counts in [3, 10]  PASSED")

    parent_seq = proposer.get_virus_sequence(TEST_VIRUS)
    for c in cands:
        diff = sum(1 for a, b in zip(parent_seq, c["sequence"]) if a != b)
        assert diff == c["n_mutations"], f"diff={diff} != n_mutations={c['n_mutations']}"
    print("  diff count matches n_mutations  PASSED")
    return cands


def main():
    print("=" * 60)
    print("PHASE 4.3 MUTATION PROPOSER SMOKE TEST")
    print("=" * 60)

    proposer = MutationProposer(seed=0)
    verify_sequence_lengths(proposer)
    single = verify_single_point(proposer)
    pwm_salt = verify_pwm_saltation(proposer)
    dms_salt = verify_dms_saltation(proposer)

    print("\n" + "=" * 60)
    print("PROPOSER SMOKE TEST PASSED")
    print(f"  single-point candidates (1 virus): {len(single)}")
    print(f"  pwm saltation (1 virus):           {len(pwm_salt)}")
    print(f"  dms saltation (1 virus):           {len(dms_salt)}")
    print("=" * 60)
    print("\nNOTE: phase 5 will subsample the full candidate pool per iteration")
    print("(full pool = panel_size x ~1600 single-point + panel_size x ~200 saltation)")


if __name__ == "__main__":
    main()