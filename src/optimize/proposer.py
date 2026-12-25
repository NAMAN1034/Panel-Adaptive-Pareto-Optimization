"""
two proposer types:
  1. single-point env mutants near the vrc01 epitope (hxb2 425-510)
  2. multi-mutation saltation candidates (half pwm, half dms)
filtering:
  - every mutated position must carry an amino acid observed in the
    LANL subtype-B alignment at that position (checked via pwm freq > 0)
  - no stop codons / ambiguous residues (all AAs come from standard 20)
  - saltation candidates cannot have conflicting mutations at same position
coordinates:
  proposal says HXB2 425-510 (86 positions). we extract this as
  ungapped[424:510] -- assuming ungapped position N ~= HXB2 position N.
  approximation may be off by a few residues near V-loop indels, but the
  CD4bs contact region is conserved enough for subtypes B/C. documented.
the proposer returns aligned (gap-preserved) sequences because the
surrogate was trained on aligned sequences. when i apply a mutation to
ungapped position u, i translate to aligned position via the per-virus
ungapped->aligned map. this preserves gap structure exactly.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd
from Bio import SeqIO

AA_ORDER = "ACDEFGHIKLMNPQRSTVWY"
EPITOPE_START_UNGGAPPED = 424   
EPITOPE_END_UNGGAPPED = 510     
EPITOPE_LEN = 86
HXB2_START = 425
HXB2_END = 510


class MutationProposer:
    def __init__(self,
                 catnap_viruses_path="data/raw/catnap_viruses.txt",
                 catnap_fasta_path="data/raw/catnap_virus_aa_alignment.fasta",
                 pwm_B_path="data/interim/lanl_pwm_subtype_B.csv",
                 pwm_C_path="data/interim/lanl_pwm_subtype_C.csv",
                 escape_strong_path="data/processed/escape_pool_strong.csv",
                 escape_weak_path="data/processed/escape_pool_weak.csv",
                 seed=0):
        self.rng = np.random.RandomState(seed)

        print("loading pwm...")
        self.pwm = pd.read_csv(pwm_B_path, index_col=0)
        self.aa_cols = list(self.pwm.columns)
        print(f"  shape={self.pwm.shape}, AAs={''.join(self.aa_cols)}")

        print("loading escape pools...")
        self.escape_strong = pd.read_csv(escape_strong_path)
        self.escape_weak = pd.read_csv(escape_weak_path)
        print(f"  strong={len(self.escape_strong)}, weak={len(self.escape_weak)}")

        print("loading catnap virus fasta...")
        fasta = {rec.id: str(rec.seq) for rec in SeqIO.parse(catnap_fasta_path, "fasta")}
        self._acc_to_seq = {fid.rsplit(".", 1)[-1]: seq for fid, seq in fasta.items()}
        print(f"  {len(self._acc_to_seq)} sequences indexed by accession")

        print("loading catnap virus metadata...")
        meta = pd.read_csv(catnap_viruses_path, sep="\t")
        vid_col = next(c for c in meta.columns if "virus name" in c.lower())
        acc_col = next(c for c in meta.columns if "accession" in c.lower())
        self._vid_to_acc = {}
        for _, row in meta.iterrows():
            vid = str(row[vid_col]).strip()
            acc = str(row[acc_col]).strip()
            if vid and acc and acc.lower() != "nan":
                self._vid_to_acc[vid] = acc

        self._seq_cache = {}

    # seqeunxe load in
    def get_virus_sequence(self, virus_id):
        """load aligned sequence for a virus_id (cached)."""
        if virus_id in self._seq_cache:
            return self._seq_cache[virus_id]
        acc = self._vid_to_acc.get(virus_id)
        if acc is None or acc not in self._acc_to_seq:
            raise KeyError(f"no sequence for {virus_id} (acc={acc})")
        seq = self._acc_to_seq[acc]
        self._seq_cache[virus_id] = seq
        return seq

    # coordinate helping hands
    def _ungapped_to_aligned_map(self, aligned_seq):
        return [i for i, c in enumerate(aligned_seq) if c != "-"]

    def _get_epitope_positions_aligned(self, aligned_seq):
        m = self._ungapped_to_aligned_map(aligned_seq)
        return m[EPITOPE_START_UNGGAPPED:EPITOPE_END_UNGGAPPED]

    def _get_epitope_seq(self, aligned_seq):
        return "".join(aligned_seq[i] for i in self._get_epitope_positions_aligned(aligned_seq))

    def _apply_mutations(self, aligned_seq, mutations):
        m = self._ungapped_to_aligned_map(aligned_seq)
        aligned = list(aligned_seq)
        for u, aa in mutations.items():
            aligned[m[u]] = aa
        return "".join(aligned)

    # pwm sampling helping hand
    def _sample_aa_from_pwm(self, pwm_row, wt_aa, max_tries=5):
        p = pwm_row.values.astype(float).copy()
        if p.sum() <= 0:
            return None
        p /= p.sum()
        if wt_aa in self.aa_cols:
            p[self.aa_cols.index(wt_aa)] = 0
        if p.sum() <= 0:
            return None
        p /= p.sum()
        return self.rng.choice(self.aa_cols, p=p)

    # single point
    def propose_single_point(self, virus_id):
        aligned = self.get_virus_sequence(virus_id)
        epi = self._get_epitope_seq(aligned)

        candidates = []
        n_skipped_pwm = 0

        for epi_i in range(EPITOPE_LEN):
            wt_aa = epi[epi_i]
            hxb2_pos = HXB2_START + epi_i
            ungapped_pos = EPITOPE_START_UNGGAPPED + epi_i

            pwm_row = self.pwm.iloc[epi_i]

            for alt_aa in self.aa_cols:
                if alt_aa == wt_aa:
                    continue
                if pwm_row[alt_aa] <= 0:
                    n_skipped_pwm += 1
                    continue
                mutated = self._apply_mutations(aligned, {ungapped_pos: alt_aa})
                candidates.append({
                    "parent_id": virus_id,
                    "hxb2_pos": hxb2_pos,
                    "wt": wt_aa,
                    "mut": alt_aa,
                    "sequence": mutated,
                    "n_mutations": 1,
                    "method": "single_point",
                })

        print(f"  single_point {virus_id}: {len(candidates)} candidates "
              f"({n_skipped_pwm} skipped by pwm filter)")
        return candidates

    # pwm based saltation
    def propose_saltation_pwm(self, virus_id, n_candidates=100):
        aligned = self.get_virus_sequence(virus_id)
        epi = self._get_epitope_seq(aligned)

        valid_positions = [i for i in range(EPITOPE_LEN)
                           if self.pwm.iloc[i].sum() > 0]
        if len(valid_positions) < 5:
            print(f"  WARNING: only {len(valid_positions)} valid pwm rows")
            return []

        candidates = []
        attempts = 0
        max_attempts = n_candidates * 5

        while len(candidates) < n_candidates and attempts < max_attempts:
            attempts += 1
            n_mut = int(self.rng.randint(5, 13))   # 5-12 inclusive
            n_mut = min(n_mut, len(valid_positions))
            positions = self.rng.choice(valid_positions, size=n_mut, replace=False)

            mutations = {}
            for epi_i in positions:
                wt_aa = epi[int(epi_i)]
                ungapped_pos = EPITOPE_START_UNGGAPPED + int(epi_i)
                new_aa = self._sample_aa_from_pwm(self.pwm.iloc[int(epi_i)], wt_aa)
                if new_aa is None:
                    continue
                mutations[ungapped_pos] = new_aa

            # keep only if enough actual mutations (skip no-ops)
            actual = {u: a for u, a in mutations.items()
                      if epi[u - EPITOPE_START_UNGGAPPED] != a}
            if len(actual) < 5:
                continue

            mutated = self._apply_mutations(aligned, actual)
            candidates.append({
                "parent_id": virus_id,
                "mutations": [{"ungapped_pos": u,
                               "hxb2_pos": u + 1,
                               "new_aa": a} for u, a in actual.items()],
                "sequence": mutated,
                "n_mutations": len(actual),
                "method": "pwm",
            })

        return candidates

    # dms based saltation
    def propose_saltation_dms(self, virus_id, n_candidates=100):
        aligned = self.get_virus_sequence(virus_id)
        epi = self._get_epitope_seq(aligned)

        # filter escape pools to epitope range
        strong = self.escape_strong[
            (self.escape_strong["hxb2_site"] >= HXB2_START) &
            (self.escape_strong["hxb2_site"] <= HXB2_END)
        ]
        weak = self.escape_weak[
            (self.escape_weak["hxb2_site"] >= HXB2_START) &
            (self.escape_weak["hxb2_site"] <= HXB2_END)
        ]
        if len(strong) < 2 or len(weak) < 3:
            print(f"  WARNING: escape pools too small for {virus_id}")
            return []

        candidates = []
        attempts = 0
        max_attempts = n_candidates * 5

        while len(candidates) < n_candidates and attempts < max_attempts:
            attempts += 1

            n_strong = int(self.rng.randint(2, 5))   # 2-4
            n_weak = int(self.rng.randint(3, 7))     # 3-6
            strong_sample = strong.sample(
                n=min(n_strong, len(strong)),
                random_state=self.rng.randint(1e9),
            )
            weak_sample = weak.sample(
                n=min(n_weak, len(weak)),
                random_state=self.rng.randint(1e9),
            )
            mutations = {}
            for _, row in strong_sample.iterrows():
                hx = int(row["hxb2_site"])
                epi_i = hx - HXB2_START
                if not (0 <= epi_i < EPITOPE_LEN):
                    continue
                mut_aa = str(row["mutant"])
                if mut_aa not in self.aa_cols:
                    continue
                ungapped_pos = EPITOPE_START_UNGGAPPED + epi_i
                if epi[epi_i] == mut_aa:
                    continue
                mutations.setdefault(ungapped_pos, mut_aa)
            for _, row in weak_sample.iterrows():
                hx = int(row["hxb2_site"])
                epi_i = hx - HXB2_START
                if not (0 <= epi_i < EPITOPE_LEN):
                    continue
                mut_aa = str(row["mutant"])
                if mut_aa not in self.aa_cols:
                    continue
                ungapped_pos = EPITOPE_START_UNGGAPPED + epi_i
                if epi[epi_i] == mut_aa:
                    continue
                mutations.setdefault(ungapped_pos, mut_aa)

            if len(mutations) < 3:
                continue

            mutated = self._apply_mutations(aligned, mutations)
            candidates.append({
                "parent_id": virus_id,
                "mutations": [{"ungapped_pos": u,
                               "hxb2_pos": u + 1,
                               "new_aa": a} for u, a in mutations.items()],
                "sequence": mutated,
                "n_mutations": len(mutations),
                "method": "dms",
            })

        return candidates


    def propose_all(self, panel_virus_ids, n_saltation_per_virus=200):
        all_single = []
        all_salt = []
        half = n_saltation_per_virus // 2
        for vid in panel_virus_ids:
            all_single.extend(self.propose_single_point(vid))
            all_salt.extend(self.propose_saltation_pwm(vid, n_candidates=half))
            # all_salt.extend(self.propose_saltation_dms(vid, n_candidates=half))
        print(f"\npropose_all: {len(all_single)} single-point + "
              f"{len(all_salt)} saltation = {len(all_single) + len(all_salt)} total")
        return all_single, all_salt