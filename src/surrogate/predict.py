"""
surrogate oracle. loads the trained rf ensemble + cached esm-2 embeddings and exposes a single interface
"""

import sys
import time
from pathlib import Path

import pickle
import numpy as np
import joblib
import torch


class SurrogateOracle:
    def __init__(self, cache_dir="cache/embeddings", model_dir="cache/models"):
        cache_dir = Path(cache_dir)
        model_dir = Path(model_dir)

        print("loading embeddings...")
        with open(cache_dir / "antibody_heavy.pkl", "rb") as f:
            self.heavy_emb = pickle.load(f)
        with open(cache_dir / "antibody_light.pkl", "rb") as f:
            self.light_emb = pickle.load(f)
        with open(cache_dir / "virus_env.pkl", "rb") as f:
            self.virus_emb = pickle.load(f)
        print(f"  heavy={len(self.heavy_emb)}, light={len(self.light_emb)}, "
              f"virus={len(self.virus_emb)}")

        print("loading rf ensemble...")
        with open(model_dir / "ensemble_meta.pkl", "rb") as f:
            self.meta = pickle.load(f)
        self.n_models = self.meta["n_models"]
        self.models = [
            joblib.load(model_dir / f"rf_{i:02d}.joblib") for i in range(self.n_models)
        ]
        print(f"  {len(self.models)} models, {self.meta['n_trees']} trees each")

        # lazy load
        self._esm_model = None
        self._esm_alphabet = None
        self._esm_batch_converter = None
        self._esm_device = None

        # cache
        self._novel_heavy = {}
        self._novel_light = {}

    # lazy esm-2 loader
    def _load_esm(self):
        if self._esm_model is not None:
            return
        print("loading esm-2 650M")
        import esm
        self._esm_model, self._esm_alphabet = esm.pretrained.esm2_t33_650M_UR50D()
        self._esm_model = self._esm_model.eval()
        self._esm_batch_converter = self._esm_alphabet.get_batch_converter()
        if torch.backends.mps.is_available():
            self._esm_model = self._esm_model.to("mps")
            self._esm_device = torch.device("mps")
        else:
            self._esm_device = torch.device("cpu")
        print(f"  esm-2 on device: {self._esm_device}")

    def _sanitize(self, seq):
        safe = set("ACDEFGHIKLMNPQRSTVWYBXZUO.-")
        return "".join(c if c in safe else "X" for c in seq)

    def _embed_one(self, seq):
        self._load_esm()
        MAX_LEN = 1022
        seq = self._sanitize(seq)
        if len(seq) > MAX_LEN - 2:
            seq = seq[:MAX_LEN - 2]

        _, _, tokens = self._esm_batch_converter([("x", seq)])
        tokens = tokens.to(self._esm_device)
        with torch.no_grad():
            results = self._esm_model(tokens, repr_layers=[33], return_contacts=False)
        rep = results["representations"][33][0, 1:len(seq) + 1, :]
        return rep.mean(dim=0).cpu().numpy()

    def _embed_antibody(self, heavy_seq, light_seq):
        # cache check by sequence content (not by ID — these are novel)
        h_key = hash(heavy_seq)
        l_key = hash(light_seq)

        if h_key not in self._novel_heavy:
            self._novel_heavy[h_key] = self._embed_one(heavy_seq)
        if l_key not in self._novel_light:
            self._novel_light[l_key] = self._embed_one(light_seq)

        return self._novel_heavy[h_key], self._novel_light[l_key]

    # core prediction
    def _predict_from_features(self, X):
        preds = np.stack([m.predict(X) for m in self.models], axis=0)  # (n_models, n)
        return preds.mean(axis=0), preds.std(axis=0)

    # fast path
    def predict_from_ids(self, ab_ids, virus_ids):
        ab_feats = []
        valid_abs = []
        for ab in ab_ids:
            if ab in self.heavy_emb and ab in self.light_emb:
                ab_feats.append(np.concatenate([self.heavy_emb[ab], self.light_emb[ab]]))
                valid_abs.append(ab)

        vir_feats = []
        valid_vir = []
        for v in virus_ids:
            if v in self.virus_emb:
                vir_feats.append(self.virus_emb[v])
                valid_vir.append(v)

        if len(ab_feats) == 0 or len(vir_feats) == 0:
            return np.zeros((len(ab_ids), len(virus_ids))), np.zeros((len(ab_ids), len(virus_ids)))

        ab_feats = np.array(ab_feats, dtype=np.float32)   # (n_abs, 2560)
        vir_feats = np.array(vir_feats, dtype=np.float32) # (n_vir, 1280)

        # cross-product
        n_abs, n_vir = len(ab_feats), len(vir_feats)
        X = np.empty((n_abs * n_vir, 3840), dtype=np.float32)
        idx = 0
        for i in range(n_abs):
            for j in range(n_vir):
                X[idx] = np.concatenate([ab_feats[i], vir_feats[j]])
                idx += 1

        mean, std = self._predict_from_features(X)
        return mean.reshape(n_abs, n_vir), std.reshape(n_abs, n_vir)

    # slow path
    def predict_antibodies_vs_viruses(self, ab_seqs, virus_ids):
        """
        this is the primary interface for phase 4 — novel evolved antibodies
        against the current panel (which is always cached).
        """
        # embed novel antibodies
        ab_feats = []
        for i, (h, l) in enumerate(ab_seqs):
            h_emb, l_emb = self._embed_antibody(h, l)
            ab_feats.append(np.concatenate([h_emb, l_emb]))
        ab_feats = np.array(ab_feats, dtype=np.float32)

        # lookup cached viruses
        vir_feats = [self.virus_emb[v] for v in virus_ids if v in self.virus_emb]
        vir_feats = np.array(vir_feats, dtype=np.float32)

        if len(vir_feats) == 0 or len(ab_feats) == 0:
            n_abs, n_vir = len(ab_seqs), len(virus_ids)
            return np.zeros((n_abs, n_vir)), np.zeros((n_abs, n_vir))

        n_abs, n_vir = len(ab_feats), len(vir_feats)
        X = np.empty((n_abs * n_vir, 3840), dtype=np.float32)
        idx = 0
        for i in range(n_abs):
            for j in range(n_vir):
                X[idx] = np.concatenate([ab_feats[i], vir_feats[j]])
                idx += 1

        mean, std = self._predict_from_features(X)
        return mean.reshape(n_abs, n_vir), std.reshape(n_abs, n_vir)


# timing profile 
# I can run this module to see the real numbers
if __name__ == "__main__":
    print("=" * 60)
    print("SURROGATE ORACLE TIMING PROFILE")
    print("=" * 60)

    oracle = SurrogateOracle()

    # grab some cached test IDs
    import pandas as pd
    train_pairs = pd.read_csv("data/processed/train_pairs.csv")
    test_ab = sorted(set(train_pairs["antibody_id"]))[:20]
    test_v = sorted(set(train_pairs["virus_id"]))[:30]

    # fast path
    print("\n FAST PATH: 20 antibodies × 30 viruses = 600 pairs")
    t0 = time.time()
    mean, std = oracle.predict_from_ids(test_ab, test_v)
    dt = time.time() - t0
    print(f"  elapsed: {dt:.3f}s")
    print(f"  per-pair: {dt/600*1000:.2f} ms")
    print(f"  mean pIC50 sample: {mean[:2, :3]}")
    print(f"  std  sample:       {std[:2, :3]}")

    # scale extrapolation
    print(f"\n  extrapolation:")
    print(f"    one acquisition iteration (100 evals against 20 viruses = 2000 pairs): {dt/600*2000:.2f}s")
    print(f"    full phase-6 estimate (4 cond × 10 rep × 17 iter × 2000 pairs): "
          f"{dt/600*2000 * 4 * 10 * 17 / 60:.1f} min just for acquisition")

    # slow path
    print("\n SLOW PATH: 5 novel antibodies × 20 viruses (embeds on the fly)")
    # use a couple of real sequences as stand-ins for "novel" ones
    sample_abs = [a for a in test_ab if a in oracle.heavy_emb and a in oracle.light_emb][:5]
    ab_seqs = [(oracle.heavy_emb[a], oracle.light_emb[a]) for a in sample_abs]
    # fasta
    from Bio import SeqIO
    heavy_fasta = {r.id: str(r.seq) for r in SeqIO.parse("data/raw/catnap_antibody_heavy_aa.fasta", "fasta")}
    light_fasta = {r.id: str(r.seq) for r in SeqIO.parse("data/raw/catnap_antibody_light_aa.fasta", "fasta")}
    real_ab_seqs = []
    for a in sample_abs:
        # find matching fasta entry (prefix match)
        h_hit = next((h for h in heavy_fasta if h.startswith(a + "_")), None)
        l_hit = next((l for l in light_fasta if l.startswith(a + "_")), None)
        if h_hit and l_hit:
            real_ab_seqs.append((heavy_fasta[h_hit], light_fasta[l_hit]))

    if real_ab_seqs:
        t0 = time.time()
        mean2, std2 = oracle.predict_antibodies_vs_viruses(real_ab_seqs[:5], test_v[:20])
        dt2 = time.time() - t0
        print(f"  5 novel antibodies × 20 viruses (100 pairs)")
        print(f"  elapsed: {dt2:.3f}s (this includes esm-2 lazy load if it was the first call)")
        print(f"  per-pair: {dt2/100:.2f} ms")

        # second call uses cached novel embeddings (i think it should be much faster)
        t0 = time.time()
        mean3, std3 = oracle.predict_antibodies_vs_viruses(real_ab_seqs[:5], test_v[:20])
        dt3 = time.time() - t0
        print(f"  second call (novel embeddings cached): {dt3:.3f}s  (per-pair {dt3/100*1000:.2f} ms)")

        # extrapolate to NSGA-II
        embed_cost = dt2 - dt3  # one-time cost for 5 abs
        print(f"\n  extrapolation:")
        print(f"    NSGA-II 100 population, 50 gens: 5000 novel abs to embed")
        print(f"    embedding cost estimate: ~{embed_cost/5 * 5000:.0f}s = {embed_cost/5*5000/60:.1f} min per NSGA-II run")
        print(f"    across 17 iterations × 10 rep × 4 conditions: "
              f"{embed_cost/5*5000*17*10*4/3600:.1f} hours just for embedding")

    print("\nmodule 3.4 interface built. use SurrogateOracle in phase 4.")