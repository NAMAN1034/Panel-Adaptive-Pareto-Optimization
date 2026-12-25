"""
surrogate oracle. loads the trained rf ensemble + cached esm-2 embeddings
and exposes the prediction interfaces that phase 4 and phase 5 need.
"""

import sys
import time
from pathlib import Path

import pickle
import numpy as np
import joblib
import torch
import esm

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

        # lazy
        self._esm_model = None
        self._esm_alphabet = None
        self._esm_batch_converter = None
        self._esm_device = None

        # novel sequence cache
        self._novel_heavy = {}
        self._novel_light = {}
        self._novel_virus = {}
        self._n_predict_pairs = 0
        self._n_embed_calls = 0
        self.n_pairs_predicted = 0
        self.n_seqs_embedded = 0

    # ;azy loader
    def _load_esm(self):
        if self._esm_model is not None:
            return
        print("loading esm-2 650M")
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

    # batched
    def _embed_batch(self, seqs, batch_size=None):
        if not seqs:
            return []
        self.n_seqs_embedded += len(seqs)
        self._load_esm()
        self._n_embed_calls += len(seqs)
        MAX_LEN = 1022
        sanitized = [self._sanitize(s)[:MAX_LEN - 2] for s in seqs]
        lens = [len(s) for s in sanitized]

        if batch_size is None:
            max_len = max(lens) if lens else 100
            if max_len > 500:
                batch_size = 8
            elif max_len > 200:
                batch_size = 16
            else:
                batch_size = 32

        out = []
        for i in range(0, len(sanitized), batch_size):
            chunk = sanitized[i:i + batch_size]
            chunk_lens = lens[i:i + batch_size]
            batch = [(f"s{j}", s) for j, s in enumerate(chunk)]
            _, _, tokens = self._esm_batch_converter(batch)
            tokens = tokens.to(self._esm_device)
            with torch.no_grad():
                results = self._esm_model(tokens, repr_layers=[33], return_contacts=False)
            reps = results["representations"][33]  
            for j, slen in enumerate(chunk_lens):
                if slen == 0:
                    # weird edge case, shouldn't happen for real seqs but guard anyway
                    out.append(np.zeros(1280, dtype=np.float32))
                    continue
                seq_rep = reps[j, 1:slen + 1, :]  
                out.append(seq_rep.mean(dim=0).cpu().numpy())
        return out

    def _embed_one(self, seq):
        # convenience for the timing profile / single-sequence cases
        return self._embed_batch([seq])[0]

    def _embed_antibody(self, heavy_seq, light_seq):
        # single-antibody path (kept for backward compatibility with old code)
        hk, lk = hash(heavy_seq), hash(light_seq)
        if hk not in self._novel_heavy:
            self._novel_heavy[hk] = self._embed_one(heavy_seq)
        if lk not in self._novel_light:
            self._novel_light[lk] = self._embed_one(light_seq)
        return self._novel_heavy[hk], self._novel_light[lk]

    def _embed_antibodies_batched(self, ab_seqs):
        novel_h, novel_l = [], []
        seen_h = set(self._novel_heavy.keys())
        seen_l = set(self._novel_light.keys())
        for h, l in ab_seqs:
            hk, lk = hash(h), hash(l)
            if hk not in seen_h:
                novel_h.append((hk, h))
                seen_h.add(hk)
            if lk not in seen_l:
                novel_l.append((lk, l))
                seen_l.add(lk)

        if novel_h:
            embs = self._embed_batch([s for _, s in novel_h], batch_size=32)
            for (k, _), e in zip(novel_h, embs):
                self._novel_heavy[k] = e
        if novel_l:
            embs = self._embed_batch([s for _, s in novel_l], batch_size=32)
            for (k, _), e in zip(novel_l, embs):
                self._novel_light[k] = e

        feats = []
        for h, l in ab_seqs:
            feats.append(np.concatenate([self._novel_heavy[hash(h)],
                                          self._novel_light[hash(l)]]))
        return np.array(feats, dtype=np.float32)

    def _embed_viruses_batched(self, virus_seqs):
        novel = []
        seen = set(self._novel_virus.keys())
        for s in virus_seqs:
            k = hash(s)
            if k not in seen:
                novel.append((k, s))
                seen.add(k)
        if novel:
            embs = self._embed_batch([s for _, s in novel], batch_size=8)
            for (k, _), e in zip(novel, embs):
                self._novel_virus[k] = e
        return np.array([self._novel_virus[hash(s)] for s in virus_seqs], dtype=np.float32)

    def _predict_from_features(self, X):
        preds = np.stack([m.predict(X) for m in self.models], axis=0)  # (n_models, n)
        self.n_pairs_predicted += len(X)
        return preds.mean(axis=0), preds.std(axis=0)

    def _predict_cross(self, ab_feats, vir_feats):
        """build the (n_abs * n_vir, 3840) feature matrix and predict."""
        n_abs, n_vir = len(ab_feats), len(vir_feats)
        self._n_predict_pairs += n_abs * n_vir
        X = np.empty((n_abs * n_vir, 3840), dtype=np.float32)
        idx = 0
        for i in range(n_abs):
            for j in range(n_vir):
                X[idx] = np.concatenate([ab_feats[i], vir_feats[j]])
                idx += 1
        mean, std = self._predict_from_features(X)
        return mean.reshape(n_abs, n_vir), std.reshape(n_abs, n_vir)

    # fast
    def predict_from_ids(self, ab_ids, virus_ids):
        ab_feats = []
        for ab in ab_ids:
            if ab in self.heavy_emb and ab in self.light_emb:
                ab_feats.append(np.concatenate([self.heavy_emb[ab], self.light_emb[ab]]))
        vir_feats = [self.virus_emb[v] for v in virus_ids if v in self.virus_emb]
        if len(ab_feats) == 0 or len(vir_feats) == 0:
            return (np.zeros((len(ab_ids), len(virus_ids))),
                    np.zeros((len(ab_ids), len(virus_ids))))
        return self._predict_cross(
            np.array(ab_feats, dtype=np.float32),
            np.array(vir_feats, dtype=np.float32),
        )

    # slow
    def predict_antibodies_vs_viruses(self, ab_seqs, virus_ids):
        if not ab_seqs or not virus_ids:
            return (np.zeros((len(ab_seqs), len(virus_ids))),
                    np.zeros((len(ab_seqs), len(virus_ids))))
        ab_feats = self._embed_antibodies_batched(ab_seqs)
        vir_feats_list = [self.virus_emb[v] for v in virus_ids if v in self.virus_emb]
        if not vir_feats_list:
            return (np.zeros((len(ab_seqs), len(virus_ids))),
                    np.zeros((len(ab_seqs), len(virus_ids))))
        return self._predict_cross(ab_feats, np.array(vir_feats_list, dtype=np.float32))

    def predict_antibodies_vs_virus_seqs(self, ab_seqs, virus_seqs):
        if not ab_seqs or not virus_seqs:
            return (np.zeros((len(ab_seqs), len(virus_seqs))),
                    np.zeros((len(ab_seqs), len(virus_seqs))))
        ab_feats = self._embed_antibodies_batched(ab_seqs)
        vir_feats = self._embed_viruses_batched(virus_seqs)
        return self._predict_cross(ab_feats, vir_feats)



if __name__ == "__main__":
    print("SURROGATE ORACLE TIMING PROFILE")

    oracle = SurrogateOracle()

    import pandas as pd
    train_pairs = pd.read_csv("data/processed/train_pairs.csv")
    test_ab = sorted(set(train_pairs["antibody_id"]))[:20]
    test_v = sorted(set(train_pairs["virus_id"]))[:30]

    print("\nFAST PATH: 20 antibodies x 30 viruses = 600 pairs")
    t0 = time.time()
    mean, std = oracle.predict_from_ids(test_ab, test_v)
    dt = time.time() - t0
    print(f"  elapsed: {dt:.3f}s  per-pair: {dt/600*1000:.2f} ms")
    print(f"  mean sample: {mean[:2, :3]}")
    print(f"  std  sample: {std[:2, :3]}")

    print("\nBATCHED SLOW PATH: 10 novel abs x 20 viruses (first call loads esm-2)")
    from Bio import SeqIO
    heavy_fasta = {r.id: str(r.seq) for r in SeqIO.parse("data/raw/catnap_antibody_heavy_aa.fasta", "fasta")}
    light_fasta = {r.id: str(r.seq) for r in SeqIO.parse("data/raw/catnap_antibody_light_aa.fasta", "fasta")}
    real_ab_seqs = []
    for a in test_ab[:10]:
        h_hit = next((h for h in heavy_fasta if h.startswith(a + "_")), None)
        l_hit = next((l for l in light_fasta if l.startswith(a + "_")), None)
        if h_hit and l_hit:
            real_ab_seqs.append((heavy_fasta[h_hit], light_fasta[l_hit]))

    t0 = time.time()
    mean2, std2 = oracle.predict_antibodies_vs_viruses(real_ab_seqs[:10], test_v[:20])
    dt2 = time.time() - t0
    print(f"  first call elapsed: {dt2:.3f}s  (includes esm-2 load ~6s)")

    t0 = time.time()
    mean3, std3 = oracle.predict_antibodies_vs_viruses(real_ab_seqs[:10], test_v[:20])
    dt3 = time.time() - t0
    print(f"  second call elapsed: {dt3:.3f}s  per-pair: {dt3/200*1000:.2f} ms")
    print(f"  (number for nsga-ii)")