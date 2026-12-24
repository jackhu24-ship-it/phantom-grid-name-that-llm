"""v7 FINAL: fully nested honest evaluation of multi-view stack, then fit final model -> submission.

Per outer group-fold:
  - vectorizers fit ONLY on outer-train (no unsupervised leakage into valid)
  - base views get inner-OOF probas on outer-train (for meta training)
  - base views refit on full outer-train -> proba on outer-valid
  - meta LogReg + weight-search ensemble trained on inner-OOF, applied to outer-valid
Then: full-data fit (bases on full train, meta from group-OOF) -> test proba -> submission.parquet.
"""
import sys, io, time, json, warnings, os
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
from scipy import sparse
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import StratifiedGroupKFold
import feat

tr, te, ss = feat.load()
y = tr['model'].values
groups = tr['prompt_id'].values
le = LabelEncoder().fit(y)
yi = le.transform(y)
K = len(le.classes_)
N, NT = len(yi), len(te)
seed = 42
outer = list(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed).split(np.zeros(N), yi, groups))
t0 = time.time()

VIEW_NAMES = ['char23', 'char24', 'char35', 'charwb25', 'char46', 'word12', 'word13', 'shape', 'style', 'punct', 'hier']

def lr(C=4.0):
    return LogisticRegression(C=C, max_iter=2000, n_jobs=-1, solver='lbfgs')

def shape_text(s):
    return ''.join(('a' if c.islower() else 'A') if c.isalpha() else ('9' if c.isdigit() else c) for c in s)

def punct_text(s):
    return ''.join(c if not c.isalnum() and c != ' ' else (' ' if c == ' ' else '') for c in s)

class ViewBuilder:
    """Stateless-ish view builders; vectorizers fit on given train texts."""
    def __init__(self, train_texts, test_texts):
        self.tr = list(train_texts); self.te = list(test_texts)
        self._cache = {}
    def _tfidf(self, key, analyzer, ngram, maxf, texts_tr, texts_te, min_df=2):
        v = TfidfVectorizer(analyzer=analyzer, ngram_range=ngram, max_features=maxf,
                            min_df=min_df, sublinear_tf=True, max_df=0.98, strip_accents='unicode' if analyzer == 'word' else None)
        return v.fit_transform(texts_tr), v.transform(texts_te)
    def get(self, name):
        if name in self._cache: return self._cache[name]
        if name == 'char23': r = self._tfidf('c23', 'char', (2, 3), 100000, self.tr, self.te)
        elif name == 'char24': r = self._tfidf('c24', 'char', (2, 4), 120000, self.tr, self.te)
        elif name == 'char35': r = self._tfidf('c35', 'char', (3, 5), 150000, self.tr, self.te)
        elif name == 'charwb25': r = self._tfidf('cw25', 'char_wb', (2, 5), 150000, self.tr, self.te)
        elif name == 'char46': r = self._tfidf('c46', 'char', (4, 6), 150000, self.tr, self.te)
        elif name == 'word12': r = self._tfidf('w12', 'word', (1, 2), 100000, self.tr, self.te)
        elif name == 'word13': r = self._tfidf('w13', 'word', (1, 3), 120000, self.tr, self.te)
        elif name == 'shape':
            r = self._tfidf('sh', 'char_wb', (3, 6), 60000, [shape_text(s) for s in self.tr], [shape_text(s) for s in self.te])
        elif name == 'punct':
            r = self._tfidf('pu', 'char', (1, 4), 30000, [punct_text(s) for s in self.tr], [punct_text(s) for s in self.te], min_df=3)
        elif name == 'style':
            Ftr = feat.style_features(self.tr); Fte = feat.style_features(self.te)
            Fz, mu, sd = feat.zscore_dense(Ftr); Ftez = (Fte - mu) / sd
            r = (sparse.csr_matrix(Fz.values), sparse.csr_matrix(Ftez.values))
        else:
            raise KeyError(name)
        self._cache[name] = r
        return r

def fit_predict_proba(Xtr, ytr, Xq, C=4.0):
    clf = lr(C)
    clf.fit(Xtr, ytr)
    return clf.predict_proba(Xq)

def hier_proba(Xtr, ytr, fam_tr, Xq, fam_q, fam_map):
    """Hierarchical: P(family) * P(model|family). Returns (Nq, K) proba."""
    fclf = lr(2.0)
    fclf.fit(Xtr, fam_tr)
    fp = fclf.predict_proba(Xq)
    out = np.zeros((Xq.shape[0], K))
    for fi in range(len(fclf.classes_)):
        f = fclf.classes_[fi]
        m = fam_tr == f
        if m.sum() < 10: continue
        sub_classes = np.unique(ytr[m])
        if len(sub_classes) == 1:
            out[:, sub_classes[0]] += fp[:, fi]
            continue
        sub = lr(4.0)
        sub.fit(Xtr[m], ytr[m])
        sp = sub.predict_proba(Xq)
        cls = sub.classes_
        out[:, cls] += fp[:, fi:fi + 1] * sp
    return out

FAM_OF = {c: next(i for i, f in enumerate(['gpt', 'claude', 'gemini', 'glm', 'kimi', 'qwen']) if c.startswith(f)) for c in le.classes_}
fam_y = np.array([FAM_OF[c] for c in y])

# ============ NESTED HONEST CV ============
view_acc = {n: [] for n in VIEW_NAMES}
meta_accs = []; wgt_accs = []; hier_only = []
inner_folds_cache = {}

def inner_splits(idx, k=3):
    key = (tuple(idx), k)
    if key in inner_folds_cache: return inner_folds_cache[key]
    s = list(StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=13).split(
        np.zeros(len(idx)), yi[idx], groups[idx]))
    res = [(idx[a], idx[b]) for a, b in s]
    inner_folds_cache[key] = res
    return res

def search_w(oofs, yidx, iters=50, seed=0):
    """oofs: (V, n, K) probas over sample set; returns weight maximizing accuracy."""
    V = oofs.shape[0]
    def acc(w):
        return accuracy_score(yidx, np.tensordot(w, oofs, axes=(0, 0)).argmax(1))
    w = np.ones(V) / V; cur = acc(w)
    for _ in range(iters):
        imp = False
        for i in range(V):
            for d in (0.1, -0.1, 0.05, -0.05):
                w2 = np.clip(w + d * (np.arange(V) == i), 0, None)
                s = w2.sum()
                if s == 0: continue
                w2 /= s
                v = acc(w2)
                if v > cur + 1e-6: cur, w, imp = v, w2, True
        if not imp: break
    return w, cur

for ok, (otr, oval) in enumerate(outer):
    vb = ViewBuilder(tr.text.iloc[otr], tr.text.iloc[oval])
    # inner OOF for meta training
    inn = inner_splits(otr, 3)
    posmap = {int(v): i for i, v in enumerate(otr)}
    inner_oof = {n: np.zeros((len(otr), K)) for n in VIEW_NAMES}
    for a, b in inn:
        vb_a = ViewBuilder(tr.text.iloc[a], tr.text.iloc[b])
        pb = [posmap[int(v)] for v in b]
        for n in VIEW_NAMES:
            if n == 'hier': continue
            XA, XB = vb_a.get(n)
            if n == 'style':
                inner_oof[n][pb] = fit_predict_proba(XA, yi[a], XB, C=1.0)
            else:
                inner_oof[n][pb] = fit_predict_proba(XA, yi[a], XB, C=4.0)
    # hier inner OOF (use char24 features)
    inner_hier = np.zeros((len(otr), K))
    for a, b in inn:
        vb_h = ViewBuilder(tr.text.iloc[a], tr.text.iloc[b])
        XA, XB = vb_h.get('char24')
        inner_hier[[posmap[int(v)] for v in b]] = hier_proba(XA, yi[a], fam_y[a], XB, None, FAM_OF)
    inner_oof['hier'] = inner_hier

    # outer-valid probas: fit on full outer-train
    outer_proba = {}
    for n in VIEW_NAMES:
        if n == 'hier':
            XA, XB = vb.get('char24')
            outer_proba[n] = hier_proba(XA, yi[otr], fam_y[otr], XB, None, FAM_OF)
        else:
            XA, XB = vb.get(n)
            C = 1.0 if n == 'style' else 4.0
            outer_proba[n] = fit_predict_proba(XA, yi[otr], XB, C=C)

    for n in VIEW_NAMES:
        view_acc[n].append(accuracy_score(yi[oval], outer_proba[n].argmax(1)))

    # meta: train on inner OOF (indexed by position in otr), predict outer-valid
    meta_X = np.concatenate([inner_oof[n] for n in VIEW_NAMES], axis=1)
    m = lr(0.5)
    m.fit(meta_X, yi[otr])
    meta_p = m.predict_proba(np.concatenate([outer_proba[n] for n in VIEW_NAMES], axis=1))
    meta_accs.append(accuracy_score(yi[oval], meta_p.argmax(1)))

    # weight search on inner OOF, apply to outer-valid
    oofs_in = np.array([inner_oof[n] for n in VIEW_NAMES])
    w, _ = search_w(oofs_in, yi[otr], iters=40, seed=ok)
    wp = np.tensordot(w, np.array([outer_proba[n] for n in VIEW_NAMES]), axes=(0, 0))
    wgt_accs.append(accuracy_score(yi[oval], wp.argmax(1)))

    print(f"fold{ok}: meta={meta_accs[-1]:.3f} wgt={wgt_accs[-1]:.3f} "
          f"best_view={max(view_acc, key=lambda n: view_acc[n][-1])}({max(v[-1] for v in view_acc.values()):.3f}) "
          f"{round(time.time()-t0)}s", flush=True)

print("\n=== NESTED HONEST group-CV (vectorizers fit on outer-train only) ===")
for n in VIEW_NAMES:
    print(f"  {n:10s} {np.mean(view_acc[n]):.4f}  ({'+'.join(f'{a:.3f}' for a in view_acc[n])})")
print(f"  META-stack {np.mean(meta_accs):.4f}  ({'+'.join(f'{a:.3f}' for a in meta_accs)})")
print(f"  WGT-ens    {np.mean(wgt_accs):.4f}  ({'+'.join(f'{a:.3f}' for a in wgt_accs)})")

json.dump({'views': {n: [float(a) for a in view_acc[n]] for n in VIEW_NAMES},
           'meta': [float(a) for a in meta_accs], 'wgt': [float(a) for a in wgt_accs]},
          open('cv_h7_nested.json', 'w'), indent=2)
print("nested elapsed", round(time.time()-t0, 1), "s")
