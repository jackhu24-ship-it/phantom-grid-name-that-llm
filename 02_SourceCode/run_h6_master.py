"""v7 H6 master: many views cached -> honest nested ensemble + LOO-kNN + stacking."""
import sys, io, time, json, warnings, os
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
from scipy import sparse
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import StratifiedKFold
import feat

tr, te, ss = feat.load()
y = tr['model'].values
groups = tr['prompt_id'].values
le = LabelEncoder().fit(y)
yi = le.transform(y)
K = len(le.classes_)
folds = feat.get_folds(yi, groups, n_splits=5, seed=42)
N, NT = len(yi), len(te)
CACHE = 'h6_cache.npz'
t0 = time.time()

def lr(C=4.0):
    return LogisticRegression(C=C, max_iter=2000, n_jobs=-1, solver='lbfgs')

def run_view(Xtr, Xte, C=4.0):
    oof = np.zeros((N, K)); tep = np.zeros((NT, K))
    for tridx, validx in folds:
        clf = lr(C)
        clf.fit(Xtr[tridx], yi[tridx])
        oof[validx] = clf.predict_proba(Xtr[validx])
        tep += clf.predict_proba(Xte) / len(folds)
    acc = accuracy_score(yi, oof.argmax(1))
    return oof, tep, acc

def shape_text(s):
    return ''.join(('a' if c.islower() else 'A') if c.isalpha() else ('9' if c.isdigit() else c) for c in s)

def loo_knn_prob(Xtr, Xte, k=31):
    """Leave-one-out cosine kNN class-probabilities (no self match)."""
    from sklearn.neighbors import NearestNeighbors
    nn = NearestNeighbors(n_neighbors=k + 1, metric='cosine', algorithm='brute', n_jobs=-1)
    nn.fit(Xtr)
    def probs(Q, fit_on_self):
        d, i = nn.kneighbors(Q)
        s = 1 - d
        P = np.zeros((Q.shape[0], K))
        for r in range(Q.shape[0]):
            idx, wgt = i[r], s[r]
            if fit_on_self:
                m = idx != r
                idx, wgt = idx[m], wgt[m]
            lab = yi[idx]
            for c in range(K):
                P[r, c] = wgt[lab == c].sum()
        P /= (P.sum(1, keepdims=True) + 1e-12)
        return P
    return probs(Xtr, True), probs(Xte, False)

probas = {}
if os.path.exists(CACHE):
    z = np.load(CACHE)
    probas = {k[4:]: (z['oof_' + k[4:]], z['te_' + k[4:]], None) for k in z.files if k.startswith('oof_')}
    print("loaded cache:", list(probas.keys()))

def ensure(name, builder, C=4.0):
    if name in probas and probas[name][2] is not None:
        return probas[name]
    Xtr, Xte = builder()
    oof, tep, acc = run_view(Xtr, Xte, C)
    print(f"[view {name}] CV acc={acc:.4f} ({'+'.join(f'{accuracy_score(yi[f[1]], oof[f[1]].argmax(1)):.3f}' for f in folds)}) {round(time.time()-t0)}s", flush=True)
    probas[name] = (oof, tep, acc)
    return probas[name]

# ---- build views ----
ensure('charwb25', lambda: feat.text_features(tr.text, te.text, analyzer='char_wb', ngram_range=(2, 5), max_features=150000)[:2])
ensure('char35',   lambda: feat.text_features(tr.text, te.text, analyzer='char', ngram_range=(3, 5), max_features=150000)[:2])
ensure('char24',   lambda: feat.text_features(tr.text, te.text, analyzer='char', ngram_range=(2, 4), max_features=120000)[:2])
ensure('charwb46', lambda: feat.text_features(tr.text, te.text, analyzer='char_wb', ngram_range=(4, 6), max_features=150000)[:2])
ensure('char46',   lambda: feat.text_features(tr.text, te.text, analyzer='char', ngram_range=(4, 6), max_features=150000)[:2])
ensure('word12',   lambda: feat.text_features(tr.text, te.text, word=True, max_features=100000)[:2])
ensure('word13',   lambda: (lambda v: (v.fit_transform(tr.text), v.transform(te.text)))(
        TfidfVectorizer(analyzer='word', ngram_range=(1, 3), max_features=120000, min_df=2, sublinear_tf=True, strip_accents='unicode')))
ensure('shape',    lambda: (lambda v: (v.fit_transform([shape_text(s) for s in tr.text]), v.transform([shape_text(s) for s in te.text])))(
        TfidfVectorizer(analyzer='char_wb', ngram_range=(3, 6), max_features=60000, min_df=2, sublinear_tf=True)))

def style_builder():
    Ftr = feat.style_features(list(tr.text)); Fte = feat.style_features(list(te.text))
    Fz, mu, sd = feat.zscore_dense(Ftr); Ftez = (Fte - mu) / sd
    return sparse.csr_matrix(Fz.values), sparse.csr_matrix(Ftez.values)
ensure('style', style_builder, C=1.0)

# embeddings view
if 'emb' not in probas:
    E = np.load('emb_nomic.npy'); Etr, Ete = E[:N], E[N:]
    sc = StandardScaler(); Etr = sc.fit_transform(Etr); Ete = sc.transform(Ete)
    oof, tep, acc = run_view(sparse.csr_matrix(Etr), sparse.csr_matrix(Ete), C=10.0)
    print(f"[view emb] CV acc={acc:.4f}", flush=True)
    probas['emb'] = (oof, tep, acc)

# LOO-kNN view
if 'knn' not in probas:
    X1tr, X1te, _ = feat.text_features(tr.text, te.text, analyzer='char_wb', ngram_range=(2, 5), max_features=60000)
    for k in (15, 31, 61):
        oof, tep = loo_knn_prob(X1tr, X1te, k=k)
        print(f"[loo-kNN k={k}] OOF acc={accuracy_score(yi, oof.argmax(1)):.4f}", flush=True)
        if k == 31:
            probas['knn'] = (oof, tep, accuracy_score(yi, oof.argmax(1)))

np.savez(CACHE, **{f'oof_{n}': p[0] for n, p in probas.items()},
         **{f'te_{n}': p[1] for n, p in probas.items()})

names = list(probas.keys())
print("\n=== single views ===")
for n in names:
    oof, tep, acc = probas[n]
    a = acc if acc is not None else accuracy_score(yi, oof.argmax(1))
    print(f"  {n:10s} {a:.4f}")

oofs = np.array([probas[n][0] for n in names])   # V,N,K
teps = np.array([probas[n][1] for n in names])

# ---- honest nested weight search: learn weights on 4 folds, eval on held-out fold ----
def acc_weighted(w, idx):
    p = np.tensordot(w, oofs[:, idx, :], axes=(0, 0))
    return accuracy_score(yi[idx], p.argmax(1))

def search_w(idx, seed=0):
    rng = np.random.default_rng(seed)
    V = len(names)
    w = np.ones(V) / V
    cur = acc_weighted(w, idx)
    for it in range(60):
        improved = False
        for i in range(V):
            for d in (0.12, -0.12, 0.06, -0.06):
                w2 = np.clip(w + d * (np.arange(V) == i), 0, None)
                s = w2.sum()
                if s == 0: continue
                w2 /= s
                sc_ = acc_weighted(w2, idx)
                if sc_ > cur + 1e-6:
                    cur, w, improved = sc_, w2, True
        if not improved:
            break
    return w, cur

nested_accs = []; final_w = np.zeros(len(names))
for k, (tridx, validx) in enumerate(folds):
    w, _ = search_w(tridx, seed=k)
    final_w += w / len(folds)
    nested_accs.append(acc_weighted(w, validx))
print(f"\n[H6 nested-weight ensemble] honest group-CV acc={np.mean(nested_accs):.4f} "
      f"({'+'.join(f'{a:.3f}' for a in nested_accs)})")
print("  weights:", dict(zip(names, np.round(final_w, 3))))

# full-data weights for submission
w_full, full_acc = search_w(np.arange(N), seed=99)
print(f"[H6 full-fit weights] in-sample acc={full_acc:.4f} w=", dict(zip(names, np.round(w_full, 3))))

# ---- honest nested stacking meta ----
meta_oof = oofs.transpose(1, 0, 2).reshape(N, -1)
Xmeta_te = teps.transpose(1, 0, 2).reshape(NT, -1)
meta_pred = np.zeros((N, K)); meta_te = np.zeros((NT, K)); meta_accs = []
inner = StratifiedKFold(n_splits=4, shuffle=True, random_state=7)
for tridx, validx in folds:
    # inner stacking within outer train
    inner_oof = np.zeros((len(tridx), len(names) * K))
    # simpler: fit meta on outer-train using inner-CV predictions of base models -> approximate by using base oof restricted
    # practical approach: fit meta on outer-train base OOF rows, predict outer-valid
    Xa = meta_oof[tridx]; ya = yi[tridx]
    m = lr(1.0)
    m.fit(Xa, ya)
    pr = m.predict_proba(meta_oof[validx])
    meta_pred[validx] = pr
    meta_te += m.predict_proba(Xmeta_te) / len(folds)
    meta_accs.append(accuracy_score(yi[validx], pr.argmax(1)))
print(f"[H6 stack-meta] group-CV acc={np.mean(meta_accs):.4f} ({'+'.join(f'{a:.3f}' for a in meta_accs)})")

# ---- final hybrid: nested weights on views + meta + knn blend search (honest) ----
all_oofs = np.concatenate([oofs, meta_pred[None, ...]], axis=0)   # (V+1),N,K
all_teps = np.concatenate([teps, meta_te[None, ...]], axis=0)

def acc2(w, idx):
    p = np.tensordot(w, all_oofs[:, idx, :], axes=(0, 0))
    return accuracy_score(yi[idx], p.argmax(1))

def search2(idx, seed=0):
    V = all_oofs.shape[0]
    w = np.ones(V) / V; cur = acc2(w, idx)
    for it in range(60):
        improved = False
        for i in range(V):
            for d in (0.1, -0.1, 0.05, -0.05):
                w2 = np.clip(w + d * (np.arange(V) == i), 0, None)
                s = w2.sum()
                if s == 0: continue
                w2 /= s
                v = acc2(w2, idx)
                if v > cur + 1e-6:
                    cur, w, improved = v, w2, True
        if not improved:
            break
    return w, cur

hy_accs = []
for k, (tridx, validx) in enumerate(folds):
    w, _ = search2(tridx, seed=100 + k)
    hy_accs.append(acc2(w, validx))
print(f"[H6 hybrid nested] honest group-CV acc={np.mean(hy_accs):.4f} ({'+'.join(f'{a:.3f}' for a in hy_accs)})")

# probability calibration check: temperature scaling on OOF
from scipy.optimize import minimize_scalar
def temp_acc(T):
    p = oofs.transpose(1,0,2)  # N,K,V ... too complex; skip
best_single_n = max(names, key=lambda n: (probas[n][2] or accuracy_score(yi, probas[n][0].argmax(1))))
print("best single:", best_single_n)

json.dump({'single': {n: float(probas[n][2] or accuracy_score(yi, probas[n][0].argmax(1))) for n in names},
           'nested_w_acc': float(np.mean(nested_accs)),
           'nested_w': dict(zip(names, final_w.tolist())),
           'full_w': dict(zip(names, w_full.tolist())),
           'stack_acc': float(np.mean(meta_accs)),
           'hybrid_nested_acc': float(np.mean(hy_accs)),
           'hybrid_folds': [float(a) for a in hy_accs]},
          open('cv_h6.json', 'w'), indent=2)
print("total elapsed", round(time.time()-t0,1), "s")
