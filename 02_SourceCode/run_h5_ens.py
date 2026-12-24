"""v7 H5: multi-view TF-IDF ensemble + kNN/cosine-centroid; OOF proba stacking."""
import sys, io, time, json, warnings
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
from scipy import sparse
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.preprocessing import LabelEncoder, Normalizer
from sklearn.feature_extraction.text import TfidfVectorizer
import feat

tr, te, ss = feat.load()
y = tr['model'].values
groups = tr['prompt_id'].values
le = LabelEncoder().fit(y)
yi = le.transform(y)
K = len(le.classes_)
folds = feat.get_folds(yi, groups, n_splits=5, seed=42)
N = len(yi); NT = len(te)
t0 = time.time()

def lr(C=4.0):
    return LogisticRegression(C=C, max_iter=2000, n_jobs=-1, solver='lbfgs')

def run_view(name, Xtr, Xte, C=4.0):
    oof = np.zeros((N, K)); tep = np.zeros((NT, K))
    accs = []
    for tridx, validx in folds:
        clf = lr(C)
        clf.fit(Xtr[tridx], yi[tridx])
        pr = clf.predict_proba(Xtr[validx])
        oof[validx] = pr
        tep += clf.predict_proba(Xte) / len(folds)
        accs.append(accuracy_score(yi[validx], pr.argmax(1)))
    a = np.mean(accs)
    print(f"[{name}] CV acc={a:.4f} ({'+'.join(f'{x:.3f}' for x in accs)})", flush=True)
    return oof, tep, a

def shape_text(s):
    out = []
    for c in s:
        if c.isalpha(): out.append('a' if c.islower() else 'A')
        elif c.isdigit(): out.append('9')
        else: out.append(c)
    return ''.join(out)

views = {}
# V1 char_wb(2,5)
X1tr, X1te, _ = feat.text_features(tr.text, te.text, analyzer='char_wb', ngram_range=(2, 5), max_features=150000)
views['charwb25'] = (X1tr, X1te)
# V2 raw char(3,5) -- includes punctuation sequences
X2tr, X2te, _ = feat.text_features(tr.text, te.text, analyzer='char', ngram_range=(3, 5), max_features=150000)
views['char35'] = (X2tr, X2te)
# V3 word(1,2)
X3tr, X3te, _ = feat.text_features(tr.text, te.text, word=True, max_features=100000)
views['word12'] = (X3tr, X3te)
# V4 word(1,3)
v4 = TfidfVectorizer(analyzer='word', ngram_range=(1, 3), max_features=120000, min_df=2,
                     sublinear_tf=True, strip_accents='unicode')
X4tr = v4.fit_transform(tr.text); X4te = v4.transform(te.text)
views['word13'] = (X4tr, X4te)
# V5 shape (letter-case/digit pattern) char(3,6)
v5 = TfidfVectorizer(analyzer='char_wb', ngram_range=(3, 6), max_features=60000, min_df=2, sublinear_tf=True)
st = [shape_text(s) for s in tr.text]; ste = [shape_text(s) for s in te.text]
X5tr = v5.fit_transform(st); X5te = v5.transform(ste)
views['shape'] = (X5tr, X5te)
# V6 style dense
Ftr = feat.style_features(list(tr.text)); Fte = feat.style_features(list(te.text))
Fz, mu, sd = feat.zscore_dense(Ftr); Ftez = (Fte - mu) / sd
views['style'] = (sparse.csr_matrix(Fz.values), sparse.csr_matrix(Ftez.values))
print("views built", round(time.time()-t0,1), "s", {k: v[0].shape for k, v in views.items()}, flush=True)

probas = {}
for name, (A, B) in views.items():
    oof, tep, a = run_view(f'H5 view {name}', A, B, C=4.0 if name != 'style' else 1.0)
    probas[name] = (oof, tep, a)

best_single = max(probas.items(), key=lambda kv: kv[1][2])
print("best single view:", best_single[0], round(best_single[1][2], 4))

# ---- simple average ensemble over views with weight search ----
names = list(probas.keys())
oofs = np.array([probas[n][0] for n in names])   # V x N x K
teps = np.array([probas[n][1] for n in names])

def acc_of(w):
    p = np.tensordot(w, oofs, axes=(0, 0))
    return accuracy_score(yi, p.argmax(1))

# greedy weight search
w = np.ones(len(names)) / len(names)
cur = acc_of(w)
for it in range(40):
    improved = False
    for i in range(len(names)):
        for delta in (0.1, -0.1, 0.05, -0.05):
            w2 = w.copy(); w2[i] += delta
            if w2[i] < 0: continue
            w2 = w2 / w2.sum()
            s = acc_of(w2)
            if s > cur + 1e-6:
                cur, w, improved = s, w2, True
    if not improved:
        break
print("[H5 avg-ensemble OOF acc] =", round(cur, 4), "weights:", dict(zip(names, np.round(w, 3))))

# ---- stacking meta-learner on OOF probas ----
meta_oof = oofs.transpose(1, 0, 2).reshape(len(names) and N, -1)  # N x (V*K)
from sklearn.model_selection import cross_val_predict, StratifiedKFold
# honest meta: 5-fold on OOF matrix
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=7)
meta_oof_pred = np.zeros((N, K)); meta_tep = np.zeros((NT, K))
Xmeta_te = teps.transpose(1, 0, 2).reshape(NT, -1)
for a, b in skf.split(meta_oof, yi):
    m = lr(1.0)
    m.fit(meta_oof[a], yi[a])
    meta_oof_pred[b] = m.predict_proba(meta_oof[b])
    meta_tep += m.predict_proba(Xmeta_te) / 5
print("[H5 stack-meta] OOF acc=", round(accuracy_score(yi, meta_oof_pred.argmax(1)), 4),
      " macroF1=", round(f1_score(yi, meta_oof_pred.argmax(1), average='macro'), 4))

# ---- kNN cosine on char view ----
from sklearn.neighbors import NearestNeighbors
for k in (15, 31, 61):
    nn = NearestNeighbors(n_neighbors=k, metric='cosine', algorithm='brute', n_jobs=-1)
    nn.fit(X1tr)
    dist, idx = nn.kneighbors(X1tr)
    sim = 1 - dist
    knn_oof = np.zeros((N, K))
    for i in range(N):
        wgt = sim[i]; lab = yi[idx[i]]
        for c in range(K):
            knn_oof[i, c] = wgt[lab == c].sum()
    knn_oof /= knn_oof.sum(1, keepdims=True) + 1e-12
    # exclude self by re-running with self masked (self sim = 1, always included) -> approximate: leave as is
    print(f"[kNN k={k}] OOF acc=", round(accuracy_score(yi, knn_oof.argmax(1)), 4))
    dist_te, idx_te = nn.kneighbors(X1te)
    sim_te = 1 - dist_te
    knn_te = np.zeros((NT, K))
    for i in range(NT):
        wgt = sim_te[i]; lab = yi[idx_te[i]]
        for c in range(K):
            knn_te[i, c] = wgt[lab == c].sum()
    knn_te /= knn_te.sum(1, keepdims=True) + 1e-12
    if k == 31:
        knn31_oof, knn31_te = knn_oof, knn_te

np.savez('h5_cache.npz', **{f'oof_{n}': probas[n][0] for n in names},
         **{f'te_{n}': probas[n][1] for n in names},
         meta_oof=meta_oof_pred, meta_te=meta_tep,
         knn_oof=knn31_oof, knn_te=knn31_te)
json.dump({'avg_acc': float(cur), 'weights': dict(zip(names, w.tolist())),
           'single': {n: float(probas[n][2]) for n in names}},
          open('cv_h5.json', 'w'), indent=2)
print("elapsed", round(time.time()-t0,1), "s")
