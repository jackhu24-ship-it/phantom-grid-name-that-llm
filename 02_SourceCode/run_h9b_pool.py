"""v7 H9b: memory-lean pool training.
- pool subsampled to POOL_N rows (stratified by model)
- hashing vectorizers with dtype=float32, built-in norms avoided -> TF-IDF fit ONCE on pool
  (pool is always-available training data => no leakage into official CV)
- transforms cached outside folds; each fold only hstacks + fits SGD
"""
import sys, io, time, json, warnings, os, gc
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import HashingVectorizer, TfidfTransformer
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import StratifiedGroupKFold

POOL_N = int(os.environ.get('POOL_N', 120000))
t0 = time.time()
def log(*a):
    print(*a, f"[{time.time()-t0:.0f}s]", flush=True)

tr = pd.read_csv('train.csv'); te = pd.read_csv('test.csv')
le = LabelEncoder().fit(tr.model)
yi = le.transform(tr.model.values)
K = len(le.classes_)
N, NT = len(yi), len(te)
folds = list(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
             .split(np.zeros(N), yi, tr.prompt_id.values))

pool = pd.read_parquet('pool/ntl_open_pool.parquet',
                       columns=['text', 'model', 'flag_near_train_prompt', 'w', 'n_words'])
pool = pool[(~pool.flag_near_train_prompt) & (pool.n_words >= 20) & pool.model.isin(le.classes_)]
# stratified subsample
per = max(1, POOL_N // K)
parts = []
for m, g in pool.groupby('model'):
    parts.append(g.sample(min(per, len(g)), random_state=0))
pool = pd.concat(parts).sample(frac=1, random_state=0).reset_index(drop=True)
log("pool subsample:", len(pool))
p_texts = pool.text.values
p_y = le.transform(pool.model.values)
p_w = np.clip(pool.w.values.astype(np.float32), 0.05, 8.0); p_w /= p_w.mean()

def make_hv(kind):
    if kind == 'char':
        return HashingVectorizer(analyzer='char_wb', ngram_range=(3, 5), n_features=2**17,
                                 alternate_sign=False, norm=None, dtype=np.float32)
    return HashingVectorizer(analyzer='word', ngram_range=(1, 2), n_features=2**16,
                             alternate_sign=False, norm=None, dtype=np.float32)

def build_view(kind, cache_tag):
    """Fit IDF on pool; transform pool + official train + test. Cached to disk (separate parts)."""
    cf = f'cache_{cache_tag}.npz'
    if os.path.exists(cf):
        z = sparse.load_npz(cf)
        n_p = len(p_texts)
        log(f"[{kind}] loaded cache", z.shape)
        return z[:n_p], z[n_p:n_p + N], z[n_p + N:]
    hv = make_hv(kind)
    tt = TfidfTransformer(sublinear_tf=True, norm='l2')
    # chunked transform to bound transient memory
    CH = 20000
    parts_p = []
    for i in range(0, len(p_texts), CH):
        parts_p.append(hv.transform(p_texts[i:i + CH]))
    Xp_raw = sparse.vstack(parts_p, format='csr')
    del parts_p; gc.collect()
    Xp = tt.fit_transform(Xp_raw)
    del Xp_raw; gc.collect()
    log(f"[{kind}] pool transformed", Xp.shape, Xp.nnz)
    Xo = tt.transform(hv.transform(list(tr.text)))
    Xt = tt.transform(hv.transform(list(te.text)))
    del hv, tt; gc.collect()
    X = sparse.vstack([Xp, Xo, Xt], format='csr')
    sparse.save_npz(cf, X)
    del X, Xp, Xo, Xt; gc.collect()
    log(f"[{kind}] saved cache")
    n_p = len(p_texts)
    z = sparse.load_npz(cf)
    return z[:n_p], z[n_p:n_p + N], z[n_p + N:]

def run(kind, tag, alpha=1e-7, view='single'):
    Xp, Xo, Xt = build_view(kind, tag)
    oof = np.zeros((N, K)); tep = np.zeros((NT, K)); accs = []
    for k, (tridx, validx) in enumerate(folds):
        Xtr = sparse.vstack([Xp, Xo[tridx]], format='csr')
        lab = np.concatenate([p_y, yi[tridx]])
        w = np.concatenate([p_w, np.ones(len(tridx), dtype=np.float32)])
        clf = SGDClassifier(loss='log_loss', alpha=alpha, max_iter=40, tol=1e-4,
                            average=True, random_state=k, n_jobs=-1)
        clf.fit(Xtr, lab, sample_weight=w)
        pr = clf.predict_proba(Xo[validx])
        oof[validx] = pr
        tep += clf.predict_proba(Xt) / len(folds)
        accs.append(balanced_accuracy_score(yi[validx], pr.argmax(1)))
        del Xtr, clf; gc.collect()
    log(f"[pool-{tag}] group-CV balAcc={np.mean(accs):.4f} ({'+'.join(f'{a:.3f}' for a in accs)})")
    return oof, tep, float(np.mean(accs))

res = {}
oofs = {}; teps = {}
for kind, tag in (('char', 'char'), ('word', 'word')):
    o, t, a = run(kind, tag)
    res[tag] = {'acc': a}; oofs[tag] = o; teps[tag] = t

# also: official-only control with same hashed view (measures pool contribution)
def run_official_only(kind, tag):
    hv = make_hv(kind)
    tt = TfidfTransformer(sublinear_tf=True, norm='l2')
    Xo = tt.fit_transform(hv.transform(list(tr.text)))
    Xt = tt.transform(hv.transform(list(te.text)))
    oof = np.zeros((N, K)); tep = np.zeros((NT, K)); accs = []
    for k, (tridx, validx) in enumerate(folds):
        clf = SGDClassifier(loss='log_loss', alpha=1e-6, max_iter=40, tol=1e-4,
                            average=True, random_state=k, n_jobs=-1)
        clf.fit(Xo[tridx], yi[tridx])
        pr = clf.predict_proba(Xo[validx])
        oof[validx] = pr; tep += clf.predict_proba(Xt) / len(folds)
        accs.append(balanced_accuracy_score(yi[validx], pr.argmax(1)))
    log(f"[official-{tag}] group-CV balAcc={np.mean(accs):.4f} ({'+'.join(f'{a:.3f}' for a in accs)})")
    return oof, tep, float(np.mean(accs))

for kind, tag in (('char', 'char'), ('word', 'word')):
    o, t, a = run_official_only(kind, tag)
    res['official_' + tag] = {'acc': a}
    oofs['official_' + tag] = o; teps['official_' + tag] = t

# ---- blend all four (honest nested weights) ----
names = list(oofs.keys())
O = np.array([oofs[n] for n in names]); T = np.array([teps[n] for n in names])
def acc_w(w, idx=None):
    p = np.tensordot(w, O if idx is None else O[:, idx, :], axes=(0, 0))
    tgt = yi if idx is None else yi[idx]
    return balanced_accuracy_score(tgt, p.argmax(1))
nested = []
for tridx, validx in folds:
    w = np.ones(len(names)) / len(names); cur = acc_w(w, tridx)
    for _ in range(50):
        imp = False
        for i in range(len(names)):
            for d in (0.1, -0.1, 0.05, -0.05):
                w2 = np.clip(w + d * (np.arange(len(names)) == i), 0, None)
                s = w2.sum()
                if s == 0: continue
                w2 /= s
                v = acc_w(w2, tridx)
                if v > cur + 1e-6: cur, w, imp = v, w2, True
        if not imp: break
    nested.append(acc_w(w, validx))
log(f"[blend] nested group-CV balAcc={np.mean(nested):.4f} ({'+'.join(f'{a:.3f}' for a in nested)})")

w = np.ones(len(names)) / len(names); cur = acc_w(w)
for _ in range(60):
    imp = False
    for i in range(len(names)):
        for d in (0.1, -0.1, 0.05, -0.05):
            w2 = np.clip(w + d * (np.arange(len(names)) == i), 0, None)
            s = w2.sum()
            if s == 0: continue
            w2 /= s
            v = acc_w(w2)
            if v > cur + 1e-6: cur, w, imp = v, w2, True
    if not imp: break
log("[blend] full-fit weights balAcc=", round(cur, 4), dict(zip(names, np.round(w, 3))))

np.savez('h9b_cache.npz', **{f'oof_{n}': oofs[n] for n in names},
         **{f'te_{n}': teps[n] for n in names})
json.dump({'views': res, 'blend_nested': float(np.mean(nested)),
           'blend_folds': [float(a) for a in nested],
           'weights': dict(zip(names, w.tolist())), 'full_insample': float(cur),
           'pool_n': int(len(pool))}, open('cv_h9b.json', 'w'), indent=2)
log("done")
