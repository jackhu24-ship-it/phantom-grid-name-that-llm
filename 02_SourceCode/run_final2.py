"""v7 FINAL2: official multi-view stack (h6 cache) + 180k-pool SGD views -> nested blend -> submission."""
import sys, io, time, json, warnings, os, gc
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import HashingVectorizer, TfidfTransformer
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import balanced_accuracy_score, accuracy_score
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import StratifiedGroupKFold

POOL_N = 180000
t0 = time.time()
def log(*a): print(*a, f"[{time.time()-t0:.0f}s]", flush=True)

tr = pd.read_csv('train.csv'); te = pd.read_csv('test.csv'); ss = pd.read_parquet('sample_submission.parquet')
le = LabelEncoder().fit(tr.model)
yi = le.transform(tr.model.values)
N, NT, K = len(yi), len(te), len(le.classes_)
folds = list(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
             .split(np.zeros(N), yi, tr.prompt_id.values))

# ---------- official views from h6 cache ----------
z6 = np.load('h6_cache.npz')
off_names = sorted({k[4:] for k in z6.files if k.startswith('oof_')})
oof_A = {n: z6['oof_' + n] for n in off_names}
te_A = {n: z6['te_' + n] for n in off_names}
log("official views:", off_names)

# ---------- pool views (char35_180000 cache from tune; word rebuilt at 180k) ----------
pool = pd.read_parquet('pool/ntl_open_pool.parquet',
                       columns=['text', 'model', 'flag_near_train_prompt', 'w', 'n_words'])
pool = pool[(~pool.flag_near_train_prompt) & (pool.n_words >= 20) & pool.model.isin(le.classes_)]
per = POOL_N // K
pool = pd.concat([g.sample(min(per, len(g)), random_state=0) for _, g in pool.groupby('model')])
pool = pool.sample(frac=1, random_state=0).reset_index(drop=True)
p_texts = pool.text.values
p_y = le.transform(pool.model.values)
p_w = np.clip(pool.w.values.astype(np.float32), 0.05, 8.0); p_w /= p_w.mean()
log("pool rows:", len(p_texts))

def get_cache(tag, kind, ng):
    cf = f'cache_{tag}.npz'
    if os.path.exists(cf):
        return sparse.load_npz(cf)
    hv = HashingVectorizer(analyzer='char_wb' if kind == 'char' else 'word', ngram_range=ng,
                           n_features=2**17 if kind == 'char' else 2**16,
                           alternate_sign=False, norm=None, dtype=np.float32)
    tt = TfidfTransformer(sublinear_tf=True, norm='l2')
    CH = 20000
    raw = sparse.vstack([hv.transform(p_texts[i:i + CH]) for i in range(0, len(p_texts), CH)], format='csr')
    Xp = tt.fit_transform(raw); del raw; gc.collect()
    Xo = tt.transform(hv.transform(list(tr.text)))
    Xt = tt.transform(hv.transform(list(te.text)))
    del hv, tt; gc.collect()
    X = sparse.vstack([Xp, Xo, Xt], format='csr')
    sparse.save_npz(cf, X); del X, Xp, Xo, Xt; gc.collect()
    return sparse.load_npz(cf)

def pool_sgd(tag, ng, alpha=1e-7):
    Z = get_cache(tag, 'char' if 'char' in tag else 'word', ng)
    Xp, Xo, Xt = Z[:len(p_texts)], Z[len(p_texts):len(p_texts) + N], Z[len(p_texts) + N:]
    del Z; gc.collect()
    oof = np.zeros((N, K)); tep = np.zeros((NT, K)); accs = []
    for k, (tridx, validx) in enumerate(folds):
        Xtr = sparse.vstack([Xp, Xo[tridx]], format='csr')
        lab = np.concatenate([p_y, yi[tridx]])
        w = np.concatenate([p_w, np.ones(len(tridx), dtype=np.float32)])
        clf = SGDClassifier(loss='log_loss', alpha=alpha, max_iter=40, tol=1e-4,
                            average=True, random_state=k, n_jobs=-1)
        clf.fit(Xtr, lab, sample_weight=w)
        pr = clf.predict_proba(Xo[validx])
        oof[validx] = pr; tep += clf.predict_proba(Xt) / len(folds)
        accs.append(balanced_accuracy_score(yi[validx], pr.argmax(1)))
        del Xtr, clf; gc.collect()
    log(f"[pool-{tag}] group-CV balAcc={np.mean(accs):.4f} ({'+'.join(f'{a:.3f}' for a in accs)})")
    return oof, tep, float(np.mean(accs))

oof_B, tep_B = {}, {}
oof_B['pool_char'], tep_B['pool_char'], a1 = pool_sgd('char35_180000', (3, 5))
oof_B['pool_word'], tep_B['pool_word'], a2 = pool_sgd('word_180000', (1, 2))

# ---------- blend ----------
names = off_names + ['pool_char', 'pool_word']
O = np.array([oof_A[n] if n in oof_A else oof_B[n] for n in names])
T = np.array([te_A[n] if n in te_A else tep_B[n] for n in names])
def acc_w(w, idx=None):
    p = np.tensordot(w, O if idx is None else O[:, idx, :], axes=(0, 0))
    tgt = yi if idx is None else yi[idx]
    return balanced_accuracy_score(tgt, p.argmax(1))

def search(idx, iters=50, seed=0):
    V = len(names)
    w = np.ones(V) / V; cur = acc_w(w, idx)
    for _ in range(iters):
        imp = False
        for i in range(V):
            for d in (0.1, -0.1, 0.05, -0.05):
                w2 = np.clip(w + d * (np.arange(V) == i), 0, None)
                s = w2.sum()
                if s == 0: continue
                w2 /= s
                v = acc_w(w2, idx)
                if v > cur + 1e-6: cur, w, imp = v, w2, True
        if not imp: break
    return w, cur

nested = []
for k, (tridx, validx) in enumerate(folds):
    w, _ = search(tridx, seed=k)
    nested.append(acc_w(w, validx))
log(f"[FINAL nested blend] honest group-CV balAcc={np.mean(nested):.4f} "
    f"({'+'.join(f'{a:.3f}' for a in nested)})")

w, full_acc = search(np.arange(N), iters=60, seed=99)
log("[FINAL full weights] in-sample balAcc=", round(full_acc, 4), dict(zip(names, np.round(w, 3))))
log("[simple avg] in-sample balAcc=", round(acc_w(np.ones(len(names)) / len(names)), 4))
log("[pool_char alone] in-sample balAcc=", round(balanced_accuracy_score(yi, oof_B['pool_char'].argmax(1)), 4))

final_te = np.tensordot(w, T, axes=(0, 0))
pred = le.inverse_transform(final_te.argmax(1))
log("test preds:", pred.tolist(), "conf:", np.round(final_te.max(1), 3).tolist())

out = ss.copy(); out['model'] = pred
assert list(out.id) == list(te.id) and list(out.columns) == ['id', 'model'], "submission format mismatch"
out.to_parquet('submission.parquet', index=False)
log("wrote submission.parquet", out.shape)
print(out.to_string())

json.dump({'nested': [float(a) for a in nested], 'nested_mean': float(np.mean(nested)),
           'weights': dict(zip(names, w.tolist())), 'full_insample': float(full_acc),
           'pool_char_cv': a1, 'pool_word_cv': a2, 'pred': pred.tolist()},
          open('final2_stats.json', 'w'), indent=2)
log("done")
