"""Quick fold-0 tuning for pool-char SGD config."""
import sys, io, time, json, warnings, os, gc
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import HashingVectorizer, TfidfTransformer
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import balanced_accuracy_score
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import StratifiedGroupKFold

POOL_N = int(os.environ.get('POOL_N', 180000))
NG = tuple(int(x) for x in os.environ.get('NGRAM', '3,5').split(','))
TAG = f"char{NG[0]}{NG[1]}_{POOL_N}"
t0 = time.time()
def log(*a): print(*a, f"[{time.time()-t0:.0f}s]", flush=True)

tr = pd.read_csv('train.csv'); te = pd.read_csv('test.csv')
le = LabelEncoder().fit(tr.model)
yi = le.transform(tr.model.values)
N, NT, K = len(yi), len(te), len(le.classes_)
folds = list(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
             .split(np.zeros(N), yi, tr.prompt_id.values))
tridx, validx = folds[0]

pool = pd.read_parquet('pool/ntl_open_pool.parquet',
                       columns=['text', 'model', 'flag_near_train_prompt', 'w', 'n_words'])
pool = pool[(~pool.flag_near_train_prompt) & (pool.n_words >= 20) & pool.model.isin(le.classes_)]
per = max(1, POOL_N // K)
pool = pd.concat([g.sample(min(per, len(g)), random_state=0) for _, g in pool.groupby('model')])
pool = pool.sample(frac=1, random_state=0).reset_index(drop=True)
p_texts = pool.text.values
p_y = le.transform(pool.model.values)
p_w = np.clip(pool.w.values.astype(np.float32), 0.05, 8.0); p_w /= p_w.mean()
log("pool", len(pool))

cf = f'cache_{TAG}.npz'
if os.path.exists(cf):
    z = sparse.load_npz(cf)
    log("loaded cache", z.shape)
else:
    hv = HashingVectorizer(analyzer='char_wb', ngram_range=NG, n_features=2**17,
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
    z = sparse.load_npz(cf)
    log("built cache", z.shape)
n_p = len(p_texts)
Xp, Xo, Xt = z[:n_p], z[n_p:n_p + N], z[n_p + N:]

configs = [
    ('a1e-7_ow1', dict(alpha=1e-7, offw=1.0)),
    ('b3e-7_ow1', dict(alpha=3e-7, offw=1.0)),
    ('c1e-7_ow5', dict(alpha=1e-7, offw=5.0)),
    ('d3e-7_ow5', dict(alpha=3e-7, offw=5.0)),
    ('e1e-8_ow1', dict(alpha=1e-8, offw=1.0)),
]
out = {}
for name, cfg in configs:
    Xtr = sparse.vstack([Xp, Xo[tridx]], format='csr')
    lab = np.concatenate([p_y, yi[tridx]])
    w = np.concatenate([p_w, np.full(len(tridx), cfg['offw'], dtype=np.float32)])
    clf = SGDClassifier(loss='log_loss', alpha=cfg['alpha'], max_iter=40, tol=1e-4,
                        average=True, random_state=0, n_jobs=-1)
    clf.fit(Xtr, lab, sample_weight=w)
    pr = clf.predict_proba(Xo[validx])
    a = balanced_accuracy_score(yi[validx], pr.argmax(1))
    out[name] = float(a)
    log(f"fold0 {name}: balAcc={a:.4f}")
    del Xtr, clf; gc.collect()

log(json.dumps(out, indent=1))
json.dump(out, open(f'tune_{TAG}.json', 'w'), indent=2)
