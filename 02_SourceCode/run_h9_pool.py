"""v7 H9: 482k open-pool training data + hashed n-grams + SGD/logistic.
Honest evaluation: StratifiedGroupKFold by prompt_id on official 2699 rows only.
Pool rows flagged near-train-prompt are dropped to avoid content leakage.
"""
import sys, io, time, json, warnings, os
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import HashingVectorizer, TfidfTransformer
from sklearn.linear_model import SGDClassifier, LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, balanced_accuracy_score
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import StratifiedGroupKFold
import feat

tr, te, ss = feat.load()
le = LabelEncoder().fit(tr.model)
yi = le.transform(tr.model.values)
K = len(le.classes_)
folds = list(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
             .split(np.zeros(len(yi)), yi, tr.prompt_id.values))
t0 = time.time()

pool = pd.read_parquet('pool/ntl_open_pool.parquet',
                       columns=['text', 'model', 'flag_near_train_prompt', 'w', 'n_words'])
print("pool raw", pool.shape, flush=True)
# drop near-train-prompt rows (content leakage vs official train prompts)
pool = pool[~pool.flag_near_train_prompt]
# keep reasonably long passages (official min 230 words; pool has 1-word rows)
pool = pool[pool.n_words >= 20]
pool = pool[pool.model.isin(le.classes_)]
print("pool filtered", pool.shape, flush=True)
print(pool.model.value_counts().to_string(), flush=True)

p_texts = pool.text.values
p_y = le.transform(pool.model.values)
p_w = pool.w.values.astype(np.float64)
# clip extreme weights, normalize mean to 1
p_w = np.clip(p_w, 0.05, 8.0)
p_w = p_w / p_w.mean()
print("elapsed", round(time.time()-t0, 1), flush=True)

HV = {}
def hv(name):
    if name not in HV:
        if name == 'char':
            HV[name] = HashingVectorizer(analyzer='char_wb', ngram_range=(2, 5), n_features=2**18,
                                         alternate_sign=False, norm=None, binary=False)
        elif name == 'word':
            HV[name] = HashingVectorizer(analyzer='word', ngram_range=(1, 2), n_features=2**17,
                                         alternate_sign=False, norm=None)
    return HV[name]

def tfidf_fit_transform(texts, name):
    X = hv(name).transform(texts)
    t = TfidfTransformer(sublinear_tf=True, norm='l2')
    X = t.fit_transform(X)
    return X, t

def tfidf_transform(texts, name, t):
    return t.transform(hv(name).transform(texts))

def make_sgd(C_like=1.0, seed=42):
    # alpha ~ 1/(C*n); use small alpha for large data
    return SGDClassifier(loss='log_loss', alpha=1e-7, max_iter=60, tol=1e-4,
                         average=True, random_state=seed, n_jobs=-1)

results = {}
for use_pool in (True, False):
    tag = 'pool' if use_pool else 'official-only'
    for view in ('char', 'word', 'both'):
        oof = np.zeros((len(yi), K)); tep = np.zeros((len(te), K))
        accs, bas = [], []
        for k, (tridx, validx) in enumerate(folds):
            tr_texts = list(tr.text.values[tridx])
            tr_lab = yi[tridx]
            tr_w = np.ones(len(tridx))
            if use_pool:
                tr_texts = tr_texts + list(p_texts)
                tr_lab = np.concatenate([tr_lab, p_y])
                tr_w = np.concatenate([tr_w, p_w])
            if view in ('char', 'both'):
                Xa, t = tfidf_fit_transform(tr_texts, 'char')
                if view == 'both':
                    Xb, t2 = tfidf_fit_transform(tr_texts, 'word')
                    Xa = sparse.hstack([Xa, Xb], format='csr')
            else:
                Xa, t = tfidf_fit_transform(tr_texts, 'word')
            clf = make_sgd(seed=k)
            clf.fit(Xa, tr_lab, sample_weight=tr_w)
            # valid
            if view in ('char', 'both'):
                Xv = tfidf_transform(list(tr.text.values[validx]), 'char', t)
                if view == 'both':
                    Xv = sparse.hstack([Xv, tfidf_transform(list(tr.text.values[validx]), 'word', t2)], format='csr')
            else:
                Xv = tfidf_transform(list(tr.text.values[validx]), 'word', t)
            pr = clf.predict_proba(Xv)
            oof[validx] = pr
            p = pr.argmax(1)
            accs.append(accuracy_score(yi[validx], p))
            bas.append(balanced_accuracy_score(yi[validx], p))
            # test proba (accumulate later outside folds for final model)
        key = f'h9_{tag}_{view}'
        print(f"[{key}] group-CV acc={np.mean(accs):.4f} ({'+'.join(f'{a:.3f}' for a in accs)}) "
              f"balAcc={np.mean(bas):.4f}", flush=True)
        results[key] = {'acc': float(np.mean(accs)), 'bal': float(np.mean(bas)),
                        'folds': [float(a) for a in accs]}
        np.save(f'oof_{key}.npy', oof)

json.dump(results, open('cv_h9.json', 'w'), indent=2)
print("total elapsed", round(time.time()-t0, 1), flush=True)
