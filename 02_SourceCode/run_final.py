"""v7 FINAL TRAIN: combines everything -> v7/submission.parquet

Components:
  A) official-only multi-view stack (char/word/shape/style/punct/hier) -- group-OOF
  B) open-pool (482k) hashed n-gram SGD models -- group-OOF
  C) meta/weight blend of A+B chosen on group-OOF (honest: all OOF computed with
     prompt-grouped folds; pool rows near train prompts excluded)
Final: refit all components on full data -> test proba -> blend -> parquet.

Metric: balanced accuracy (official). Classes balanced in train so acc ~= balAcc locally.
"""
import sys, io, time, json, warnings, os
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
from scipy import sparse
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.feature_extraction.text import TfidfVectorizer, HashingVectorizer, TfidfTransformer
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
import feat

tr, te, ss = feat.load()
y = tr['model'].values
groups = tr['prompt_id'].values
le = LabelEncoder().fit(y)
yi = le.transform(y)
K = len(le.classes_)
N, NT = len(yi), len(te)
folds = list(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42).split(np.zeros(N), yi, groups))
t0 = time.time()

def lr(C=4.0):
    return LogisticRegression(C=C, max_iter=2000, n_jobs=-1, solver='lbfgs')

def ba(idx, pred):
    return balanced_accuracy_score(yi[idx], pred)

def shape_text(s):
    return ''.join(('a' if c.islower() else 'A') if c.isalpha() else ('9' if c.isdigit() else c) for c in s)

def punct_text(s):
    return ''.join(c if (not c.isalnum() and c != ' ') else (' ' if c == ' ' else '') for c in s)

# ================= A. official-only views =================
VIEWS = ['char23', 'char24', 'char35', 'charwb25', 'char46', 'word12', 'word13', 'shape', 'style', 'punct', 'hier']

def build(name, texts_tr, texts_te):
    def tf(an, ng, maxf, a, b, min_df=2):
        v = TfidfVectorizer(analyzer=an, ngram_range=ng, max_features=maxf, min_df=min_df,
                            sublinear_tf=True, max_df=0.98,
                            strip_accents='unicode' if an == 'word' else None)
        return v.fit_transform(a), v.transform(b)
    if name == 'char23': return tf('char', (2, 3), 100000, texts_tr, texts_te)
    if name == 'char24': return tf('char', (2, 4), 120000, texts_tr, texts_te)
    if name == 'char35': return tf('char', (3, 5), 150000, texts_tr, texts_te)
    if name == 'charwb25': return tf('char_wb', (2, 5), 150000, texts_tr, texts_te)
    if name == 'char46': return tf('char', (4, 6), 150000, texts_tr, texts_te)
    if name == 'word12': return tf('word', (1, 2), 100000, texts_tr, texts_te)
    if name == 'word13': return tf('word', (1, 3), 120000, texts_tr, texts_te)
    if name == 'shape': return tf('char_wb', (3, 6), 60000, [shape_text(s) for s in texts_tr], [shape_text(s) for s in texts_te])
    if name == 'punct': return tf('char', (1, 4), 30000, [punct_text(s) for s in texts_tr], [punct_text(s) for s in texts_te], min_df=3)
    if name == 'style':
        Ftr = feat.style_features(texts_tr); Fte = feat.style_features(texts_te)
        Fz, mu, sd = feat.zscore_dense(Ftr); Ftez = (Fte - mu) / sd
        return sparse.csr_matrix(Fz.values), sparse.csr_matrix(Ftez.values)
    raise KeyError(name)

FAM_NAMES = ['gpt', 'claude', 'gemini', 'glm', 'kimi', 'qwen']
FAM_OF = {c: next(i for i, f in enumerate(FAM_NAMES) if c.startswith(f)) for c in le.classes_}
fam_y = np.array([FAM_OF[c] for c in y])

def hier_proba(Xtr, ytr, fam_tr, Xq):
    fclf = lr(2.0); fclf.fit(Xtr, fam_tr)
    fp = fclf.predict_proba(Xq)
    out = np.zeros((Xq.shape[0], K))
    for fi, f in enumerate(fclf.classes_):
        m = fam_tr == f
        if m.sum() < 10: continue
        sub_classes = np.unique(ytr[m])
        if len(sub_classes) == 1:
            out[:, sub_classes[0]] += fp[:, fi]; continue
        sub = lr(4.0); sub.fit(Xtr[m], ytr[m])
        out[:, sub.classes_] += fp[:, fi:fi + 1] * sub.predict_proba(Xq)
    return out

oof_A = {}; teproba_A = {}
for n in VIEWS:
    if n == 'hier': continue
    XA, XB = build(n, list(tr.text), list(te.text))
    o = np.zeros((N, K)); t = np.zeros((NT, K)); accs = []
    C = 1.0 if n == 'style' else 4.0
    for tridx, validx in folds:
        clf = lr(C); clf.fit(XA[tridx], yi[tridx])
        o[validx] = clf.predict_proba(XA[validx])
        t += clf.predict_proba(XB) / len(folds)
        accs.append(ba(validx, o[validx].argmax(1)))
    oof_A[n] = o; teproba_A[n] = t
    print(f"[A {n}] group-CV balAcc={np.mean(accs):.4f} ({'+'.join(f'{a:.3f}' for a in accs)})", flush=True)

Xh_tr, Xh_te = build('char24', list(tr.text), list(te.text))
o = np.zeros((N, K)); t = np.zeros((NT, K)); accs = []
for tridx, validx in folds:
    p = hier_proba(Xh_tr[tridx], yi[tridx], fam_y[tridx], Xh_tr[validx])
    o[validx] = p
    t += hier_proba(Xh_tr[tridx], yi[tridx], fam_y[tridx], Xh_te) / len(folds)
    accs.append(ba(validx, p.argmax(1)))
oof_A['hier'] = o; teproba_A['hier'] = t
print(f"[A hier] group-CV balAcc={np.mean(accs):.4f} ({'+'.join(f'{a:.3f}' for a in accs)})", flush=True)

# ================= B. open-pool models =================
pool = pd.read_parquet('pool/ntl_open_pool.parquet',
                       columns=['text', 'model', 'flag_near_train_prompt', 'w', 'n_words'])
pool = pool[~pool.flag_near_train_prompt]
pool = pool[pool.n_words >= 20]
pool = pool[pool.model.isin(le.classes_)]
p_texts = pool.text.values
p_y = le.transform(pool.model.values)
p_w = np.clip(pool.w.values.astype(np.float64), 0.05, 8.0); p_w /= p_w.mean()
print("[B] pool rows:", len(p_texts), flush=True)

def hv_char(): return HashingVectorizer(analyzer='char_wb', ngram_range=(2, 5), n_features=2**18,
                                        alternate_sign=False, norm=None)
def hv_word(): return HashingVectorizer(analyzer='word', ngram_range=(1, 2), n_features=2**17,
                                        alternate_sign=False, norm=None)
HC, HW = hv_char(), hv_word()

def sgd(seed=42, alpha=1e-7):
    return SGDClassifier(loss='log_loss', alpha=alpha, max_iter=60, tol=1e-4,
                         average=True, random_state=seed, n_jobs=-1)

def pool_view(view, seed_off=0):
    """group-OOF + test proba for a pool-trained view (IDF fit on train side only)."""
    o = np.zeros((N, K)); t = np.zeros((NT, K)); accs = []
    for k, (tridx, validx) in enumerate(folds):
        texts = list(tr.text.values[tridx]) + list(p_texts)
        lab = np.concatenate([yi[tridx], p_y])
        w = np.concatenate([np.ones(len(tridx)), p_w])
        tt_c = None; tt_w = None
        if view in ('char', 'both'):
            tt_c = TfidfTransformer(sublinear_tf=True)
            Xa = tt_c.fit_transform(HC.transform(texts))
        if view in ('word', 'both'):
            tt_w = TfidfTransformer(sublinear_tf=True)
            Xw = tt_w.fit_transform(HW.transform(texts))
            Xa = sparse.hstack([Xa, Xw], format='csr') if view == 'both' else Xw
        clf = sgd(seed=k + seed_off)
        clf.fit(Xa, lab, sample_weight=w)
        if view in ('char', 'both'):
            Xv_c = tt_c.transform(HC.transform(list(tr.text.values[validx])))
            Xt_c = tt_c.transform(HC.transform(list(te.text)))
        if view in ('word', 'both'):
            Xv_w = tt_w.transform(HW.transform(list(tr.text.values[validx])))
            Xt_w = tt_w.transform(HW.transform(list(te.text)))
            if view == 'both':
                Xv = sparse.hstack([Xv_c, Xv_w], format='csr')
                Xt = sparse.hstack([Xt_c, Xt_w], format='csr')
            else:
                Xv, Xt = Xv_w, Xt_w
        else:
            Xv, Xt = Xv_c, Xt_c
        pr = clf.predict_proba(Xv)
        o[validx] = pr
        t += clf.predict_proba(Xt) / len(folds)
        accs.append(ba(validx, pr.argmax(1)))
    print(f"[B pool-{view}] group-CV balAcc={np.mean(accs):.4f} ({'+'.join(f'{a:.3f}' for a in accs)})", flush=True)
    return o, t, float(np.mean(accs))

oof_B, teproba_B, acc_B = {}, {}, {}
for view in ('char', 'word'):
    o, t, a = pool_view(view)
    oof_B[view] = o; teproba_B[view] = t; acc_B[view] = a

# ================= C. blend =================
names = VIEWS + ['pool_char', 'pool_word']
oofs = np.array([oof_A[n] if n in oof_A else oof_B[n.split('_')[1]] for n in names])
teps = np.array([teproba_A[n] if n in teproba_A else teproba_B[n.split('_')[1]] for n in names])

def acc_w(w, idx=None):
    p = np.tensordot(w, oofs if idx is None else oofs[:, idx, :], axes=(0, 0))
    tgt = yi if idx is None else yi[idx]
    return balanced_accuracy_score(tgt, p.argmax(1))

# honest nested weight selection
nested = []
for k, (tridx, validx) in enumerate(folds):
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
print(f"[C nested blend] honest group-CV balAcc={np.mean(nested):.4f} "
      f"({'+'.join(f'{a:.3f}' for a in nested)})", flush=True)

# full-data weights for the actual submission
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
print("[C full weights] in-sample balAcc=", round(cur, 4), dict(zip(names, np.round(w, 3))), flush=True)

# also: simple average baseline for reference
w_avg = np.ones(len(names)) / len(names)
print("[C simple avg] in-sample balAcc=", round(acc_w(w_avg), 4), flush=True)

final_te = np.tensordot(w, teps, axes=(0, 0))
pred = le.inverse_transform(final_te.argmax(1))
print("test preds:", pred.tolist(), "conf:", np.round(final_te.max(1), 3).tolist(), flush=True)

out = ss.copy(); out['model'] = pred
assert list(out.id) == list(te.id) and list(out.columns) == ['id', 'model']
out.to_parquet('submission.parquet', index=False)
print("wrote submission.parquet", out.shape, flush=True)

json.dump({'A': {n: None for n in VIEWS}, 'B': acc_B, 'nested_blend': float(np.mean(nested)),
           'nested_folds': [float(a) for a in nested], 'full_w': dict(zip(names, w.tolist())),
           'full_insample': float(cur), 'pred': pred.tolist()},
          open('final_stats.json', 'w'), indent=2)
print("total elapsed", round(time.time()-t0, 1), flush=True)
