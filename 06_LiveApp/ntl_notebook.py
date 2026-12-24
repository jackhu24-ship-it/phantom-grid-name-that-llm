"""Name That LLM v7 - Kaggle code-competition notebook (self-contained, v3 robust).

Pipeline
  1. official views: 9 TF-IDF views (char / word / shape) + 64-dim stylometry, each a
     LogisticRegression with 5-fold OOF and averaged test probabilities
  2. open-pool views: 180k-row stratified sample of the public open pool, hashed
     char_wb(3,5) and word(1,2) features, SGDClassifier inside the same folds
  3. nested greedy weight search -> honest group-CV score -> final weights
  4. submission.parquet built ONLY from test.csv ids (v3: optional sample_submission,
     robust pool lookup/fallback, explicit /kaggle/working output path)
"""
import sys, os, glob, gc, time, json, re, warnings

warnings.filterwarnings('ignore')
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer, HashingVectorizer, TfidfTransformer
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import LabelEncoder

FAST = os.environ.get('NTL_FAST') == '1'
POOL_N = 20000 if FAST else 180000
MAX_ITER = 6 if FAST else 40
t0 = time.time()


def log(*a):
    print(*a, '[%ds]' % (time.time() - t0), flush=True)


ON_KAGGLE = os.path.exists('/kaggle/input')
ROOT = os.environ.get('NTL_ROOT', r'C:\Users\user\mirror_sandbox\name_that_llm\v7')


def locate(name):
    if ON_KAGGLE:
        hits = sorted(glob.glob('/kaggle/input/**/' + name, recursive=True))
        if not hits:
            raise FileNotFoundError(name)
        comp = [h for h in hits if '/competitions/' in h.replace('\\', '/').lower()]
        return (comp or hits)[0]
    direct = os.path.join(ROOT, name)
    if os.path.exists(direct):
        return direct
    hits = sorted(glob.glob(os.path.join(ROOT, '**', name), recursive=True))
    if hits:
        return hits[0]
    raise FileNotFoundError(name)


def locate_pool():
    if ON_KAGGLE:
        hits = sorted(glob.glob('/kaggle/input/**/*.parquet', recursive=True))
        pref = [h for h in hits
                if 'open-pool' in h.replace('\\', '/').lower()
                and os.path.basename(h).lower() != 'prompts.parquet']
        pool = [h for h in pref if 'pool' in os.path.basename(h).lower()]
        cand = pool or pref
        return cand[0] if cand else None
    direct = os.path.join(ROOT, 'pool', 'ntl_open_pool.parquet')
    if os.path.exists(direct):
        return direct
    hits = sorted(glob.glob(os.path.join(ROOT, '**', '*open*pool*.parquet'), recursive=True))
    return hits[0] if hits else None


tr = pd.read_csv(locate('train.csv'))
te = pd.read_csv(locate('test.csv'), dtype={'id': str})
tr['text'] = tr['text'].fillna('').astype(str)
te['text'] = te['text'].fillna('').astype(str)
te['id'] = te['id'].astype(str)
# sample_submission is optional on the hidden rerun; never make execution depend on it.
try:
    ss = pd.read_parquet(locate('sample_submission.parquet'))
    log('sample_submission columns:', list(ss.columns), 'rows:', len(ss))
    del ss
except Exception as e:
    log('sample_submission not required:', type(e).__name__, str(e)[:200])
le = LabelEncoder().fit(tr.model)
yi = le.transform(tr.model.values)
N, NT, K = len(yi), len(te), len(le.classes_)
folds = list(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
             .split(np.zeros(N), yi, tr.prompt_id.values))
log('train', N, 'test', NT, 'classes', K)

# ---------------- helpers (ported from feat.py) ----------------
_PUNCT = [';', ':', ',', '?', '!', '(', ')', '"', "'", '-', '/', '\u2014', '\u2013', '\u201c', '\u201d',
          '\u2019', '.', '[', ']', '*', '#', '%', '&', '+', '=', '<', '>', '@', '$']


def style_features(texts):
    rows = []
    for s in texts:
        n = max(len(s), 1)
        words = re.findall(r"[A-Za-z']+", s)
        nw = max(len(words), 1)
        wl = np.array([len(w) for w in words]) if words else np.array([0])
        lower = [w.lower() for w in words]
        r = {'len': n, 'nwords': nw, 'wlen_mean': wl.mean(), 'wlen_std': wl.std(), 'wlen_max': wl.max(), 'wlen_min': wl.min(),
             'wlen_1_3': (wl <= 3).mean(), 'wlen_4_6': ((wl >= 4) & (wl <= 6)).mean(),
             'wlen_7_9': ((wl >= 7) & (wl <= 9)).mean(), 'wlen_10p': (wl >= 10).mean(),
             'type_token': len(set(lower)) / nw, 'upper_ratio': sum(c.isupper() for c in s) / n,
             'digit_ratio': sum(c.isdigit() for c in s) / n, 'space_ratio': s.count(' ') / n,
             'nonascii': sum(ord(c) > 127 for c in s) / n, 'uniq_char': len(set(s))}
        for p in _PUNCT:
            r['p_' + str(ord(p))] = s.count(p) / n * 1000
        r['hapax'] = sum(1 for w in set(lower) if lower.count(w) == 1) / nw
        sents = [x for x in re.split(r'[.!?]+', s) if x.strip()]
        sl = np.array([len(x.split()) for x in sents]) if sents else np.array([0])
        r['sent_n'] = len(sents); r['sent_len_mean'] = sl.mean(); r['sent_len_std'] = sl.std()
        r['sent_cap_start'] = np.mean([x.strip()[:1].isupper() for x in sents]) if sents else 0
        r['semi_per_sent'] = s.count(';') / max(len(sents), 1)
        r['colon_per_sent'] = s.count(':') / max(len(sents), 1)
        r['num_int'] = len(re.findall(r'\b\d{1,4}\b', s)) / n * 1000
        r['num_dec'] = len(re.findall(r'\b\d+\.\d+\b', s)) / n * 1000
        for ch, name in [('\u2014', 'emdash'), ('\u2192', 'arrow'), ('\u2212', 'minus'),
                         ('\u00b0', 'degree'), ('\u00d7', 'times'), ('\u2264', 'leq'), ('\u2265', 'geq')]:
            r['u_' + name] = s.count(ch) / n * 1000
        stops = ['the', 'of', 'and', 'to', 'in', 'a', 'is', 'that', 'for', 'it', 'with', 'as', 'was', 'on', 'be',
                 'by', 'this', 'are', 'or', 'from', 'an', 'but', 'not', 'we', 'you', 'they', 'which', 'can', 'if', 'its', 'has', 'have']
        r['stop_ratio'] = sum(1 for w in lower if w in stops) / nw
        r['open_is_the'] = 1.0 if lower and lower[0] == 'the' else 0.0
        r['open_first_len'] = len(words[0]) if words else 0
        rows.append(r)
    return pd.DataFrame(rows).astype(np.float32)


def text_features(train_texts, test_texts, analyzer='char_wb', ngram_range=(3, 6),
                  max_features=120000, min_df=2, word=False):
    if word:
        v = TfidfVectorizer(analyzer='word', ngram_range=(1, 2), max_features=max_features,
                           min_df=min_df, sublinear_tf=True, strip_accents='unicode')
    else:
        v = TfidfVectorizer(analyzer=analyzer, ngram_range=ngram_range, max_features=max_features,
                           min_df=min_df, sublinear_tf=True, max_df=0.95)
    return v.fit_transform(train_texts), v.transform(test_texts)


def shape_text(s):
    return ''.join(('a' if c.islower() else 'A') if c.isalpha() else ('9' if c.isdigit() else c) for c in s)


# ---------------- official views ----------------
def lr(C=4.0):
    return LogisticRegression(C=C, max_iter=2000, n_jobs=-1, solver='lbfgs')


def run_view(Xtr, Xte, C=4.0):
    oof = np.zeros((N, K)); tep = np.zeros((NT, K))
    for tridx, validx in folds:
        clf = lr(C)
        clf.fit(Xtr[tridx], yi[tridx])
        oof[validx] = clf.predict_proba(Xtr[validx])
        tep += clf.predict_proba(Xte) / len(folds)
    return oof, tep, accuracy_score(yi, oof.argmax(1))


views = {}
builders = [
    ('charwb25', lambda: text_features(tr.text, te.text, analyzer='char_wb', ngram_range=(2, 5), max_features=150000)),
    ('char35', lambda: text_features(tr.text, te.text, analyzer='char', ngram_range=(3, 5), max_features=150000)),
    ('char24', lambda: text_features(tr.text, te.text, analyzer='char', ngram_range=(2, 4), max_features=120000)),
    ('charwb46', lambda: text_features(tr.text, te.text, analyzer='char_wb', ngram_range=(4, 6), max_features=150000)),
    ('char46', lambda: text_features(tr.text, te.text, analyzer='char', ngram_range=(4, 6), max_features=150000)),
    ('word12', lambda: text_features(tr.text, te.text, word=True, max_features=100000)),
    ('word13', lambda: (lambda v: (v.fit_transform(tr.text), v.transform(te.text)))(
        TfidfVectorizer(analyzer='word', ngram_range=(1, 3), max_features=120000, min_df=2, sublinear_tf=True, strip_accents='unicode'))),
    ('shape', lambda: (lambda v: (v.fit_transform([shape_text(s) for s in tr.text]), v.transform([shape_text(s) for s in te.text])))(
        TfidfVectorizer(analyzer='char_wb', ngram_range=(3, 6), max_features=60000, min_df=2, sublinear_tf=True))),
]
for name, b in builders:
    Xtr, Xte = b()
    oof, tep, acc = run_view(Xtr, Xte)
    views[name] = (oof, tep)
    log('[view %s] CV acc=%.4f' % (name, acc))
    del Xtr, Xte; gc.collect()

Ftr = style_features(list(tr.text)); Fte = style_features(list(te.text))
mu, sd = Ftr.mean(), Ftr.std().replace(0, 1)
oof, tep, acc = run_view(sparse.csr_matrix(((Ftr - mu) / sd).values), sparse.csr_matrix(((Fte - mu) / sd).values), C=1.0)
views['style'] = (oof, tep)
log('[view style] CV acc=%.4f' % acc)

# ---------------- pool views ----------------
pool_path = locate_pool()
if pool_path is None:
    log('open-pool dataset unavailable; continuing with official views only')
else:
    try:
        pool = pd.read_parquet(pool_path,
                               columns=['text', 'model', 'flag_near_train_prompt', 'w', 'n_words'])
        pool = pool[(~pool.flag_near_train_prompt) & (pool.n_words >= 20) & pool.model.isin(le.classes_)]
        per = POOL_N // K
        pool = pd.concat([g.sample(min(per, len(g)), random_state=0) for _, g in pool.groupby('model')])
        pool = pool.sample(frac=1, random_state=0).reset_index(drop=True)
        p_texts = pool.text.astype(str).values
        p_y = le.transform(pool.model.values)
        p_w = np.clip(pool.w.values.astype(np.float32), 0.05, 8.0); p_w /= p_w.mean()
        log('pool rows:', len(p_texts), 'from', pool_path)

        def pool_view(kind, ng, alpha=1e-7):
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
            oof = np.zeros((N, K)); tep = np.zeros((NT, K)); accs = []
            for k, (tridx, validx) in enumerate(folds):
                Xtr = sparse.vstack([Xp, Xo[tridx]], format='csr')
                lab = np.concatenate([p_y, yi[tridx]])
                w = np.concatenate([p_w, np.ones(len(tridx), dtype=np.float32)])
                clf = SGDClassifier(loss='log_loss', alpha=alpha, max_iter=MAX_ITER, tol=1e-4,
                                    average=True, random_state=k, n_jobs=-1)
                clf.fit(Xtr, lab, sample_weight=w)
                pr = clf.predict_proba(Xo[validx])
                oof[validx] = pr; tep += clf.predict_proba(Xt) / len(folds)
                accs.append(balanced_accuracy_score(yi[validx], pr.argmax(1)))
                del Xtr, clf; gc.collect()
            log('[pool-%s] group-CV balAcc=%.4f' % (kind, np.mean(accs)))
            return oof, tep

        views['pool_char'] = pool_view('char', (3, 5))
        views['pool_word'] = pool_view('word', (1, 2))
    except Exception as e:
        log('pool views skipped after error:', type(e).__name__, str(e)[:300])
        for k in ['pool_char', 'pool_word']:
            views.pop(k, None)

# ---------------- nested blend ----------------
names = list(views.keys())
O = np.array([views[n][0] for n in names])
T = np.array([views[n][1] for n in names])


def acc_w(w, idx=None):
    p = np.tensordot(w, O if idx is None else O[:, idx, :], axes=(0, 0))
    tgt = yi if idx is None else yi[idx]
    return balanced_accuracy_score(tgt, p.argmax(1))


def search(idx, iters=50):
    V = len(names)
    w = np.ones(V) / V; cur = acc_w(w, idx)
    for _ in range(iters):
        imp = False
        for i in range(V):
            for d in (0.1, -0.1, 0.05, -0.05):
                w2 = np.clip(w + d * (np.arange(V) == i), 0, None)
                ssum = w2.sum()
                if ssum == 0:
                    continue
                w2 /= ssum
                vv = acc_w(w2, idx)
                if vv > cur + 1e-6:
                    cur, w, imp = vv, w2, True
        if not imp:
            break
    return w, cur


nested = []
for k, (tridx, validx) in enumerate(folds):
    w, _ = search(tridx)
    nested.append(acc_w(w, validx))
log('[nested blend] honest group-CV balAcc=%.4f (%s)' % (np.mean(nested), '+'.join('%.3f' % a for a in nested)))

w, full_acc = search(np.arange(N), iters=60)
log('[full weights] in-sample balAcc=%.4f' % full_acc, dict(zip(names, np.round(w, 3))))

final_te = np.tensordot(w, T, axes=(0, 0))
assert np.isfinite(final_te).all(), 'non-finite blend prediction'
pred = le.inverse_transform(final_te.argmax(1)).astype(str)

# v3: build output ONLY from test.csv ids; never rely on sample_submission row parity.
out = pd.DataFrame({'id': te['id'].astype(str).values, 'model': pred})
assert list(out.columns) == ['id', 'model'], 'submission columns must be id,model'
assert len(out) == NT, 'submission row count %d != test rows %d' % (len(out), NT)
assert out['id'].is_unique, 'duplicate test ids'
assert not out.isna().any().any(), 'null value in submission'
assert out['model'].isin(set(le.classes_)).all(), 'invalid model label'
out_paths = []
if os.path.isdir('/kaggle/working'):
    out_paths.append('/kaggle/working/submission.parquet')
rel_path = os.path.abspath('submission.parquet')
if rel_path not in out_paths:
    out_paths.append(rel_path)
for p in out_paths:
    out.to_parquet(p, index=False)
log('wrote submission.parquet', out.shape, 'to', out_paths)
print(out.head(10).to_string())
