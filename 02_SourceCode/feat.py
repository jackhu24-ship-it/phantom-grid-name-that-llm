"""v7 shared feature extraction & CV harness for Name That LLM."""
import re, unicodedata
import numpy as np, pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import StratifiedGroupKFold

def load():
    tr = pd.read_csv('train.csv'); te = pd.read_csv('test.csv')
    ss = pd.read_parquet('sample_submission.parquet')
    return tr, te, ss

def get_folds(y, groups, n_splits=5, seed=42):
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return list(sgkf.split(np.zeros(len(y)), y, groups))

# ---------------- stylometric dense features ----------------
_PUNCT = [';', ':', ',', '?', '!', '(', ')', '"', "'", '-', '/',
          '\u2014', '\u2013', '\u201c', '\u201d', '\u2019', '.', '[', ']', '*', '#', '%', '&', '+', '=', '<', '>', '@', '$']

def style_features(texts):
    rows = []
    for s in texts:
        n = max(len(s), 1)
        words = re.findall(r"[A-Za-z']+", s)
        nw = max(len(words), 1)
        wl = np.array([len(w) for w in words]) if words else np.array([0])
        lower = [w.lower() for w in words]
        r = {
            'len': n, 'nwords': nw, 'wlen_mean': wl.mean(), 'wlen_std': wl.std(),
            'wlen_max': wl.max(), 'wlen_min': wl.min(),
            'wlen_1_3': (wl <= 3).mean(), 'wlen_4_6': ((wl >= 4) & (wl <= 6)).mean(),
            'wlen_7_9': ((wl >= 7) & (wl <= 9)).mean(), 'wlen_10p': (wl >= 10).mean(),
            'type_token': len(set(lower)) / nw,
            'upper_ratio': sum(c.isupper() for c in s) / n,
            'digit_ratio': sum(c.isdigit() for c in s) / n,
            'space_ratio': s.count(' ') / n,
            'nonascii': sum(ord(c) > 127 for c in s) / n,
            'uniq_char': len(set(s)),
        }
        for p in _PUNCT:
            r['p_' + str(ord(p))] = s.count(p) / n * 1000
        # word shape / hapax
        r['hapax'] = sum(1 for w in set(lower) if lower.count(w) == 1) / nw
        # sentence length proxy (split on . ! ?)
        sents = [x for x in re.split(r'[.!?]+', s) if x.strip()]
        sl = np.array([len(x.split()) for x in sents]) if sents else np.array([0])
        r['sent_n'] = len(sents); r['sent_len_mean'] = sl.mean(); r['sent_len_std'] = sl.std()
        r['sent_cap_start'] = np.mean([x.strip()[:1].isupper() for x in sents]) if sents else 0
        # commas per clause, semicolon ratio
        r['semi_per_sent'] = s.count(';') / max(len(sents), 1)
        r['colon_per_sent'] = s.count(':') / max(len(sents), 1)
        # digit patterns
        r['num_int'] = len(re.findall(r'\b\d{1,4}\b', s)) / n * 1000
        r['num_dec'] = len(re.findall(r'\b\d+\.\d+\b', s)) / n * 1000
        # rare unicode
        for ch, name in [('\u2014','emdash'), ('\u2192','arrow'), ('\u2212','minus'),
                         ('\u00b0','degree'), ('\u00d7','times'), ('\u2264','leq'), ('\u2265','geq')]:
            r['u_'+name] = s.count(ch) / n * 1000
        # stopword ratios (rough function-word fingerprint)
        stops = ['the','of','and','to','in','a','is','that','for','it','with','as','was','on','be',
                 'by','this','are','or','from','an','but','not','we','you','they','which','can','if','its','has','have']
        sw = sum(1 for w in lower if w in stops) / nw
        r['stop_ratio'] = sw
        # opening word
        r['open_is_the'] = 1.0 if lower and lower[0] == 'the' else 0.0
        r['open_first_len'] = len(words[0]) if words else 0
        rows.append(r)
    return pd.DataFrame(rows).astype(np.float32)

# ---------------- text vectorizers ----------------
def text_features(train_texts, test_texts, analyzer='char_wb', ngram_range=(3, 6),
                  max_features=120000, min_df=2, word=False):
    if word:
        v = TfidfVectorizer(analyzer='word', ngram_range=(1, 2), max_features=max_features,
                            min_df=min_df, sublinear_tf=True, strip_accents='unicode')
    else:
        v = TfidfVectorizer(analyzer=analyzer, ngram_range=ngram_range, max_features=max_features,
                            min_df=min_df, sublinear_tf=True, max_df=0.95)
    Xtr = v.fit_transform(train_texts)
    Xte = v.transform(test_texts)
    return Xtr, Xte, v

def hstack(dense_df, sparse_mat):
    return sparse.hstack([sparse_mat, sparse.csr_matrix(dense_df.values)], format='csr')

def zscore_dense(df):
    mu = df.mean(); sd = df.std().replace(0, 1)
    return (df - mu) / sd, mu, sd
