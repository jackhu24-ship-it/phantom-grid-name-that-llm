"""v7 H8: prompt-conditioned hypothesis.
If the hidden test reuses the 150 train prompts, then within-prompt style matching
(leave-one-out) would be strong. Estimate both bounds:
  (a) leave-one-out WITHIN prompt (optimistic bound if test prompts seen in train)
  (b) nearest-prompt-matched style NN when prompt unknown
Also: similarity-threshold detector to decide if a text's prompt is in train.
"""
import sys, io, time, warnings
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity, linear_kernel
from sklearn.metrics import accuracy_score, f1_score
from sklearn.preprocessing import LabelEncoder
import feat

tr, te, ss = feat.load()
le = LabelEncoder().fit(tr.model)
yi = le.transform(tr.model.values)
N = len(yi)
t0 = time.time()

# ---------- (a) within-prompt LOO nearest-neighbour by style similarity ----------
for spec in [('char_wb', (2, 5), 80000), ('char', (3, 5), 80000), ('word', (1, 2), 60000)]:
    an, ng, mf = spec
    v = TfidfVectorizer(analyzer=an, ngram_range=ng, max_features=mf, min_df=2, sublinear_tf=True,
                        strip_accents='unicode' if an == 'word' else None)
    X = v.fit_transform(tr.text)
    S = cosine_similarity(X)  # N x N
    np.fill_diagonal(S, -1)
    pred = np.zeros(N, dtype=int)
    for i in range(N):
        same = tr.prompt_id.values == tr.prompt_id.values[i]
        same[i] = False
        idx = np.where(same)[0]
        pred[i] = yi[idx[np.argmax(S[i][idx])]]
    print(f"[within-prompt LOO NN {an}{ng}] acc={accuracy_score(yi, pred):.4f} "
          f"macroF1={f1_score(yi, pred, average='macro'):.4f} ({time.time()-t0:.0f}s)", flush=True)

# ---------- (a2) within-prompt kNN vote ----------
v = TfidfVectorizer(analyzer='char_wb', ngram_range=(2, 5), max_features=80000, min_df=2, sublinear_tf=True)
X = v.fit_transform(tr.text)
S = cosine_similarity(X)
for k in (3, 5, 9):
    pred = np.zeros(N, dtype=int)
    for i in range(N):
        same = tr.prompt_id.values == tr.prompt_id.values[i]
        same[i] = False
        idx = np.where(same)[0]
        order = idx[np.argsort(-S[i][idx])][:k]
        labs = yi[order]
        w = S[i][order]
        sc = np.bincount(labs, weights=w, minlength=len(le.classes_))
        pred[i] = sc.argmax()
    print(f"[within-prompt LOO kNN k={k}] acc={accuracy_score(yi, pred):.4f}", flush=True)

# ---------- (b) prompt-in-train detector using test similarity ----------
from sklearn.feature_extraction.text import TfidfVectorizer as TV
v2 = TV(analyzer='char_wb', ngram_range=(2, 5), max_features=80000, min_df=2, sublinear_tf=True)
All = v2.fit_transform(list(tr.text) + list(te.text))
Sall = cosine_similarity(All[-3:], All[:-3])
pr = tr.prompt_id.values
for i in range(3):
    per_prompt = {p: Sall[i][pr == p].mean() for p in np.unique(pr)}
    per_prompt_top = {p: np.sort(Sall[i][pr == p])[-3:].mean() for p in np.unique(pr)}
    bp = max(per_prompt, key=per_prompt.get); bt = max(per_prompt_top, key=per_prompt_top.get)
    print(f"test{i}: best mean-sim prompt={bp} {per_prompt[bp]:.3f} | best top3-sim={bt} {per_prompt_top[bt]:.3f} "
          f"| overall mean={Sall[i].mean():.3f}")
    # baseline: distribution of best mean-sim for a TRAIN text vs its own prompt (LOO)
# calibration: for train texts, LOO best-prompt mean-sim
v3 = TV(analyzer='char_wb', ngram_range=(2, 5), max_features=80000, min_df=2, sublinear_tf=True)
X3 = v3.fit_transform(tr.text)
S3 = cosine_similarity(X3)
own_best = []; other_best = []
for i in range(0, N, 7):
    same = pr == pr[i]; same[i] = False
    idx = np.where(same)[0]; oth = np.where(~same)[0]
    own_best.append(S3[i][idx].mean())
    # best over other prompts (sample)
    means = [S3[i][oth[pr[oth] == p]].mean() for p in np.unique(pr) if p != pr[i]]
    other_best.append(max(means))
own_best = np.array(own_best); other_best = np.array(other_best)
print(f"\ntrain LOO own-prompt mean-sim: mean={own_best.mean():.3f} p5={np.percentile(own_best,5):.3f}")
print(f"train LOO best-other-prompt mean-sim: mean={other_best.mean():.3f} p95={np.percentile(other_best,95):.3f}")
print(f"overlap region: own<other in {(own_best < other_best).mean()*100:.1f}% of samples")
