"""v7 H4: local Ollama embeddings (nomic-embed-text) -> classifiers. $0 cost, local CPU."""
import sys, io, time, json, warnings, subprocess, os
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
import feat

tr, te, ss = feat.load()
y = tr['model'].values
groups = tr['prompt_id'].values
le = LabelEncoder().fit(y)
yi = le.transform(y)
folds = feat.get_folds(yi, groups, n_splits=5, seed=42)

CACHE_EMB = 'emb_nomic.npy'
if os.path.exists(CACHE_EMB):
    E = np.load(CACHE_EMB)
    Etr, Ete = E[:len(tr)], E[len(tr):]
    print("loaded cached embeddings", E.shape)
else:
    import urllib.request
    texts = list(tr.text) + list(te.text)
    t0 = time.time()
    vecs = []
    BATCH = 16
    for i in range(0, len(texts), BATCH):
        batch = texts[i:i+BATCH]
        payload = json.dumps({"model": "nomic-embed-text", "input": batch}).encode()
        req = urllib.request.Request("http://127.0.0.1:11434/api/embed", data=payload,
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=300) as r:
            out = json.loads(r.read())
        vecs.extend(out["embeddings"])
        if i % 320 == 0:
            print(f"embedded {i}/{len(texts)} {time.time()-t0:.0f}s", flush=True)
    E = np.array(vecs, dtype=np.float32)
    np.save(CACHE_EMB, E)
    Etr, Ete = E[:len(tr)], E[len(tr):]
    print("embedded", E.shape, "in", round(time.time()-t0,1), "s")

sc = StandardScaler()
Etr_z = sc.fit_transform(Etr)
Ete_z = sc.transform(Ete)

def eval_dense(name, make_clf, Atr, Ate):
    oof = np.zeros(len(yi), dtype=int)
    tep = np.zeros((len(te), len(le.classes_)))
    accs, f1s = [], []
    for tridx, validx in folds:
        clf = make_clf()
        clf.fit(Atr[tridx], yi[tridx])
        pr = clf.predict_proba(Atr[validx])
        p = pr.argmax(1)
        oof[validx] = p
        tep += clf.predict_proba(Ate) / len(folds)
        accs.append(accuracy_score(yi[validx], p))
        f1s.append(f1_score(yi[validx], p, average='macro'))
    print(f"[{name}] CV acc={np.mean(accs):.4f} ({'+'.join(f'{a:.3f}' for a in accs)}) macroF1={np.mean(f1s):.4f}")
    return oof, tep, np.mean(accs)

res = {}
res['h4a_lr_emb'] = eval_dense('H4a LogReg(nomic emb)',
    lambda: LogisticRegression(C=10.0, max_iter=3000, n_jobs=-1),
    Etr_z, Ete_z)
res['h4b_hgb_emb'] = eval_dense('H4b HistGB(nomic emb)',
    lambda: HistGradientBoostingClassifier(max_iter=400, learning_rate=0.08, random_state=42),
    Etr_z, Ete_z)
res['h4c_et_emb'] = eval_dense('H4c ExtraTrees(nomic emb)',
    lambda: ExtraTreesClassifier(n_estimators=600, min_samples_leaf=2, n_jobs=-1, random_state=42),
    Etr_z, Ete_z)

json.dump({k: float(v[2]) for k, v in res.items()}, open('cv_h4.json', 'w'), indent=2)
np.save('oof_h4.npy', np.array([v[0] for v in res.values()]))
np.save('teproba_h4.npy', np.array([v[1] for v in res.values()]))
