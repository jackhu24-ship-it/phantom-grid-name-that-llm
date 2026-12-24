"""v7 H2: stylometric dense features + tree/GBM models; H3: hierarchical family->model."""
import sys, io, time, json, warnings
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
from scipy import sparse
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.preprocessing import LabelEncoder
from sklearn.feature_selection import mutual_info_classif
import feat

tr, te, ss = feat.load()
y = tr['model'].values
groups = tr['prompt_id'].values
le = LabelEncoder().fit(y)
yi = le.transform(y)
folds = feat.get_folds(yi, groups, n_splits=5, seed=42)
FAM = {'gpt': 0, 'claude': 1, 'gemini': 2, 'glm': 3, 'kimi': 4, 'qwen': 5}
def _fam(m):
    for k in FAM:
        if m.startswith(k):
            return FAM[k]
    raise KeyError(m)
fam_y = np.array([_fam(m) for m in y])

t0 = time.time()
Ftr = feat.style_features(list(tr.text))
Fte = feat.style_features(list(te.text))
Fz_tr, mu, sd = feat.zscore_dense(Ftr)
Fte_z = (Fte - mu) / sd
print(f"style features: {Ftr.shape} cols, time={time.time()-t0:.1f}s")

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
Atr = np.asarray(Fz_tr); Ate = np.asarray(Fte_z)
res['h2a_hgb_style'] = eval_dense('H2a HistGB(style)',
    lambda: HistGradientBoostingClassifier(max_iter=400, learning_rate=0.08, max_leaf_nodes=31,
                                           l2_regularization=1.0, random_state=42),
    Atr, Ate)
res['h2b_et_style'] = eval_dense('H2b ExtraTrees(style, 600)',
    lambda: ExtraTreesClassifier(n_estimators=600, min_samples_leaf=2, n_jobs=-1, random_state=42),
    Atr, Ate)
res['h2c_lr_style'] = eval_dense('H2c LogReg(style)',
    lambda: LogisticRegression(C=1.0, max_iter=3000, n_jobs=-1),
    Atr, Ate)

# ---------- H3: hierarchical ----------
print("\n--- H3 hierarchical ---")
def hier_eval(fam_clf_factory, within_factory, name):
    """Stage1: family; Stage2: model within predicted family."""
    oof = np.zeros(len(yi), dtype=int)
    tep = np.zeros((len(te), len(le.classes_)))
    accs, f1s = [], []
    classes = le.classes_
    for tridx, validx in folds:
        f1c = fam_clf_factory()
        f1c.fit(Atr[tridx], fam_y[tridx])
        fam_pred_val = f1c.predict(Atr[validx])
        fam_pred_te = f1c.predict(Ate)
        fam_pr_val = f1c.predict_proba(Atr[validx])
        fam_pr_te = f1c.predict_proba(Ate)
        # within-family sub-models
        p_val = np.full(len(validx), -1, dtype=int)
        for f in sorted(set(fam_y)):
            mtr = fam_y[tridx] == f
            sub = within_factory()
            sub.fit(Atr[tridx][mtr], yi[tridx][mtr])
            mv = fam_pred_val == f
            if mv.sum():
                pr = sub.predict_proba(Atr[validx][mv])
                sub_classes = sub.classes_
                p_val[mv] = sub_classes[pr.argmax(1)]
            mt = fam_pred_te == f
            if mt.sum():
                pr = sub.predict_proba(Ate[mt])
                sub_classes = sub.classes_
                pred = sub_classes[pr.argmax(1)]
                tep[np.where(mt)[0], pred] += 1.0
        pred_enc = p_val
        accs.append(accuracy_score(yi[validx], pred_enc))
        f1s.append(f1_score(yi[validx], pred_enc, average='macro'))
        # family accuracy too
    print(f"[{name}] CV acc={np.mean(accs):.4f} ({'+'.join(f'{a:.3f}' for a in accs)}) macroF1={np.mean(f1s):.4f}")
    return oof, tep, np.mean(accs)

res['h3a_hier'] = hier_eval(
    lambda: HistGradientBoostingClassifier(max_iter=300, learning_rate=0.08, random_state=42),
    lambda: HistGradientBoostingClassifier(max_iter=300, learning_rate=0.08, random_state=42),
    'H3a HistGB family->HistGB model (style)')

# family-only CV acc
facc = []
for tridx, validx in folds:
    c = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.08, random_state=42)
    c.fit(Atr[tridx], fam_y[tridx])
    facc.append(accuracy_score(fam_y[validx], c.predict(Atr[validx])))
print(f"[family stage only] CV acc={np.mean(facc):.4f} ({'+'.join(f'{a:.3f}' for a in facc)})")

json.dump({k: float(v[2]) for k, v in res.items()}, open('cv_h2h3.json', 'w'), indent=2)
np.save('oof_h2.npy', np.array([v[0] for v in res.values()]))
np.save('teproba_h2.npy', np.array([v[1] for v in res.values()]))
print("elapsed", round(time.time()-t0, 1))
