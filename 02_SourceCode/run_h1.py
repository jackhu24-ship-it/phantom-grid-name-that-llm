"""v7 experiment runner H1: char/word n-gram TF-IDF + linear models, group-CV by prompt_id."""
import sys, io, time, json, warnings
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
from scipy import sparse
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.naive_bayes import ComplementNB
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import accuracy_score, f1_score
from sklearn.preprocessing import LabelEncoder
import feat

tr, te, ss = feat.load()
y = tr['model'].values
groups = tr['prompt_id'].values
le = LabelEncoder().fit(y)
yi = le.transform(y)
folds = feat.get_folds(yi, groups, n_splits=5, seed=42)

def eval_model(name, make_clf, Xtr_all, Xte):
    oof = np.zeros(len(yi), dtype=int)
    oof_proba = np.zeros((len(yi), len(le.classes_)))
    tep = np.zeros((len(te), len(le.classes_)))
    accs, f1s = [], []
    for tridx, validx in folds:
        clf = make_clf()
        clf.fit(Xtr_all[tridx], yi[tridx])
        if hasattr(clf, 'predict_proba'):
            pr = clf.predict_proba(Xtr_all[validx])
            p = pr.argmax(1)
            oof_proba[validx] = pr
            tep += clf.predict_proba(Xte) / len(folds)
        else:
            p = clf.predict(Xtr_all[validx])
            onehot = np.zeros((len(te), len(le.classes_)))
            onehot[np.arange(len(te)), clf.predict(Xte)] = 1.0
            tep += onehot / len(folds)
        oof[validx] = p
        accs.append(accuracy_score(yi[validx], p))
        f1s.append(f1_score(yi[validx], p, average='macro'))
    print(f"[{name}] CV acc={np.mean(accs):.4f} ({'+'.join(f'{a:.3f}' for a in accs)}) macroF1={np.mean(f1s):.4f}")
    return oof, oof_proba, tep, np.mean(accs)

def lr(C=4.0):
    return LogisticRegression(C=C, max_iter=3000, n_jobs=-1, solver='lbfgs')

results = {}
t0 = time.time()

Xc_tr, Xc_te, _ = feat.text_features(tr.text, te.text, analyzer='char_wb', ngram_range=(3, 6), max_features=150000)
print(f"char_wb(3,6) shape={Xc_tr.shape} time={time.time()-t0:.1f}s")

results['h1a_lr_charwb'] = eval_model('H1a char_wb(3,6)+LogReg(C=4)', lambda: lr(4.0), Xc_tr, Xc_te)
results['h1b_svm_charwb'] = eval_model('H1b char_wb(3,6)+LinearSVC(C=0.5) calibrated',
    lambda: CalibratedClassifierCV(LinearSVC(C=0.5, max_iter=8000), cv=3), Xc_tr, Xc_te)
results['h1c_cnb_charwb'] = eval_model('H1c char_wb(3,6)+ComplementNB(0.3)',
    lambda: ComplementNB(alpha=0.3), Xc_tr, Xc_te)

Xw_tr, Xw_te, _ = feat.text_features(tr.text, te.text, word=True, max_features=80000)
results['h1d_lr_word'] = eval_model('H1d word(1,2)+LogReg(C=4)', lambda: lr(4.0), Xw_tr, Xw_te)

Xc2_tr, Xc2_te, _ = feat.text_features(tr.text, te.text, analyzer='char', ngram_range=(2, 5), max_features=150000)
results['h1e_lr_char25'] = eval_model('H1e char(2,5)+LogReg(C=4)', lambda: lr(4.0), Xc2_tr, Xc2_te)

Xall_tr = sparse.hstack([Xc_tr, Xw_tr], format='csr')
Xall_te = sparse.hstack([Xc_te, Xw_te], format='csr')
results['h1f_lr_comb'] = eval_model('H1f char_wb(3,6)+word(1,2)+LogReg(C=4)', lambda: lr(4.0), Xall_tr, Xall_te)

# C sweep on combined
for C in [1.0, 2.0, 8.0]:
    results[f'h1g_lr_C{C}'] = eval_model(f'H1g comb+LogReg(C={C})', lambda C=C: lr(C), Xall_tr, Xall_te)

np.save('oof_h1.npy', np.array([r[0] for r in results.values()]))
np.save('proba_h1.npy', np.array([r[1] for r in results.values()]))
np.save('teproba_h1.npy', np.array([r[2] for r in results.values()]))
json.dump({k: float(v[3]) for k, v in results.items()}, open('cv_h1.json', 'w'), indent=2)
print("elapsed", round(time.time()-t0, 1), "s")
