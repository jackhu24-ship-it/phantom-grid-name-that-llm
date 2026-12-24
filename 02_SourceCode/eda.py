"""v7 EDA: dataset structure, leakage check, style fingerprints."""
import pandas as pd, numpy as np, re, unicodedata, sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

tr = pd.read_csv('train.csv'); te = pd.read_csv('test.csv'); ss = pd.read_parquet('sample_submission.parquet')

print("=== SHAPE ===")
print("train", tr.shape, "test", te.shape, "sample_submission", ss.shape)
print("classes:", tr.model.nunique(), "| prompts:", tr.prompt_id.nunique())
print(tr.model.value_counts().to_string())
print("\nprompt x model grid: min/max per prompt:")
print(tr.groupby('prompt_id').size().describe().to_string())

print("\n=== LENGTH ===")
tr['L'] = tr.text.str.len(); tr['W'] = tr.text.str.split().str.len()
print(tr.groupby('model')[['L','W']].agg(['mean','std']).round(1).to_string())
print("test lens:", te.text.str.len().tolist())

print("\n=== LEAKAGE CHECKS ===")
print("exact dup within train:", tr.text.duplicated().sum())
print("test in train:", sum(t in set(tr.text) for t in te.text))
# id format
print("id lens:", tr.id.str.len().unique(), "test id lens:", te.id.str.len().unique())
# prompt id embedded in text? check for p0xx patterns
print("text contains 'p0' prefix pattern:", tr.text.str.contains(r'\bp\d{3}\b').sum())
# newlines / markdown
print("train has newline:", tr.text.str.contains('\n').sum(), "test:", te.text.str.contains('\n').sum())
print("train has markdown bullets:", tr.text.str.contains(r'(^|\s)[-\*] ').sum())
print("train has '**':", tr.text.str.contains(r'\*\*').sum())

print("\n=== STYLE FINGERPRINT (per 1000 chars, train) ===")
def feats(s):
    n = max(len(s),1)
    return {
        'emdash': s.count('\u2014')/n*1000, 'endash': s.count('\u2013')/n*1000,
        'semi': s.count(';')/n*1000, 'colon': s.count(':')/n*1000,
        'comma': s.count(',')/n*1000, 'q': s.count('?')/n*1000,
        'excl': s.count('!')/n*1000, 'paren': (s.count('(')+s.count(')'))/n*1000,
        'quote': (s.count('\u201c')+s.count('\u201d')+s.count('"'))/n*1000,
        'apos': s.count('\u2019')/n*1000, 'digit': sum(c.isdigit() for c in s)/n*1000,
        'upper': sum(c.isupper() for c in s)/n*1000,
        'ellipsis': s.count('...')/n*1000, 'arrow': s.count('\u2192')/n*1000,
    }
F = pd.DataFrame([feats(t) for t in tr.text])
F['model'] = tr.model.values
agg = F.groupby('model').mean().round(2)
print(agg.to_string())
# separability quick check: how far apart are families
fam = tr.model.str.extract(r'^(gpt|claude|gemini|glm|kimi|qwen)')[0]
F['fam'] = fam.values
print("\n=== FAMILY LEVEL ===")
print(F.groupby('fam').mean().round(2).to_string())
