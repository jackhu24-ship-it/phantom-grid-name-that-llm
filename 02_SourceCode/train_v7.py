"""v7 re-runnable entry point.

Usage (from v7/):
    python train_v7.py

Pipeline:
  1. (once) download data:  kaggle competitions download -c name-that-llm -p .
  2. (once) download pool:  kaggle datasets download -d crtproduction/name-that-llm-open-pool -p pool
                            && expand the zip in pool/
  3. (once, ~8 min)         python run_h6_master.py      # 11 official-view OOF cache -> h6_cache.npz
  4. (once, ~22 min)        python tune_pool.py          # builds cache_char35_180000.npz + tuning
  5. (final, ~25 min)       python train_v7.py           # = run_final2.py -> submission.parquet

train_v7.py is a thin wrapper around run_final2.py so there is exactly one final-training code path.
"""
import runpy
import sys

if __name__ == '__main__':
    sys.argv[0] = 'train_v7.py'
    runpy.run_path('run_final2.py', run_name='__main__')
