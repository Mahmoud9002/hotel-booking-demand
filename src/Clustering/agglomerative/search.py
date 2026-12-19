"""Grouped inner search for a fixed outer evaluation protocol."""
import json
import os
from tempfile import TemporaryDirectory
from time import perf_counter
import warnings

import joblib
import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist,squareform
from sklearn.metrics import silhouette_score
from sklearn.model_selection import GridSearchCV
from threadpoolctl import threadpool_limits

from .core import OUT,GRID,load,folds,pipeline


def shares(y,k):
    counts = np.bincount(y,minlength=k)/len(y)
    return counts.min(),counts.max()


def score(pipe,X,y=None):
    """Evaluate linkage assignments with training preprocessing and partition frozen."""
    model = pipe['cluster']
    with threadpool_limits(limits=1),warnings.catch_warnings(record=True) as caught:
        Z = pipe[:-1].transform(X)
        pipe.audit_projection(X,Z)
        for w in caught:
            if 'encountered in matmul' not in str(w.message):
                raise RuntimeError(str(w.message))
        labels = model.attach(Z)
        lo,hi = shares(labels,model.n_clusters)
        tlo,thi = shares(model.labels_,model.n_clusters)
        sil = (silhouette_score(squareform(pdist(Z)), labels, metric="precomputed")
               if 1 < np.unique(labels).size < len(Z) else np.nan)
    # Size summaries are diagnostics only. Silhouette is undefined for a single label.
    return dict(sil=sil, warning=float(bool(caught or pipe.numeric_warnings_)),
                low=min(lo,tlo), high=max(hi,thi))


def search(frame,groups,stage):
    start = perf_counter()
    workers = int(os.getenv('AGG_JOBS','3'))
    with TemporaryDirectory(prefix='h2-hierarchy-') as cache:
        grid = GridSearchCV(pipeline(frame, {"refine": True}, memory=cache),GRID,scoring=score,
                            cv=folds(groups,5),refit="sil",n_jobs=workers,
                            pre_dispatch=workers,error_score='raise')
        with joblib.parallel_config(backend='loky',inner_max_num_threads=1):
            grid.fit(frame)
        results = grid.cv_results_
    table = pd.DataFrame(results['params']).rename(columns=lambda c:c.replace('cluster__',''))
    table["linkage"] = "ward"
    for i in range(5):
        table[f"fold{i+1}"] = results[f"split{i}_test_sil"]
    table["checked_projection_warnings"] = np.rint(results["mean_test_warning"]*5).astype(int)
    table["mean_silhouette"] = results["mean_test_sil"]
    table["sd_silhouette"] = results["std_test_sil"]
    if not np.isfinite(grid.best_score_):
        raise ValueError("No cluster count produced a defined mean silhouette")
    table['smallest_share'] = np.min([results[f'split{i}_test_low'] for i in range(5)],axis=0)
    table['largest_share'] = np.max([results[f'split{i}_test_high'] for i in range(5)],axis=0)
    table['mean_fit_seconds'] = results['mean_fit_time']
    table['selected'] = table.index==grid.best_index_
    table.to_csv(OUT/f'{stage}_grid.csv',index=False)
    row = table.loc[grid.best_index_]
    result = dict(stage=stage,n_clusters=int(row.n_clusters),linkage=row.linkage,
                  mean_silhouette=float(row.mean_silhouette),refine=True,
                  train_rows=len(frame),elapsed_seconds=perf_counter()-start)
    print(result,flush=True)
    return result


def main():
    data,groups = load()
    plan = pd.DataFrame(dict(source_row=data.index,profile=groups))
    choices = []
    for i,(a,b) in enumerate(folds(groups,3),1):
        plan.loc[b,'outer'] = i
        for j,(_,v) in enumerate(folds(groups[a],5),1):
            plan.loc[a[v],f'inner_{i}'] = j
        choices.append(search(data.iloc[a],groups[a],f'outer_{i}'))
    for j,(_,v) in enumerate(folds(groups,5),1):
        plan.loc[v,'final_cv'] = j
    choices.append(search(data,groups,'final'))
    plan.fillna(0).astype(int).to_csv(OUT/'folds.csv',index=False)
    (OUT/'choices.json').write_text(json.dumps(choices,indent=2))


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
