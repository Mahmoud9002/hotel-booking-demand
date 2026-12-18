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
        occupied = len(np.unique(labels))==model.n_clusters
        value = silhouette_score(squareform(pdist(Z)),labels,metric='precomputed') if occupied else -2.
    if not np.isfinite(value):
        raise FloatingPointError('Non-finite validation score')
    return dict(sil=value,warning=float(bool(caught or pipe.numeric_warnings_)),occupied=float(occupied),low=min(lo,tlo), high=max(hi,thi),
                balanced=float(min(lo,tlo)>=.01 and max(hi,thi)<=.90))


def select(results):
    # Pilot screening rule. A score of -2 marks a missing validation group.
    eligible = np.flatnonzero(results['mean_test_balanced']==1)
    if not len(eligible):
        raise ValueError('No candidate passed the predeclared group-size checks in every fold')
    return int(eligible[np.argmax(results['mean_test_sil'][eligible])])


def search(frame,groups,stage):
    start = perf_counter()
    workers = int(os.getenv('AGG_JOBS','3'))
    with TemporaryDirectory(prefix='h2-hierarchy-') as cache:
        grid = GridSearchCV(pipeline(frame,memory=cache),GRID,scoring=score,
                            cv=folds(groups,5),refit=select,n_jobs=workers,
                            pre_dispatch=workers,error_score='raise')
        with joblib.parallel_config(backend='loky',inner_max_num_threads=1):
            grid.fit(frame)
        results = grid.cv_results_
    table = pd.DataFrame(results['params']).rename(columns=lambda c:c.replace('cluster__',''))
    for i in range(5):
        marks = results[f'split{i}_test_sil']
        table[f'fold{i+1}'] = np.where(marks==-2.,np.nan,marks)
    table['checked_projection_warnings'] = np.rint(results['mean_test_warning']*5).astype(int)
    table['occupied_folds'] = np.rint(results['mean_test_occupied']*5).astype(int)
    table['balanced_folds'] = np.rint(results['mean_test_balanced']*5).astype(int)
    table['mean_silhouette'] = np.where(table.occupied_folds==5,results['mean_test_sil'],np.nan)
    table['smallest_share'] = np.min([results[f'split{i}_test_low'] for i in range(5)],axis=0)
    table['largest_share'] = np.max([results[f'split{i}_test_high'] for i in range(5)],axis=0)
    table['mean_fit_seconds'] = results['mean_fit_time']
    table['selected'] = table.index==grid.best_index_
    table.to_csv(OUT/f'{stage}_grid.csv',index=False)
    row = table.loc[grid.best_index_]
    result = dict(stage=stage,n_clusters=int(row.n_clusters),linkage=row.linkage,
                  mean_silhouette=float(row.mean_silhouette),eligible=int((table.balanced_folds==5).sum()),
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
