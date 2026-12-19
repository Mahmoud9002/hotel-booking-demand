"""Nested, paired evaluation with no held-out booking used to learn a training tree."""
import json
import warnings
from itertools import combinations
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist, squareform
from sklearn.metrics import (adjusted_rand_score, silhouette_score,
                             davies_bouldin_score, calinski_harabasz_score)
from sklearn.model_selection import GroupShuffleSplit
from threadpoolctl import threadpool_limits

from .core import OUT, ART, GRID, Hierarchy, RefinedWard, load, folds, pipeline

NAMES = ["Untuned", "Ward 7", "Refined 7", "Before pass", "Tuned"]


def configuration(name, selected):
    # Fixed references never participate in the refined grid selection.
    return {"Untuned": {}, "Ward 7": {"n_clusters": 7},
            "Refined 7": {"n_clusters": 7, "refine": True},
            "Before pass": dict(selected, refine=False), "Tuned": selected}[name]


def settings():
    results = {}
    for row in json.loads((OUT/'choices.json').read_text()):
        table = pd.read_csv(OUT/(row['stage']+'_grid.csv'))
        win = table.loc[table.selected].iloc[0]
        assert table.n_clusters.tolist() == GRID['cluster__n_clusters'] and table.selected.sum()==1
        assert win.mean_silhouette==table.mean_silhouette.max()
        assert win.linkage==row['linkage'] and win.n_clusters==row['n_clusters']
        results[row['stage']] = {k:row[k] for k in ('n_clusters','linkage','refine')}
    return results


def metrics(X,y):
    if len(np.unique(y))<2:
        raise ValueError('No separation on this evaluation split')
    return dict(sil=silhouette_score(squareform(pdist(X)),y,metric='precomputed'),
                dbi=davies_bouldin_score(X,y),ch=calinski_harabasz_score(X,y))


def paired(data,groups,choices):
    rows = []
    plan = pd.read_csv(OUT/'folds.csv')
    np.testing.assert_array_equal(plan.source_row,data.index)
    for i,(a,b) in enumerate(folds(groups,3),1):
        np.testing.assert_array_equal(plan.index[plan.outer==i],b)
        for name in NAMES:
            opts = configuration(name, choices[f'outer_{i}'])
            start = perf_counter()
            model = pipeline(data,opts).fit(data.iloc[a])
            seconds = perf_counter()-start
            tree = model['cluster']
            V = model[:-1].transform(data.iloc[b])
            model.audit_projection(data.iloc[b], V)
            pred = tree.attach(V)
            train = metrics(tree.training_,tree.labels_)
            valid = metrics(V,pred)
            # Independent second view: is the same cut reproducible on a new tree?
            estimator = RefinedWard if opts.get("refine") else Hierarchy
            new_tree = estimator(linkage=tree.linkage, n_clusters=tree.n_clusters).fit_predict(V)
            row = dict(model=name,fold=i,k=tree.n_clusters,linkage=tree.linkage,
                       training_n=len(a),validation_n=len(b),fit_seconds=seconds,
                       train=train['sil'],validation=valid['sil'],gap=train['sil']-valid['sil'],
                       dbi=valid['dbi'],ch=valid['ch'],fresh_sil=metrics(V,new_tree)['sil'],
                       fresh_ari=adjusted_rand_score(pred,new_tree),
                       val_sizes=np.bincount(pred,minlength=tree.n_clusters).tolist())
            rows.append(row)
            print(name,'outer',i,round(row['validation'],5),flush=True)
    table = pd.DataFrame(rows)
    table.to_csv(OUT/'outer_scores.csv',index=False)
    return table


def tree_labels(tree):
    return tree.labels_


def stability(data,groups,params,model,name,partition=tree_labels):
    records,sets = [],[]
    # No validation assignment rule is used for this check. Compare the actual
    # partition labels on shared rows of independently fitted 80% subsamples.
    for ids,_ in GroupShuffleSplit(5,train_size=.8,random_state=531).split(data,groups=groups):
        frame = data.iloc[ids]
        labels = partition(pipeline(frame,params).fit(frame)['cluster'])
        sets.append(pd.Series(labels,index=frame.index))
    for (i,x),(j,y) in combinations(enumerate(sets,1),2):
        common = x.index.intersection(y.index)
        records.append(dict(model=name,check='subsample',first=i,second=j,shared=len(common),
                            ari=adjusted_rand_score(x.loc[common],y.loc[common])))
    original = partition(model['cluster'])
    for seed in (43,44):
        ix = np.random.default_rng(seed).permutation(len(data))
        shuffled = partition(pipeline(data,params).fit(data.iloc[ix])['cluster'])
        records.append(dict(model=name,check='order',first=0,second=seed,shared=len(ix),
                            ari=adjusted_rand_score(original[ix],shuffled)))
    return records


def profiles(data,y,name):
    table = data.assign(group=y,nights=data.StaysInWeekNights+data.StaysInWeekendNights)
    result = []
    for j,g in table.groupby('group'):
        row = dict(model=name,group=j,count=len(g),share=len(g)/len(table),
                   lead_median=g.LeadTime.median(),nights_median=g.nights.median(),
                   adults_median=g.Adults.median(),requests_median=g.TotalOfSpecialRequests.median(),
                   with_children_or_babies=((g.Children.fillna(0)+g.Babies)>0).mean(),
                   repeat_guest_share=g.IsRepeatedGuest.mean(),
                   previous_kept_median=g.PreviousBookingsNotCanceled.median())
        for col in ['MarketSegment','DepositType','CustomerType','Meal','ReservedRoomType']:
            rates = g[col].value_counts(normalize=True)
            row[col] = rates.index[0]
            row[col+'_share'] = rates.iloc[0]
        result.append(row)
    return result


def run():
    data,groups = load()
    choices = settings()
    details = paired(data,groups,choices)
    models,checks,groups_table,rows = {},[],[],[]
    assignments = pd.DataFrame({'source_row':data.index})
    ART.mkdir(exist_ok=True,parents=True)
    for name in NAMES:
        opts = configuration(name, choices['final'])
        start = perf_counter()
        model = models[name] = pipeline(data,opts).fit(data)
        seconds = perf_counter()-start
        tree = model['cluster']
        y = tree.labels_
        assignments[name] = y
        path = ART/(name.lower().replace(' ', '_')+'.joblib')
        joblib.dump(model,path)
        recovered = joblib.load(path)
        np.testing.assert_array_equal(recovered['cluster'].labels_,y)
        np.testing.assert_allclose(recovered[:-1].transform(data),tree.training_,atol=1e-7)
        checks.extend(stability(data,groups,opts,model,name))
        groups_table.extend(profiles(data,y,name))
        part = details[details.model==name]
        stability_values = lambda kind: [r['ari'] for r in checks if r['model']==name and r['check']==kind]
        rows.append(dict(model=name,k=tree.n_clusters,linkage=tree.linkage,
             refined=bool(opts.get('refine')), changed=int(np.sum(y!=getattr(tree,'cut_labels_',y))),
             train_sil=part.train.mean(),validation_sil=part.validation.mean(),
             validation_sd=part.validation.std(),mean_gap=part.gap.mean(),worst_gap=part.gap.max(),
             validation_dbi=part.dbi.mean(),fresh_sil=part.fresh_sil.mean(),
             fresh_ari=part.fresh_ari.mean(),subsample_ari=np.mean(stability_values('subsample')),
             order_ari=np.mean(stability_values('order')),fit_seconds=seconds,
             **{'final_'+k:v for k,v in metrics(tree.training_,y).items()}))
    np.testing.assert_allclose(models['Untuned']['cluster'].training_,models['Tuned']['cluster'].training_)
    pd.DataFrame(checks).to_csv(OUT/'stability.csv',index=False)
    pd.DataFrame(groups_table).to_csv(OUT/'profiles.csv',index=False)
    assignments.to_csv(OUT/'assignments.csv',index=False)
    table = pd.DataFrame(rows)
    table.to_csv(OUT/'summary.csv',index=False)
    from .refinement import export_comparison
    export_comparison(models["Tuned"]["cluster"], assignments, details, table,
                      pd.DataFrame(groups_table), pd.DataFrame(checks))
    print(table.round(5).to_string(index=False))
    return models


def main():
    with threadpool_limits(limits=1),warnings.catch_warnings(record=True) as caught:
        models = run()
    warnings_seen = sorted({str(w.message) for w in caught})
    pca = models['Tuned']['pca']
    (OUT/'diagnostics.json').write_text(json.dumps(dict(warnings=warnings_seen,
                pca_variance=pca.explained_variance_ratio_.tolist()),indent=2))
    if warnings_seen:
        print('Numerical warnings',warnings_seen)


if __name__=='__main__':
    main()
