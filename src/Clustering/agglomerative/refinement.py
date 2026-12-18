"""Optional Lecture 09 reassignment experiment after the unmodified Ward cut."""
import warnings
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist

from .core import OUT, attach, folds, load, pipeline
from .evaluate import metrics as original_metrics, profiles, settings, stability

DEST = OUT/'refinement'


def metrics(X, y):
    # Cross-check the DB index with direct Euclidean distances on Apple BLAS.
    with warnings.catch_warnings(record=True) as caught:
        result = original_metrics(X, y)
    for w in caught:
        if 'encountered in matmul' not in str(w.message):
            raise RuntimeError(str(w.message))
    blocks = [X[y == i] for i in np.unique(y)]
    means = np.stack([block.mean(axis=0) for block in blocks])
    radii = np.array([cdist(block, mu[None, :]).mean() for block, mu in zip(blocks, means)])
    d = cdist(means, means)
    np.fill_diagonal(d, np.inf)
    direct = ((radii[:, None]+radii[None, :])/d).max(axis=1).mean()
    np.testing.assert_allclose(result['dbi'], direct, atol=1e-7)
    if not np.isfinite(list(result.values())).all():
        raise FloatingPointError('Non-finite clustering score')
    return result


def reassign(X, labels):
    """Freeze all original means and reassign simultaneously, with no iteration."""
    ids = np.unique(labels)
    means = np.stack([X[labels == j].mean(axis=0) for j in ids])
    distances = cdist(X, means)
    if not np.isfinite(distances).all():
        raise ValueError('Non-finite distances to cluster means')
    new = ids[distances.argmin(axis=1)]
    if not np.array_equal(np.unique(new), ids):
        raise ValueError('One-pass reassignment left an empty group')
    return new, distances


def refined(tree):
    return reassign(tree.training_, tree.labels_)[0]


def ward7(data, params):
    if params != dict(linkage='ward', n_clusters=7):
        raise ValueError('This experiment requires the saved seven-group Ward choice')
    return pipeline(data, params).fit(data)


def final_fit(data, params):
    model = ward7(data, params)
    saved = pd.read_csv(OUT/'assignments.csv')
    np.testing.assert_array_equal(saved.source_row, data.index)
    np.testing.assert_array_equal(saved.Tuned, model['cluster'].labels_)
    return model


def compare(data, groups, choices):
    plan = pd.read_csv(OUT/'folds.csv')
    np.testing.assert_array_equal(plan.source_row, data.index)
    original = pd.read_csv(OUT/'outer_scores.csv').query("model=='Tuned'").set_index('fold')
    rows = []
    for i, (a, b) in enumerate(folds(groups, 3), 1):
        np.testing.assert_array_equal(plan.index[plan.outer == i], b)
        model = ward7(data.iloc[a], choices[f'outer_{i}'])
        tree = model['cluster']
        X = tree.training_
        updated = refined(tree)
        with warnings.catch_warnings(record=True) as caught:
            V = model[:-1].transform(data.iloc[b])
            model.audit_projection(data.iloc[b], V)
        for w in caught:
            if 'encountered in matmul' not in str(w.message):
                raise RuntimeError(str(w.message))
        for name, labels in [('Tuned', tree.labels_), ('Refined', updated)]:
            # attach recomputes sizes and representatives using training rows only.
            pred = attach(X, labels, V, 'ward')
            val = metrics(V, pred)
            train = metrics(X, labels)['sil']
            same_rule = metrics(X, attach(X, labels, X, 'ward'))['sil']
            if name == 'Tuned':
                np.testing.assert_allclose([train, val['sil'], val['dbi']],
                    original.loc[i, ['train','validation','dbi']].to_numpy(dtype=float), atol=1e-8)
            rows.append(dict(model=name, fold=i, train=train, validation=val['sil'],
                dbi=val['dbi'], gap=train-val['sil'], assignment_gap=same_rule-val['sil'],
                changed_train=int((labels != tree.labels_).sum()),
                validation_counts=np.bincount(pred, minlength=7).tolist()))
    return pd.DataFrame(rows)


def run():
    data, groups = load()
    choices = settings()
    details = compare(data, groups, choices)
    model = final_fit(data, choices['final'])
    tree = model['cluster']
    y = tree.labels_
    z, distances = reassign(tree.training_, y)
    checks = pd.DataFrame(stability(data, groups, choices['final'], model, 'Refined', refined))
    base = pd.read_csv(OUT/'stability.csv').query("model=='Tuned'")
    checks = pd.concat([base, checks], ignore_index=True)
    summary, descriptions = [], []
    for name, labels in [('Tuned', y), ('Refined', z)]:
        part = details[details.model == name]
        ari = checks[checks.model == name].groupby('check').ari.mean()
        final = metrics(tree.training_, labels)
        summary.append(dict(model=name, train=part.train.mean(), validation=part.validation.mean(),
            dbi=part.dbi.mean(), gap=part.gap.mean(), max_gap=part.gap.max(),
            assignment_gap=part.assignment_gap.mean(), subsample_ari=ari['subsample'],
            order_ari=ari['order'], final_sil=final['sil'], changed=int((labels != y).sum())))
        for row in profiles(data, labels, name):
            frame = data.iloc[labels == row['group']]
            row['with_children_or_babies'] = ((frame.Children.fillna(0)+frame.Babies)>0).mean()
            row['repeat_guest_share'] = frame.IsRepeatedGuest.mean()
            descriptions.append(row)
    table = pd.DataFrame(summary)
    records = pd.DataFrame(dict(source_row=data.index, Tuned=y, Refined=z,
        distance_original=distances[np.arange(len(y)), y], distance_nearest=distances.min(axis=1)))
    DEST.mkdir(parents=True, exist_ok=True)
    for filename, frame in [('summary',table), ('outer_scores',details), ('stability',checks),
                            ('profiles',pd.DataFrame(descriptions)), ('assignments',records)]:
        frame.to_csv(DEST/(filename+'.csv'), index=False)
    print('Original Ward cut and optional single reassignment, same three outer folds')
    print(table.round(6).to_string(index=False))
    print('Training bookings by original group (rows) and reassigned group (columns)')
    print(pd.crosstab(records.Tuned, records.Refined))
    print('Experiment saved separately in', DEST)


def trace(row):
    """Follow the actual parent nodes of a sampled booking through the cut."""
    data, _ = load()
    pos = data.index.get_loc(row)
    model = final_fit(data, settings()['final'])
    tree = model['cluster']
    n = len(data)
    X = tree.training_
    print('H2 source row', row, '(zero based)')
    print(data.loc[row].to_string())
    print('Features, encoded columns, principal components', data.shape[1],
          model['pca'].n_features_in_, X.shape[1])
    print('PCA coordinates', X[pos].round(5))
    sizes = np.ones(2*n-1, dtype=int)
    node = pos
    print('Ward merge path to the cut')
    for step, (a, b) in enumerate(tree.children_[:n-tree.n_clusters], 1):
        parent = n+step-1
        sizes[parent] = sizes[a]+sizes[b]
        if node not in (a,b):
            continue
        sibling = b if node == a else a
        partner = f'H2 row {data.index[sibling]}' if sibling<n else f'branch of {sizes[sibling]}'
        height = tree.distances_[step-1]
        print(f'{step:4d}   {sizes[node]} + {partner} -> {sizes[parent]} bookings'
              f'   height {height:.6f}   added squared error {height**2/2:.6f}')
        node = parent
    group = tree.labels_[pos]
    assert sizes[node] == (tree.labels_ == group).sum()
    print(f'Ward group {group} with {sizes[node]} bookings after {n-tree.n_clusters} merges')
    z, distances = reassign(X, tree.labels_)
    print('Optional pass distances to the seven original means, groups 0 through 6')
    print(distances[pos].round(5))
    print('Optional group', z[pos], '  Original Ward group', group)
