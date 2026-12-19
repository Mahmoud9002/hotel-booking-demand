"""Inspect the single reassignment already included in the selected pipeline."""
import numpy as np
import pandas as pd

from .core import OUT, load, pipeline, reassign
from .evaluate import settings

DEST = OUT / "refinement"


def export_comparison(tree, assignments, details, table, profiles, checks):
    """Use the same fitted objects as the main evaluation, without a second pass."""
    raw = tree.cut_labels_
    np.testing.assert_array_equal(assignments["Before pass"], raw)
    final, distances = reassign(tree.training_, raw)
    np.testing.assert_array_equal(final, tree.labels_)
    rows = pd.DataFrame(dict(source_row=assignments.source_row, Cut=raw, Refined=final,
        distance_original=distances[np.arange(len(raw)), raw],
        distance_nearest=distances.min(axis=1)))
    DEST.mkdir(parents=True, exist_ok=True)
    rows.to_csv(DEST / "assignments.csv", index=False)
    for filename, frame in [("summary", table), ("outer_scores", details),
                            ("profiles", profiles), ("stability", checks)]:
        pair = frame[frame.model.isin(["Before pass", "Tuned"])].copy()
        pair["model"] = pair.model.map({"Before pass": "Cut", "Tuned": "Refined"})
        pair.to_csv(DEST / (filename + ".csv"), index=False)


def final_fit(data, params):
    model = pipeline(data, params).fit(data)
    rows = pd.read_csv(OUT / "assignments.csv")
    np.testing.assert_array_equal(data.index, rows.source_row)
    np.testing.assert_array_equal(model["cluster"].labels_, rows.Tuned)
    return model


def run():
    from .evaluate import main
    main()
    print(pd.read_csv(DEST / "summary.csv").round(5).to_string(index=False))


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
    group = tree.cut_labels_[pos]
    assert sizes[node] == (tree.cut_labels_ == group).sum()
    print(f'Ward group {group} with {sizes[node]} bookings after {n-tree.n_clusters} merges')
    z, distances = reassign(X, tree.cut_labels_)
    print('Distances to the original Ward means in group ID order')
    print(distances[pos].round(5))
    print('Final group', z[pos], '  Original Ward group', group)
