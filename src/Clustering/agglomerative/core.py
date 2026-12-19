"""Use the team representation with Euclidean hierarchical clustering."""
from pathlib import Path
import hashlib
import warnings
import json

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from sklearn.cluster import AgglomerativeClustering
from sklearn.decomposition import PCA
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.PreProcessing import make_preprocessor

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT/'outputs'/'agglomerative'
ART = ROOT/'artifacts'/'agglomerative'
SOURCE = ROOT/'data'/'H2.csv'
# Same exclusions as src/Clustering/gmm_tuned.py. Importing that script would run GMM.
DROP = ['IsCanceled','Hotel','ReservationStatus','ReservationStatusDate','Agent',
        'Country','Company','ADR','AssignedRoomType','ArrivalDateYear']
# Fix the minimum-variance linkage, tune only the number of groups.
GRID = {'cluster__n_clusters': list(range(2, 16))}


def features(raw):
    frame = raw.drop(columns=DROP,errors='ignore').copy()
    for col in frame.select_dtypes(exclude='number'):
        frame[col] = frame[col].str.strip()
    return frame


def load():
    meta = json.loads((OUT/'sample_info.json').read_text())
    if hashlib.sha256(SOURCE.read_bytes()).hexdigest() != meta['h2_sha256']:
        raise ValueError('Check H2 version and source row order before using the sample manifest.')
    ids = pd.read_csv(OUT/'sample.csv').source_row
    assert ids.is_unique and len(ids)==meta['size']
    frame = features(pd.read_csv(SOURCE).iloc[ids])
    assert frame.shape[1]==22
    return frame,frame.groupby(list(frame.columns),dropna=False).ngroup().to_numpy()


def folds(groups,k):
    parts = list(GroupKFold(k).split(groups,groups=groups))
    for a,b in parts:
        assert not np.intersect1d(groups[a],groups[b]).size
    np.testing.assert_array_equal(np.sort(np.concatenate([b for _,b in parts])),np.arange(len(groups)))
    return parts


def attach(train, labels, new, method):
    """Validation diagnostic. Treat each row as a singleton, independently.
    Keep the training tree fixed. This is an adaptation of the lecture's merge costs.
    """
    groups = np.unique(labels)
    costs = np.empty((len(new),len(groups)))
    for j,group in enumerate(groups):
        members = train[labels==group]
        if method=='ward':
            n = len(members)
            costs[:,j] = n/(n+1)*cdist(new,members.mean(axis=0,keepdims=True),'sqeuclidean')[:,0]
        else:
            reduce = {'single':np.min,'complete':np.max,'average':np.mean}[method]
            for start in range(0,len(new),256):
                block = slice(start,start+256)
                costs[block,j] = reduce(cdist(new[block],members),axis=1)
    if not np.isfinite(costs).all():
        raise FloatingPointError('Invalid linkage cost')
    return groups[costs.argmin(axis=1)]


class Hierarchy(AgglomerativeClustering):
    """Standard sklearn tree with a separate operation for scoring unseen bookings."""
    def fit(self,X,y=None):
        values = np.asarray(X,dtype=float)
        if not np.isfinite(values).all():
            raise FloatingPointError('Invalid PCA result')
        super().fit(values)
        self.training_ = values
        return self

    def attach(self,X):
        return attach(self.training_,self.labels_,X,self.linkage)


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


class RefinedWard(Hierarchy):
    """Keep the exact hierarchy and apply one simultaneous pass after the cut."""

    def fit(self, X, y=None):
        if self.linkage != "ward":
            raise ValueError("The refined Ward pipeline requires Ward linkage")
        super().fit(X)
        self.cut_labels_ = self.labels_.copy()
        self.labels_, _ = reassign(self.training_, self.cut_labels_)
        return self


class CheckedPipeline(Pipeline):
    """Check the team PCA projection independently when running on Apple BLAS."""
    def fit(self,X,y=None,**params):
        with warnings.catch_warnings(record=True) as observed:
            warnings.filterwarnings('always',category=RuntimeWarning,message='.*encountered in matmul')
            super().fit(X,y,**params)
        self.numeric_warnings_ = sorted({str(w.message) for w in observed})
        for w in observed:
            if 'encountered in matmul' not in str(w.message):
                warnings.warn(w.message)
        self.audit_projection(X,self['cluster'].training_,check_variance=True)
        return self

    def audit_projection(self,X,projection,check_variance=False):
        scaled = self[:-2].transform(X)
        pca = self['pca']
        centered = scaled-pca.mean_
        direct = np.einsum('ij,kj->ik',centered,pca.components_,optimize=False)
        if not np.isfinite(direct).all():
            raise FloatingPointError('Non-finite projection')
        np.testing.assert_allclose(projection,direct,atol=1e-8)
        if check_variance:
            cov = np.einsum('ij,ik->jk',centered,centered,optimize=False)/(len(X)-1)
            expected = np.linalg.eigvalsh(cov)[::-1][:len(pca.explained_variance_)]
            np.testing.assert_allclose(expected,pca.explained_variance_,atol=1e-8)


def pipeline(frame,params=None,memory=None):
    num = frame.select_dtypes(include='number').columns.tolist()
    cat = frame.select_dtypes(exclude='number').columns.tolist()
    pre = make_preprocessor(num,cat)
    # Same numeric values as calling toarray() in the team's tuned GMM.
    pre.set_params(sparse_threshold=0)
    options = dict(params or {})
    estimator = RefinedWard if options.pop("refine", False) else Hierarchy
    tree = estimator(compute_distances=True, compute_full_tree=True, memory=memory, **options)
    return CheckedPipeline([('preprocessor',pre),('scaler',StandardScaler()),
                     ('pca',PCA(n_components=10,random_state=42)),('cluster',tree)])
