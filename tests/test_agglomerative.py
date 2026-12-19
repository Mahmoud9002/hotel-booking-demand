import ast
import json
import unittest
import warnings
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import linkage,cut_tree
from scipy.spatial.distance import pdist
from sklearn.cluster import AgglomerativeClustering
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score,silhouette_score
from sklearn.model_selection import ParameterGrid
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from src.PreProcessing import make_preprocessor
from src.Clustering.agglomerative.core import (ROOT,OUT,DROP,GRID,load,folds,pipeline,attach)
from src.Clustering.agglomerative.evaluate import settings
from src.Clustering.agglomerative.search import score
from src.Clustering.agglomerative.plots import tree_matrix


class HierarchyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data,cls.groups = load()

    def test_tutorial(self):
        X = [(1,1),(2,1),(5,4),(6,5),(6.5,6)]
        for method,distances in [('single',[1,np.sqrt(1.25),np.sqrt(2),np.sqrt(18)]),
                                 ('complete',[1,np.sqrt(1.25),2.5,np.sqrt(55.25)])]:
            Z = linkage(X,method=method)
            np.testing.assert_allclose(Z[:,2],distances)
            np.testing.assert_array_equal(cut_tree(Z,height=3).ravel(),[0,0,1,1,1])

    def test_linkage_costs_for_new_singletons(self):
        X = np.array([[0.],[8.],[10.]])
        y = np.array([0,0,1])
        # The point 7 is nearest to 8 but closer to 10 by maximum / average cost.
        for method,expected in [('single',0),('complete',1),('average',1),('ward',1)]:
            self.assertEqual(attach(X,y,[[7.]],method)[0],expected)
        # Ward's n/(n+1) factor favors the singleton when the means are equidistant.
        self.assertEqual(attach(X,y,np.array([[7.]]),'ward')[0],1)

    def test_no_labels(self):
        self.assertEqual(self.data.shape,(6000,22))
        self.assertFalse(set(self.data)&{'ADR','IsCanceled','ReservationStatus','ReservationStatusDate','AssignedRoomType'})

    def test_team_pipeline(self):
        # Inspect the team's feature declaration without triggering its GMM training.
        source = ast.parse((ROOT/'src/Clustering/gmm_tuned.py').read_text())
        rules = next(n for n in source.body if isinstance(n,ast.Assign)
                     and getattr(n.targets[0],'id',None)=='DROP_COLUMNS')
        self.assertEqual(ast.literal_eval(rules.value),DROP)
        X = self.data.iloc[:1200]
        num = X.select_dtypes(include='number').columns.tolist()
        cat = X.select_dtypes(exclude='number').columns.tolist()
        with warnings.catch_warnings(record=True),threadpool_limits(limits=1):
            team = make_preprocessor(num,cat).fit_transform(X)
            if hasattr(team,'toarray'):
                team = team.toarray()
            expected = PCA(n_components=10,random_state=42).fit_transform(StandardScaler().fit_transform(team))
            tree = pipeline(X).fit(X)['cluster']
            np.testing.assert_allclose(pdist(tree.training_),pdist(expected),atol=1e-7)
            self.assertEqual(adjusted_rand_score(tree.labels_,AgglomerativeClustering().fit_predict(expected)),1)

    def test_group_boundaries(self):
        plan = pd.read_csv(OUT/'folds.csv')
        np.testing.assert_array_equal(plan.source_row,self.data.index)
        for col in ['outer','inner_1','inner_2','inner_3','final_cv']:
            self.assertEqual(plan.groupby('profile')[col].nunique().max(),1)
        for i,(a,b) in enumerate(folds(self.groups,3),1):
            self.assertTrue(((plan.outer==i)==(plan[f'inner_{i}']==0)).all())
            for tr,v in folds(self.groups[a],5):
                self.assertFalse(np.intersect1d(self.groups[a[tr]],self.groups[b]).size)
                self.assertFalse(np.intersect1d(self.groups[a[v]],self.groups[b]).size)

    def test_inner_selection(self):
        self.assertEqual(len(list(ParameterGrid(GRID))),14)
        choices = settings()
        self.assertEqual(len(choices),4)
        for stage, params in choices.items():
            self.assertEqual(params, dict(linkage="ward", n_clusters=10, refine=True))
            grid = pd.read_csv(OUT / (stage + "_grid.csv"))
            means = grid[[f"fold{i}" for i in range(1,6)]].mean(axis=1, skipna=False)
            np.testing.assert_allclose(means,grid.mean_silhouette,equal_nan=True)
            self.assertEqual(grid.loc[means.idxmax(),"n_clusters"],params["n_clusters"])
            self.assertNotIn("balanced_folds", grid)

    def test_refinement_inside_fold(self):
        from src.Clustering.agglomerative.core import reassign
        a,b = folds(self.groups,5)[0]
        with threadpool_limits(limits=1), warnings.catch_warnings(record=True):
            model = pipeline(self.data, settings()["final"]).fit(self.data.iloc[a])
            t = model["cluster"]
            z,_ = reassign(t.training_, t.cut_labels_)
            np.testing.assert_array_equal(t.labels_, z)
            v = model[:-1].transform(self.data.iloc[b])
            y = attach(t.training_, z, v, "ward")
            value = score(model, self.data.iloc[b])["sil"]
            self.assertAlmostEqual(value,silhouette_score(v,y),places=6)
            grid = pd.read_csv(OUT/"final_grid.csv")
            self.assertAlmostEqual(grid.loc[grid.selected,"fold1"].iloc[0], value)

    def test_outer_scores(self):
        df = pd.read_csv(OUT/'outer_scores.csv')
        summary = pd.read_csv(OUT/'summary.csv').set_index('model')
        self.assertEqual(len(df),15)
        self.assertTrue((df.groupby('model').validation_n.sum()==6000).all())
        np.testing.assert_allclose(df.train-df.validation,df.gap)
        for metric,key in [('validation','validation_sil'),('train','train_sil'),('gap','mean_gap')]:
            np.testing.assert_allclose(df.groupby('model')[metric].mean().loc[summary.index],summary[key])

    def test_actual_cut_and_score(self):
        summary = pd.read_csv(OUT/'summary.csv').set_index('model')
        with warnings.catch_warnings(record=True),threadpool_limits(limits=1):
            for name,options in [('Untuned',{}),('Tuned',settings()['final'])]:
                tree = pipeline(self.data,options).fit(self.data)['cluster']
                Z,_ = tree_matrix(tree)
                y = cut_tree(Z,n_clusters=tree.n_clusters).ravel()
                self.assertEqual(adjusted_rand_score(y,getattr(tree,'cut_labels_',tree.labels_)),1.)
                sample = pd.read_csv(OUT/'assignments.csv')[name]
                np.testing.assert_array_equal(sample,tree.labels_)
                self.assertAlmostEqual(silhouette_score(tree.training_,sample),summary.loc[name,'final_sil'],places=6)

    def test_single_reassignment(self):
        from src.Clustering.agglomerative.refinement import reassign
        X = np.array([[0.],[1.],[4.5],[6.],[7.],[8.]])
        y = np.array([0,0,0,0,1,1])
        before = y.copy()
        z, distances = reassign(X,y)
        np.testing.assert_array_equal(before,y)
        np.testing.assert_allclose(distances,abs(X-np.array([2.875,7.5])))
        np.testing.assert_array_equal(z,[0,0,0,1,1,1])
        self.assertFalse(np.array_equal(z,reassign(X,z)[0]))
        with self.assertRaises(ValueError):
            reassign(np.ones((4,1)),np.array([0,0,1,1]))

    def test_refinement_keeps_tree_and_reproduces_labels(self):
        from src.Clustering.agglomerative.refinement import DEST, final_fit, reassign
        with threadpool_limits(limits=1):
            tree = final_fit(self.data, settings()['final'])['cluster']
            rows = pd.read_csv(DEST/'assignments.csv')
            np.testing.assert_array_equal(rows.source_row,self.data.index)
            z, _ = reassign(tree.training_,tree.cut_labels_)
            np.testing.assert_array_equal(rows.Cut,tree.cut_labels_)
            np.testing.assert_array_equal(rows.Refined,z)
            np.testing.assert_array_equal(tree.labels_,z)
            self.assertEqual(len(np.unique(z)),10)
            self.assertTrue((rows.distance_nearest <= rows.distance_original).all())
            summary = pd.read_csv(DEST/'summary.csv').set_index('model')
            self.assertEqual((z != tree.cut_labels_).sum(),summary.loc['Refined','changed'])
            outer = pd.read_csv(DEST/'outer_scores.csv')
            for name in ('Cut','Refined'):
                part = outer[outer.model == name]
                self.assertEqual(sorted(part.fold),[1,2,3])
                for key,col in [('train','train_sil'),('validation','validation_sil'),
                                ('gap','mean_gap'),('dbi','validation_dbi')]:
                    self.assertAlmostEqual(part[key].mean(),summary.loc[name,col])

    def test_final_profiles(self):
        profiles = pd.read_csv(OUT/"profiles.csv").query("model == 'Tuned'").sort_values("group")
        y = pd.read_csv(OUT/"assignments.csv").Tuned
        np.testing.assert_array_equal(profiles["count"],np.bincount(y))
        np.testing.assert_allclose(profiles.share, profiles["count"]/len(y))
        self.assertEqual(profiles["count"].sum(),6000)
        self.assertEqual(len(profiles),10)
