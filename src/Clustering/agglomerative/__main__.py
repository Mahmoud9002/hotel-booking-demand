"""Show results or reproduce the City Hotel hierarchical clustering comparison."""
import argparse
import json
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import linkage,cut_tree
from threadpoolctl import threadpool_limits
from .core import OUT


def tutorial():
    points = np.array([(1,1),(2,1),(5,4),(6,5),(6.5,6)])
    for method in ['single','complete']:
        Z = linkage(points,method=method)
        names = list('ABCDE')
        print(method.title(),'linkage')
        for a,b,h,_ in Z:
            left,right = names[int(a)],names[int(b)]
            names.append(''.join(sorted(left+right)))
            print(f'  {left} + {right}  ->  {names[-1]}    height {h:.3f}')
        labels = cut_tree(Z,height=3).ravel()
        assert labels.tolist()==[0,0,1,1,1]
        print('  Cut at height 3 gives {A,B} and {C,D,E}')


def results():
    table = pd.read_csv(OUT/'summary.csv')
    print('H2   |   Same three outer folds   |   Higher silhouette and ARI are better')
    print(table[['model','linkage','k','train_sil','validation_sil','mean_gap',
                 'validation_dbi','subsample_ari','order_ari']].round(5).to_string(index=False))
    print('Validation uses frozen linkage costs. Gap = training minus validation.')
    print('Independent reclustering on validation rows')
    print(table[['model','fresh_sil','fresh_ari']].round(5).to_string(index=False))
    print('Dendrogram and PCA',OUT/'dendrogram_pca.png')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',nargs='?',default='results',
                        choices=['results','grid','train','evaluate','profiles','tutorial','plots','booking','refine','trace'])
    parser.add_argument('--row',type=int,help='Original zero-based H2 row ID from assignments.csv')
    args = parser.parse_args()
    if args.action=='refine':
        from .refinement import run
        run()
    elif args.action=='trace':
        from .refinement import trace
        try:
            trace(44747 if args.row is None else args.row)
        except KeyError:
            parser.error('Choose a sampled source_row from outputs/agglomerative/assignments.csv')
    elif args.action=='tutorial':
        tutorial()
    elif args.action=='profiles':
        print(pd.read_csv(OUT/'profiles.csv').query("model == 'Tuned'").round(3).to_string(index=False))
    elif args.action=='grid':
        grid = pd.read_csv(OUT/'final_grid.csv')
        print(grid.sort_values('mean_silhouette',ascending=False).round(4).to_string(index=False))
    elif args.action=='booking':
        from .core import load
        data,_ = load()
        table = pd.read_csv(OUT/'assignments.csv').set_index('source_row')
        index = table.index[0] if args.row is None else args.row
        if index not in table.index:
            parser.error('Choose a sampled source_row from outputs/agglomerative/assignments.csv')
        print('Recorded membership for H2 row',index)
        print(data.loc[index].to_string())
        print(table.loc[index].to_string())
    else:
        if args.action=='train':
            from . import search
            search.main()
        if args.action in ('train','evaluate'):
            from . import evaluate
            evaluate.main()
        if args.action in ('train','evaluate','plots'):
            from .plots import draw
            draw()
        results()


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
