"""Dendrograms from the actual fitted trees. Display only two of the ten PCs."""
import joblib
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import dendrogram,cut_tree
from sklearn.metrics import adjusted_rand_score
from .core import ART,OUT

INK = '#153550'
MUTED = '#476175'
COLORS = ['#00699d','#c4511d','#007864','#824490','#ad7a00','#5260ab','#bf3761','#607d16','#924387','#804923']


def tree_matrix(tree):
    n = len(tree.labels_)
    counts = np.ones(2*n-1)
    group = np.full(2*n-1,-1,dtype=int)
    group[:n] = getattr(tree, 'cut_labels_', tree.labels_)
    for i,(a,b) in enumerate(tree.children_,n):
        counts[i] = counts[a]+counts[b]
        if group[a]==group[b]:
            group[i] = group[a]
    matrix = np.column_stack([tree.children_,tree.distances_,counts[n:]])
    assert counts[-1]==n
    return matrix,group


def draw():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,
                         'axes.edgecolor':'#c9d7df','axes.labelcolor':MUTED,
                         'text.color':INK,'xtick.color':MUTED,'ytick.color':MUTED})
    fig,axes = plt.subplots(2,2,figsize=(13.6,9),gridspec_kw={'width_ratios':[1.12,1]})
    fig.subplots_adjust(top=.835,bottom=.122,left=.07,right=.97,wspace=.18,hspace=.42)
    fig.text(.066,.94,'City Hotel   /   Two cuts of the booking hierarchy',weight='bold',fontsize=20)
    cuts = []
    for (a,b),name in zip(axes,['Untuned','Tuned']):
        pipe = joblib.load(ART/(name.lower()+'.joblib'))
        tree = pipe['cluster']
        y = tree.labels_
        k = tree.n_clusters
        Z,group = tree_matrix(tree)
        height = (Z[-k,2]+Z[1-k,2])/2
        assert adjusted_rand_score(cut_tree(Z,height=height).ravel(),getattr(tree,'cut_labels_',y))==1
        cuts.append(dict(model=name,k=k,height=height))
        def color(node):
            return COLORS[group[node]] if group[node]>=0 else INK
        den = dendrogram(Z,truncate_mode='lastp',p=30,no_labels=True,link_color_func=color,ax=a)
        a.axhline(height,ls='--',lw=1.4,color='#b0314f')
        for j,node in enumerate(den['leaves']):
            a.scatter(5+10*j,0,s=14,color=color(node),clip_on=False,zorder=5)
        a.set_title(f'{name}   /   {tree.linkage.capitalize()} with {k} groups',weight='bold',loc='left',pad=10)
        a.set_title(f'Cut at {height:.2f}',loc='right',color='#a32c4a',fontsize=10,pad=10)
        a.set_ylabel('Linkage height')
        a.set_xlabel('30 terminal branches shown',labelpad=10)
        X = tree.training_
        ratio = pipe['pca'].explained_variance_ratio_
        for j in range(k):
            block = X[y==j]
            b.scatter(*block[:,:2].T,s=8,color=COLORS[j],alpha=.45,linewidths=0,
                      label=f'{j}  ({len(block):,})')
        b.set_title('PCA after one reassignment' if name=='Tuned' else 'PCA of the tree cut',loc='left',weight='bold',pad=10)
        b.legend(loc='best',ncol=2 if k>3 else 1,fontsize=8.7,markerscale=2,framealpha=.94)
        b.set_xlabel(f'PC1  ({ratio[0]:.1%})')
        b.set_ylabel(f'PC2  ({ratio[1]:.1%})')
        for ax in a,b:
            ax.set_axisbelow(True)
            ax.grid(axis='y',alpha=.22)
            ax.tick_params(length=0,pad=6)
    fig.text(.066,.893,f'{len(y):,} bookings   •   10 components used for clustering   •   '
             f'The two visible axes capture {ratio[:2].sum():.1%} of the standardized variation',color=MUTED,fontsize=12)
    fig.text(.066,.036,'Left: original tree cuts. Right: final labels. '
             'The tuned PCA view includes the reassignment step. Group IDs are local to each fit.',color=MUTED)
    fig.savefig(OUT/'dendrogram_pca.png',dpi=155)
    plt.close(fig)
    pd.DataFrame(cuts).to_csv(OUT/'cuts.csv',index=False)

    grid = pd.read_csv(OUT/'final_grid.csv')
    winner = grid.loc[grid.selected].iloc[0]
    fig, ax = plt.subplots(figsize=(10, 3.7))
    fig.subplots_adjust(left=.10, bottom=.19, top=.82, right=.96)
    ax.plot(grid.n_clusters, grid.mean_silhouette, color=COLORS[2], marker='o', lw=2)
    ax.fill_between(grid.n_clusters, grid.mean_silhouette-grid.sd_silhouette,
                    grid.mean_silhouette+grid.sd_silhouette, color=COLORS[2], alpha=.1)
    ax.scatter(winner.n_clusters, winner.mean_silhouette, s=95, color=COLORS[1], zorder=4)
    ax.annotate(f"k = {winner.n_clusters}    {winner.mean_silhouette:.4f}",
                (winner.n_clusters, winner.mean_silhouette), xytext=(0, 11),
                textcoords="offset points", ha="center", weight="bold", color=COLORS[1])
    ax.margins(y=.18)
    ax.set(xticks=grid.n_clusters, xlabel="Number of clusters", ylabel="Validation silhouette")
    ax.set_title("Ward after one reassignment   /   Five-fold mean and standard deviation", loc="left", weight="bold")
    ax.grid(axis="y", alpha=.22)
    fig.savefig(OUT/"selection.png", dpi=150)
    plt.close(fig)

    # Fold-level scores and label agreement show variation hidden by averages.
    scores = pd.read_csv(OUT/'outer_scores.csv')
    stable = pd.read_csv(OUT/'stability.csv')
    fig,axes = plt.subplots(1,3,figsize=(13.5,4.7))
    fig.subplots_adjust(top=.69,bottom=.24,left=.06,right=.98,wspace=.28)
    fig.text(.054,.89,'What changed after tuning?',fontsize=20,weight='bold')
    fig.text(.054,.79,'Each line connects the same fold or subsample pair. Dark points show the means.',color=MUTED,fontsize=11)
    panels = [(scores,'validation','Held-out silhouette','Fixed training groups'),
              (scores,'fresh_sil','Fresh-tree silhouette','Recluster the validation rows'),
              (stable[stable.check=='subsample'],'ari','Subsample agreement','Adjusted Rand index on shared rows')]
    for ax,(df,key,title,desc) in zip(axes,panels):
        values = np.array([df[df.model==n][key].to_numpy() for n in ['Untuned','Tuned']])
        ax.plot([0,1],values,lw=1.2,color='#a6bfc9',marker='o',ms=4)
        margin = max(.01,np.ptp(values)*.20)
        ax.set(xlim=(-.38,1.38),ylim=(values.min()-margin,values.max()+margin),
               xticks=[0,1],xticklabels=['Untuned','Tuned'])
        for j,avg in enumerate(values.mean(axis=1)):
            ax.scatter(j,avg,s=65,color=INK,zorder=4)
            ax.text(j+(.08 if j else -.08),avg,f'{avg:.3f}',ha='left' if j else 'right',va='center',weight='bold')
        ax.set_title(title,weight='bold',loc='left',pad=10)
        ax.set_xlabel(desc,labelpad=12)
        ax.grid(axis='y',alpha=.22)
        ax.tick_params(length=0,pad=5)
    fig.savefig(OUT/'comparison.png',dpi=155)
    plt.close(fig)


if __name__=='__main__':
    draw()
