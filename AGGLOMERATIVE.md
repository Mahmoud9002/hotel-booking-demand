# City Hotel · Agglomerative hierarchical clustering

**GridSearchCV selected Ward linkage with seven clusters.** The default two-cluster model scored higher when assigning held-out bookings to the existing groups. The seven-cluster model gave a more detailed segmentation, a lower Davies–Bouldin index, and better agreement with groups discovered independently on new samples. Tuning improved some measures and reduced others.

This contribution uses [the team repository at c485a69](https://github.com/Mahmoud9002/hotel-booking-demand/tree/c485a696ad932337af74f5f99e79e663177b6e1b). It adds one clustering algorithm. The linkage choices are variants of that algorithm. No teammate files need to be replaced.

[Follow a real booking through the tree](#follow-a-real-booking-through-the-tree) · [Optional reassignment experiment](#optional-reassignment-experiment)

## Paired results

| Measure | Default Ward, 2 | Tuned Ward, 7 |
|---|---:|---:|
| Training silhouette | .32841 | .29619 |
| Held-out silhouette with training groups fixed | .33166 | .30987 |
| Standard deviation across three outer folds | .00817 | .00505 |
| Mean training minus validation silhouette | −.00325 | −.01368 |
| Largest positive drop | .00902 | .00000 |
| Validation Davies–Bouldin, lower is better | 1.78703 | 1.14808 |
| Agreement across overlapping subsamples, ARI | .97920 | .94734 |
| Agreement after reordering, ARI | 1.00000 | 1.00000 |
| Silhouette of a new tree on the validation bookings | .23361 | .30268 |
| Agreement of new tree with fixed-group assignments, ARI | .27249 | .78121 |
| Silhouette after fitting all 6,000 sampled bookings | .33068 | .29709 |
| Davies–Bouldin on all 6,000 sampled bookings | 1.82055 | 1.21120 |

![Paired folds and stability](outputs/agglomerative/comparison.png)

**Why did tuning pick seven when two scored higher on validation?** GridSearchCV chose the number of groups using only the inner folds. In the final five-fold search, two groups averaged .27105 with scores from .16782 to .35548. Seven averaged .31462 with scores from .29703 to .32746. The separate outer comparisons favored two on the fixed-group silhouette in all three rounds. Their results were never used to change the chosen parameters. Compared with the default, tuning lost .02179 silhouette points on this measure.

**Overfitting.** With two groups the gaps were +.00028, −.01905 and +.00902. With seven they were −.02068, −.00515 and −.01520. The largest signed gap for seven was −.00515, so there was no positive drop in those folds. A negative gap means held-out assignments separated better by this measure. This is limited evidence about generalization, not a percentage of overfitting or proof that it is absent. Training labels come from the hierarchy while validation labels use a fixed-tree assignment rule. The three outer folds use the same historical dataset and are not a future-season test.

**Stability.** With the chosen settings fixed, five fits used 80% of the distinct feature profiles each. We computed the adjusted Rand index for all ten pairs on shared rows, using actual cluster labels and allowing for arbitrary ID numbering. An ARI of one means identical partitions. Two additional full fits shuffled the records with seeds 43 and 44. Both models were stable under those changes. Building a completely new tree on each validation fold is harder. The default two-group split changed substantially on two of three folds, while the seven-group partition was more reproducible on this check.

## From the lectures to the code

- **Lecture 10, PDF pages 5–6, 15, 18 and 19.** Begin with one cluster per booking. Merge the closest pair and repeat. Single linkage uses the smallest cross-cluster distance, complete uses the largest, and average uses the mean over cross-cluster pairs (UPGMA). Ward minimizes the increase in within-cluster squared error. All four use Euclidean geometry.
- **Tutorial 12, PDF pages 41–56.** The tutorial command repeats single and complete linkage for points A–E. Both yield {A,B} and {C,D,E} at height 3. The final merge heights are 4.243 and 7.433. The tutorial's 2.5 Max-Min threshold belongs to a separate sequential algorithm. The hotel dendrogram cuts are inferred from the fitted tree for the chosen cluster count.
- **Project description, pages 6–7.** The project calls for baseline and optimized results, internal metrics, interpretation, a two-dimensional view and a dendrogram for hierarchical clustering. It explicitly allows a justified subset for this algorithm. The grouped validation design, cluster-size checks, stability diagnostics and linkage-based validation assignment are project choices. The lecture and tutorial do not prescribe those settings.

### How validation works without a native prediction method

Agglomerative clustering produces a tree for its fitted sample. Scikit-learn does not define a native prediction function for this model. We therefore report two different questions.

1. **How well do the learned groups accommodate held-out bookings?** Fit the whole pipeline and hierarchy on the training fold. Transform a validation booking using that fitted pipeline. Treat it as a singleton and assign it independently to the group with the smallest lecture linkage cost. For Ward, a group of size n and mean m has cost n/(n+1) times the squared Euclidean distance from the booking to m. No group is updated. This diagnostic is the GridSearchCV scoring rule. It is an adaptation of the lecture formula, not a new cut of the tree.
2. **Would the same setting discover similar groups again?** Transform the validation bookings with the training pipeline, build a new hierarchy on those rows alone, then compare its labels with the first check. This separate diagnostic measures repeatability. Its scores do not enter selection.

## Sampling, tuning and leakage audit

H2 contains 79,330 bookings. A condensed pairwise distance array for all rows would consume about 25.2 GB before clustering overhead, compared with 144 MB for 6,000. The saved [row manifest](outputs/agglomerative/sample.csv) identifies the exact rows by zero-based H2 index. The loader verifies the original file checksum. The project can run without any GMM artifacts.

We sampled 6,000 bookings without replacement with seed 42 from the remaining 52,099 development records, after excluding 12,000 pilot rows from the 64,099-row development pool. The prior holdout was excluded. Repeated profiles represent bookings and are retained. The 4,892 distinct profiles across the 22 features are grouped so that identical profiles cannot occur on both sides of any split. The sample has 17.50% group bookings compared with 17.62% in H2.

**Sensitivity to sampling.** An initial check excluded every profile matching any pilot booking. That removed many legitimate repeated bookings and reduced the Groups segment to about 3.6%. It selected Ward with two clusters. We changed sampling because the booking mix was distorted. The primary comparison above preserves that mix much more closely. This is an exploratory comparison, and seven groups should not be treated as a universal optimum.

The default is scikit-learn's untuned Ward model with two clusters. Recording merge distances and building the full tree enable the dendrogram without changing the partition. Each of three outer rounds holds out 2,000 bookings. Inside the other 4,000 bookings, five-fold GroupKFold searches four linkages and counts 2–8. A separate five-fold search fits the final choice on the whole sample. The four searches make 560 candidate fits plus refits. Preprocessing is learned anew in every training fold.

The predeclared pilot size check requires every group to contain between 1% and 90% of bookings on both sides of every inner split. This prevents a very high silhouette from rewarding a nearly isolated outlier. Among eligible candidates the largest mean inner silhouette wins. All three nested searches and the final search selected Ward with seven groups. Six of the 28 settings passed the final screen. Ward with eight averaged .31797, but one group fell to .42% in an inner split. Complete with two averaged .65859, with a group as small as .083%. Missing validation groups are flagged, with their silhouette left blank in the CSV.

**Team pipeline.** We use the exact 22 fields, whitespace cleanup and exclusions of [the team's tuned GMM](src/Clustering/gmm_tuned.py), with the existing [make_preprocessor](src/PreProcessing.py). Numeric variables use median imputation and RobustScaler. Categorical variables use most-frequent imputation and one-hot encoding with a minimum frequency of ten, ignoring unseen categories. The dense output goes through StandardScaler and PCA with ten components and random state 42. Both models use this same sequence. Unlike a full-sample fit, a validation row contributes nothing to the imputation, scales, category frequencies or PCA basis. Scores are not directly comparable with another algorithm evaluated on other rows or another representation.

**Leakage audit.** This is a retrospective analysis of recorded bookings. Timing and length of stay describe demand patterns. Party composition and requested services describe needs. Room, meal and segment fields describe products and channels. Customer history and deposit fields describe booking behavior. No cancellation flag, ADR, final status, status date or assigned room is used. Changes to bookings and time on a waiting list may be known only later. They are retained for consistency with the team's retrospective representation. An at-booking analysis would need a separate feature audit. The [full field list](outputs/agglomerative/sample_info.json) accompanies the sample.

## Interpreting the seven segments

![Dendrogram and PCA comparison](outputs/agglomerative/dendrogram_pca.png)

The dashed cuts cross two and seven branches. The drawings collapse smaller branches into 30 terminal branches for readability. Ward heights use the library's linkage-distance scale. The first two components display 14.51% of standardized variation. All ten components enter clustering. The picture alone cannot establish separation.

The two-cluster fit puts 5,161 bookings in a group with a median lead of 86 days and 839 in a group with a median of 12 days. Seven clusters give more detail. The labels below summarize the final sample only.

| Group | Bookings | Median lead, days | Median nights | Characteristic |
|---|---:|---:|---:|---|
| 0 | 317 | 7 | 1 | 73% corporate, 36% repeat guests, median one adult |
| 1 | 1,870 | 62 | 3 | 96% online travel agency, mostly breakfast |
| 2 | 1,349 | 98 | 3 | 78% Transient-Party, mostly offline agency or tour operator |
| 3 | 522 | 17.5 | 2 | 95% direct bookings |
| 4 | 950 | 181.5 | 2 | All recorded as non-refundable, 62% Groups |
| 5 | 827 | 50 | 3 | 93% online travel agency, 84% self-catering |
| 6 | 165 | 64 | 3 | 88% include children or babies, 98% online travel agency, 70% room F |

The group IDs are arbitrary and specific to this fitted model. The descriptions summarize patterns after fitting. They are neither input labels nor rules that always determine membership. Lead time means days from booking to arrival. Among the online bookings, group 1 stands out for the BB meal plan, group 5 for the SC meal plan, and group 6 for children or babies. Group 2 and group 4 both include bookings through intermediaries. The key difference is the deposit type. In group 2, 98% have no deposit. In group 4, every booking is recorded as Non Refund.

## Follow a real booking through the tree

1. Start with zero-based H2 source rows 44747 and 23969. Both are February bookings for two adults staying five nights, with Online TA, BB, reserved room D, no deposit and one special request. One was booked five days ahead and the other 30. They also differ in arrival day and week.
2. The team pipeline turns 22 source fields into 54 numeric columns on this sample, then 10 PCA coordinates. Those ten retain 43.01% of standardized variation. All distances below use those ten dimensions. The two-dimensional plot only visualizes the result.
3. Begin with 6,000 individual clusters. The first 1,108 merges have effectively zero height because profile repetitions are present. At each step Ward takes the merge that increases the total within-group squared error least. For groups A and B multiply the squared distance between their means by nA × nB / (nA + nB). This accounts for group size as well as distance.
4. At merge 1,285 the two example rows meet. Their Euclidean distance is .100853. Each contains one booking, so their added squared error is .5 × .100853², about .005086. The new mean is the average of their two vectors. At merge 1,608 this pair joins row 7225. When branches have unequal sizes, the combined mean weights each branch by its booking count.
5. This branch grows from 3 to 4, 5, 6, 10, 21, 31, 34, 62, 79, 82, 124, 360 and 721 bookings. Merge 5,992 adds another 1,149, giving 1,870 bookings in group 1. Other branches merge in between. The full hierarchy contains 5,999 merges. The selected cut retains the first 5,993 because 6,000 − 5,993 = 7.
6. The last included height is 109.079 and the next is 116.351. The dendrogram shows the midpoint 112.715. Choosing seven fixes the cut. No Max-Min threshold is needed. Cluster IDs just identify the branches.
7. The trace command rebuilds the fitted tree from the sample, verifies all original assignments, then follows the requested booking. The Ward height in the output equals the square root of twice the increase in squared error. Only merges touching the example branch are printed.

## Optional reassignment experiment

**Ward 7 remains the tuned model.** This is a separate adaptation of Lecture 09, PDF page 25. The lecture describes simultaneous reassignment in its sequential clustering section. Here we apply that idea once after the Ward cut. Reassigned groups can cross branches of the original dendrogram.

Freeze the seven training means, assign every training point to its closest original mean, then compute updated group means and counts for the validation rule. There is no second reassignment. The seven means, group sizes and original training labels are learned without validation rows. The original search is unchanged. The additional comparison reuses the three original outer folds, so it is exploratory.

| Measure | Ward 7 | Ward 7 with one pass |
|---|---:|---:|
| Mean training silhouette | .29619 | .31021 |
| Mean validation silhouette | .30987 | .31157 |
| Mean validation Davies–Bouldin, lower is better | 1.14808 | 1.14253 |
| Stability on shared bookings, mean subsample ARI | .94734 | .98445 |
| Mean training minus validation silhouette | −.01368 | −.00136 |
| Mean gap using Ward assignment on both sides | +.00033 | −.00033 |
| Full 6,000-booking silhouette | .29709 | .31006 |

Validation silhouette improved on all three folds, by .00148, .00318 and .00045. The mean improvement was small at .00170. Stability improved by .03711. The largest positive ordinary gap after refinement was .00194. These checks show little evidence of systematic overfitting and cannot establish performance on future seasons. Matrix multiplication warnings on this machine prompted direct checks of the PCA projections and Davies–Bouldin calculations.

**Example of a move.** H2 row 57682 is an Online TA booking with BB, no deposit and customer type Transient-Party. Ward placed it in group 2. The distances to the original means for groups 0 through 6 were 8.426, 3.897, 4.076, 7.501, 6.802, 6.072 and 8.035. Group 1 was nearest. The single pass moved it there. In total 321 bookings changed groups (5.35%), including 165 from group 2 to group 1. The main Ward assignments stay intact.

[Optional comparison](outputs/agglomerative/refinement/summary.csv) · [Folds](outputs/agglomerative/refinement/outer_scores.csv) · [Assignments and distances](outputs/agglomerative/refinement/assignments.csv) · [Expanded profiles](outputs/agglomerative/refinement/profiles.csv) · [Stability](outputs/agglomerative/refinement/stability.csv)

## Running from the repository root

The contribution ZIP overlays the team repository. Use its existing data and requirements. Python 3.12, scikit-learn 1.7.2 and SciPy 1.18.1 were used. SciPy and threadpoolctl are installed with scikit-learn. The saved results, profile table and booking lookup work without model files.

```bash
python -m pip install -r requirements.txt
python -m src.Clustering.agglomerative results
python -m src.Clustering.agglomerative tutorial
python -m src.Clustering.agglomerative profiles
python -m src.Clustering.agglomerative booking --row 6656
python -m src.Clustering.agglomerative trace --row 44747
python -m src.Clustering.agglomerative trace --row 57682
python -m src.Clustering.agglomerative refine
python -m src.Clustering.agglomerative grid
python -m src.Clustering.agglomerative train
python -m unittest discover -s tests -p test_agglomerative.py -v
```

Run refine separately to reproduce the optional comparison after training. It writes only to outputs/agglomerative/refinement. The train command runs GridSearchCV, the paired evaluation, refits and plots. Use evaluate to regenerate from recorded choices. Fitted pipelines remain local in artifacts/agglomerative. The optional AGG_JOBS environment variable controls workers and defaults to three. Set it to one on a smaller machine.

The local numerical library emitted matrix multiplication warnings during PCA. Each fitted projection and its leading variances were independently checked against direct summation and covariance eigenvalues. Inner validation projections were also checked. Direct silhouette calculations and tree cuts matched the recorded final results. The tests include a direct comparison to the team preprocessing sequence.

[All candidates](outputs/agglomerative/final_grid.csv) · [Outer comparison](outputs/agglomerative/outer_scores.csv) · [Stability](outputs/agglomerative/stability.csv) · [Profiles](outputs/agglomerative/profiles.csv) · [Assignments](outputs/agglomerative/assignments.csv)
