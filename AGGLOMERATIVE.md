# City Hotel booking segments

**GridSearchCV chose ten Ward groups with one reassignment.** Validation silhouette increased from 0.3099 for the previous seven groups to 0.3346. Subsample agreement increased from 0.9473 to 0.9773. All three outer searches and the full-sample search selected ten groups. The resulting partition includes a small segment of 43 bookings, 42 of them from repeat guests.

## Paired results

| Ward configuration | Train silhouette | Validation silhouette | Train minus validation | Validation DBI | Subsample ARI | Full-sample silhouette |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Default, 2 groups | .32841 | .33166 | −.00325 | 1.78703 | .97920 | .33068 |
| Previous, 7 groups | .29619 | .30987 | −.01368 | 1.14808 | .94734 | .29709 |
| 7 groups with one pass | .31021 | .31157 | −.00136 | 1.14253 | .98445 | .31006 |
| Selected cut, 10 groups before the pass | .31083 | .33073 | −.01990 | 1.09060 | .93627 | .30823 |
| **10 groups with one pass** | **.32951** | **.33457** | **−.00506** | **1.08218** | **.97732** | **.32860** |

Silhouette measures separation and compactness. Higher is better. Lower Davies–Bouldin index (DBI) indicates better separation relative to within-group scatter. The adjusted Rand index (ARI) compares memberships independently of group numbering. Refined Ward 7 has the highest subsample ARI here. Refined Ward 10 has the highest validation silhouette and lowest validation DBI. Its advantage in silhouette over the two-group baseline is small. The ten profiles distinguish different booking patterns that the two-way split combines.

[Scores by fold](outputs/agglomerative/outer_scores.csv) · [Summary](outputs/agglomerative/summary.csv) · [Stability checks](outputs/agglomerative/stability.csv) · [Before and after reassignment](outputs/agglomerative/refinement/summary.csv)

![Paired validation and stability](outputs/agglomerative/comparison.png)

## Model selection and course material

1. Fit the team's preprocessing pipeline on training rows only. Ward's algorithm starts with one booking per leaf and merges the two groups with the smallest increase in within-group squared error. This uses Euclidean geometry as in Lecture 10, page 19.
2. Cut the hierarchy at each candidate group count. Tutorial 12, pages 41–56 demonstrate how to read a cut using single and complete linkage. The tutorial command reproduces the five-point example. The distance threshold of 2.5 in the Max-Min example applies to a different algorithm.
3. Apply the simultaneous reassignment in Lecture 9, page 25 after the Ward cut. Freeze the original group means, assign every training booking to its nearest mean once and recompute representatives. The estimator keeps the cut in `cut_labels_` and the final partition in `labels_`. The pass is inside every fitted candidate, including the full refit.
4. Score held-out bookings independently. A fitted hierarchy has no native prediction rule. For a validation point x, use the group's refined training size n and mean m to minimize the Ward increase n/(n+1) × ‖x − m‖². Validation bookings never update groups. Compute silhouette using the held-out coordinates and assigned labels.
5. Use the highest five-fold mean silhouette to choose the group count. Ward is fixed for its minimum-variance criterion. An exploratory search over 2–8 reached the upper boundary, so the final search tests each integer from 2 through 15. No group-size filter, penalty, outcome or stability weight enters selection. The mean peaks at 0.33909 for ten groups. It falls to 0.32774 at eleven. A separate exploratory search allowing four linkages over 2–8 favored single linkage with 5,980 bookings in one group and just 20 in the other. The ten-group result is the winner within Ward.

![Ward count selection](outputs/agglomerative/selection.png)

[Final grid](outputs/agglomerative/final_grid.csv) · [Outer and final choices](outputs/agglomerative/choices.json) · [Exact fold assignments](outputs/agglomerative/folds.csv)

## How reliable are the segments?

Three outer GroupKFold splits each reserve 2,000 bookings. Five inner folds select the count on the other 4,000. A fourth search uses all 6,000 for the final fit. This gives 280 candidate fits plus four refits. The previous Ward 7, refined Ward 7 and unrefined selected cut are comparisons only. Processing, PCA and the pass are learned independently within each fit.

Validation silhouette was 0.33518, 0.34035 and 0.32817. The mean training advantage was −0.00506, measured in silhouette units. Training scored lower in all three splits. These results give little evidence of a training advantage on these folds. They are exploratory because earlier analyses used the same sample. They cannot guarantee performance on future data.

For stability, five fits each used 80% of distinct profiles with seed 531. ARI over the ten pairs of overlapping bookings ranged from 0.9674 to 0.9829. Two row shuffles gave 1.0000. Separately, fitting fresh Ward trees and reassigning once on validation rows gave mean ARI 0.9745 against the frozen-group assignments. The smallest group warrants caution because a high overall ARI can mask changes in a small segment.

## Sampling and leakage audit

An all-pairs condensed array for all 79,330 H2 bookings would require about 25.2 GB, compared with 144 MB for 6,000 rows. The fixed [sample](outputs/agglomerative/sample.csv) was drawn without replacement with seed 42 from 52,099 development bookings after excluding 12,000 pilot rows. The prior holdout was excluded. Group bookings account for 17.50% of the sample and 17.62% of H2. Identical profiles stay in the same fold. The sample contains 4,892 distinct profiles. The loader verifies the source checksum.

The [22 input fields](outputs/agglomerative/sample_info.json) and whitespace cleanup follow the team's GMM. Dates and lead time capture timing, stay lengths and party sizes describe demand, and meal, room, requests and parking describe service needs. Channel, market, customer type, deposit and prior history describe booking behavior. Booking changes and waiting time are retrospective. They may be unavailable at confirmation, so these segments are descriptive.

The workflow excludes IsCanceled, ReservationStatus, ReservationStatusDate, AssignedRoomType and ADR. It also omits arrival year and high-cardinality country, agent and company fields. The shared preprocessor uses medians, RobustScaler, categorical modes and one-hot encoding with a minimum frequency of ten. StandardScaler then gives comparable scales to encoded features. Ten PCA components retain 43.01% of standardized variation. The first two explain 14.51% and are used for display. The ten PCA dimensions and ten clusters are different quantities.

## Final profiles

| Group | Bookings | Share | Distinguishing pattern |
| --- | ---: | ---: | --- |
| 0 | 1,272 | 21.2% | Online stays, 97% reserve room A and nearly all include breakfast. |
| 1 | 943 | 15.7% | Median lead time of 181 days, nearly all non-refundable. |
| 2 | 961 | 16.0% | 83% Transient-Party, often through offline agencies. |
| 3 | 509 | 8.5% | 95% book directly, with median lead time of 17 days. |
| 4 | 252 | 4.2% | 80% corporate, with a median stay of one night. |
| 5 | 750 | 12.5% | 97% online travel agencies and 93% self-catering. |
| 6 | 178 | 3.0% | 90% include children or babies, 72% reserve room F. |
| 7 | 43 | 0.7% | 42 repeat guests and a median of 14 previous kept bookings. |
| 8 | 805 | 13.4% | 91% use online agencies and 92% reserve room D. |
| 9 | 287 | 4.8% | 96% half board, median lead time of 184 days. |

The [profiles](outputs/agglomerative/profiles.csv) and [assignments](outputs/agglomerative/assignments.csv) use the **Tuned** column or row for the final membership. Numbers identify groups within each fit. The left panels below show the tree before reassignment, truncated to 30 terminal branches. The tuned scatter uses final memberships.

![Dendrogram and PCA views](outputs/agglomerative/dendrogram_pca.png)

## Follow one real booking

H2 row 57682 uses the zero-based CSV index. After 5,990 merges the Ward cut at height 77.755 places this booking in group 2. Its ten-dimensional distance to the original mean of group 2 is 4.061. The closest mean belongs to group 8 at 3.654. The booking joins group 8 in the single reassignment. Overall, 338 of 6,000 bookings changed groups. The [distance audit](outputs/agglomerative/refinement/assignments.csv) records both memberships.

## Reproduce from the repository root

```bash
python -m pip install -r requirements.txt
python -m src.Clustering.agglomerative train
python -m src.Clustering.agglomerative grid
python -m src.Clustering.agglomerative results
python -m src.Clustering.agglomerative profiles
python -m src.Clustering.agglomerative trace --row 57682
python -m src.Clustering.agglomerative tutorial
python -m unittest discover -s tests -p 'test_agglomerative.py' -v
```

Training generates all comparisons and figures. The optional `AGG_JOBS` environment variable sets parallel workers and defaults to three. The `evaluate` action rebuilds from saved choices. The `refine` action repeats the paired evaluation from those choices, with a single pass per refined fit. The Mac runtime reported matrix multiplication warnings. Independent coordinate and eigenvalue checks passed. See [diagnostics](outputs/agglomerative/diagnostics.json).

The deployable local pipeline is `artifacts/agglomerative/tuned.joblib`. Keep trained files out of the submission ZIP. The [GUI](GUI.md) reads the committed summaries, profiles and figures for inspection.
