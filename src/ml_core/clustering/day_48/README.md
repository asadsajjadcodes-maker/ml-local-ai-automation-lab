# Day 48: Evaluate Clustering

## Quest

Clustering is usually unsupervised: there may be no correct label to compare against. How can we tell whether a grouping is useful? Today we will combine a numeric score with a plot and an understanding of the shapes each algorithm can find.

## 1. The three ideas

### K-Means inertia

Inertia is the sum of squared distances from each point to its assigned K-Means centroid. Lower means tighter groups around their centers. But inertia always stays the same or decreases when you add more clusters, so it cannot choose the best number of clusters on its own. It also favors compact, roughly round groups.

### Silhouette score

For one sample, let **a** be its average distance to points in its own cluster, and **b** the smallest average distance to another cluster. Its silhouette is:

```text
s = (b - a) / max(a, b)     range: -1 to +1
```

```text
       close to own group           far from other groups
                 a                              b
       ●──●──●──●  |──────────────|  ○──○──○
                   sample ●

  s near +1  well separated       s near 0  boundary/overlap
  s below 0  may fit another cluster better
```

The overall silhouette is the mean across samples. It rewards groups that are internally close and separated from one another. It works best when distance is meaningful and clusters are reasonably compact. A high value is evidence, not proof, that the groups are useful.

### DBSCAN noise and coverage

DBSCAN assigns `-1` to noise instead of forcing every point into a group. The lesson reports **coverage** (the fraction assigned to a cluster) alongside silhouette. It calculates silhouette on assigned points only. This can make DBSCAN look better by hiding difficult points, so never compare that score without also checking coverage and the plot.

## 2. Visual: same score, different shapes

Run the script to create this chart and print its measurements. K-Means is designed around centroid distance; DBSCAN can follow dense curved regions. Notice an important limitation: silhouette can prefer K-Means' compact split of the moons even though that split cuts across the curved shapes. The metric rewards compact, separated groups, so use it with the plot and knowledge of the data rather than treating it as a universal winner selector.

![K-Means and DBSCAN compared on blobs and curved moons](cluster_evaluation.png)

The diagram below shows the decision loop we want to practice:

```text
       Data + distance choice
                 │
        ┌────────┴────────┐
        ▼                 ▼
   K-Means             DBSCAN
  centroid groups    dense regions + noise
        └────────┬────────┘
                 ▼
   Plot + silhouette + coverage
                 │
                 ▼
       Does it fit the use case?
```

## 3. Run the code

From the repository root:

```bash
python src/ml_core/clustering/day_48/cluster_evaluation.py
```

It creates deterministic blob-shaped and moon-shaped datasets, scales their features, fits K-Means and DBSCAN, reports silhouette and coverage, and saves `cluster_evaluation.png` next to the script. Inspect the chart before deciding which result is better; there is no single winner across both shapes.

### Important limitation

This demo's cluster labels are used only to color the chart. The script intentionally does not use the datasets' generated labels to score the models. If trusted reference labels are available, external measures such as adjusted Rand index can be useful; they answer a different question from silhouette.

## 4. Check understanding

Choose one answer for each question. Answers are at the bottom; try first without scrolling.

1. What does a silhouette near `+1` usually indicate?
   - A. The sample is close to its own cluster and separated from other clusters.
   - B. The model has exactly one cluster.
   - C. Every point was labeled as noise.

2. Why can't K-Means inertia alone choose the best `k`?
   - A. It is only defined for DBSCAN.
   - B. It tends to decrease as more clusters are added.
   - C. It measures the number of noise points.

3. What extra value should accompany DBSCAN silhouette when noise is excluded?
   - A. Coverage: the fraction of points assigned to a cluster.
   - B. The training accuracy.
   - C. The number of input columns.

4. Which method is more naturally suited to two curved, dense moon shapes?
   - A. K-Means, because each cluster must be a centroid neighborhood.
   - B. DBSCAN, because it can join dense neighborhoods without round boundaries.
   - C. Neither can ever represent curved shapes.

### Answers

1. A — high positive values indicate a point is closer to its own group than to neighboring groups.
2. B — adding clusters can keep shrinking within-cluster distances, even when extra groups are not useful.
3. A — a high score on a small selected subset may hide lots of unassigned points.
4. B — density connectivity can follow non-convex curved shapes.

## 5. Test it

Run the checks from the repository root:

```bash
python -m unittest discover -s src/ml_core/clustering/day_48 -p "test_*.py" -v
```

## Boss battle

Change DBSCAN's `eps` for the moons dataset. Record the cluster count, noise count, silhouette, and coverage for three settings. Pick a setting based on the plot and the task you imagine, not the highest silhouette alone.
