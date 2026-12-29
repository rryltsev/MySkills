---
name: asap-structure-maps
description: Map atomistic dataset coverage with ASAP/asaplib, periodic SOAP descriptors, PCA and UMAP. Use for comparisons of alloy configurations, sources, domains and frozen MLIP splits.
---

# ASAP structure maps

Use ASAP (Automatic Selection And Prediction) to build a common structural space. Each frame gets one row. For a question about rare atomic sites, compute a separate atom-resolved map and retain the frame ID and atom index for each point.

## Prepare the frame table

Join EXTXYZ geometry to its manifest by a stable frame ID. Verify one-to-one correspondence, species counts, cell, periodic flags and coordinate units. Retain composition fractions, source, domain, frozen split, parent group, trajectory step and available label masks. Distinct frames along one relaxation can describe a single independent parent. Report both counts where possible.

## Compute SOAP

Use the same ordered species list and descriptor settings across all frames. For periodic solids and liquids preserve the cell and periodic boundaries. Record cutoff in Å, Gaussian width, radial and angular basis sizes, species cross terms, aggregation and normalization. Averaging atom descriptors provides a size-intensive frame descriptor. Averages can conceal rare motifs. Investigate components or local environments if rare environments matter.

Inspect the installed ASAP and DScribe versions before a long run. Test two different cells and confirm finite descriptors of identical width. ASAP 0.0.2 constructs DScribe SOAP using the older constructor names `rcut`, `nmax`, `lmax` and `crossover`. Use a compatible environment or compute SOAP with the installed DScribe API and pass the resulting matrix to the actual ASAP reducers. Record which component computed each step. Cache descriptors with frame IDs, input hashes and a parameter fingerprint. [ASAP descriptor reference](https://bingqingcheng.github.io/gen_desc.html)

## Build and check the maps

For descriptive maps of a fixed corpus, a joint fit is appropriate. For evaluation of a held-out geometry against a training reference, fit preprocessing and reducers on training data, then transform the held-out frames. Explicitly state the fitting population. Assign colors and markers after fitting. Side-by-side domain, composition, source and split panels can reuse the same coordinates and limits.

Look up the installed reduction interface. For example, ASAP 0.0.2 accepts a UMAP specification through `asaplib.reducedim.Dimension_Reducers`:

```python
from asaplib.reducedim import Dimension_Reducers

neighbors = min(15, len(train_matrix) - 1)  # for a population of at least four structures
umap = Dimension_Reducers({
    "map": {"type": "UMAP", "parameter": {
        "n_components": 2, "n_neighbors": neighbors, "min_dist": 0.1,
        "metric": "euclidean", "random_state": 42,
    }}
})
xy_train = umap.fit_transform(train_matrix)
xy_other = umap.transform(other_matrix)
```

Use identical feature preprocessing for both maps when comparing their geometry. Record the scaling convention and PCA explained variance on the fitted matrix. ASAP 0.0.2's native PCA whitens projected axes. Compute explained fractions from eigenvalues of the fitted covariance or squared singular values of the centered fitting matrix. Its `scalecenter=False` transform expects the caller to supply already centered data for centered scores. Its legacy SciPy `eigh(eigvals=...)` call requires a compatible SciPy version. Inspect the installed implementation before choosing a compatibility route. [ASAP map reference](https://bingqingcheng.github.io/map.html)

Save a coordinate table keyed by frame ID, readable figures, versions, input/feature hashes, fit population and UMAP seed, distance metric, neighbor count and minimum distance. Verify the number of plotted rows and finite coordinates. If a gap affects data acquisition, verify it with distances in the original descriptor space to training frames from other parent groups. UMAP island areas and inter-island distances depend on the embedding. Use independent holdout errors and target property tests to assess fine-tune adequacy.
