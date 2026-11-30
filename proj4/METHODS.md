# Methodological guidance

Use only sections relevant to the objective and executable registry contracts; registry constraints take precedence.

## analysis-planning

---
name: analysis-planning
description: Analysis planning guidance.
---

Select only necessary registered tools. Use ordered steps with explicit dependencies and input artifacts. Explain rejected alternatives. Do not require a fixed number of candidates.


## analysis-reflection

---
name: analysis-reflection
description: Analysis reflection guidance.
---

Use validation evidence or execution failures to propose bounded revisions. Never tune on held-out test data. Retain unsuccessful results and allow stopping.


## challenge-identification

---
name: challenge-identification
description: Challenge identification guidance.
---

Link each challenge to measured profile evidence; distinguish possible risks from confirmed problems. Unknown batch metadata is not proof of no batch effects.


## contrastive-learning

---
name: contrastive-learning
description: Method guidance for contrastive learning; use when relevant to the objective.
---

Use the registry and current AGENTS.md for execution, filenames, splits and selection. The following inherited methodological guidance is subordinate to those rules; ignore old dataset-specific commands and fixed candidate counts.


# Contrastive Learning

## Instructions

Use paired symmetric InfoNCE across two learned encoders, with aligned rows as positives and other batch rows as negatives. Explain temperature, possible false negatives, and why retrieval-based selection can favor contrastive training. Training is performed by host `analysis/multimodal/train_representation.py`; representation quality is assessed by `analysis/multimodal/evaluate_representation.py`, and paired retrieval by `analysis/multimodal/evaluate_retrieval.py`. Never confuse frozen raw feature extractors with trained projection encoders.


## data-inspection

---
name: data-inspection
description: Data inspection guidance.
---

Use the standardized dataset profile. Distinguish measured facts from unknowns. Check pairing, labels, missingness, sparsity and split overlap. Do not infer biological labels.


## diffusion-analysis

---
name: diffusion-analysis
description: Method guidance for diffusion analysis; use when relevant to the objective.
---

Use the registry and current AGENTS.md for execution, filenames, splits and selection. The following inherited methodological guidance is subordinate to those rules; ignore old dataset-specific commands and fixed candidate counts.

# Diffusion Analysis

## Method

Use `analysis/train_diffusion.py`. Dataset modality is detected automatically.

- `image`: convolutional noise-prediction network.
- `scrna`: time-conditioned MLP on transformed expression, followed by approximate count conversion.

Choose compatible preprocessing, diffusion steps, epochs, and network size based on the objective, dataset characteristics, generation quality, and compute cost.

## Outputs

Save the model checkpoint, `training_history.csv`, `training_config.json`, and synthetic samples in the shared format.

## Evaluation

Run `analysis/evaluate_generation.py`. Assess quality and diversity, including image texture or gene-count sparsity. Short runs validate the pipeline but do not establish model quality.



## downstream-evaluation

---
name: downstream-evaluation
description: Method guidance for downstream evaluation; use when relevant to the objective.
---

Use the registry and current AGENTS.md for execution, filenames, splits and selection. The following inherited methodological guidance is subordinate to those rules; ignore old dataset-specific commands and fixed candidate counts.


# Downstream Evaluation

## Purpose

Assess whether trained multimodal representations support paired cross-modal retrieval. Run this stage **after** `analysis/multimodal/evaluate_representation.py` has generated embeddings. Do not train or modify model weights in this stage.

## Instructions

1. Use `analysis/multimodal/evaluate_retrieval.py` to load the embeddings produced by `analysis/multimodal/evaluate_representation.py` for the requested split. Preserve pairing and row alignment between modalities.
2. Compute retrieval in **both directions** (modality 1 → modality 2 and modality 2 → modality 1). Treat the matching row as the correct target; do not use class labels as substitutes for pair identity.
3. Report Recall@1, Recall@5, Recall@10, Recall@20, Recall@50, Recall@100, mean reciprocal rank (MRR), and median rank, for each direction and their bidirectional summary where supported. Compare with random-retrieval baselines based on the number of candidates.
4. Save downstream results in `downstream_quality_metrics.json`. Keep the combined `evaluation_metrics.json` compatible with `run_agent.py` and its report generation. Preserve `expanded_retrieval/paired_cell_ranks.csv` for per-pair ranks where applicable.
5. For **candidate selection**, use only mean bidirectional Recall@5 on the validation split. Evaluate all three candidates using the same validation split, then select the best checkpoint without retraining it.
6. Evaluate the selected checkpoint on the untouched test split **once, after selection**. Never use test metrics to choose architectures, preprocessing settings, or hyperparameters.
7. Explain downstream metrics separately from representation-quality metrics. Retrieval performance measures usefulness for paired matching; it is not, by itself, proof of clinical or biological validity.

## Workflow boundaries

- `analysis/multimodal/train_representation.py`: learns model parameters.
- `analysis/multimodal/evaluate_representation.py`: produces embeddings and `embedding_quality_metrics.json` without updating weights.
- `analysis/multimodal/evaluate_retrieval.py`: consumes embeddings and produces retrieval metrics without updating weights.
- `run_agent.py`: orchestrates stages and model selection; Codex planning/reporting should not execute training or evaluation inside its sandbox.

Do not add KMeans, silhouette, or other clustering-based metrics unless explicitly requested.


## embedding-evaluation

---
name: embedding-evaluation
description: Method guidance for embedding evaluation; use when relevant to the objective.
---

Use the registry and current AGENTS.md for execution, filenames, splits and selection. The following inherited methodological guidance is subordinate to those rules; ignore old dataset-specific commands and fixed candidate counts.
# Embedding Evaluation Skill

## Purpose

Use this skill after running one or more dimension-reduction methods.

Evaluate the resulting embeddings quantitatively and qualitatively to determine how well they represent the structure of the original data and to identify important limitations or sensitivity.

## Procedure

1. Identify the dimension-reduction methods that were run.

2. Run:

   ```bash
   python3 analysis/evaluate_embeddings.py \
     --data-dir <DATA_DIR> \
     --output-dir <OUTPUT_DIR>
   ```

3. Inspect:

   `<OUTPUT_DIR>/embedding_evaluation.json`

4. Inspect the metrics and plots produced by each selected dimension-reduction method.

5. Compare the results in the context of the analysis objective and the properties of each method.

6. If an important result appears sensitive to a method choice or hyperparameter, consider a limited follow-up analysis.

## Evaluation Options

### Quantitative Evaluation

Use trustworthiness as a common neighborhood-preservation metric across the selected methods.

Higher trustworthiness indicates that local neighborhoods in the embedding more closely agree with neighborhoods in the corresponding preprocessed feature space.

For methods that support out-of-sample transformation, consider both training and evaluation trustworthiness.

Also consider available method-specific metrics:

- PCA: explained variance;
- MDS: stress;
- Isomap: reconstruction error;
- LLE: reconstruction error;
- t-SNE: KL divergence.

Interpret method-specific metrics according to the method that produced them rather than comparing their numerical values directly across methods.

### Qualitative Evaluation

Inspect the generated two-dimensional plots for meaningful structure, overlap, separation, unusual observations, or other patterns relevant to the analysis objective.

When evaluation embeddings are available, compare their general structure with the training embedding.

If labels are available, they may be used for post-hoc visualization and interpretation but should not determine which unsupervised embedding is preferred solely because it produces visually cleaner label separation.

Do not infer clusters, populations, trajectories, or other scientific conclusions from visual separation alone.

## Interpretation

Do not select a preferred representation from a single metric alone.

Consider quantitative metrics, visual structure, the objective of the analysis, method assumptions, and important limitations together.

Training performance alone does not demonstrate that an embedding generalizes to new observations when evaluation results are available.

Differences between methods should be interpreted in terms of what each method is designed to preserve.

## Reporting

Report the most relevant quantitative and qualitative findings.

Explain what the evaluation supports, note important limitations, and describe any follow-up or sensitivity analysis performed.

## flow-analysis

---
name: flow-analysis
description: Method guidance for flow analysis; use when relevant to the objective.
---

Use the registry and current AGENTS.md for execution, filenames, splits and selection. The following inherited methodological guidance is subordinate to those rules; ignore old dataset-specific commands and fixed candidate counts.

# Flow Analysis

## Method

Use `analysis/train_flow.py`. Dataset modality is detected automatically.

The script applies selected preprocessing, fits PCA on training data, standardizes PCA coordinates, and trains a RealNVP flow. Synthetic samples are reconstructed into image pixels or approximate integer gene counts.

Choose compatible preprocessing, PCA dimension, coupling layers, and training settings based on the dataset, objective, and compute budget.

## Outputs

Save `flow_model.pt`, `training_history.csv`, `training_config.json`, and synthetic samples in the shared format.

## Evaluation

Run `analysis/evaluate_generation.py`. Report PCA explained variance and sample-quality diagnostics. Flow likelihood applies to PCA coordinates, not directly to original pixels or counts; count conversion is heuristic.



## gan-analysis

---
name: gan-analysis
description: Method guidance for gan analysis; use when relevant to the objective.
---

Use the registry and current AGENTS.md for execution, filenames, splits and selection. The following inherited methodological guidance is subordinate to those rules; ignore old dataset-specific commands and fixed candidate counts.

# GAN Analysis

## Method

Use `analysis/train_gan.py`. Dataset modality is detected automatically.

- `image`: convolutional GAN.
- `scrna`: fully connected GAN on transformed expression, with approximate conversion to counts.

Choose compatible preprocessing and training settings based on dataset characteristics, objective, and stability. Pass the selected method using `--preprocessing`.

Monitor generator and discriminator losses, but do not use them as the sole quality measure.

## Outputs

Save `gan_model.pt`, `training_history.csv`, `training_config.json`, and synthetic samples in the shared format.

## Evaluation

Run `analysis/evaluate_generation.py`. Check diversity, mode collapse, image realism, and scRNA-seq sparsity and gene-detection patterns as appropriate.



## generative-evaluation

---
name: generative-evaluation
description: Method guidance for generative evaluation; use when relevant to the objective.
---

Use the registry and current AGENTS.md for execution, filenames, splits and selection. The following inherited methodological guidance is subordinate to those rules; ignore old dataset-specific commands and fixed candidate counts.

# Generative Evaluation

## Method

Use `analysis/evaluate_generation.py` for each trained model:

```bash
.venv/bin/python3 analysis/evaluate_generation.py \
  --data-dir <DATA_DIR> \
  --model-dir <MODEL_DIR> \
  --output-dir <OUTPUT_DIR>
```

Dataset modality is detected automatically. Inspect `evaluation_metrics.json` and generated samples.

## Interpretation

- Images: compare color statistics, spatial variation, diversity, and nearest-neighbor distances; inspect image grids.
- scRNA-seq: compare library sizes, sparsity, detected genes, expression differences, and sample distances.

Interpret metrics relative to real-data baselines and the user objective. Identify possible mode collapse, memorization, unrealistic samples, or distorted count distributions.

Use held-out data only for evaluation. Nearest-neighbor distances are not privacy guarantees; summary statistics alone do not establish biological realism or downstream utility.

If the objective requires evaluation that existing tools cannot perform, explicitly report the limitation rather than claiming success.

## Recommendation

Recommend `RETAIN_MODEL`, `IMPROVE_MODEL`, `TRY_ALTERNATIVE`, or `DO_NOT_USE_SYNTHETIC_DATA`, with reasons grounded in the objective and observed results.

Explain appropriate downstream uses and any restrictions.


## isomap-analysis

---
name: isomap-analysis
description: Method guidance for isomap analysis; use when relevant to the objective.
---

Use the registry and current AGENTS.md for execution, filenames, splits and selection. The following inherited methodological guidance is subordinate to those rules; ignore old dataset-specific commands and fixed candidate counts.
# Isomap Analysis Skill

## Purpose

Use this skill when Isomap is appropriate for representing nonlinear structure that may lie on a lower-dimensional manifold.

Isomap preserves approximate geodesic distances by constructing a neighborhood graph and measuring distances along that graph.

## When to Consider Isomap

Consider Isomap when:

- nonlinear manifold structure is plausible;
- distances along the underlying manifold are meaningful;
- preserving approximate geodesic distances is relevant to the analysis objective.

Isomap may be less appropriate when the neighborhood graph does not provide a reliable approximation of manifold distances or computational cost is too high.

Compared with other neighborhood methods, prefer Isomap when preserving global manifold geometry through geodesic distances is important.

## Procedure

1. Review the dataset inspection and selected preprocessing strategy.

2. Select an appropriate neighborhood size and distance metric.

3. Run:

   ```bash
   python3 analysis/run_isomap.py \
     --data-dir <DATA_DIR> \
     --output-dir <OUTPUT_DIR> \
     --preprocessing <strategy> \
     --n-neighbors <n_neighbors> \
     --metric <metric>
   ```

4. Inspect:

   - `isomap_metrics.json`
   - `isomap_train.csv`
   - `isomap_eval.csv`
   - `isomap_train_2d.png`
   - `isomap_eval_2d.png`

5. Use the Isomap results together with embedding evaluation and visualization to determine whether the representation is useful.

## Hyperparameters

`n_neighbors` controls the neighborhood graph used to approximate the manifold.

Smaller values emphasize more local relationships but may produce a poorly connected or unstable graph. Larger values create a more connected graph but may make the representation less sensitive to local manifold structure.

`metric` determines how distances between observations are calculated when constructing neighborhoods.

Choose hyperparameters based on the data characteristics and analysis objective rather than assuming the defaults are optimal.

If the result appears sensitive to the neighborhood size, consider a limited sensitivity analysis using another reasonable value.

## Isomap Output

The implementation fits Isomap using the training data and applies the fitted transformation to evaluation data.

Pay attention to:

- train and evaluation trustworthiness;
- reconstruction error;
- structure visible in the two-dimensional embeddings;
- sensitivity to the neighborhood size when relevant.

## Interpretation

Interpret Isomap as a nonlinear representation based on approximate geodesic distances.

Do not assume that visible groups in the embedding represent distinct populations without additional evidence.

If labels are available, use them only for post-hoc visualization or interpretation and not for fitting Isomap.

## Reporting

Report why Isomap was selected, the preprocessing and hyperparameters used, and the most relevant evaluation results.

Mention important sensitivity or limitations when they affect interpretation.

## kernelpca-analysis

---
name: kernelpca-analysis
description: Method guidance for kernelpca analysis; use when relevant to the objective.
---

Use the registry and current AGENTS.md for execution, filenames, splits and selection. The following inherited methodological guidance is subordinate to those rules; ignore old dataset-specific commands and fixed candidate counts.
# Kernel PCA Analysis Skill

## Purpose

Use this skill when Kernel PCA is appropriate for representing nonlinear structure that may not be captured by ordinary PCA.

Kernel PCA extends PCA by using a kernel to represent nonlinear relationships between observations.

## When to Consider Kernel PCA

Consider Kernel PCA when:

- nonlinear structure is plausible but a PCA-like representation is still useful;
- ordinary PCA may be too restrictive because relationships between observations are nonlinear;
- a kernel similarity can meaningfully represent the structure of the data.

Kernel PCA may be less appropriate when a linear representation is sufficient or the kernel matrix is too computationally expensive.

Compared with ordinary PCA, prefer Kernel PCA when there is a reason to model nonlinear rather than linear structure.

## Procedure

1. Review the dataset inspection and selected preprocessing strategy.

2. Select an appropriate kernel and kernel parameters.

3. Run:

   ```bash
   python3 analysis/run_kernel_pca.py \
     --data-dir <DATA_DIR> \
     --output-dir <OUTPUT_DIR> \
     --preprocessing <strategy> \
     --kernel <kernel> \
     --gamma <gamma>
   ```

4. Inspect:

   - `kernel_pca_metrics.json`
   - `kernel_pca_train.csv`
   - `kernel_pca_eval.csv`
   - `kernel_pca_train_2d.png`
   - `kernel_pca_eval_2d.png`

5. Use the Kernel PCA results together with embedding evaluation and visualization to determine whether the representation is useful.

## Hyperparameters

`kernel` determines the nonlinear similarity function used by Kernel PCA.

`gamma` controls the influence of individual observations for kernels such as the RBF kernel.

Choose the kernel and its parameters based on the data characteristics and analysis objective rather than assuming the defaults are optimal.

If the representation appears sensitive to the kernel parameters, consider a limited sensitivity analysis using another reasonable value.

## Kernel PCA Output

The implementation fits Kernel PCA using the training data and applies the fitted transformation to evaluation data.

Unlike ordinary PCA, Kernel PCA does not provide the same direct explained-variance interpretation.

Pay attention to:

- train and evaluation trustworthiness;
- structure visible in the two-dimensional embeddings;
- sensitivity to the selected kernel and its parameters when relevant.

## Interpretation

Interpret Kernel PCA as a nonlinear kernel-based representation of the data.

Do not interpret its components as explaining percentages of the original feature variance in the same way as ordinary PCA.

If labels are available, use them only for post-hoc visualization or interpretation and not for fitting Kernel PCA.

## Reporting

Report why Kernel PCA was selected, the preprocessing and hyperparameters used, and the most relevant evaluation results.

Mention important sensitivity or limitations when they affect interpretation.

## lapleigen-analysis

---
name: lapleigen-analysis
description: Method guidance for lapleigen analysis; use when relevant to the objective.
---

Use the registry and current AGENTS.md for execution, filenames, splits and selection. The following inherited methodological guidance is subordinate to those rules; ignore old dataset-specific commands and fixed candidate counts.
# Laplacian Eigenmaps Analysis Skill

## Purpose

Use this skill when Laplacian Eigenmaps is appropriate for representing local nonlinear structure in the data.

Laplacian Eigenmaps constructs a neighborhood graph and uses its spectral structure to produce a lower-dimensional representation that preserves local relationships.

## When to Consider Laplacian Eigenmaps

Consider Laplacian Eigenmaps when:

- local neighborhood connectivity is the main structure of interest;
- a graph-based representation of the observations is appropriate;
- preserving nearby relationships is more important than preserving global distances.

Laplacian Eigenmaps may be less appropriate when global geometry or out-of-sample transformation is important.

Compared with LLE, this method is motivated by the neighborhood graph and its spectral structure rather than local linear reconstruction.

## Procedure

1. Review the dataset inspection and selected preprocessing strategy.

2. Select an appropriate neighborhood size.

3. Run:

   ```bash
   python3 analysis/run_laplacian_eigenmaps.py \
     --data-dir <DATA_DIR> \
     --output-dir <OUTPUT_DIR> \
     --preprocessing <strategy> \
     --n-neighbors <n_neighbors>
   ```

4. Inspect:

   - `laplacian_eigenmaps_metrics.json`
   - `laplacian_eigenmaps_train.csv`
   - `laplacian_eigenmaps_train_2d.png`

5. Use the Laplacian Eigenmaps results together with embedding evaluation and visualization to determine whether the representation is useful.

## Hyperparameters

`n_neighbors` controls the neighborhood graph used to construct the embedding.

Smaller values emphasize more local relationships but may produce a poorly connected or unstable graph. Larger values produce a more connected graph but may weaken the emphasis on local structure.

Choose the neighborhood size based on the data characteristics and analysis objective rather than assuming the default is optimal.

If the result appears sensitive to neighborhood size, consider a limited sensitivity analysis using another reasonable value.

## Laplacian Eigenmaps Output

The implementation produces a two-dimensional embedding of the training data.

The current implementation does not provide an out-of-sample transformation for evaluation data.

Pay attention to:

- training trustworthiness;
- structure visible in the two-dimensional embedding;
- sensitivity to neighborhood size when relevant.

## Interpretation

Interpret Laplacian Eigenmaps as a graph-based representation that emphasizes local neighborhood structure.

Do not treat distances or separation in the embedding as direct measurements of global distance in the original feature space.

If labels are available, use them only for post-hoc visualization or interpretation and not for fitting the embedding.

## Reporting

Report why Laplacian Eigenmaps was selected, the preprocessing and neighborhood size used, and the most relevant evaluation results.

Mention the lack of out-of-sample transformation and other important limitations when they affect interpretation.

## lle-analysis

---
name: lle-analysis
description: Method guidance for lle analysis; use when relevant to the objective.
---

Use the registry and current AGENTS.md for execution, filenames, splits and selection. The following inherited methodological guidance is subordinate to those rules; ignore old dataset-specific commands and fixed candidate counts.
# LLE Analysis Skill

## Purpose

Use this skill when LLE is appropriate for representing nonlinear structure that can be described by local relationships between nearby observations.

LLE constructs a lower-dimensional representation by preserving local neighborhood relationships.

## When to Consider LLE

Consider LLE when:

- nonlinear manifold structure is plausible;
- observations can reasonably be approximated by linear combinations of nearby observations;
- preserving these local reconstruction relationships is relevant to the analysis objective.

LLE may be less appropriate when global distances are important, local neighborhoods are unstable, or there is little reason to expect the manifold to be locally linear.

Compared with other neighborhood methods, prefer LLE when the local linear reconstruction assumption is meaningful rather than simply because local structure is of interest.

## Procedure

1. Review the dataset inspection and selected preprocessing strategy.

2. Select an appropriate neighborhood size.

3. Run:

   ```bash
   python3 analysis/run_lle.py \
     --data-dir <DATA_DIR> \
     --output-dir <OUTPUT_DIR> \
     --preprocessing <strategy> \
     --n-neighbors <n_neighbors>
   ```

4. Inspect:

   - `lle_metrics.json`
   - `lle_train.csv`
   - `lle_eval.csv`
   - `lle_train_2d.png`
   - `lle_eval_2d.png`

5. Use the LLE results together with embedding evaluation and visualization to determine whether the representation is useful.

## Hyperparameters

`n_neighbors` controls the local neighborhoods used to construct the embedding.

Smaller values emphasize more local structure but may produce unstable neighborhoods. Larger values use broader neighborhoods but may weaken the assumption that the manifold is locally linear.

Choose the neighborhood size based on the data characteristics and analysis objective rather than assuming the default is optimal.

If the result appears sensitive to neighborhood size, consider a limited sensitivity analysis using another reasonable value.

## LLE Output

The implementation fits LLE using the training data and applies the fitted transformation to evaluation data.

Pay attention to:

- train and evaluation trustworthiness;
- reconstruction error;
- structure visible in the two-dimensional embeddings;
- sensitivity to neighborhood size when relevant.

## Interpretation

Interpret LLE as a nonlinear representation that attempts to preserve local neighborhood relationships.

Do not assume that global distances in the embedding represent global distances in the original data.

If labels are available, use them only for post-hoc visualization or interpretation and not for fitting LLE.

## Reporting

Report why LLE was selected, the preprocessing and neighborhood size used, and the most relevant evaluation results.

Mention important sensitivity or limitations when they affect interpretation.

## mds-analysis

---
name: mds-analysis
description: Method guidance for mds analysis; use when relevant to the objective.
---

Use the registry and current AGENTS.md for execution, filenames, splits and selection. The following inherited methodological guidance is subordinate to those rules; ignore old dataset-specific commands and fixed candidate counts.
# MDS Analysis Skill

## Purpose

Use this skill when MDS is appropriate for producing a lower-dimensional representation that preserves pairwise distances between observations.

MDS represents observations so that distances in the embedding approximate distances in the original feature space.

## When to Consider MDS

Consider MDS when:

- preserving pairwise distances is central to the analysis objective;
- the relative geometry of observations is more important than explaining feature variance;
- the dataset is small enough for pairwise-distance calculations and optimization to be practical.

MDS may be less appropriate for large datasets because of its computational cost.

Compared with neighborhood-based methods, prefer MDS when preserving overall pairwise distances rather than primarily local relationships is the goal.

## Procedure

1. Review the dataset inspection and selected preprocessing strategy.

2. Run:

   ```bash
   python3 analysis/run_mds.py \
     --data-dir <DATA_DIR> \
     --output-dir <OUTPUT_DIR> \
     --preprocessing <strategy>
   ```

3. Inspect:

   - `mds_metrics.json`
   - `mds_train.csv`
   - `mds_train_2d.png`

4. Use the MDS results together with embedding evaluation and visualization to determine whether the representation is useful.

## MDS Output

The implementation produces a two-dimensional embedding of the training data.

The current implementation does not provide an out-of-sample transformation for evaluation data.

Pay attention to:

- training trustworthiness;
- stress;
- structure visible in the two-dimensional embedding.

Lower stress indicates that distances in the embedding more closely reproduce the distances targeted by MDS, but interpret stress together with the visualization and other evaluation results.

## Interpretation

Interpret MDS as a representation designed to preserve pairwise distances.

Do not assume that visible groups in the embedding represent distinct populations without additional evidence.

If labels are available, use them only for post-hoc visualization or interpretation and not for fitting MDS.

## Reporting

Report why MDS was selected, the preprocessing used, and the most relevant evaluation results.

Mention computational cost, lack of out-of-sample transformation, or other important limitations when they affect interpretation.

## multimodal-integration

---
name: multimodal-integration
description: Multimodal integration guidance.
---

Compare matched unimodal and balanced concatenated features. Fit scaling on training data. Use adapt_features for matched unimodal and integrated views. Compare dimensionality reduction and neighborhood preservation; do not infer biological superiority from trustworthiness across different reference spaces.


## objective-interpretation

---
name: objective-interpretation
description: Objective interpretation guidance.
---

Translate the objective into measurable questions, suitable baselines and evaluation criteria. Do not select methods by dataset name. Identify unsupported requests explicitly.


## pca-analysis

---
name: pca-analysis
description: Method guidance for pca analysis; use when relevant to the objective.
---

Use the registry and current AGENTS.md for execution, filenames, splits and selection. The following inherited methodological guidance is subordinate to those rules; ignore old dataset-specific commands and fixed candidate counts.
# PCA Analysis Skill

## Purpose

Use this skill when PCA is appropriate for summarizing variation in a dataset with a linear, lower-dimensional representation.

PCA is useful as a global linear baseline and when understanding how much variation can be represented by a smaller number of components is important.

## When to Consider PCA

Consider PCA when:

- the main goal is to summarize global variation using a linear representation;
- correlated features may be represented by fewer linear combinations;
- explained variance is useful for assessing how much information is retained.

PCA may be less appropriate when the important structure is strongly nonlinear.

Compared with nonlinear methods, prefer PCA when a linear representation is appropriate or when a simple global baseline is useful.

## Procedure

1. Review the dataset inspection and selected preprocessing strategy.

2. Run:

   ```bash
   python3 analysis/run_pca.py \
     --data-dir <DATA_DIR> \
     --output-dir <OUTPUT_DIR> \
     --preprocessing <strategy>
   ```

3. Inspect:

   - `pca_metrics.json`
   - `pca_train.csv`
   - `pca_eval.csv`
   - `pca_train_2d.png`
   - `pca_eval_2d.png`

4. Use the PCA results together with embedding evaluation and visualization to determine whether PCA provides a useful representation.

## PCA Output

The implementation fits PCA using the training data and applies the fitted transformation to evaluation data.

All available principal components are computed internally so that explained variance can be assessed.

The saved embeddings contain only the first two principal components for visualization and comparison with other dimension-reduction methods.

Pay attention to:

- variance explained by the first two components;
- cumulative explained variance;
- number of components required to explain 90% of the variance;
- structure visible in the two-dimensional embedding.

A low two-dimensional explained variance does not by itself mean that PCA failed. It indicates that the first two components represent only a limited portion of the total variation.

## Interpretation

Interpret PCA as a linear representation of major directions of variation.

Do not interpret separation in the PCA plot as evidence of distinct populations without additional support.

If labels are available, use them only for post-hoc visualization or interpretation and not for fitting PCA.

Compare PCA with nonlinear methods when the inspection results or analysis objective suggest that important structure may not be linear.

## Reporting

Report why PCA was selected, the preprocessing used, and the most relevant explained-variance results.

Describe important visible structure and limitations without overstating what the embedding demonstrates.

## preprocessing

---
name: preprocessing
description: Preprocessing guidance.
---

Fit transforms on training data only for predictive tasks. Keep raw counts sparse; bounded selected subsets or minibatches may be dense. Use objective-appropriate partitions; separate validation monitoring from final testing. Use modality-specific preparation and preserve sample IDs. Never silently discard invalid pairs.


## report-generation

---
name: report-generation
description: Report generation guidance.
---

Report actual artifacts, methods, metrics, limitations and rationale. Distinguish exploratory findings from validated conclusions. Do not invent results.


## representation-evaluation

---
name: representation-evaluation
description: Method guidance for representation evaluation; use when relevant to the objective.
---

Use the registry and current AGENTS.md for execution, filenames, splits and selection. The following inherited methodological guidance is subordinate to those rules; ignore old dataset-specific commands and fixed candidate counts.


# Representation Evaluation

## Purpose

Measure the structure and cross-modal alignment of learned representations without changing model weights.

## Instructions

1. After `analysis/multimodal/train_representation.py`, run `analysis/multimodal/evaluate_representation.py` on the specified validation or test split using the trained checkpoint.
2. Generate paired embeddings for both modalities, preserving row order and sample identifiers for downstream retrieval.
3. Compute positive and negative paired cosine similarity, similarity gap, pairwise AUC, alignment, within-modality uniformity, and effective rank where supported.
4. Save representation-quality metrics to `embedding_quality_metrics.json` and export embeddings for reuse by `analysis/multimodal/evaluate_retrieval.py`. Produce relevant PCA visualizations where supported.
5. Preserve compatibility with the combined `evaluation_metrics.json` consumed by `run_agent.py` and the final report.
6. Interpret metrics carefully: for normalized embeddings, squared alignment distance is related to positive cosine similarity; embedding metrics do not establish biological or clinical validity.

## Boundaries

- `analysis/multimodal/evaluate_representation.py` measures **representation quality**, not retrieval rankings.
- `analysis/multimodal/evaluate_retrieval.py` handles **downstream retrieval**, including Recall@K, MRR, median rank, and random baselines. Follow the `downstream-evaluation` skill for those instructions.
- Never retrain or update weights during evaluation, and never use the untouched test set for model selection.
- Codex planning/reporting should not run training or evaluation inside its sandbox; `run_agent.py` orchestrates execution outside it.

Do not add KMeans or silhouette metrics unless explicitly requested.


## self-supervised-learning

---
name: self-supervised-learning
description: Method guidance for self supervised learning; use when relevant to the objective.
---

Use the registry and current AGENTS.md for execution, filenames, splits and selection. The following inherited methodological guidance is subordinate to those rules; ignore old dataset-specific commands and fixed candidate counts.


# Self-Supervised Learning

## Instructions

Use within-modality reconstruction objectives on numeric training features when supported by `analysis/multimodal/train_representation.py`. Explain that independent reconstruction does not necessarily align paired modalities, so validation retrieval Recall@5 may be lower than contrastive alternatives. Evaluate with `analysis/multimodal/evaluate_representation.py` and `analysis/multimodal/evaluate_retrieval.py`; do not use test data for model selection.


## supervised-learning

---
name: supervised-learning
description: Method guidance for supervised learning; use when relevant to the objective.
---

Use the registry and current AGENTS.md for execution, filenames, splits and selection. The following inherited methodological guidance is subordinate to those rules; ignore old dataset-specific commands and fixed candidate counts.


# Supervised Learning

## Instructions

Use supervised learning only when genuine training labels are available and supported by `analysis/multimodal/train_representation.py`. Do not invent labels from row IDs, captions, or evaluation pairs. Report class balance and limitations. Evaluate learned representations with `analysis/multimodal/evaluate_representation.py` and downstream paired retrieval with `analysis/multimodal/evaluate_retrieval.py`, using the same validation-only selection protocol.


## tsne-analysis

---
name: tsne-analysis
description: Method guidance for tsne analysis; use when relevant to the objective.
---

Use the registry and current AGENTS.md for execution, filenames, splits and selection. The following inherited methodological guidance is subordinate to those rules; ignore old dataset-specific commands and fixed candidate counts.
# t-SNE Analysis Skill

## Purpose

Use this skill when t-SNE is appropriate for visualizing local structure in high-dimensional data.

t-SNE produces a nonlinear embedding that emphasizes preservation of local neighborhood relationships.

## When to Consider t-SNE

Consider t-SNE when:

- exploratory visualization is the primary objective;
- very local neighborhood structure is of interest;
- nonlinear patterns may not be represented well by linear methods.

t-SNE may be less appropriate when global distances or out-of-sample transformation are important.

Compared with methods intended to preserve broader geometry, prefer t-SNE when the main goal is exploratory visualization of local neighborhood structure.

## Procedure

1. Review the dataset inspection and selected preprocessing strategy.

2. Select appropriate t-SNE hyperparameters.

3. Run:

   ```bash
   python3 analysis/run_tsne.py \
     --data-dir <DATA_DIR> \
     --output-dir <OUTPUT_DIR> \
     --preprocessing <strategy> \
     --perplexity <perplexity> \
     --learning-rate <learning_rate> \
     --init <init> \
     --random-state <random_state>
   ```

4. Inspect:

   - `tsne_metrics.json`
   - `tsne_train.csv`
   - `tsne_train_2d.png`

5. Use the t-SNE results together with embedding evaluation and visualization to determine whether the representation is useful.

## Hyperparameters

`perplexity` affects the neighborhood scale considered by t-SNE. Choose a value appropriate for the number of observations and the local structure of interest.

`learning_rate` affects the optimization used to construct the embedding.

`init` determines how the embedding is initialized.

Use `random_state` to make the analysis reproducible.

Choose hyperparameters based on the data characteristics and analysis objective rather than assuming the defaults are optimal.

If the conclusions appear sensitive to important hyperparameters, consider a limited sensitivity analysis.

## t-SNE Output

The implementation produces a two-dimensional embedding of the training data.

The current implementation does not provide an out-of-sample transformation for evaluation data.

Pay attention to:

- training trustworthiness;
- KL divergence;
- structure visible in the two-dimensional embedding;
- sensitivity to important hyperparameters when relevant.

## Interpretation

Interpret t-SNE primarily as a visualization of local neighborhood structure.

Do not interpret distances between separated groups or their relative positions as reliable measures of global relationships.

Visible clusters should not automatically be interpreted as distinct populations without additional evidence.

If labels are available, use them only for post-hoc visualization or interpretation and not for fitting t-SNE.

## Reporting

Report why t-SNE was selected, the preprocessing and hyperparameters used, and the most relevant evaluation results.

Mention the lack of out-of-sample transformation and other important limitations when they affect interpretation.

## umap-analysis

---
name: umap-analysis
description: Method guidance for umap analysis; use when relevant to the objective.
---

Use the registry and current AGENTS.md for execution, filenames, splits and selection. The following inherited methodological guidance is subordinate to those rules; ignore old dataset-specific commands and fixed candidate counts.
# UMAP Analysis Skill

## Purpose

Use this skill when UMAP is appropriate for producing a nonlinear representation that emphasizes local neighborhood structure.

UMAP constructs a neighborhood-based representation that can be useful for exploratory visualization of high-dimensional data.

## When to Consider UMAP

Consider UMAP when:

- nonlinear local neighborhood structure is important;
- exploratory visualization is a major objective;
- a flexible neighborhood-based representation is useful;
- out-of-sample transformation for evaluation data is valuable.

UMAP may be less appropriate when preserving global distances or directly quantifying explained variance is the primary objective.

Compared with more assumption-specific manifold methods, UMAP is useful when local neighborhood preservation is the goal without requiring a locally linear or geodesic-distance interpretation.

## Procedure

1. Review the dataset inspection and selected preprocessing strategy.

2. Select appropriate UMAP hyperparameters.

3. Run:

   ```bash
   python3 analysis/run_umap.py \
     --data-dir <DATA_DIR> \
     --output-dir <OUTPUT_DIR> \
     --preprocessing <strategy> \
     --n-neighbors <n_neighbors> \
     --min-dist <min_dist> \
     --metric <metric> \
     --random-state <random_state>
   ```

4. Inspect:

   - `umap_metrics.json`
   - `umap_train.csv`
   - `umap_eval.csv`
   - `umap_train_2d.png`
   - `umap_eval_2d.png`

5. Use the UMAP results together with embedding evaluation and visualization to determine whether the representation is useful.

## Hyperparameters

`n_neighbors` controls the scale of the neighborhood structure emphasized by UMAP. Smaller values emphasize more local structure, while larger values incorporate broader neighborhoods.

`min_dist` controls how closely observations can be placed in the embedding. Smaller values allow tighter groupings, while larger values encourage a more spread-out representation.

`metric` determines how distances between observations are calculated.

Use `random_state` to make the analysis reproducible.

Choose hyperparameters based on the data characteristics and analysis objective rather than assuming the defaults are optimal.

If the result appears sensitive to important hyperparameters, consider a limited sensitivity analysis using another reasonable configuration.

## UMAP Output

The implementation fits UMAP using the training data and applies the fitted transformation to evaluation data.

Pay attention to:

- train and evaluation trustworthiness;
- structure visible in the two-dimensional embeddings;
- sensitivity to important hyperparameters when relevant.

## Interpretation

Interpret UMAP primarily as a nonlinear representation of neighborhood structure.

Do not assume that distances between separated groups in the embedding accurately represent global distances in the original data.

Visible groups should not automatically be interpreted as distinct populations without additional evidence.

If labels are available, use them only for post-hoc visualization or interpretation and not for fitting UMAP.

## Reporting

Report why UMAP was selected, the preprocessing and hyperparameters used, and the most relevant evaluation results.

Mention important sensitivity or limitations when they affect interpretation.

## vae-analysis

---
name: vae-analysis
description: Method guidance for vae analysis; use when relevant to the objective.
---

Use the registry and current AGENTS.md for execution, filenames, splits and selection. The following inherited methodological guidance is subordinate to those rules; ignore old dataset-specific commands and fixed candidate counts.


# VAE Analysis

## Method

Use `analysis/train_vae.py`. Dataset modality is detected automatically.

- `image`: convolutional VAE with Gaussian latent variables.
- `scrna`: count-aware VAE with a negative-binomial reconstruction model.

Choose preprocessing, latent dimension, KL weight, and training settings based on the data and objective. Pass the selected preprocessing using `--preprocessing`.

## Outputs

Save `vae_model.pt`, `training_history.csv`, `training_config.json`, and synthetic samples (`synthetic_images.npy` or `synthetic_counts.csv`). Image runs also save `synthetic_grid.png`.

## Evaluation

Run `analysis/evaluate_generation.py`. Assess fidelity and diversity, not training loss alone. Preserve the training/evaluation split and report limitations.

