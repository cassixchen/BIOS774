# AI Agent for Autonomous Biomedical Data Analysis

## Overview

This project develops an objective-driven AI agent for analyzing complex biomedical datasets. Given a dataset directory and a natural-language objective, the agent inspects the data, identifies analytical challenges, constructs an analysis plan, selects and executes appropriate computational tools, evaluates the results, and generates visualizations and a final analysis report.

Codex CLI provides reasoning, planning, and interpretation, while predefined Python tools perform numerical computations. The project extends the methods developed in Projects 1–3 into a reusable analytical toolkit. Unlike a fixed pipeline, the workflow allows the agent to select methods, sample sizes, and hyperparameters according to the observed data, objective, and computational constraints.

The experiments emphasize **autonomy, adaptability, and transparent evaluation rather than maximizing model performance**.

## Workflow

```text
Dataset + User Objective
          |
          v
   Dataset Inspection
          |
          v
   Challenge Identification
          |
          v
   Objective-driven Planning <--- Tool Registry + Resource Constraints
          |
          v
   Plan Validation / Bounded Repair
          |
          v
   Python Tool Execution
          |
          v
   Results Collection + Artifact Audit
          |
          v
   Visualization + Visual Interpretation
          |
          v
   Reflection
          |
          v
   Final Analysis Report
```

Dataset inspection is mandatory and uses Python to examine actual file contents. The inspector discovers supported file formats, identifies observed modalities and data structure, and summarizes sample counts, feature dimensions, missingness, annotations, pairing, and available batch information. Diagnostics depend on the structures present; unavailable information is reported as unknown rather than invented.

Codex interprets the inspection and objective, identifies challenges, and proposes an ordered plan with tool names, parameters, dependencies, and rationales. The plan is checked against registered tool contracts and resource constraints before execution. Python executes the validated steps locally, and Codex uses the resulting evidence to interpret the findings and prepare the report.

## Analytical Toolkit

| Method family | Available methods | Origin |
|---|---|---|
| Dimensionality reduction | PCA, kernel PCA, MDS, Isomap, LLE, Laplacian Eigenmaps, t-SNE, UMAP | Project 1 |
| Generative modeling | VAE, GAN, normalizing flow, diffusion | Project 2 |
| Multimodal representation learning | Contrastive, self-supervised reconstruction, supervised learning with compatible labels | Project 3 |
| Supporting tools | Data preparation, balanced multimodal integration, retrieval, embedding and generation evaluation | Projects 1–4 |

The agent records selected and rejected methods with rationales, validates tool compatibility and resource budgets, and prioritizes the minimum sufficient analysis for the objective. It interprets selected figures as well as quantitative metrics. Inspection supports CSV/TSV, images and HDF5; executable preparation requires compatible structures. Not every available method has been tested end-to-end. Experiments ran locally on an Apple M4 with 24 GB unified memory.

## Datasets

- **ROCOv2 v2.0.1:** [Download](https://doi.org/10.5281/zenodo.10821435). Paired radiology images, captions and medical concept annotations; 59,958 training pairs and 9,903 usable official validation pairs.
- **10x PBMC Multiome:** [Download](https://www.10xgenomics.com/datasets/10-k-human-pbm-cs-multiome-v-1-0-chromium-x-1-standard-2-0-0). Paired RNA and ATAC measurements for 10,970 cells, 36,601 genes and 111,743 peaks; approximately 93% sparse. RNA-derived CellTypist predictions provide post-hoc annotation context.

## Installation

From the repository root, enter `proj4` and install Python dependencies:

```bash
cd proj4
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Install and authenticate [Codex CLI](https://github.com/openai/codex) following its official instructions:

```bash
codex --version
codex login
```

Download the datasets from the sources above and arrange the local files as follows:

```text
data/
├── dataset_1/
│   ├── train/train/                # Training images
│   ├── valid/valid/                # Official validation images
│   ├── train_captions.csv
│   ├── valid_captions.csv
│   ├── train_concepts.csv
│   ├── valid_concepts.csv
│   ├── train_concepts_manual.csv
│   ├── valid_concepts_manual.csv
│   └── cui_mapping.csv
└── dataset_2/
    ├── filtered_feature_bc_matrix.h5
    ├── cell_annotations.csv
    └── annotation_provenance.json
```

Dataset 2 annotations are generated separately from RNA using CellTypist (not required for the core agent installation). To reproduce them, install `scanpy` and `celltypist` in a compatible environment and run the following from `proj4`:

```python
import scanpy as sc
import celltypist
from celltypist import models

adata = sc.read_10x_h5("data/dataset_2/filtered_feature_bc_matrix.h5", gex_only=True)
adata.var_names_make_unique()
sc.pp.normalize_total(adata, target_sum=1e4)
sc.pp.log1p(adata)
for model, label, confidence in [
    ("Immune_All_Low.pkl", "predicted_cell_type", "confidence"),
    ("Immune_All_High.pkl", "predicted_cell_type_broad", "confidence_broad"),
]:
    models.download_models(model=model)
    pred = celltypist.annotate(adata, model=model, majority_voting=False)
    if label == "predicted_cell_type":
        annotations = pred.predicted_labels.rename(columns={"predicted_labels": label}).copy()
    else:
        annotations[label] = pred.predicted_labels["predicted_labels"]
    annotations[confidence] = pred.probability_matrix.max(axis=1)
annotations.index.name = "barcode"
annotations.to_csv("data/dataset_2/cell_annotations.csv")
```

Retain `annotation_provenance.json` alongside the CSV. These predictions are not independent ground truth.

The concept annotation files are included for inspection in the reported experiment. Keep the raw datasets, virtual environment, and large generated artifacts local rather than committing them to Git.

## Running the Agent

Execute the complete workflow from `proj4` using one command per experiment. The output directory must not already exist.

**ROCOv2:**

```bash
python run_agent.py \
    --data-dir data/dataset_1 \
    --objective "Investigate the cross-modal correspondence between radiological images and their associated textual descriptions, assess how reliably matched image-text pairs can be distinguished from unmatched pairs on unseen data, and determine whether this correspondence enables effective cross-modal retrieval" \
    --output-dir outputs/final_dataset_1 \
    --report-name generated_report_1
```

**10x Multiome:**

```bash
python run_agent.py \
    --data-dir data/dataset_2 \
    --objective "Investigate cellular heterogeneity by learning and comparing low-dimensional representations of RNA expression, chromatin accessibility, and their multimodal integration" \
    --output-dir outputs/final_dataset_2 \
    --report-name generated_report_2
```

**ROCOv2 image generation (supplementary):**

```bash
python run_agent.py \
    --data-dir data/dataset_1 \
    --objective "Learn the distribution of radiological images and generate realistic synthetic images resembling those in the dataset" \
    --output-dir outputs/final_dataset_3 \
    --report-name generated_report_3
```

The objective is supplied as natural language. None of the commands specifies a model, sample size, or hyperparameters. Use `python run_agent.py --help` for supported arguments, including an optional saved plan for reproducible testing. If reporting fails after execution, `python -m agent.report_results --help` describes how to resume reporting from existing artifacts without retraining.

## Experimental Results

The configurations below describe completed runs, not hardcoded choices.

### Experiment 1: Cross-modal correspondence and retrieval

The agent selected frozen ResNet18 image features, training-fitted TF-IDF text features and linear contrastive projections with symmetric InfoNCE loss. It used 4,000 training, 500 validation and 500 evaluation pairs, training for 20 epochs. Concept classification and independent reconstruction were not selected because they do not directly address paired retrieval. The shared embedding dimension was 64. Correspondence and retrieval were evaluated in separate stages.

| Metric | Image → Text | Text → Image | Random |
|---|---:|---:|---:|
| Recall@1 | 4.8% | 5.8% | 0.2% |
| Recall@10 | 32.2% | 30.4% | 2.0% |

Matched versus unmatched mean cosine similarity was 0.288 versus 0.0009; sampled pairwise AUC was 0.886. The scores support cross-modal correspondence and pair discrimination, but above-chance retrieval does not imply reliable exact-match recovery. Selected figures show retrieval, cosine similarity and modality-colored shared PCA.

### Experiment 2: Cellular heterogeneity

The agent selected 3,000 training, 500 validation and 500 evaluation cells. RNA normalization and ATAC TF-IDF were followed by training-fitted SVD (50 components per modality), balanced concatenation and matched two-dimensional UMAP analyses of RNA, ATAC and integrated features. Broad predicted cell types were used for post-hoc visualization and evaluation, not embedding training. Annotation metrics use the same 498 evaluation cells.

| Metric | RNA | ATAC | Integrated |
|---|---:|---:|---:|
| Trustworthiness | 0.814 | 0.832 | 0.833 |
| Broad-label silhouette | 0.082 | -0.042 | 0.168 |
| 15-neighbor label purity | 87.6% | 79.5% | 89.9% |

Integrated UMAP shows stronger descriptive association with predicted broad cell types. Trustworthiness refers to different reference spaces, and RNA-derived annotations cannot establish independent biological validity. The report includes three held-out UMAP plots.

### Experiment 3: Image generation (supplementary)

With the same ROCOv2 dataset but a different objective, the agent selected an unconditional convolutional VAE, 64 × 64 images, 1,800 training, 200 validation and 400 evaluation images, and 30 epochs. It generated 400 synthetic images. Synthetic-to-held-out feature discrepancy was 0.0851 versus a real train-to-held-out baseline of 0.0233; mean pairwise distance was 0.273 for synthetic versus 0.352 for held-out images. Blurred, repetitive patterns and reduced variation indicate limited fidelity and diversity. Realistic generation was not demonstrated, but the workflow demonstrates objective-driven reuse of Project 2.

All three workflows reported successful execution. Objective coverage was addressed, evidence strength limited, and scientific validity not established. The agent distinguishes successful execution from successful scientific outcomes.

## Outputs and Reproducibility

Each run creates a separate output directory with the following structure:

```text
outputs/final_dataset_N/
├── data_profile.json
├── analytical_challenges.json
├── proposed_plan.json
├── execution_records.json
├── artifact_audit.json
├── analysis_results.json
├── reflection.json
├── visual_interpretation.json
├── visualizations.json
├── generated_report_N.md
├── figures/
└── steps/
```

| Output | Contents |
|---|---|
| `data_profile.json` | Dataset characteristics, modality evidence, and data-quality diagnostics |
| `analytical_challenges.json` | Objective-specific challenges and constraints |
| `proposed_plan.json` | Selected tools, dependencies, parameters, rationales, and rejected alternatives |
| `execution_records.json` | Step execution outcomes and artifact references |
| `artifact_audit.json` | Available partition, alignment, and saved-array checks |
| `analysis_results.json` | Centralized quantitative results, configurations, warnings, and supporting evidence |
| `visual_interpretation.json` | Figure-specific observations and interpretation limitations |
| `reflection.json` | Interpretation, objective assessment, limitations, and next steps |
| `visualizations.json`, `figures/` | Figure manifest and generated visualizations |
| `generated_report_N.md` | Dataset-specific final analysis report, including selected methods and results |
| `steps/` | Intermediate data, model artifacts, histories, and tool-specific metrics |

Preprocessing transformations are fitted on training observations in the reported workflows, and evaluation uses disjoint saved sample IDs. The artifact audit checks available saved artifacts but does not prove numerical correctness or independence at the patient/study level. Recorded plans and configurations support reproducibility; Codex may select different valid plans on repeated autonomous runs.

## Limitations

- Supported formats and tools are finite; arbitrary biomedical datasets are not guaranteed to work.
- Numerical warnings in the primary experiments remain unresolved; finite artifacts do not prove numerical accuracy.
- Subsets, single configurations and limited baselines restrict generalization. ID-disjoint partitions do not establish patient-level independence.
- Batch effects and independent biological validity remain unverified. CellTypist labels are predictions, not ground truth.
- Codex may choose different valid plans or produce invalid outputs; validation reduces but does not eliminate failures.

## References

- [ROCOv2 v2.0.1 — Zenodo](https://doi.org/10.5281/zenodo.10821435)
- [10x Genomics 10k Human PBMC Multiome dataset](https://www.10xgenomics.com/datasets/10-k-human-pbm-cs-multiome-v-1-0-chromium-x-1-standard-2-0-0)
- [OpenAI Codex CLI](https://github.com/openai/codex)
- [Project 1 — Exploratory analysis](../proj1/)
- [Project 2 — Generative modeling](../proj2/)
- [Project 3 — Multimodal representation learning](../proj3/)
