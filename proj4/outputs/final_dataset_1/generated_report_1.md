# Automated analysis report

## Objective

Investigate the cross-modal correspondence between radiological images and their associated textual descriptions, assess how reliably matched image-text pairs can be distinguished from unmatched pairs on unseen data, and determine whether this correspondence enables effective cross-modal retrieval.

## Dataset inspection

ROCOv2 contains paired radiological images and captions, with 59,958 usable training pairs and 9,903 usable validation pairs. Image IDs do not overlap across the supplied splits, but independence across patients, studies, publications, or near-duplicate content is unknown. The validation profile flags one invalid or duplicate observation and reports one blank caption; their relationship and disposition remain unresolved. Images vary in size and color mode, captions vary in length, and repeated captions make exact-ID matching an imperfect measure of semantic relevance. No corrupt images were found among 1,000 sampled per split; this does not establish that every image is readable (`data/dataset_1/train_captions.csv`; `data/dataset_1/valid_captions.csv`; `data/dataset_1/train/train`; `data/dataset_1/valid/valid`).

## Analytical methods

The completed analysis used 4,000 training, 500 validation, and 500 final evaluation pairs, with no ID overlap in the saved partitions. The evaluation pairs were drawn from the official validation split. Frozen ImageNet ResNet18 image features and train-fitted TF-IDF text features were projected into a shared 64-dimensional space using linear encoders trained with symmetric contrastive learning for 20 epochs (`prepare/dataset_metadata.json`; `artifact_audit.json`; `representation/training_config.json`). Matched-versus-sampled-unmatched discrimination was summarized by cosine similarity and pairwise AUC: the estimated probability that a matched pair scores above a sampled unmatched pair. Retrieval ranked 500 candidates in each direction using exact recorded-pair identity; Recall@K is the fraction of queries whose recorded target appears among the top K. Its random baseline is K/500 (`retrieval/embedding_quality_metrics.json`; `retrieval/downstream_quality_metrics.json`). Independent reconstruction and supervised CUI-based modeling were proposed alternatives that were rejected, not evaluated.

## Results

Across 500 evaluation pairs, mean cosine similarity was 0.288 for matched pairs and 0.0009 for sampled unmatched pairs; estimated pairwise AUC was 0.886 (`correspondence/evaluation_metrics.json`). The mean separation is visible in `figures/plot_3_cosine.png`, but the bars do not show individual-score overlap (`visual_interpretation.json`). Image-to-text and text-to-image Recall@1 were 4.8% and 5.8%, respectively, versus 0.2% random; Recall@10 was 32.2% and 30.4%, versus 2% random. Median ranks were 24 and 26 (`retrieval/downstream_quality_metrics.json`). In `figures/plot_0_retrieval.png`, both curves rise with K, remain close, and lie above the displayed random baseline (`visual_interpretation.json`). The projection in `figures/existing_0.png` shows substantial central overlap of image and text points and some outliers; unlinked points in two dimensions cannot establish proximity of individual pairs or a biological explanation (`visual_interpretation.json`). All four analysis stages reported success, with no failed steps recorded. No interpreted image is reported as unreadable.

## Overall interpretation

**Objective coverage:** Addressed: the analysis assessed correspondence, sampled-pair discrimination, and retrieval in both directions. The reported scores and visual mean separation are consistent with an image–text association, and retrieval exceeds the specified random baseline, although exact-pair recovery at rank one is low. Whether retrieval is effective depends on the intended use and candidate pool. **Evidence strength:** Limited, because results come from a sampled 500-pair evaluation and key uncertainty and negative-sampling details are absent. **Scientific validity:** Not established: the held-out IDs provide an evaluation on unseen recorded pairs, but do not establish independent patient- or study-level validation, and unresolved numerical warnings affect confidence in the results (`artifact_audit.json`; `retrieval/downstream_quality_metrics.json`; `visual_interpretation.json`). **Outstanding challenges:** Feature integrity, meaningful mismatches, broader independence, and relevance beyond the recorded pair remain unresolved. Unfavorable or modest performance does not make the objective unmet.

## Limitations and next steps

Preparation emitted divide-by-zero, overflow, and invalid-value warnings; their effects are unknown despite successful stage statuses. Verify feature integrity and reproducibility before relying on the metrics. Document the unmatched-pair sampling scheme and evaluate plausible hard mismatches, score distributions, confidence intervals, and operating thresholds on appropriately separated data. Test larger retrieval pools with relevance judgments that allow valid alternatives, and assess patient, study, publication, and near-duplicate overlap. Reconcile the flagged validation observation and document exclusions; use validation data for revisions and retain independent test data for final evaluation. The frozen image encoder is not radiology-specific, and neither the reported association nor retrieval establishes clinical validity (`prepare/dataset_metadata.json`; `artifact_audit.json`; `retrieval/embedding_quality_metrics.json`).

## Figures

![Retrieval](figures/plot_0_retrieval.png)
Source: `retrieval/downstream_quality_metrics.json`

![Cosine](figures/plot_3_cosine.png)
Source: `correspondence/evaluation_metrics.json`

![representation — modality pca](figures/existing_0.png)
Source: `representation/modality_pca.png`

