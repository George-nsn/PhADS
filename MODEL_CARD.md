# Model Card

## Selected Models

Hardened PHADS models were retrained on the updated `D:\tran_new` assets: **4,539 proteins**, **213 ADS clusters/families**, and a **213-profile HMM feature matrix (`evo_dim` = 213)**. The hardened artifacts are deployed under `database/PhADS_model/` with the following mapping:

- `mix_model` -> `database/PhADS_model/mix_model/` and `database/PhADS_model/best_model/`
- `prott5_model` -> `database/PhADS_model/prott5_model/`
- `esm2_model` -> `database/PhADS_model/single_model/` (the ESM2 single-model route)

### mix Model

- Model: `mix_model` (`pool_lr_1e5_judge_4539`, residue-level Pool-Gate SDH-ProtoNet)
- Source run: `D:\tran_new\models\mix_model` (retrain log: `D:\tran_new\models\retrain_4539_20261210_150558.out.log`)
- Model file: `sdh_protonet_best.pth`
- Family map: `family_map.pth`
- Family thresholds: `family_thresholds.tsv` (all 213 clusters)
- ADS detection threshold: `ads_detection_threshold.tsv` (`decision_rule=score_only`)
- Cluster-guarded ADS thresholds: `ads_detection_cluster_thresholds.tsv`

### ProtT5 Model

- Model: `prott5_model` (`trainable_protT5_judge_4539`, residue-level SDH-ProtoNet over ProtT5 residue embeddings)
- Source run: `D:\tran_new\models\prott5_model`
- Model file: `sdh_protonet_best.pth`
- Family map: `family_map.pth`
- Family thresholds: `family_thresholds.tsv` (all 213 clusters)
- ADS detection threshold: `ads_detection_threshold.tsv` (`decision_rule=score_only`)

### ESM2 Model

- Model: `esm2_model` (`trainable_esm2_layer30_judge_4539`, residue-level SDH-ProtoNet over ESM2 layer30 residue embeddings; deployed as the `single_model` route)
- Source run: `D:\tran_new\models\esm2_model`
- Model file: `sdh_protonet_best.pth`
- Family map: `family_map.pth`
- Family thresholds: `family_thresholds.tsv` (all 213 clusters)
- ADS detection threshold: `ads_detection_threshold.tsv` (`decision_rule=score_only`)

## Architecture

Residue-level Pool-Gate SDH-ProtoNet:

1. `ESM2`: project ESM2 layer30 residue embeddings, masked mean-pool, then HMM gate.
2. `ProtT5`: project ProtT5 residue embeddings, masked mean-pool, then HMM gate.
3. `mix`: project ESM2 and ProtT5 residue embeddings separately, masked mean-pool each modality, use `seq_gate` to fuse modalities, then HMM gate.
4. L2-normalize the projected latent vector.
5. Predict by squared Euclidean distance to family prototypes, small prototypes, or instances.
6. Online heuristic judge reranks prototypes by distance, prototype probability/rank, HMM score/rank, and prototype/HMM top-1 agreement.

## Dimensions

- `input_mode`: residue
- `esm_dim`: 1280
- `prost_dim`: 1024
- `evo_dim`: 213 (213-profile HMM feature matrix)
- `latent_dim`: 512
- `cross_n_heads`: 4
- `cross_dropout`: 0.1
- Training proteins: 4,539
- Labels: 0 through 212, 213 families
- `mix_model` multi-prototypes: 218 x 512
- `prott5_model` multi-prototypes: 216 x 512
- `esm2_model` multi-prototypes: 215 x 512
- Family prototypes: `normalize_prototypes=False` (mean of stored `instance_features`)

## Family Thresholds (213 Clusters)

Every cluster has an explicit distance threshold in `family_thresholds.tsv`, so there are no silent `NoThreshold` pass-through families:

- 36 clusters: `empirical_n_ge_10` (empirical quantile thresholds)
- 56 clusters: `small_sample_guarded` (conservative guards)
- 121 clusters: `singleton_guarded` (conservative guards)

The heuristic-judge candidate is frozen for ADS detection. Family-distance fallback only updates family-assignment fields: when the judge-selected candidate is `Fail`, fallback considers `Pass` candidates only (`min distance2` among them), never `NoThreshold`, and never overwrites the frozen `ads_detection_score` or detection cluster. If no `Pass` candidate exists, the `Fail` status is preserved.

Output policy:

- `--output-tsv` defaults to `--output-policy ads_candidate`, exporting every `ads_detection_status == "ADS_candidate"` row regardless of `filter_status`.
- `--output-policy family_supported` additionally requires `filter_status == "Pass"`.
- `Unknown_or_non_ADS` and `NotCalibrated` rows are never exported; `--all-results-tsv` always writes all input queries.

## Online Decision Network Status

Online inference uses the **heuristic judge** (`--judge-mode heuristic`), identified in calibrated threshold tables as `score_kind=heuristic_judge`, `score_version=final_candidate_v1`. `judge_score()` in `scripts/predict_residue_pool_gate.py` computes:

```text
J = 0.42 * 1/(1 + d^2)
  + 0.20 * p_proto
  + 0.13 * 1/rank_proto
  + 0.18 * hmm_score
  + 0.05 * 1/rank_hmm   (only when hmm_score > 0)
  + 0.02 * [proto top-1 == HMM top-1]
```

The frozen heuristic-judge candidate supplies `judge_score` / `ads_detection_score` and the detection cluster (`ads_detection_threshold_cluster`, used for cluster-guarded threshold lookup). Family-distance fallback updates only family-assignment fields (`pred_id`, `pred_label`, `pred_cluster`, `pred_distance2`, `filter_status`, `threshold_tier`, ...). `--judge-mode off` disables reranking.

The offline training-time sklearn **LogisticRegression** judge trained by `train_judge_network.py` is **not** used by online inference. Its artifacts (`.../judge/`) are retained only for traceability and the training-time ablation reports. Older ADS thresholds calibrated against offline logistic-regression judge scores are superseded by the heuristic-judge calibration below.

## ADS Detection Operating Points

`family_thresholds.tsv` filters family assignment only. Open-set ADS/non-ADS detection uses the externally calibrated threshold on `judge_score` and is fully decoupled from `filter_status`:

```text
ADS_candidate      if judge_score >= applied_threshold
Unknown_or_non_ADS if judge_score <  applied_threshold
NotCalibrated      if no threshold table is loaded
```

Both calibration and deployment use the score-only rule (`decision_rule=score_only`) with the complete 3,784-query external denominator preserved.

Calibration protocol: 3,784-protein CD-HIT 90 external benchmark, 10-split 30%/70% stratified calibration (`random_state=42`, `MIN_PRECISION=0.90`, `MIN_CLUSTER_N=10`, `SHRINKAGE_K=30`), reading full-audit `all_results.tsv` (not `prediction_topk.tsv`). Threshold metadata: `score_field=judge_score`, `score_kind=heuristic_judge`, `score_version=final_candidate_v1`, `decision_rule=score_only`, `filter_mode=moderate`.

Calibrated global operating points:

```text
mix   : heuristic_judge >= 0.36209934989621245
ProtT5: heuristic_judge >= 0.3631664097237251
ESM2  : heuristic_judge >= 0.3664706641411676
```

10-split held-out test metrics (mean +/- sd; binary calls use `judge_score >= threshold`, AUROC/AUPRC use the continuous judge score):

| Model | Threshold | Recall | Precision | F1 | MCC | AUROC | AUPRC |
| --- | --- | --- | --- | --- | --- | --- | --- |
| mix (global) | 0.3621 +/- 0.0065 | 0.8908 +/- 0.0067 | 0.9077 +/- 0.0162 | 0.8991 +/- 0.0080 | 0.8540 +/- 0.0122 | 0.9464 +/- 0.0026 | 0.9176 +/- 0.0056 |
| mix (cluster-guarded) | 0.3621 +/- 0.0065 | 0.8902 +/- 0.0067 | 0.9093 +/- 0.0144 | 0.8996 +/- 0.0071 | 0.8549 +/- 0.0108 | 0.9464 +/- 0.0026 | 0.9176 +/- 0.0056 |
| ProtT5 | 0.3632 +/- 0.0092 | 0.8877 +/- 0.0108 | 0.9050 +/- 0.0160 | 0.8961 +/- 0.0059 | 0.8498 +/- 0.0090 | 0.9129 +/- 0.0051 | 0.9093 +/- 0.0061 |
| ESM2 | 0.3665 +/- 0.0096 | 0.8850 +/- 0.0157 | 0.9038 +/- 0.0146 | 0.8941 +/- 0.0046 | 0.8470 +/- 0.0065 | 0.9626 +/- 0.0023 | 0.9263 +/- 0.0056 |

Full CD-HIT 90 evaluation at the deployed mean thresholds (`evaluation/external_evaluation_summary.tsv`):

| Model | Recall | Precision | F1 |
| --- | ---: | ---: | ---: |
| mix (global) | 0.8942 | 0.9096 | 0.9019 |
| mix (cluster-guarded) | 0.8934 | 0.9103 | 0.9018 |
| ProtT5 | 0.8926 | 0.9064 | 0.8994 |
| ESM2 | 0.8926 | 0.9025 | 0.8975 |

Strict family support (`ADS_candidate AND filter_status == "Pass"`) is reported separately in the evaluation appendix; on CD-HIT 90 it keeps Recall 0.1142 (mix), 0.2428 (ProtT5), 0.1607 (ESM2). Among `ADS_candidate` rows whose family filter fails, 82.6%-86.0% belong to `empirical_n_ge_10` families, not only small-sample/singleton families.

`prediction_reliability` dual-axis grading:

- `NotCalibrated` or `ads_detection_status != "ADS_candidate"` -> `D_very_low`
- `ADS_candidate` + `filter_status == "Pass"` + `threshold_tier == "empirical_n_ge_10"` -> may reach `A_high`
- `ADS_candidate` + `Pass` + guarded/unknown tier (or `NoThreshold`) -> capped at `B_moderate`
- `ADS_candidate` + `Fail` -> capped at `C_low`

Prediction outputs include:

```text
ads_detection_score
ads_detection_threshold
ads_detection_status
ads_detection_threshold_source
ads_detection_threshold_mode
ads_detection_threshold_rule
ads_detection_threshold_cluster
prediction_reliability
```

The external CD-HIT 90 benchmark also calibrates PHADS-mix-specific cluster-guarded thresholds (`ads_detection_cluster_thresholds.tsv`): the detection cluster (`ads_detection_threshold_cluster`) selects a shrunk cluster threshold only for clusters with enough calibration evidence, while unsupported clusters revert to the global threshold. 94 clusters appeared during calibration and 6 carry an active guard. `--ads-detection-threshold-mode auto` uses cluster-guarded thresholds for `mix` and global thresholds for `ProtT5`/`ESM2`.

Calibration boundary: the thresholds above were calibrated and evaluated on the same 3,784-protein CD-HIT 90 benchmark with a 10-split 30%/70% protocol. CD-HIT 70/50/40 share most representatives with CD-HIT 90; their evaluation is a shared-calibration sensitivity analysis and is reported separately in `D:\tran_new\hardening_stage\evaluation\generalization_report.md`, together with closed-set and fixed-encoder parent-prototype leave-one-out results.

Traditional baselines in the external benchmark use their native mechanisms:

```text
HMMER native stringent: min(full_evalue, domain_i_evalue) <= 1e-10
BLASTP native         : evalue <= 1e-5, qcovs >= 50, pident >= 30
```

Their bit scores remain useful for AUROC/AUPRC ranking, but binary baseline calls use the native rules above.

## Source Artifacts

Hardened 4,539-protein / 213-cluster artifacts:

```text
D:\tran_new\models\mix_model
D:\tran_new\models\prott5_model
D:\tran_new\models\esm2_model
D:\tran_new\hardening_stage\models\{mix_model,prott5_model,esm2_model}\
```

Deployment database:

```text
database/PhADS_model/mix_model/      <- hardening_stage/models/mix_model
database/PhADS_model/best_model/     <- hardening_stage/models/mix_model
database/PhADS_model/prott5_model/   <- hardening_stage/models/prott5_model
database/PhADS_model/single_model/   <- hardening_stage/models/esm2_model
```
