# Data ingestion and validation protocol

1. Prefer governed public sources (for example, PhysioNet datasets with an explicit credential/data-use process) or an institutional dataset with IRB/ethics and data-transfer approval. Record dataset version, DOI/URL, license, cohort definition, inclusion/exclusion criteria, missingness, and label definition in a data card.
2. Do not commit patient-level data, identifiers, free text, dates that can re-identify a person, or derived restricted artifacts. Store approved files outside git and use a checksum in the experiment record.
3. Define the prediction time and outcome window before modeling. Remove post-index variables and proxy identifiers. Run the leakage audit in `ml/pipeline.py`; split by patient/admission when repeated records exist.
4. Fit imputation, encoding, scaling, feature selection, and resampling only on the training fold. Use a temporally external test set where possible. Report AUROC, AUPRC, calibration/Brier score, confidence intervals, subgroup performance, missingness, and decision thresholds separately.
5. Treat SHAP as a model explanation, not causal evidence. Check explanation stability and document the background sample.
6. No model may be described as clinically useful without prospective/temporal validation, calibration assessment, bias analysis, clinical review, and applicable regulatory/ethics approval.

The current UI/API demo uses synthetic deterministic signals. It is a product/engineering placeholder, not an empirical result.
