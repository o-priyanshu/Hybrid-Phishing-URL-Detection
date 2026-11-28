# Paper notes and viva preparation

## 1. Suggested structure
1. **Abstract**: problem, hybrid idea, dataset, headline metrics (test set), explainability contribution.
2. **Introduction**: phishing impact; black-box ML is hard to trust; contribution = rules + RF + SHAP in one real-time tool.
3. **Related work**: blacklists (PhishTank), heuristic/lexical detectors, ML URL classifiers, XAI (SHAP). Cite real papers you have read.
4. **System design**: pipeline diagram (README section 5), the 23 features (table), the rules (table with weights), the blend + floor.
5. **Dataset and preprocessing**: sources, cleaning, balancing, DATA_MODE and why, domain-grouped split (60/20/20).
6. **Experiments and results**: model comparison, test metrics, confusion matrix, ROC, ablation, latency.
7. **Explainability evaluation**: SHAP summary, per-URL examples, agreement/disagreement between rules and SHAP.
8. **Discussion and limitations**.
9. **Conclusion and future work**.

## 2. Which output goes in which figure/table
| Paper item | Source |
|---|---|
| Class balance, feature distributions, correlation | `eda_class_balance.png`, `eda_distributions.png`, `eda_correlation.png` |
| Model comparison table (RF vs baseline) | `model_comparison_validation.csv` |
| Final test metrics | `model_meta.json` -> `test_metrics` |
| Confusion matrix, ROC | `confusion_matrix.png`, `roc_curve.png` |
| Global feature importance, SHAP summary | `feature_importance.png`, `shap_summary.png` |
| Per-URL explanations | `shap_per_url.png` + screenshots of the web UI |
| Ablation (rules only / RF only / hybrid) | `ablation_test.csv` |
| Latency | `model_meta.json` -> `latency_ms` |

## 3. Limitations you must state (examiners respect honesty)
* **Dataset bias:** Tranco = popular sites, not "typical" legitimate URLs. Crawled legit URLs come from homepage links only.
* **host_only mode** discards path information; **full_url mode** depends on a convenience crawl.
* **Balanced test set** overstates precision for real traffic where phishing is rare; report the false positive rate and discuss base rates.
* **Static, lexical features only:** no page content, no WHOIS/domain age, no TLS/reputation data. Domain age is only a "proxy" in the original brief and is not trained here.
* **Concept drift:** phishing tactics change; the model needs periodic retraining. Evaluate with a time-based split if you can (future work).
* **Adversarial evasion:** an attacker who knows the rules/features can adapt (for example avoid brand words, use a clean-looking domain).
* **Hand-set rule weights** and the simplified suffix list (`MULTI_SUFFIXES`) are heuristics, not learned or exhaustive.
* **SHAP explains the model, not ground truth**: a feature can push toward phishing for a spurious dataset reason. Rules and SHAP can disagree; discuss it.

## 4. Likely viva questions (short answers you should be able to give)
* **Why hybrid?** Rules are instant, interpretable and catch obvious tricks with zero training; ML catches subtle patterns; blending plus a floor means a strong rule is never averaged away.
* **Why Random Forest?** Strong on tabular features, robust to scaling and outliers, fast single-URL inference, works with TreeExplainer SHAP.
* **How do you prevent data leakage?** Domain-grouped split (assertion in the notebook), `www`/scheme not used as features, same parser for training and serving, DATA_MODE addressing the domain-vs-URL mismatch.
* **How were blend weights chosen?** Grid search on the validation set (F1), reported once on the test set; values are saved in `model_meta.json`.
* **Why entropy?** Generated hostnames look random; Shannon entropy H = -sum(p log2 p) measures that.
* **What does SHAP add over feature importance?** Importance is global; SHAP gives a per-URL signed contribution, which is what makes the UI explanation specific to the link being checked.
* **Is it real time?** Report measured mean and p95 latency from `model_meta.json`. Rules alone take well under a millisecond.
* **Security of the web app?** Only text is analysed (no fetching, so no SSRF or malware download), inputs validated and length-limited, UI inserts text via `textContent` (no XSS).
* **What would you improve?** Time-based evaluation, richer legit data, WHOIS/domain-age and certificate features with caching, periodic retraining, calibration of probabilities.
