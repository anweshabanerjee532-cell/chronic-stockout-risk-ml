# Machine Learning for Chronic Stockout Risk Assessment

**Implications for Quick-Commerce Inventory Planning**  
**Course:** Advanced Machine Learning in Business Transformation (AMLBT), Goa Institute of Management  
**Authors:** Anwesha Banerjee, Anisha Saha, Nishant Khandelwal

## Research question and business decision

Can machine-learning risk rankings help inventory managers identify products exposed to **repeated stockouts** when they can investigate only a limited share of inventory? How do those rankings compare with conventional inventory rules when the objective is to identify chronic-risk cases, cover distinct affected products, or prioritise simulated shortage-cost exposure?

The study evaluates **risk-based review prioritisation**, not automatic replenishment or experimentally proven stockout prevention. Two independently sourced synthetic inventory datasets support complementary analyses. Their targets, units of observation and simulation mechanisms are different; results are not pooled as though they came from one dataset.

## Study design

### Study A — Original inventory benchmark

- **Source:** S. Nefedov, [Inventory and Stockout Optimization Dataset](https://www.kaggle.com/datasets/sergionefedov/inventory-and-stockout-optimization).
- **Data:** 45,000 simulated SKU-level summaries, 28 fields.
- **Target:** Dataset-defined chronic stockout, `stockout_occurred = (stockout_frequency >= 0.20)`; this is a **retrospective label**, not a future event prediction.
- **Modelling:** Five classifiers, evaluated using the same stratified 70% training / 15% validation / 15% test split. Validation average precision determines the originally selected model.
- **Decision analysis:** Model-versus-safety-stock-rule comparisons at 5%, 10% and 20% review capacities; policy-feature ablations, category-holdout stress tests, and assumption-based financial sensitivity.
- **Primary selected result:** The validation-selected 16-feature CatBoost achieved validation AP **0.7897** and held-out test AP **0.7692**. At a 10% test review budget (675 of 6,750 SKU records), CatBoost identified **603** labelled chronic-risk SKUs, versus **608** for the conventional rule.

### Study B — Separately sourced pharmaceutical inventory simulation

- **Source:** [Pharmaceutical warehouse inventory optimisation repository](https://github.com/chandanc5525/pharma-inventory-optimization). The dataset is **synthetic pharmaceutical distribution data**, not observed quick-commerce transactions.
- **Data:** 219,300 daily records for 300 SKU–warehouse combinations over 2024–2025.
- **Target:** A future chronic-risk flag indicating **at least six stockout days during days t+1 through t+28**, constructed from sequential records. The 20% threshold concept is similar to Study A, but the temporal definition is different.
- **Evaluation:** Chronological train/validation/test partitions with gaps separating future-label windows; screening at 5%, 10% and 20% daily review capacity.
- **Harmonisation:** Six shared inventory concepts based on demand, variability, replenishment lead time and policy quantities. The original-trained **six-feature** model was evaluated on the second dataset without refitting. It is **not** the originally selected 16-feature CatBoost.
- **Operational comparison:** Models trained on the pharmaceutical dataset additionally use information about current inventory and on-order quantities. At 10% daily review capacity, operational Logistic Regression captured **445 of 668 (66.62%)** positive daily prediction records, versus **242 (36.23%)** for the post-order reorder-gap rule. An exploratory pre-order version of the rule captured **248** records.

These are **prediction records**, not independent products. The external test comparison and several subsequent analyses are exploratory, because the test period had already been inspected before those refinements were designed.

## Managerial findings

1. The preferred screening method depends on the **decision objective and review capacity**, not only average precision or ROC-AUC. Conventional rules remain competitive in the original benchmark and in held-out product categories.
2. Policy variables help predict simulator-defined chronic risk, but the original dataset and the pharmaceutical dataset follow different safety-stock policy relationships. Transfer of a shared-feature model is limited, indicating sensitivity to the data-generating environment.
3. Daily chronic-risk capture, coverage of **distinct affected SKU–warehouse combinations**, and simulated **shortage-cost exposure** are different measures. Better detection of recurrent stockout risk does not necessarily produce a higher cost-exposure ranking.
4. Financial comparisons are **assumption-based**. Avoided fractions, review costs, holding/financing, expediting, spoilage and system costs were varied in sensitivity analyses. No actual prevention effect, savings, or causal return on investment was measured.
5. A fixed 50/50 hybrid review policy was examined as an **exploratory** alternative; combining scores did not automatically improve all screening objectives.

## Project files

**Primary executable notebooks**

- `EDA_ETL_Pipeline.ipynb` — initial source-data inspection and EDA.
- `QCommerce_Stockout_V3_Financial_Uncertainty.ipynb` — Study A, original model comparisons, methodological checks and financial uncertainty extension.
- `External_Stockout_Validation_Harmonized_Audited.ipynb` — Study B, matched-feature model transfer, operational refitting and dated inventory-review comparisons.

**Supporting evidence archives** (where uploaded to this repository)

- `AMLBT_V3_Research_Evidence.zip` — earlier V3 experiment results; **historical archive**, not the complete set of subsequent findings.
- `Aligned_External_Harmonization_Audited_Evidence.zip` — harmonised external-study tables, policy audits and uncertainty analyses.
- `AMLBT_Financial_Feedback_Update.zip` — financial uncertainty assumptions, tables and revised original notebook.
- `AMLBT_Category_Holdout_Validation_Evidence.zip` — six-category holdout stress test, results and paired uncertainty.

The previous `QCommerce_Stockout.ipynb` and `QCommerce_Stockout_V3.ipynb` remain as **earlier research versions**. They should not be used as the final reproduction entry points. ZIP archives are not automatically extracted by GitHub; download them to access the enclosed CSV, figures and methodological records.

The current four-page IEEE manuscript is maintained in Overleaf. Its numerical conclusions should match the primary notebooks and the evidence files. Any uploaded manuscript PDF is a snapshot of the corresponding Overleaf version.

## Reproduction guidance

1. Obtain `inventory_optimization.csv` from the original Kaggle source (or use the repository copy **only if redistribution is permitted**). Original source checksum (SHA-256): `bef1c3cd6d53ce8c4397bb47d0dc4564941ee842ecdf984dba696860948347a6`.
2. Obtain the pharmaceutical repository archive from its linked source as `pharma-inventory-optimization-main.zip`. The external notebook reads the original inventory CSV **and** the pharmaceutical archive; it does not generate them.
3. Open each primary notebook in Google Colab or Jupyter. Follow its initial input-path cells and install the pinned dependencies noted in the notebook. Package versions can differ across Colab sessions, so check the notebook's recorded environment and `requirements.txt` rather than assuming the environments are identical.
4. Run the original and external notebooks **independently** from top to bottom. Compare their generated tables with the corresponding evidence archives. The financial and category-holdout archives also contain executed code and settings for the supplementary checks.
5. Interpret Study A's record-level split and Study B's chronological split separately. No single frozen 16-feature classifier has been shown to work unchanged in both datasets.

## Methodological limits

Both sources are **synthetic**. The original simulation generator code and a new comparable draw were not available. The original target is deterministically constructed from the `stockout_frequency` field; this source field is excluded from model inputs. Policy-feature relationships were audited but full prediction-time provenance in the original undated summaries cannot be proven. Category-holdout experiments are internal robustness tests, not a fresh simulator replication. The pharmaceutical study provides external-simulation evidence about the **methodology**, not prospective validation of the original fitted 16-feature model. Financial values describe exposure and assumptions, not observed intervention outcomes.

## Code availability and AI-use disclosure

The IEEE paper and this repository document the study's methods, figures, model comparisons, limitations and supporting evidence. The authors used **ChatGPT (OpenAI)** to assist with research design, methodological development, mathematical verification, coding, data analysis, interpretation of results, figure preparation and manuscript preparation. **The authors reviewed and validated the AI-assisted work and take full responsibility for its accuracy, integrity, and originality.**

No similarity or AI-detection scores are reported in the project manuscript.
