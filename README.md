# Volleyball Attack Strategy Prediction and Tactical Discovery Using Machine Learning

**Course**: CMPE 257 Machine Learning (Fall 2026)  
**Author**: Raj Dharmendra Kadvani (Student ID: 018283798)  
**Institution**: San Jose State University  
**Instructor**: Prof. Zara Hajihashemi  
**Teaching Assistant**: Aditya Hegde  

---

## Project Overview

In volleyball, an attack point (kill) rarely comes from an isolated hit. Instead, the outcome depends on a connected sequence of actions: how well the ball was passed (in-system vs out-of-system), what type of set was delivered, the attacker's court zone, and how many opponent blockers are contesting at the net.

While coaches traditionally spend hours reviewing match video to spot tendencies, manual scouting is time-consuming and makes it hard to systematically evaluate multi-action combinations across matches.

The goal of this project is to apply machine learning to structured volleyball rally data in order to:
1. Predict whether an attack sequence will result in a point (attack success / kill).
2. Compare linear baselines against non-linear tree ensembles using 5-fold `GroupKFold` cross-validation.
3. Extract interpretable, high-precision strategy rules from decision trees to verify recovery of structured tactical patterns.

This project is inspired by the research by Jan Van Haaren et al., *"Analyzing Volleyball Match Data from the 2014 World Championships Using Machine Learning Techniques"* (ACM SIGKDD 2016), adapted to a synthetic benchmark dataset structured according to the VREN schema.

---

## Dataset

This project uses a **synthetically generated benchmark dataset** (`data/vren_dataset.csv`, 1,632 possessions across 15 sequential match IDs `M01`–`M15`) structured after the open-source **VREN (Volleyball Rally Dataset with Expression Notation Language)** schema [Xia et al., arXiv:2209.13846]. Because `match_id` is assigned sequentially (`rally_id mod 15`) rather than drawn from real match logs, `GroupKFold` behaves similarly to a stratified 5-fold split. Attacks occur across `Zone_2`, `Zone_3`, `Zone_4`, and `Zone_6`.

### Feature Summary

| Feature Name | Type | Description |
|---|---|---|
| `match_id` | Categorical | Sequential match identifier (`rally_id mod 15`, used for GroupKFold) |
| `rally_id` | Integer | Rally index within each match |
| `round` | Integer | Possession round within rally (1 = serve receive attack, 2+ = transition) |
| `team` | Categorical | Attacking team identifier (`Team_A`, `Team_B`) |
| `serve_type` | Categorical | Serve technique (`Jump_Serve`, `Float_Serve`, `Topspin`) |
| `pass_rating` | Ordinal | Reception quality (`1 = Poor / Out-of-system`, `2 = Medium`, `3 = Perfect / In-system`) |
| `set_type` | Categorical | Set trajectory and tempo (`Quick`, `Outside`, `Slide`, `Pipe`, `High_Ball`, `Opposite`) |
| `set_zone` | Categorical | Net zone where set was placed (`Zone_2`, `Zone_3`, `Zone_4`) |
| `attack_type` | Categorical | Hitter stroke technique (`Hard_Spike`, `Tip`, `Roll_Shot`, `Tool_Block`, `Off_Speed`) |
| `attack_zone` | Categorical | Court zone of the attack (`Zone_2`, `Zone_3`, `Zone_4`, and `Zone_6` in the current benchmark file) |
| `num_blockers` | Integer | Number of opposing blockers at the net (`0`, `1`, `2`, `3`) |
| `block_touch` | Binary | Whether the defensive block touched the ball (`0 = No`, `1 = Yes`) |
| **`attack_success`** | **Binary (Target)** | **Possession outcome (`1 = Point Won / Kill`, `0 = Defended / Point Lost`)** |

**Data Leakage Prevention**: Features encoding terminal rally outcomes (such as error classifications, referee whistle reasons, or post-rally tags) are explicitly excluded from the feature matrix so models only train on information available before the attack concludes.

---

## Project Pipeline

```mermaid
flowchart TD
    A["Synthetic VREN-Schema Benchmark Dataset"] --> B["Data Loader & Leakage Audit (src/data_loader.py)"]
    B --> C["Feature Engineering (src/features.py)"]
    C --> D["Sequential GroupKFold Split (src/models.py)"]
    D --> E["Model Training & Cross-Validation"]
    E --> F1["Logistic Regression (Baseline)"]
    E --> F2["Decision Tree (Rule Extraction)"]
    E --> F3["Random Forest (Bagging)"]
    E --> F4["XGBoost / Gradient Boosting"]
    F1 & F2 & F3 & F4 --> G["Evaluation: Precision, Recall, F1, ROC-AUC (src/evaluate.py)"]
    F2 --> H["Strategy Rule Extraction (src/rule_extraction.py)"]
    H --> I["Tactical Insights & Streamlit Simulator (app.py)"]
```

---

## Feature Engineering

To capture domain knowledge from volleyball gameplay, several engineered features were created in `src/features.py`:
- `is_in_system`: Binary indicator for `pass_rating == 3` (perfect pass allowing all offensive tempo options).
- `is_out_of_system`: Binary indicator for `pass_rating == 1` (forces high-ball sets to the outside pins).
- `is_quick_attack`: Indicates fast-tempo sets (Quick, Slide) that test opposing middle blockers.
- `is_back_row`: Separates back-row pipe attacks (Zones 1, 5, 6) from front-row net attacks (Zones 2, 3, 4).
- `block_advantage`: Net difference against a standard double block (`2.0 - num_blockers`).
- `tempo_blocker_edge`: Interaction feature capturing quick tempo attacks executed against single or split blocks.

---

## Machine Learning Models & Optimization Pipeline

We implemented a systematic machine learning progression to compare model families, interaction features, ensembles, and threshold calibration:

1. **Baseline Suite**:
   - **Logistic Regression**: Linear benchmark and odds ratio estimation ($e^\beta$).
   - **Decision Tree**: White-box model for Phase 3 rule extraction.
   - **Random Forest**: 100-tree bagging ensemble.
   - **Gradient Boosting / XGBoost**: Iterative residual boosting.

2. **Step 3: Polynomial Feature Interactions**:
   - Generates non-linear cross-product interaction terms (e.g. `pass_rating * num_blockers`, `round * tempo`, `block_advantage * is_in_system`) to capture volleyball physics.

3. **Step 2: Hyperparameter Tuning**:
   - Regularized shrinkage ($L_1 / L_2$ penalties `reg_alpha`, `reg_lambda`), tree depth constraints (`max_depth=5`), and minimum leaf samples (`min_samples_leaf=4`) to prevent overfitting.

4. **Step 1: Stacking & Soft-Voting Ensembles**:
   - **Soft Voting Classifier**: Weighted blend of Tuned XGBoost (0.45) + Random Forest (0.40) + Logistic Regression (0.15).
   - **Stacking Classifier**: Base models feed out-of-fold probability predictions into a Logistic Regression meta-learner.

5. **Step 5: Optimal Decision Threshold Calibration**:
   - Optimizes the classification cutoff probability using Youden's J statistic ($J = \text{Sensitivity} + \text{Specificity} - 1$) on the ROC curve instead of assuming an arbitrary 0.50 threshold.

### Cross-Validation Strategy
To evaluate models without splitting identical sequential groups, we used **5-Fold `GroupKFold` cross-validation grouped by `match_id`** (note: because `match_id` in the synthetic benchmark is assigned round-robin mod 15, this operates similarly to a stratified 5-fold split rather than testing true cross-match generalization).

---

## Experimental Results & Model Comparison

Verified 5-fold `GroupKFold` results on `data/vren_dataset.csv` (*N* = 1,632 possessions, 45.9% kills / 54.1% defended; reproducing Table II of the final report via `notebooks/02_baseline_models.ipynb`):

| Stage / Model Architecture | Configuration | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
|---|---|---|---|---|---|---|
| **Majority-Class Baseline** | Always predict `0` (No Kill) | 0.541 ± 0.020 | 0.000 | 0.000 | 0.000 | 0.500 |
| **Logistic Regression** (Base) | 31 features, $C=1.0$ | 0.721 ± 0.023 | 0.714 | 0.654 | 0.683 | **0.786** |
| **Decision Tree** (Base) | CART, `max_depth=4` | 0.706 ± 0.019 | 0.718 | 0.601 | 0.651 | 0.764 |
| **Random Forest** (Base) | 100 trees, `max_depth=6` | 0.719 ± 0.025 | 0.726 | 0.626 | 0.671 | 0.780 |
| **XGBoost** (Base) | 100 trees, $\eta=0.08$ | 0.713 ± 0.020 | 0.734 | 0.588 | 0.652 | 0.770 |
| **+ Interactions: Logistic Reg.** | 37 features (Step 3) | **0.725 ± 0.019** | 0.716 | **0.663** | **0.688** | 0.783 |
| **+ Interactions: Decision Tree** | 37 features (Step 3) | 0.710 ± 0.021 | 0.713 | 0.619 | 0.661 | 0.772 |
| **+ Interactions: Random Forest** | 37 features (Step 3) | 0.721 ± 0.026 | 0.724 | 0.635 | 0.676 | 0.781 |
| **+ Interactions: XGBoost** | 37 features (Step 3) | 0.706 ± 0.022 | 0.723 | 0.584 | 0.645 | 0.771 |
| **+ Tuned Logistic Regression** | $C=0.5$, 37 features | 0.721 ± 0.018 | 0.713 | 0.656 | 0.683 | 0.784 |
| **+ Tuned Decision Tree** | `max_depth=5`, `min_leaf=12` | 0.698 ± 0.016 | 0.684 | 0.637 | 0.658 | 0.767 |
| **+ Tuned Random Forest** | 250 trees, `max_depth=8` | 0.721 ± 0.022 | 0.734 | 0.616 | 0.669 | 0.778 |
| **+ Tuned XGBoost** | `max_depth=5`, $\alpha=0.1, \lambda=1.5$ | 0.696 ± 0.029 | 0.704 | 0.587 | 0.639 | 0.763 |
| **Soft-Voting Ensemble** | 0.45 XGB / 0.40 RF / 0.15 LR | 0.716 ± 0.028 | 0.744 | 0.582 | 0.652 | 0.779 |
| **Stacking Classifier** | LR Meta-Learner ($\tau=0.50$) | 0.721 ± 0.027 | **0.746** | 0.595 | 0.661 | 0.782 |
| **Calibrated Stacking** | Youden Cutoff ($\tau=0.448, J=0.440$, pooled OOF) | **0.725** | 0.718 | 0.660 | **0.688** | 0.778 |

**Analytical Takeaway**: All models substantially outperform the 54.1% majority-class baseline. Logistic Regression with interaction terms (`72.5%` accuracy, `0.688` F1, `0.783` AUC, default $\tau = 0.5$) is the most reliable result; no model significantly outperforms it within fold variance (`±1.8%–2.9%`), and tuning slightly degraded XGBoost (`71.3% → 69.6%`).

**Known limitations of this evaluation:**
- *Threshold bias*: Calibrated Stacking's $\tau = 0.448$ was selected on the same pooled out-of-fold predictions used to report its metrics, so its `72.5%` / `0.688` F1 is optimistically biased. Nested threshold selection is future work.
- *Preprocessing*: `StandardScaler`/`OneHotEncoder` are fit on the full dataset before CV (`src/features.py`); this label-free leak has minimal effect but should be moved into a per-fold `Pipeline`.
- *Hardware variance*: XGBoost and the ensembles containing it vary by roughly `±0.5%` across CPUs/thread counts despite fixed seeds (an independent rerun gave Calibrated Stacking `72.0%`, $\tau = 0.418$). Logistic Regression, Decision Tree, and Random Forest reproduce exactly.

---

## Extracted Strategy Rules (Phase 3)

Traversing the fitted `Tuned Decision Tree` on the full dataset (in-sample, not validated on a held-out split) with support $\ge 3\%$ and precision $\ge 60\%$ in `src/rule_extraction.py` recovers planted synthetic tactical rules:

*(Note: Because `data/vren_dataset.csv` is synthetic, these extracted rules demonstrate that the pipeline can recover planted tactical structure rather than providing real-world empirical evidence about volleyball. Validating on true VREN match logs with real match boundaries is the primary future work.)*

- **Tree Rule 1 (In-System Fast Tempo vs. Reduced Block)**:  
  Standardized: `interact_pass_blockers > 1.14 AND tempo_blocker_edge > 0.97 AND attack_type_Off_Speed <= 0.50 AND round <= 1.03`  
  Raw equivalent: `pass_rating × (3 - num_blockers) > 5.0 AND tempo_blocker_edge == 1 AND attack_type != Off_Speed AND round <= 2`  
  $\rightarrow$ **In-Sample Kill Rate: 95.0%** *(Support: 10.5% of rallies; empirical `STRAT-01` `pass_rating == 3 & Quick/Slide & blockers <= 1`: **93.0%**, 13.2% support)*  
  *Tactical takeaway*: Fast tempo on in-system passes isolates the middle blocker and produces the highest-percentage scoring look.

- **Empirical Rule 2 (Tooling Against Triple Blocks — Descriptive In-Contact Pattern)**:  
  `IF (Opposing Blockers == 3 AND Attack Type == Tool_Block)`  
  $\rightarrow$ **Kill Rate: 29.8%** *(vs. **10.5%** for `Hard_Spike` against 3 blockers; **38.0%** vs. **32.6%** against $\ge 2$ blockers)*  
  *Note*: Because `Tool_Block` and `block_touch` reflect in-contact outcomes, this rule is descriptive rather than strictly pre-attack prescriptive.

- **Empirical Rule 3 (High-Risk Out-of-System Breakdown)**:  
  `IF (Pass Rating == 1 AND Set Type == High_Ball AND Blockers == 3)`  
  $\rightarrow$ **Kill Rate: 10.0%** *(Support: 4.9% of rallies)*  
  *Tactical takeaway*: Out-of-system high outside balls allow defense to form a triple block; hitters score higher via tips (`22.9%` against 3 blockers) or defensive resets.

---

## Repository Structure

```text
volleyball-attack-strategy/
├── README.md                      # Project documentation and summary
├── requirements.txt               # Dependencies (scikit-learn, xgboost, pandas, streamlit)
├── .gitignore                     # Git ignore rules for Python and local files
├── app.py                         # Streamlit interactive simulator
│
├── data/                          # Dataset files and schema
│   ├── README.md                  # Data dictionary and descriptions
│   └── vren_dataset.csv           # 1,632 synthetic possessions across 15 sequential match IDs
│
├── src/                           # Python source modules
│   ├── __init__.py
│   ├── data_loader.py             # Data loading and leakage prevention
│   ├── features.py                # Feature engineering functions
│   ├── models.py                  # Baseline models and GroupKFold CV
│   ├── evaluate.py                # Evaluation metrics and tables
│   └── rule_extraction.py         # Decision tree rule extraction algorithm
│
└── notebooks/                     # Jupyter notebooks
    ├── 01_exploratory_data_analysis.ipynb # Data inspection and EDA plots
    └── 02_baseline_models.ipynb           # Model training, CV, and rule mining
```

---

## How to Run

### 1. Clone the repository
```bash
git clone https://github.com/RajKadvani/Volleyball-attack-strategy-ml.git
cd Volleyball-attack-strategy-ml
```

### 2. Set up virtual environment and install dependencies
```bash
python -m venv venv
venv\Scripts\activate      # On Windows
# source venv/bin/activate  # On macOS/Linux

pip install -r requirements.txt
```

### 3. Run Jupyter Notebooks
Tested with Python 3.15.2 (pinned dependencies in `requirements.txt`). Notebook `02_baseline_models.ipynb` reproduces the full model comparison table in ~20–30 seconds:
```bash
jupyter notebook notebooks/01_exploratory_data_analysis.ipynb
jupyter notebook notebooks/02_baseline_models.ipynb
```

### 4. Run the Streamlit Interactive Tactical Simulator
The Streamlit app is an illustrative simulator: its kill probabilities come from hand-set logistic weights chosen to reflect the patterns in the analysis. It does not load or run the trained models.
```bash
streamlit run app.py
```

---

## References

1. Jan Van Haaren, Horesh Ben Shitrit, Jesse Davis, and Pascal Fua. *"Analyzing Volleyball Match Data from the 2014 World Championships Using Machine Learning Techniques."* In *Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining (KDD '16)*, pp. 273–282, 2016. https://doi.org/10.1145/2939672.2939725
2. Haotian Xia, Ryan Tracy, Yixuan Zhao, Emma Fraisse, Yanzhi Wang, and Linda Petzold. *"VREN: Volleyball Rally Dataset with Expression Notation Language."* *arXiv preprint arXiv:2209.13846*, 2022. https://arxiv.org/abs/2209.13846
3. VREN Dataset Repository: https://github.com/haotianxia/VREN
