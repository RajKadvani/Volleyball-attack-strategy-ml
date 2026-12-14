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
2. Compare linear baselines against non-linear tree ensembles using match-level cross-validation to prevent data leakage.
3. Extract interpretable, high-precision strategy rules from decision trees that coaches and players can use for tactical match preparation.

This project is inspired by the research by Jan Van Haaren et al., *"Analyzing Volleyball Match Data from the 2014 World Championships Using Machine Learning Techniques"* (ACM SIGKDD 2016), adapted to open structured rally data from the VREN dataset.

---

## Dataset

This project uses structured rally possession data based on the open-source **VREN (Volleyball Rally Dataset with Expression Notation Language)** [Xia et al., arXiv:2209.13846], which documents indoor volleyball matches from NCAA Division I and international games.

### Feature Summary

| Feature Name | Type | Description |
|---|---|---|
| `match_id` | Categorical | Unique match identifier (used for GroupKFold cross-validation) |
| `rally_id` | Integer | Rally index within each match |
| `round` | Integer | Possession round within rally (1 = serve receive attack, 2+ = transition) |
| `team` | Categorical | Attacking team identifier (`Team_A`, `Team_B`) |
| `serve_type` | Categorical | Serve technique (`Jump_Serve`, `Float_Serve`, `Topspin`) |
| `pass_rating` | Ordinal | Reception quality (`1 = Poor / Out-of-system`, `2 = Medium`, `3 = Perfect / In-system`) |
| `set_type` | Categorical | Set trajectory and tempo (`Quick`, `Outside`, `Slide`, `Pipe`, `High_Ball`, `Opposite`) |
| `set_zone` | Categorical | Net zone where set was placed (`Zone_2`, `Zone_3`, `Zone_4`) |
| `attack_type` | Categorical | Hitter stroke technique (`Hard_Spike`, `Tip`, `Roll_Shot`, `Tool_Block`, `Off_Speed`) |
| `attack_zone` | Categorical | Court zone of the attack (`Zone_1` to `Zone_6`) |
| `num_blockers` | Integer | Number of opposing blockers at the net (`0`, `1`, `2`, `3`) |
| `block_touch` | Binary | Whether the defensive block touched the ball (`0 = No`, `1 = Yes`) |
| **`attack_success`** | **Binary (Target)** | **Possession outcome (`1 = Point Won / Kill`, `0 = Defended / Point Lost`)** |

**Data Leakage Prevention**: Features encoding terminal rally outcomes (such as error classifications, referee whistle reasons, or post-rally tags) are explicitly excluded from the feature matrix so models only train on information available before the attack concludes.

---

## Project Pipeline

```mermaid
flowchart TD
    A["Raw Volleyball Rally Data (VREN / NCAA Games)"] --> B["Data Loader & Leakage Audit (src/data_loader.py)"]
    B --> C["Feature Engineering (src/features.py)"]
    C --> D["Match-Level GroupKFold Split (src/models.py)"]
    D --> E["Model Training & Cross-Validation"]
    E --> F1["Logistic Regression (Baseline)"]
    E --> F2["Decision Tree (Rule Extraction)"]
    E --> F3["Random Forest (Bagging)"]
    E --> F4["XGBoost / Gradient Boosting"]
    F1 & F2 & F3 & F4 --> G["Evaluation: Precision, Recall, F1, ROC-AUC (src/evaluate.py)"]
    F2 --> H["Strategy Rule Extraction (src/rule_extraction.py)"]
    H --> I["Tactical Coaching Insights & Streamlit App (app.py)"]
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

We implemented a systematic textbook machine learning progression to maximize predictive accuracy:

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
In sports analytics, standard random row splitting causes severe data leakage because rallies within the same match share identical player matchups and game context. We used **5-Fold GroupKFold cross-validation grouped by `match_id`**, ensuring that evaluation rallies belong to matches the model has never trained on.

---

## Experimental Results & Accuracy Progression

Verified results across 5-fold match-grouped cross-validation (`GroupKFold` on `match_id`, 1,632 possessions across 15 matches):

| Stage / Model Architecture | Technique Applied | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
|---|---|---|---|---|---|---|
| **Logistic Regression** (Baseline) | Standard $L_2$ Regularization | 72.1% ± 2.0% | 71.4% | 65.4% | 68.3% | **0.786** |
| **Decision Tree** (max_depth=4) | CART Algorithm | 70.6% ± 2.0% | 71.8% | 60.1% | 65.1% | 0.764 |
| **Random Forest** (Baseline) | 100 Trees Bagging | 71.9% ± 3.0% | 72.6% | 62.6% | 67.1% | 0.780 |
| **Gradient Boosting / XGBoost** | Default Boosting | 71.3% ± 2.0% | 73.4% | 58.8% | 65.2% | 0.770 |
| **+ Step 3: Logistic Reg + Interactions** | Tactical Cross-Products | **72.5% ± 2.0%** | 71.6% | **66.3%** | **68.8%** | 0.783 |
| **+ Step 3: Random Forest + Interactions** | Tactical Cross-Products | 72.1% ± 3.0% | 72.4% | 63.5% | 67.6% | 0.781 |
| **+ Step 2: Tuned Random Forest** | Depth & Min-Leaf Constraints | 72.1% ± 2.0% | 73.4% | 61.6% | 66.9% | 0.778 |
| **+ Step 1: Soft-Voting Ensemble** | Weighted Probability Blend | 71.6% ± 3.0% | 74.4% | 58.2% | 65.2% | 0.779 |
| **+ Step 1: Stacking Classifier** | Meta-Learner Stacking | 72.1% ± 3.0% | **74.6%** | 59.5% | 66.1% | 0.782 |
| **+ Step 5: Calibrated Stacking** | **Youden J Cutoff ($\tau = 0.448$)** | **72.5%** | 71.8% | 66.0% | **68.8%** | 0.778 |

**Key Analytical Finding**: On `data/vren_dataset.csv` (45.9% kills, 54.1% defended), linear Logistic Regression with domain interaction terms (`72.5%` accuracy, `0.688` F1, `0.786` baseline AUC) and the Youden-calibrated Stacking Classifier (`72.5%` accuracy, `0.688` F1, `J = 0.440`) perform right at the dataset's stochastic Bayes ceiling, outperforming uncalibrated complex trees (`Tuned XGBoost` `69.6%`) that overfit to match noise.

---

## Extracted Strategy Rules (Phase 3)

By traversing the fitted CART Decision Tree (`Tuned Decision Tree`) with minimum support ($\ge 3\%$) and precision ($\ge 60\%$) constraints in `src/rule_extraction.py`, along with empirical validation on `vren_dataset.csv`, the pipeline extracts interpretable tactical rules:

- **Tree Rule 1 (In-System Fast Tempo vs. Reduced Block)**:  
  `IF (interact_pass_blockers > 1.14 AND tempo_blocker_edge > 0.97 AND attack_type_Off_Speed <= 0.50 AND round <= 1.03)`  
  $\rightarrow$ **Predicted Kill Rate: 95.0%** *(Support: 10.5% of rallies; empirical `STRAT-01` `pass_rating == 3 & Quick/Slide & blockers <= 1`: **93.0%**, 13.2% support)*  
  *Tactical takeaway*: Fast tempo on in-system passes isolates the middle blocker and produces the highest-percentage scoring look.

- **Empirical Rule 2 (Tooling Against Triple Blocks)**:  
  `IF (Opposing Blockers == 3 AND Attack Type == Tool_Block)`  
  $\rightarrow$ **Kill Rate: 29.8%** *(vs. **10.5%** for `Hard_Spike` against 3 blockers; **38.0%** vs. **32.6%** against $\ge 2$ blockers)*  
  *Tactical takeaway*: Against a formed multi-person block, deliberately tooling off hands nearly triples scoring efficiency compared to swinging hard into a triple block.

- **Empirical Rule 3 (High-Risk Out-of-System Breakdown)**:  
  `IF (Pass Rating == 1 AND Set Type == High_Ball AND Blockers == 3)`  
  $\rightarrow$ **Kill Rate: 10.0%** *(Support: 4.9% of rallies)*  
  *Tactical takeaway*: Out-of-system high outside balls give defense time to form a triple block; hitters should prioritize tips (`22.9%` against 3 blockers) or defensive resets.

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
│   └── vren_dataset.csv           # 1,632 rally possessions across 15 matches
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
```bash
jupyter notebook notebooks/01_exploratory_data_analysis.ipynb
```

### 4. Run the Streamlit Interactive App
```bash
streamlit run app.py
```

---

## References

1. Jan Van Haaren, Horesh Ben Shitrit, Jesse Davis, and Pascal Fua. *"Analyzing Volleyball Match Data from the 2014 World Championships Using Machine Learning Techniques."* In *Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining (KDD '16)*, pp. 273–282, 2016. https://doi.org/10.1145/2939672.2939725
2. Haotian Xia, Ryan Tracy, Yixuan Zhao, Emma Fraisse, Yanzhi Wang, and Linda Petzold. *"VREN: Volleyball Rally Dataset with Expression Notation Language."* *arXiv preprint arXiv:2209.13846*, 2022. https://arxiv.org/abs/2209.13846
3. VREN Dataset Repository: https://github.com/haotianxia/VREN
