# Volleyball Rally & Attack Strategy Dataset

This directory contains the benchmark dataset and schema documentation used for analyzing and discovering successful volleyball attack strategies.

## Dataset Provenance & Overview

- **File**: `data/vren_dataset.csv` (**1,632 offensive possessions**, 13 columns)
- **Provenance**: This file contains **1,632 synthetically generated volleyball possessions** designed to follow the structure and feature vocabulary of the **VREN (Volleyball Rally Dataset with Expression Notation Language)** schema [Xia et al., *arXiv:2209.13846*, 2022]. It is **not** the original raw VREN match dataset, and the data generation script is not included in this static benchmark release.
- **Match Grouping Caveat**: `match_id` (`M01`–`M15`, 108–109 rows per match) is assigned sequentially (`rally index mod 15`) rather than drawn from distinct real match logs. Consequently, `GroupKFold` on `match_id` behaves similarly to a stratified 5-fold split rather than testing true cross-match generalization.
- **Court Zone Coverage**: Attacks in this dataset occur in `Zone_2`, `Zone_3`, `Zone_4`, and `Zone_6` (back-row pipe). `Zone_1` and `Zone_5` do not appear in the generated records.

## Schema & Feature Dictionary

| Feature Name | Type | Description | Values / Range |
|---|---|---|---|
| `match_id` | Categorical / ID | Sequential match identifier (`rally_id mod 15`) | `M01`–`M15` |
| `rally_id` | Integer | Sequential possession index | `1`–`1632` |
| `round` | Integer | Possession round within rally (`1` = serve-receive, `2+` = transition) | `1`, `2`, `3`, `4` |
| `team` | Categorical | Attacking team identifier | `Team_A`, `Team_B` |
| `serve_type` | Categorical | Type of serve initiating the rally | `Jump_Serve`, `Float_Serve`, `Topspin` |
| `pass_rating` | Ordinal | Reception / pass quality | `1` (Poor), `2` (Medium), `3` (Perfect / In-system) |
| `set_type` | Categorical | Trajectory and tempo of set | `Quick`, `Outside`, `Slide`, `Pipe`, `High_Ball`, `Opposite` |
| `set_zone` | Categorical | Net zone where set was delivered | `Zone_2`, `Zone_3`, `Zone_4` |
| `attack_type` | Categorical | Spiker offensive stroke execution | `Hard_Spike`, `Tip`, `Roll_Shot`, `Off_Speed`, `Tool_Block` |
| `attack_zone` | Categorical | Court zone from which attack was launched | `Zone_2`, `Zone_3`, `Zone_4`, `Zone_6` |
| `num_blockers` | Integer | Number of opposing blockers contesting the net (`0` has `n=56`) | `0`, `1`, `2`, `3` |
| `block_touch` | Binary | Whether defensive block touched the ball (in-contact attribute) | `0` (No), `1` (Yes) |
| `attack_success` | Binary (Target) | Whether the attacking possession won the point | `1` (Kill: 749 / 45.9%), `0` (Defended: 883 / 54.1%) |

## Methodological Notes
1. **Terminal Leakage Removal**: Post-rally columns (e.g., `win_reason`, `lose_reason`, `referee_call`) are excluded in `src/data_loader.py`.
2. **In-Contact Features**: `block_touch` and `attack_type = Tool_Block` encode information realized during or after net contact rather than strictly pre-attack state; decision rules using them should be interpreted as descriptive rather than prescriptive.
