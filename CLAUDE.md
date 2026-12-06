# CLAUDE.md — Superhero Intelligence System (AI Assignment 03)

## Context
- University ML assignment, group of 2. Deadline: **06 Dec 2026, 11:59 PM (PKT)**. Late penalties start at 10% within 5 minutes.
- The teacher allowed AI help **on condition that both students can explain everything at the demo**. So:
  - Write clear, simple code. No clever one-liners.
  - Put a short markdown cell before every code cell: **what** it does and **why**.
  - After finishing each milestone, give the students a plain-language summary in cause → effect style ("we did X, because Y, which produces Z, which feeds into W").
  - Never hide a step inside a helper the students won't understand.
- Full step-by-step plan: `PLAN.md`. Follow it in order and tick off milestones.

## Project layout (mandatory)
```
my_project/
├── superhero_project.ipynb   # single notebook, all tasks
├── data/
│   ├── train.csv
│   └── test.csv
└── figures/                  # optional: saved G1–G16 PNGs
```
Read the data with `pd.read_csv("data/train.csv")` and `pd.read_csv("data/test.csv")`.
Dataset source: https://huggingface.co/datasets/jrtec/Superheroes (all publishers, do NOT filter).

## Hard rules (breaking any of these loses marks)
1. **Inputs = exactly 6 columns**: `intelligence_score, strength_score, speed_score, durability_score, power_score, combat_score`.
2. **Target** = `alignment` (Good / Bad / Neutral / blank). `name` = label only, never an input.
3. **Never use** `overall_score` (it leaks the answer), text columns (`history_text`, `powers_text`, `superpowers`), any `has_…` column, or any other column.
4. **Do NOT merge** train and test. **Do NOT make your own train/test split** (the only split allowed is the 80/20 validation split inside train for Task 3).
5. **test.csv is opened for scoring only once**, at the end of Task 1 and Task 3. Never `.fit()` or `.fit_transform()` on test data. Never pick settings based on test scores.
6. **Clustering never sees alignment** until after the clusters exist (T8 / Q8 only).
7. `random_state=42` in every function that accepts it. Neural networks: `tf.keras.utils.set_random_seed(42)`.
8. Allowed tools only: pandas, numpy, scikit-learn, SciPy, matplotlib, seaborn, TensorFlow/Keras.
9. Not allowed: class weights, oversampling, undersampling, extra features, dropout, extra layers/neurons, changing the fixed settings.
10. Imputer, scaler and model go inside a scikit-learn `Pipeline` (Task 1).

## Fixed colours (hex)
| Item | Colour |
|---|---|
| Hero / Good | `#1F5FBF` |
| Villain / Bad | `#D62839` |
| Baseline | `#9E9E9E` |
| Decision Tree | `#2E7D32` |
| KNN | `#F9A825` |
| Network A | `#6A1B9A` |
| Network B | `#00838F` |
| Clusters | `tab10` order (Cluster 1 = 1st tab10 colour, Cluster 2 = 2nd, …) |

## Every graph and table
- Title, labelled axes, and a legend if there's more than one colour.
- 1–2 sentences under it (markdown cell): what it shows plus the conclusion.
- Number them **G1–G16** and **T1–T11** exactly as in the brief (see PLAN.md).

## Confusion matrix format (G2, G3, G15)
- Rows = actual, columns = predicted. Order: **Good (Hero, 0)** then **Bad (Villain, 1)**.
- Show the count in every cell. Layout: `[[TN, FP], [FN, TP]]` with Villain = positive class.

## Metrics conventions
- Main metric everywhere for classification = **Macro-F1** (`f1_score(..., average="macro")`).
- Use `classification_report(y_true, y_pred, digits=3)`.
- Clustering: Silhouette, Davies–Bouldin, Calinski–Harabasz (all on the scaled data) plus ARI between K-Means and Agglomerative. Never accuracy/precision/recall for clustering.

## Working style for Claude Code
- Build the notebook milestone by milestone (PLAN.md). Run each section and check the outputs before moving on.
- Don't make up numbers in the written answers (Q1–Q12). Pull them from actual printed outputs.
- If the real data contradicts the brief (e.g., column names differ), stop and tell the students. Don't silently work around it.
- At the end, run the full notebook top to bottom (Restart & Run All) to prove it's reproducible.
