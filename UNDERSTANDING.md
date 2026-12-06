# UNDERSTANDING.md — Superhero Intelligence System

Written before any code. Sources: `CLAUDE.md`, `PLAN.md`, `Assignment 03.pdf`, and a read-only look at `train.csv` / `test.csv`.

---

## A. The project as one cause → effect story

1. **Problem.** We want to know: *can six ability scores (intelligence, strength, speed, durability, power, combat) tell a hero from a villain?*
2. **Raw data is messy** → some scores are `0` (which means "unknown", not "zero ability"), and some characters are missing most of their scores. **So we clean** both files with the *same four rules*: inspect → remove duplicates → turn 0/blank into NaN → drop rows with 3 or more missing scores.
3. **Cleaning gives two datasets:**
   - **Set A** = cleaned train.csv, every character (Good, Bad, Neutral, blank). Used for clustering, where labels aren't needed.
   - **Set B** = cleaned train.csv **and** test.csv, only Good (0 = Hero) and Bad (1 = Villain). Used for prediction, because prediction needs a yes/no target.
4. **Task 1 (Set B):** a Baseline (always guesses the most common class), a Decision Tree and KNN learn hero vs villain on train.csv. Settings are picked with 5-fold cross-validation, then each model is scored **once** on test.csv. → We find out whether the scores carry *any* signal beyond guessing.
5. **Task 2 (Set A):** with no labels, K-Means and Agglomerative clustering look for natural groups of characters. **Only afterwards** do we look at alignment inside each group. → We find out whether villains naturally gather in one group.
6. **Task 3 (Set B):** two small neural networks (A: 1 hidden layer, B: 2 hidden layers) attempt the same prediction, trained on 80% of train and checked on a 20% validation part, then scored once on test. → We find out whether a deeper network helps.
7. **Final ranking:** all 5 predictors (Baseline, DT, KNN, Net A, Net B) are ranked by test Macro-F1 → this answers the opening question.

---

## B. Hard rules (never break these)

| Area | Rule |
|---|---|
| Inputs | Exactly 6 columns: `intelligence_score, strength_score, speed_score, durability_score, power_score, combat_score`. |
| Target | `alignment` (Good → 0, Bad → 1). `name` is a label only, never an input. |
| Banned columns | `overall_score` (made from the 6 scores, so it leaks), `history_text`, `powers_text`, `superpowers`, every `has_…` column, and every other column (incl. `id`, `prompt`). |
| Test set | Don't merge train and test. Don't make our own train/test split (only the 80/20 validation split inside train for Task 3). test.csv is scored only once, at the end of Task 1 and Task 3. Never `.fit()` / `.fit_transform()` on test. Never choose settings from test scores. |
| Leakage | Imputer (median) and scaler are fitted on training data only, inside a `Pipeline` in Task 1. Clustering never sees alignment until T8 / Q8. |
| Seeds | `random_state=42` everywhere it exists; `tf.keras.utils.set_random_seed(42)` before each network. |
| Tools | pandas, numpy, scikit-learn, SciPy, matplotlib, seaborn, TensorFlow/Keras only. |
| Banned techniques | Class weights, over/undersampling, extra features, dropout, extra layers/neurons, changing any fixed setting. |
| Presentation | Fixed hex colours; every G/T has a title, axis labels, legend (if >1 colour) and a 1–2 sentence caption; confusion matrices = rows actual, columns predicted, Good then Bad, counts in every cell. |
| Metrics | Main metric = Macro-F1. Clustering = Silhouette, Davies–Bouldin, Calinski–Harabasz + ARI (never accuracy/precision/recall). |

---

## C. Milestones

### M0 — Setup
- **Build:** folder layout (`data/train.csv`, `data/test.csv`, `figures/`), notebook `superhero_project.ipynb`, imports, `RANDOM_STATE = 42`, colour constants, `FEATURES` list.
- **Produces:** nothing graded yet.

### M1 — Data preparation (10 marks)
- **Build:** steps 1–4 on both files: inspect → drop duplicate names (within a file keep first; name in both files → drop from train; exact match only) → `pd.to_numeric(errors="coerce")`, 0 and blank → NaN (count each) → drop rows with ≥ 3 NaN scores. No filling yet (median fill happens inside pipelines, fitted on train only). Then build Set A and Set B, counting removed Neutral and blank rows per file.
- **Produces:** **T1** (shape, columns, dtypes, missing counts, 0s/blanks turned into NaN), **T2** (rows after each step).

### M2 — Task 1: Classification (25 marks)
- **Settings:**
  - Baseline: `DummyClassifier(strategy="most_frequent")`.
  - Decision Tree: `SimpleImputer(median)` → `DecisionTreeClassifier(criterion="gini", random_state=42)`; grid `max_depth` ∈ {3, 5, 7, 10, None}, `min_samples_leaf` ∈ {1, 5, 10} (15 combos).
  - KNN: `SimpleImputer(median)` → `StandardScaler` → `KNeighborsClassifier(metric="euclidean")`; grid `n_neighbors` ∈ {3, 5, 7, 9, 11, 15}, `weights` ∈ {uniform, distance} (12 combos).
  - Search: `GridSearchCV(pipe, grid, cv=StratifiedKFold(5, shuffle=True, random_state=42), scoring="f1_macro", refit=True)` on train only.
- **Rules:** winner = highest test Macro-F1 (gap < 0.01 → higher Villain recall); "useful" = beats Baseline; overfit = train − test Macro-F1 > 0.10.
- **Produces:** **G1** class counts, **G2** CM Decision Tree, **G3** CM KNN, **G4** metric bars; **T3** class counts/%, **T4** best settings + CV Macro-F1, **T5** results; **Q1–Q4**.

### M3 — Task 2: Clustering (25 marks)
- **Settings:** Set A, 6 scores → `SimpleImputer(median)` → `StandardScaler` (fitted on Set A) → `X_scaled`. `KMeans(n_clusters=k, n_init=10, random_state=42)` for k = 2…8 (save inertia + Silhouette). Final k = highest Silhouette (tie at 3 decimals → smaller k). `AgglomerativeClustering(n_clusters=k, linkage="ward")`. Metrics on `X_scaled` + `adjusted_rand_score`. Renumber clusters by mean of the 6 original (imputed) scores, lowest = Cluster 1, tab10 colours. `PCA(n_components=2, random_state=42)` fitted once. SciPy `linkage(..., "ward")` → `dendrogram(truncate_mode="lastp", p=30)` + dashed cut line. Alignment mix only at the end.
- **Produces:** **G5** elbow, **G6** silhouette vs k, **G7** dendrogram, **G8/G9** PCA scatter, **G10/G11** profiles; **T6** metrics + wins + ARI, **T7** profiles + names, **T8** alignment mix; **Q5–Q8**.

### M4 — Task 3: Neural networks (25 marks)
- **Settings:** `train_test_split(X_train, y_train, test_size=0.2, stratify=y_train, random_state=42)`; imputer + scaler fitted on the 80% only. Seed 42 before each build.
  - Net A: 6 → Dense(8, relu) → Dense(1, sigmoid) = 65 params.
  - Net B: 6 → Dense(16, relu) → Dense(8, relu) → Dense(1, sigmoid) = 257 params.
  - `binary_crossentropy`, `Adam(learning_rate=0.001)`, metric accuracy, `batch_size=32`, `epochs=200`, `EarlyStopping(monitor="val_loss", patience=15, restore_best_weights=True)`. Threshold 0.5 → Villain.
  - Evaluate train / val / test: Accuracy, Macro-F1, log loss (val, test), per-class P/R/F1 + CM on test.
- **Rules:** "deeper improved" only if B ≥ A + 0.01 test Macro-F1; overfit = gap > 0.10 or val loss rising while train loss falls. Note DT/KNN used 100% of train, networks 80%.
- **Produces:** **G12** architecture diagrams (drawn by hand/tool), **G13/G14** loss curves, **G15** CMs, **G16** all-5-model bars; **T9** settings + best epoch, **T10** results by split; **Q9–Q11**.

### M5 — Final ranking and checks
- **Build:** ranking by test Macro-F1 (tie < 0.01 → Villain recall), full checklist, Restart & Run All.
- **Produces:** **T11** final ranking, **Q12** two limitations.

---

## D. What the data actually contains (read-only check)

| | train.csv | test.csv |
|---|---|---|
| Shape | 1158 rows × 83 cols | 290 rows × 83 cols |
| Same columns in both? | yes | yes |
| `alignment` | Good 641 · Bad 358 · Neutral 93 · blank 66 | Good 154 · Bad 91 · Neutral 31 · blank 14 |
| Duplicate names inside file | 0 (also 0 ignoring case/spaces) | 0 |
| Names in both files | 0 | 0 |

**The 6 score columns:** all are `int64`, all values within 0–100, **no blanks, no non-numeric values**. Missing values are coded **only as 0**:

| Column | train 0s | train blanks | test 0s | test blanks |
|---|---|---|---|---|
| intelligence_score | 85 | 0 | 20 | 0 |
| strength_score | 91 | 0 | 22 | 0 |
| speed_score | 86 | 0 | 20 | 0 |
| durability_score | 87 | 0 | 20 | 0 |
| power_score | 57 | 0 | 14 | 0 |
| combat_score | 85 | 0 | 20 | 0 |

Zeros per row (train): 0 → 1064 rows, 1 → 7, 2 → 1, 3 → 1, 5 → 31, 6 → 54. Test: 0 → 268, 1 → 2, 5 → 6, 6 → 14. So the "≥ 3 missing" rule removes almost exactly the "all/most unknown" characters.

**Expected row counts** (preliminary, to be confirmed by the notebook): train 1158 → 1158 (no duplicates) → 1072 after weak rows = **Set A 1072**; **Set B train 916** (588 Good, 328 Bad; removes 93 Neutral + 63 blank); test 290 → 290 → 270 → **Set B test 225** (137 Good, 88 Bad; removes 31 Neutral + 14 blank).

**Mismatches / things to note**
1. **File location:** the CSVs are in the project root, not in `data/`. The brief requires `data/train.csv` and `data/test.csv`; in M0 we must move or copy them (needs your OK).
2. **Step 2 removes nothing:** there are no duplicate names, either within a file or across files. The step still has to be coded and reported in T2 (counts stay the same).
3. **No blanks in scores:** the "blank → NaN" count in T1 will be 0 for every column; only zeros become NaN.
4. **`overall_score` is a text column** containing values like `"-"`. Doesn't matter because we never use it.
5. **Two extra columns not in the brief: `id` and `prompt`** (prompt looks like `"hero: …"`, which could reveal the label). Banned anyway under "every other column".
6. Class imbalance: about 64% Good / 36% Bad in Set B, which is why Macro-F1 matters.

---

## E. Open questions before starting

1. **Moving the CSVs:** OK to create `data/` and **move** `train.csv` / `test.csv` into it (or would you prefer copies)?
2. **Folder name:** CLAUDE.md shows `my_project/` as the root. Should we keep working directly in `AI-Assignment-3/` (treating it as `my_project/`), or create a `my_project/` subfolder?
3. **Baseline and NaNs:** PLAN says "keep it simple". Proposal: put the Baseline in a Pipeline as `SimpleImputer(median)` → `DummyClassifier`, so it follows the same pattern as the others (Dummy ignores X anyway). OK?
4. **G12 (architecture diagrams):** the brief says hand-drawn or any drawing tool. Should we leave a placeholder for you to insert the image, or draw it with matplotlib boxes and arrows?
5. **Train Macro-F1 for the Baseline (T5):** we'll compute it the same way (refit on all of train, score on train). Just confirming that's what you expect.
