# PLAN.md — Superhero Intelligence System: Milestones

**Question the project answers:** can six ability scores tell a hero from a villain?
**Total:** Data Prep 10 + Task 1 25 + Task 2 25 + Task 3 25 marks.
**Deadline:** 06 Dec 2026, 11:59 PM. Aim to finish by ~8 PM for buffer.

## The story (read first)
Messy raw data → **clean it the same way in both files** → produces **Set A** (everyone, train only) and **Set B** (Good/Bad only, train + test).
Set B → **Task 1**: Baseline, Decision Tree and KNN learn hero vs villain → one test score each.
Set A → **Task 2**: with no labels, K-Means and Agglomerative find natural groups → afterwards we check whether any group is mostly villains.
Set B → **Task 3**: two small neural networks try the same prediction → compare shallow vs deep.
Finally → **rank all 5 predictors** on test.csv → answers the question.

## Suggested split (2 people)
| Person | Owns | Starts |
|---|---|---|
| P1 | M0, M1 (cleaning), M2 (Task 1) | Immediately |
| P2 | M3 (Task 2), M4 (Task 3) | After M1 is done (needs Set A / B) |
| Both | M5 (final ranking, report, demo prep) | At the end |

Each person must still be able to explain the other's part at the demo.

---

## M0 — Setup
- [ ] Create the `my_project/` structure (see CLAUDE.md). Put `train.csv` and `test.csv` in `data/`.
- [ ] Notebook `superhero_project.ipynb`. Imports, `RANDOM_STATE = 42`, colour constants, `FEATURES` list of the 6 score columns.

**Demo, be ready to explain:** why we fix a random seed (reproducibility).

---

## M1 — Section 2: Data Preparation (10 marks)
Apply steps 1–4 to **both** files in exactly the same way. Count rows after every step.

1. **Inspect.** For each file: shape, column names, dtypes, missing counts. Goes into **T1**.
2. **Remove duplicates.**
   - Same `name` twice within one file → keep the first.
   - A `name` that appears in both files → remove it from **train.csv**.
   - "Captain X" and "Captain X (Film)" are different characters → keep both (exact name match only).
3. **Mark missing.** Convert the 6 scores to numeric (`pd.to_numeric(errors="coerce")`). Turn blanks and **0 → NaN** (0 means "unknown", not "no ability"). Count how many 0s and how many blanks became NaN per column → add to **T1**.
4. **Remove weak rows.** Drop rows with **≥ 3 of the 6 scores missing**.
5. **Fill gaps.** Don't do this now. It happens later, *inside each Pipeline*, with `SimpleImputer(strategy="median")` fitted on training data only.

Build the two datasets:
- **Clean Set A:** cleaned train.csv, all characters (any alignment, including blank). Used for Task 2.
- **Clean Set B:** cleaned train.csv **and** test.csv, only `alignment` ∈ {Good, Bad}. Target: Good → 0, Bad → 1. Report how many Neutral and how many blank rows were removed (per file).

**T2 – rows after each step:**
| Step | train.csv | test.csv |
|---|---|---|
| Loaded | | |
| After step 2 (duplicates) | | |
| After step 4 (weak rows) | | |
| Clean Set A | | not used |
| Clean Set B | | |

**Demo, be ready to explain:** why 0 → NaN; why the median (not pulled by outliers); why ≥ 3 missing gets dropped (too much guessing); why overall_score leaks the answer; why the imputer is fitted only on train (the test must stay unseen = data leakage).

---

## M2 — Task 1: Classification (25 marks)
Data: Clean Set B. `X_train`/`y_train` from train, `X_test`/`y_test` from test.

| Model | Pipeline (order) | Grid | Fixed |
|---|---|---|---|
| Baseline | `DummyClassifier` | none | `strategy="most_frequent"` |
| Decision Tree | `SimpleImputer(median)` → `DecisionTreeClassifier` | `max_depth`: 3, 5, 7, 10, None · `min_samples_leaf`: 1, 5, 10 (15 combos) | `criterion="gini"`, `random_state=42` |
| KNN | `SimpleImputer(median)` → `StandardScaler` → `KNeighborsClassifier` | `n_neighbors`: 3, 5, 7, 9, 11, 15 · `weights`: uniform, distance (12 combos) | `metric="euclidean"` |

Search (DT and KNN):
`GridSearchCV(pipe, grid, cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42), scoring="f1_macro", refit=True)` fitted on train only.
The Baseline still needs an imputer if NaNs are present (or fit it on y only; Dummy ignores X). Keep it simple.

Steps: fit on train → best params and best CV macro-F1 (**T4**) → train macro-F1 (refitted model on all of train) → predict test **once** → metrics.

**Deliverables**
- **G1** Class counts: Good vs Bad bars, train and test side by side, % labels, hero/villain colours.
- **G2** Confusion matrix, Decision Tree. **G3** Confusion matrix, KNN. Required format.
- **G4** Grouped bars: Accuracy, Macro-Precision, Macro-Recall, Macro-F1 for the 3 models, y from 0 to 1, model colours.
- **T3** Class counts and % per file. **T4** Best settings and best CV macro-F1.
- **T5** Per model: Train Macro-F1, Accuracy, Precision/Recall/F1 Hero, Precision/Recall/F1 Villain, Macro-F1 (test).

**Rules for answers**
- Winner = highest test Macro-F1. If the gap is < 0.01, higher Villain recall wins.
- "Useful" only if test Macro-F1 > Baseline's.
- Overfitting if Train Macro-F1 − Test Macro-F1 > 0.10.

**Answer:** Q1 winner with numbers · Q2 did both beat the Baseline, by how much · Q3 which class is harder (use the CMs) · Q4 overfitting (train–test gap).

**Demo, be ready to explain:** how a tree splits; what max_depth / min_samples_leaf control; why KNN needs scaling but the tree doesn't; what 5-fold stratified CV does; why macro-F1 instead of accuracy (class imbalance); reading TN/FP/FN/TP.

---

## M3 — Task 2: Clustering (25 marks)
Data: Clean Set A, 6 scores only. No alignment, no test.csv.

1. `SimpleImputer(median)` → `StandardScaler()`, fitted on Set A → `X_scaled`.
2. `KMeans(n_clusters=k, n_init=10, random_state=42)` for k = 2…8. Save inertia and Silhouette.
3. **Final k** = highest Silhouette (tie to 3 decimals → smaller k). The elbow is only described.
4. `AgglomerativeClustering(n_clusters=k, linkage="ward")` with the same k.
5. Metrics for both on `X_scaled`: Silhouette ↑, Davies–Bouldin ↓, Calinski–Harabasz ↑. `adjusted_rand_score(kmeans_labels, agglo_labels)`.
6. **Renumber clusters:** the mean of the 6 original (0–100, imputed) scores per cluster, sorted ascending → lowest = Cluster 1. tab10 colours in that order, in every graph.
7. `PCA(n_components=2, random_state=42)` fitted **once** on `X_scaled`, used for both scatter plots. Axis labels include % variance explained.
8. Dendrogram: `scipy linkage(X_scaled, method="ward")` → `dendrogram(..., truncate_mode="lastp", p=30)` plus a dashed horizontal cut line where the tree gives k groups.
9. Only now: alignment mix per cluster (% Good / Bad / Neutral / blank), giving **T8**.

**Deliverables**
- **G5** Elbow (inertia vs k). **G6** Silhouette vs k with the final k marked. **G7** Dendrogram with the cut line.
- **G8** PCA scatter, K-Means. **G9** PCA scatter, Agglomerative (same projection/axes).
- **G10** Profiles, K-Means: x = 6 scores, one bar per cluster, y = average 0–100. **G11** Same for Agglomerative.
- **T6** Metrics + "Wins (of 3)" + ARI. **T7** Profiles: Size, INT, STR, SPD, DUR, POW, COM, plus a name for each cluster (per algorithm). **T8** Alignment mix.

**Interpretation bands**
- Silhouette: 0.71–1 strong · 0.51–0.70 reasonable · 0.26–0.50 weak · ≤ 0.25 no real structure.
- ARI: ≥ 0.70 high · 0.40–0.69 moderate · < 0.40 low.
- Better separated = wins ≥ 2 of the 3 metrics. Easier to interpret = profiles differ more clearly.

**Answer:** Q5 chosen k + what the elbow says · Q6 similar groups? (ARI + profiles) · Q7 better separated / easier to interpret · Q8 each cluster in plain words; any cluster mostly villains?

**Demo, be ready to explain:** the K-Means loop (centres → assign → move → repeat); Ward merging; what silhouette measures; why scaling is needed; why alignment is kept out (unsupervised); what PCA does (squash 6D → 2D just for plotting).

---

## M4 — Task 3: Neural Networks (25 marks)
Data: Clean Set B.

1. `train_test_split(X_train, y_train, test_size=0.2, stratify=y_train, random_state=42)` → fit part (80%) + validation (20%).
2. Imputer(median) + StandardScaler fitted on the **80% only**. Transform validation and test.
3. `tf.keras.utils.set_random_seed(42)` before building each network.
   - **Network A:** Input(6) → Dense(8, relu) → Dense(1, sigmoid) → **65 params**.
   - **Network B:** Input(6) → Dense(16, relu) → Dense(8, relu) → Dense(1, sigmoid) → **257 params**.
   - Check with `model.summary()`.
4. Compile: `binary_crossentropy`, `Adam(learning_rate=0.001)`, metric accuracy.
   Fit: `batch_size=32`, `epochs=200`, `validation_data=(X_val, y_val)`, `EarlyStopping(monitor="val_loss", patience=15, restore_best_weights=True)`.
5. Predict: probability ≥ 0.5 → Villain (1).
6. Evaluate on train / validation / test: Accuracy, Macro-F1; Log loss on validation and test (`sklearn.metrics.log_loss`); per-class P/R/F1 and confusion matrix on test.

**Deliverables**
- **G12** Architecture diagrams A and B (hand-drawn or any drawing tool, the only non-code graph).
- **G13 / G14** Loss curves A / B: train vs validation loss over epochs, dashed vertical line at the best epoch (lowest val_loss).
- **G15** Confusion matrices A and B (required format).
- **G16** Grouped bars: test Accuracy and Macro-F1 for all 5 models (model colours).
- **T9** Settings + best epoch per network. **T10** Results by split (+ per-class test P/R/F1). **T11** Final ranking.

**Rules**
- "Deeper network improved results" only if B's test Macro-F1 ≥ A's + 0.01.
- Overfitting: train − test Macro-F1 > 0.10, or val loss rises while train loss falls.
- Note in the report: DT/KNN trained on 100% of train, the networks on 80%.

**Answer:** Q9 B vs A by ≥ 0.01? why · Q10 over/underfitting in the curves, best epoch · Q11 did a network beat DT/KNN (numbers) · Q12 two limitations (e.g., small dataset, missing values imputed, class imbalance, only 6 numeric features, Neutral dropped, 0 ambiguity).

**Demo, be ready to explain:** what a neuron / ReLU / sigmoid does; how 65 and 257 parameters are counted (weights + biases: 6·8+8 + 8·1+1 = 65); what binary cross-entropy measures; what early stopping and patience do; reading the loss curves.

---

## M5 — Final ranking, report and demo prep (both)
- [ ] **T11**: Rank, Model, Test accuracy, Test Macro-F1, Villain recall, Beats baseline? Ranked by test Macro-F1 (gap < 0.01 → higher Villain recall ranks higher).
- [ ] All G1–G16 and T1–T11 present, numbered, titled, with 1–2 sentence captions.
- [ ] Q1–Q12 answered with real numbers from the outputs.
- [ ] Restart & Run All passes cleanly.
- [ ] Final checklist: no `overall_score`; no fit on test; test used once; seeds set; colours correct; CM order Good → Bad.
- [ ] Demo rehearsal: each person explains the full story (see the top of this file) in 2 minutes, then one random milestone in depth.
- [ ] Submit before 11:59 PM on 06 Dec.
