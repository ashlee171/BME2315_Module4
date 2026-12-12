# part2_3_classify_LUAD.py
# BME 2315 Fall 2026, Module 4, Parts 2 and 3: classify early vs. late stage LUAD
# Team: Vincent LaGrua and Ashlee Hyun
#
# Project question: Can RNA-seq expression of genes from the "Tissue Invasion and Metastasis"
# hallmark classify early-stage (I-II) vs. late-stage (III-IV) lung adenocarcinoma (LUAD)?
#
# Adapted from the course template part2_3_classify.py
#
# ---------------------------------------------------------------------------------------------
# PSEUDOCODE (big picture)
#   1. Load the training data and filter it like Part 1 (LUAD, usable stage, 596 invasion genes)
#   2. Make the outcome y: 1 = Late (III-IV), 0 = Early (I-II); split 80/20 (stratified)
#   3. Model 1 = default logistic regression, Model 2 = balanced class weights; compare scores
#   4. 5-fold cross-validation of Model 2 (more reliable than one small validation split)
#   5. Tune C for Model 2 with GridSearchCV (scored by balanced accuracy)
#   6. Model 3 = top 10 PCs + balanced logistic regression; tune C the same way
#   7. Pick the final model by its cross-validation score
#   ---- PART 3 (run only once, after the model is final) ----
#   8. Load the test data and filter it EXACTLY like the training data
#   9. Test scores, training vs. validation vs. test plot, confusion matrix, ROC, PR curve
#  10. Coefficient for each PC, and the genes behind the PC with the largest coefficient
# ---------------------------------------------------------------------------------------------
#
# NOTE: The data .csv files are NOT in the GitHub repo. Keep them in a local folder and set DATA_FOLDER.

#%% 0. Import packages
import os
os.environ["OMP_NUM_THREADS"] = "1"   # avoids a scikit-learn memory-leak warning on Windows
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, precision_score, recall_score, f1_score
from sklearn.metrics import ConfusionMatrixDisplay, RocCurveDisplay, PrecisionRecallDisplay

DATA_FOLDER = ""  # e.g. "../module4_data/" if the csv files live in a different folder

#%% 1. Load and filter the training data (same steps as Part 1)
# PSEUDOCODE:
#   read expression, metadata, and hallmark gene lists
#   keep the 596 Tissue Invasion and Metastasis genes (columns)
#   keep LUAD patients whose stage starts with "Stage" (drops blanks and [Discrepancy])
#   label each stage Early (I-II) or Late (III-IV)
expression = pd.read_csv(DATA_FOLDER + "train_expression_log2TPM.csv", index_col=0)
metadata = pd.read_csv(DATA_FOLDER + "train_metadata.csv", index_col=0)
hallmarks = pd.read_csv(DATA_FOLDER + "hallmark_genes_core.csv")

HALLMARK = "Tissue Invasion and Metastasis"
genes = hallmarks[HALLMARK].dropna()

CANCER_TYPE = "LUAD"
metadata = metadata[metadata["cancer_type"] == CANCER_TYPE]
has_stage = metadata["ajcc_pathologic_tumor_stage"].str.startswith("Stage", na=False)
metadata = metadata[has_stage].copy()


def stage_to_group(stage_text):
    """Turn a detailed AJCC stage (e.g. 'Stage IIIA') into Early or Late."""
    if "III" in stage_text or "IV" in stage_text:
        return "Late (III-IV)"
    else:
        return "Early (I-II)"


metadata["stage_group"] = metadata["ajcc_pathologic_tumor_stage"].apply(stage_to_group)
X = expression.loc[metadata.index, genes]
pc_names = [f"PC{i+1}" for i in range(10)]

#%% 2. Outcome and 80/20 split
# PSEUDOCODE:
#   y = 1 if the patient is Late, 0 if Early
#   split 80% training / 20% validation, keeping the same Early/Late ratio in both (stratify)
# Same 148 LUAD patients and 596 invasion/metastasis genes as Part 1
# Outcome (y): 1 = Late (III-IV), the positive class; 0 = Early (I-II)
y = (metadata["stage_group"] == "Late (III-IV)").astype(int)
print("Features (X):", X.shape[0], "patients x", X.shape[1], "genes")
print("Outcome (y): 1 = Late (III-IV), 0 = Early (I-II)")
print(y.value_counts())

# Hold-out validation: 80% training, 20% validation
# stratify=y keeps the same Early/Late ratio in both sets; random_state=0 makes the split reproducible
X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, stratify=y, random_state=0)
print(f"\nTraining set:   {len(y_train)} patients ({y_train.sum()} Late)")
print(f"Validation set: {len(y_val)} patients ({y_val.sum()} Late)")

#%% 3. Model 1 (default) vs. Model 2 (balanced class weights)
# PSEUDOCODE:
#   get_scores(model): training accuracy + validation accuracy, balanced accuracy, precision, recall, F1 (Late)
#   fit both models on the training set (genes z-scored inside the pipeline)
#   print a table and plot the scores side by side
#   (balanced accuracy = average recall of the two classes; 0.5 = chance)
def get_scores(model):
    """Training accuracy plus validation metrics. Precision, recall, and F1 are for the Late class."""
    pred = model.predict(X_val)
    return pd.Series({
        "Training accuracy": model.score(X_train, y_train),
        "Validation accuracy": accuracy_score(y_val, pred),
        "Validation balanced accuracy": balanced_accuracy_score(y_val, pred),
        "Precision (Late)": precision_score(y_val, pred, zero_division=0),
        "Recall (Late)": recall_score(y_val, pred, zero_division=0),
        "F1 (Late)": f1_score(y_val, pred, zero_division=0),
    })


# Model 1: default logistic regression (from the course template)
# Model 2: same model, but class_weight="balanced" makes mistakes on the smaller Late class count more
# Genes are z-scored inside each pipeline, so the scaler only learns from the training data
model_default = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
model_balanced = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, class_weight="balanced"))
model_default.fit(X_train, y_train)
model_balanced.fit(X_train, y_train)

compare_12 = pd.DataFrame({"Model 1: default": get_scores(model_default),
                           "Model 2: balanced class weights": get_scores(model_balanced)})
print(compare_12.round(2).to_string())

compare_12.plot.barh(figsize=(8, 5))
plt.xlim(0, 1.05)
plt.xlabel("Score (0 to 1)")
plt.title("Logistic regression on all 596 genes: training and validation scores\n(hold-out validation, 80/20 split)")
plt.legend(loc="lower right")
plt.gca().invert_yaxis()
plt.tight_layout()
plt.show()

#%% 4. Hold-out vs. 5-fold cross-validation (Model 2)
# PSEUDOCODE:
#   split the TRAINING set into 5 folds; each fold takes a turn as validation
#   compare the mean CV balanced accuracy to the single hold-out score
# 5-fold cross-validation on the training set only (the validation and test sets are not used)
# Each fold takes a turn as a mini validation set while the model trains on the other four
k = 5
cv_bal = cross_val_score(model_balanced, X_train, y_train, cv=k, scoring="balanced_accuracy")
holdout_bal = balanced_accuracy_score(y_val, model_balanced.predict(X_val))

print(f"Hold-out balanced accuracy (1 split):   {holdout_bal:.2f}")
print(f"{k}-fold CV balanced accuracy (mean +/- SD): {cv_bal.mean():.2f} +/- {cv_bal.std():.2f}")
print(f"  balanced accuracy of each fold:       {cv_bal.round(2)}")

plt.bar(["Hold-out\n(1 split)", f"{k}-fold CV\n(mean of folds)"], [holdout_bal, cv_bal.mean()],
        yerr=[0, cv_bal.std()], capsize=6, color=["tab:orange", "tab:blue"])
plt.scatter([1] * k, cv_bal, color="black", zorder=3, label="Individual folds")
plt.axhline(0.5, color="gray", linestyle="--", label="Chance (0.5)")
plt.ylim(0, 1.05)
plt.ylabel("Balanced accuracy")
plt.title("Model 2: hold-out vs. 5-fold cross-validation")
plt.legend(loc="upper right")
plt.tight_layout()
plt.show()

#%% 5. Tune C for Model 2 (all 596 genes)
# PSEUDOCODE:
#   for each C in [0.001, 0.01, 0.1, 1, 10]: 5-fold CV balanced accuracy on the training set
#   small C = strong regularization (smaller coefficients, simpler model)
#   plot the mean +/- SD for each C and keep the best one
def show_search(search, title):
    """Print and plot the cross-validation balanced accuracy for every value of C that was tried."""
    results = pd.DataFrame(search.cv_results_)
    results["setting"] = [f"C = {c}" for c in results["param_logisticregression__C"]]
    print(results[["setting", "mean_test_score", "std_test_score"]].round(3).to_string(index=False))
    print(f"Best setting: {search.best_params_}   ({k}-fold CV balanced accuracy = {search.best_score_:.2f})")
    results.plot.barh(x="setting", y="mean_test_score", xerr="std_test_score", legend=False, capsize=4)
    plt.axvline(0.5, color="gray", linestyle="--")
    plt.xlim(0, 1.05)
    plt.xlabel(f"{k}-fold CV balanced accuracy (gray line = chance)")
    plt.ylabel("Setting")
    plt.title(title)
    plt.tight_layout()
    plt.show()


# C controls regularization: small C = strong regularization (smaller coefficients, simpler model)
menu_C = {"logisticregression__C": [0.001, 0.01, 0.1, 1, 10]}
search_genes = GridSearchCV(model_balanced, menu_C, cv=k, scoring="balanced_accuracy")
search_genes.fit(X_train, y_train)
show_search(search_genes, "Model 2 (all 596 genes): tuning C")

#%% 6. Model 3: top 10 PCs + balanced logistic regression, tune C
# PSEUDOCODE:
#   pipeline: z-score genes -> PCA down to 10 PCs -> balanced logistic regression
#   (scaler and PCA are fit on the training patients only)
#   tune C exactly like step 5
# Model 3: shrink the 596 genes down to the top 10 principal components (like Part 1a),
# then run the balanced logistic regression on those 10 PC scores.
# The scaler and PCA are inside the pipeline, so they are only fit on the training patients.
model_pca = make_pipeline(StandardScaler(), PCA(n_components=10, random_state=0),
                          LogisticRegression(max_iter=1000, class_weight="balanced"))
search_pca = GridSearchCV(model_pca, menu_C, cv=k, scoring="balanced_accuracy")
search_pca.fit(X_train, y_train)
show_search(search_pca, "Model 3 (top 10 PCs): tuning C")

#%% 7. Choose the final model
# PSEUDOCODE:
#   compare the best CV score of Model 2 and Model 3; the final model = Model 3 (higher CV score)
#   show both tuned models' training, validation, and CV scores
# Pick the final model by its 5-fold CV score (more stable than one small validation split)
cv_compare = pd.Series({"Model 2: all 596 genes (tuned C)": search_genes.best_score_,
                        "Model 3: top 10 PCs (tuned C)": search_pca.best_score_})
print("5-fold CV balanced accuracy of each tuned model:")
print(cv_compare.round(3).to_string())

final_model = search_pca.best_estimator_      # best C, refit on all 118 training patients
final_scores = pd.DataFrame({"Model 2: all 596 genes (tuned C)": get_scores(search_genes.best_estimator_),
                             "Model 3: top 10 PCs (tuned C)": get_scores(final_model)})
final_scores.loc["5-fold CV balanced accuracy"] = cv_compare.values     # add the CV score as the last row
print("\nHold-out validation scores of the tuned models:")
print(final_scores.round(2).to_string())

final_scores.plot.barh(figsize=(8, 5.5), color=["tab:gray", "tab:green"])
plt.xlim(0, 1.05)
plt.xlabel("Score (0 to 1)")
plt.title("Tuned models: training, validation (80/20 split), and 5-fold CV scores")
plt.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2)
plt.gca().invert_yaxis()
plt.tight_layout()
plt.show()

# ======================================================================================================
# PART 3: TEST SET EVALUATION
# Run only once, after the final model is chosen. The test set must not influence any choice we make.
# ======================================================================================================

#%% 8. Load and filter the test data
# PSEUDOCODE:
#   read the test files; keep LUAD; drop blank/[Discrepancy] stages; label Early/Late
#   keep the same 596 genes in the same order as the training data
# Load the test data and filter it EXACTLY like the training data
test_expression = pd.read_csv(DATA_FOLDER + "test_expression_log2TPM.csv", index_col=0)
test_metadata = pd.read_csv(DATA_FOLDER + "test_metadata.csv", index_col=0)

test_metadata = test_metadata[test_metadata["cancer_type"] == CANCER_TYPE]     # LUAD only
print(CANCER_TYPE + " test samples before stage filtering:", len(test_metadata))
test_has_stage = test_metadata["ajcc_pathologic_tumor_stage"].str.startswith("Stage", na=False)
print("Test samples dropped (blank or [Discrepancy] stage):", (~test_has_stage).sum())
test_metadata = test_metadata[test_has_stage].copy()
test_metadata["stage_group"] = test_metadata["ajcc_pathologic_tumor_stage"].apply(stage_to_group)

X_test = test_expression.loc[test_metadata.index, genes]   # same 596 genes, same order as training
y_test = (test_metadata["stage_group"] == "Late (III-IV)").astype(int)
print("Final test set:", X_test.shape[0], "patients x", X_test.shape[1], "genes")
print(test_metadata["stage_group"].value_counts())

#%% 9. Test set performance
# PSEUDOCODE:
#   predict the test patients with the final model
#   print accuracy, balanced accuracy, precision, recall, F1 (Late) and the always-Early baseline
#   plot training vs. validation vs. test to check for overfitting
# Run the final model on the test set (ONCE, after all tuning was finished)
test_pred = final_model.predict(X_test)
test_scores = pd.Series({
    "Accuracy": accuracy_score(y_test, test_pred),
    "Balanced accuracy": balanced_accuracy_score(y_test, test_pred),
    "Precision (Late)": precision_score(y_test, test_pred, zero_division=0),
    "Recall (Late)": recall_score(y_test, test_pred, zero_division=0),
    "F1 (Late)": f1_score(y_test, test_pred, zero_division=0),
})
print(test_scores.round(2).to_string())
print(f"\nFor comparison, always guessing Early would give {1 - y_test.mean():.2f} accuracy, "
      f"0.50 balanced accuracy, and 0 recall for Late")

# Training vs. validation vs. test for the final model (checks for overfitting)
train_pred = final_model.predict(X_train)
val_pred = final_model.predict(X_val)
summary = pd.DataFrame({
    "Training": [balanced_accuracy_score(y_train, train_pred), recall_score(y_train, train_pred), f1_score(y_train, train_pred)],
    "Validation": [balanced_accuracy_score(y_val, val_pred), recall_score(y_val, val_pred), f1_score(y_val, val_pred)],
    "Test": [balanced_accuracy_score(y_test, test_pred), recall_score(y_test, test_pred), f1_score(y_test, test_pred)],
}, index=["Balanced accuracy", "Recall (Late)", "F1 (Late)"])
print("\nFinal model across all three data sets:")
print(summary.round(2).to_string())

summary.plot.bar(rot=0, figsize=(8, 4.5), color=["tab:blue", "tab:orange", "tab:green"])
plt.axhline(0.5, color="gray", linestyle="--", label="Chance balanced accuracy (0.5)")
plt.ylim(0, 1.05)
plt.ylabel("Score (0 to 1)")
plt.title("Final model (top 10 PCs, tuned C): training vs. validation vs. test")
plt.legend(loc="upper right", fontsize=8)
plt.tight_layout()
plt.show()

#%% 10. Confusion matrix (test set)
# PSEUDOCODE: count true/false Early and Late predictions in a 2x2 grid
ConfusionMatrixDisplay.from_estimator(final_model, X_test, y_test,
                                      display_labels=["Early (I-II)", "Late (III-IV)"], cmap="Blues")
plt.xlabel("Predicted stage group")
plt.ylabel("True stage group")
plt.title(f"Final model: confusion matrix (test set, n = {len(y_test)})")
plt.tight_layout()
plt.show()

#%% 11. ROC curve (test set)
# PSEUDOCODE: sweep every threshold; plot true positive rate vs. false positive rate; AUC 0.5 = chance
RocCurveDisplay.from_estimator(final_model, X_test, y_test, name="Final model")
plt.plot([0, 1], [0, 1], "k--", label="Chance (AUC = 0.5)")   # dashed line: a model guessing at random
plt.legend(loc="lower right")
plt.xlabel("False positive rate (Early patients called Late)")
plt.ylabel("True positive rate / recall (Late patients caught)")
plt.title("Final model: ROC curve (test set)")
plt.tight_layout()
plt.show()

#%% 12. Precision-recall curve (test set)
# PSEUDOCODE: sweep every threshold; plot precision vs. recall; chance = share of Late patients
PrecisionRecallDisplay.from_estimator(final_model, X_test, y_test, name="Final model")
plt.axhline(y_test.mean(), color="k", linestyle="--", label=f"Chance (share of Late = {y_test.mean():.2f})")
plt.legend(loc="upper right")
plt.xlabel("Recall (Late patients caught)")
plt.ylabel("Precision (Late predictions that were correct)")
plt.title("Final model: precision-recall curve (test set)")
plt.tight_layout()
plt.show()

#%% 13. Coefficient for each PC
# PSEUDOCODE:
#   one coefficient per PC (positive = pushes toward Late)
#   find the PC with the largest coefficient and list its top positive and negative gene loadings
# The final model's inputs are the 10 PCs, so each PC gets one coefficient
# Positive coefficient = a higher score on that PC pushes the prediction toward Late
# (This PCA was fit on the 118 training patients, so the PCs are close to, but not exactly, the Part 1a PCs)
pc_coefficients = pd.Series(final_model[-1].coef_[0], index=pc_names)
print(pc_coefficients.round(3).to_string())

bar_colors = ["tab:red" if value > 0 else "tab:blue" for value in pc_coefficients]
pc_coefficients.plot.barh(color=bar_colors)
plt.axvline(0, color="black", linewidth=0.8)
plt.xlabel("Coefficient (positive = predicts Late, negative = predicts Early)")
plt.ylabel("Principal component")
plt.title("Final model: logistic regression coefficient for each PC")
plt.gca().invert_yaxis()
plt.tight_layout()
plt.show()

# Which genes make up the PC with the largest coefficient?
top_pc = pc_coefficients.abs().idxmax()
pc_number = pc_names.index(top_pc)
train_loadings = pd.Series(final_model.named_steps["pca"].components_[pc_number], index=X.columns).sort_values()
print(f"\nPC with the largest coefficient: {top_pc}")
print("Top 5 negative loadings:", ", ".join(train_loadings.head(5).index))
print("Top 5 positive loadings:", ", ".join(train_loadings.tail(5).index))
