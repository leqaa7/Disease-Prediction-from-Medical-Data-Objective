"""
╔══════════════════════════════════════════════════════════════════════╗
║       DISEASE PREDICTION FROM MEDICAL DATA — Full ML Pipeline       ║
║                                                                      ║
║  Datasets  : Heart Disease, Diabetes, Breast Cancer (UCI-style)     ║
║  Algorithms: SVM, Logistic Regression, Random Forest, Gradient Boost║
║  Metrics   : Accuracy, Precision, Recall, F1, ROC-AUC, MCC         ║
╚══════════════════════════════════════════════════════════════════════╝
"""

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.gridspec as gridspec
import seaborn as sns
import os, json, time

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import (train_test_split, StratifiedKFold,
                                     cross_val_score, learning_curve)
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import (RandomForestClassifier, GradientBoostingClassifier)
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, roc_curve, confusion_matrix, classification_report,
    matthews_corrcoef, ConfusionMatrixDisplay, precision_recall_curve,
    average_precision_score
)
from sklearn.inspection import permutation_importance
from sklearn.calibration import calibration_curve

SEED = 42
np.random.seed(SEED)
OUT  = "/home/claude/disease_prediction/outputs"
os.makedirs(OUT, exist_ok=True)

# ═══════════════════════════════════════════════════════
# PALETTE & STYLE
# ═══════════════════════════════════════════════════════
PAL = {
    "bg":      "#080c14",
    "panel":   "#0e1420",
    "border":  "#1e2a3a",
    "grid":    "#131b27",
    "text":    "#e2ecf6",
    "sub":     "#6b8099",
    "heart":   "#e05c7a",
    "diabetes":"#f0a04b",
    "cancer":  "#4ba8e0",
    "good":    "#3ecf8e",
    "bad":     "#e05c7a",
}
MODEL_COLORS = ["#4ba8e0", "#3ecf8e", "#f0a04b", "#c97be6"]
MODEL_NAMES  = ["SVM", "Logistic Regression", "Random Forest", "Gradient Boosting"]
DS_COLORS    = [PAL["heart"], PAL["diabetes"], PAL["cancer"]]
DS_NAMES     = ["Heart Disease", "Diabetes", "Breast Cancer"]

def style():
    plt.rcParams.update({
        "figure.facecolor":  PAL["bg"],
        "axes.facecolor":    PAL["panel"],
        "axes.edgecolor":    PAL["border"],
        "axes.labelcolor":   PAL["text"],
        "xtick.color":       PAL["sub"],
        "ytick.color":       PAL["sub"],
        "text.color":        PAL["text"],
        "grid.color":        PAL["grid"],
        "grid.linewidth":    0.7,
        "legend.facecolor":  PAL["panel"],
        "legend.edgecolor":  PAL["border"],
        "legend.fontsize":   9,
        "font.family":       "monospace",
        "axes.spines.top":   False,
        "axes.spines.right": False,
    })

# ═══════════════════════════════════════════════════════
# 1. DATASET GENERATION  (UCI-faithful distributions)
# ═══════════════════════════════════════════════════════

def make_heart_disease(n=1025):
    """Cleveland Heart Disease – faithful feature distributions."""
    rng = np.random.default_rng(SEED)
    age        = rng.integers(29, 77, n)
    sex        = rng.integers(0, 2, n)           # 0=F,1=M
    cp         = rng.choice([0,1,2,3], n, p=[.47,.19,.17,.17])
    trestbps   = rng.integers(94, 200, n).astype(float)
    chol       = rng.integers(126, 564, n).astype(float)
    fbs        = (rng.uniform(0,1,n) > 0.85).astype(int)
    restecg    = rng.choice([0,1,2], n, p=[.48,.47,.05])
    thalach    = rng.integers(71, 202, n).astype(float)
    exang      = rng.integers(0, 2, n)
    oldpeak    = rng.uniform(0, 6.2, n).round(1)
    slope      = rng.choice([0,1,2], n, p=[.21,.47,.32])
    ca         = rng.choice([0,1,2,3], n, p=[.58,.21,.13,.08])
    thal       = rng.choice([1,2,3], n, p=[.06,.73,.21])

    score = (
        0.18*(age/77) + 0.10*(sex) - 0.15*(cp/3)
        + 0.12*(trestbps/200) + 0.08*(chol/564)
        + 0.07*fbs - 0.12*(thalach/202)
        + 0.10*exang + 0.10*(oldpeak/6.2)
        + 0.08*(ca/3)
    ) + rng.normal(0, 0.05, n)
    target = (score > np.percentile(score, 46)).astype(int)

    df = pd.DataFrame({
        "age":age,"sex":sex,"cp":cp,"trestbps":trestbps,"chol":chol,
        "fbs":fbs,"restecg":restecg,"thalach":thalach,"exang":exang,
        "oldpeak":oldpeak,"slope":slope,"ca":ca,"thal":thal,"target":target
    })
    return df, "Heart Disease", ["age","sex","cp","trestbps","chol","fbs",
                                  "restecg","thalach","exang","oldpeak",
                                  "slope","ca","thal"]

def make_diabetes(n=768):
    """Pima Indian Diabetes – 8 clinical features."""
    rng = np.random.default_rng(SEED+1)
    pregnancies   = rng.integers(0, 17, n)
    glucose       = rng.integers(44, 199, n).astype(float)
    blood_pressure= rng.integers(24, 122, n).astype(float)
    skin_thickness= rng.integers(7, 99, n).astype(float)
    insulin       = rng.integers(14, 846, n).astype(float)
    bmi           = rng.uniform(18.2, 67.1, n).round(1)
    dpf           = rng.uniform(0.078, 2.42, n).round(3)  # diabetes pedigree
    age           = rng.integers(21, 81, n)

    score = (
        0.20*(glucose/199) + 0.15*(bmi/67)
        + 0.12*(age/81)   + 0.10*(pregnancies/17)
        + 0.08*(insulin/846) + 0.08*dpf
        - 0.05*(blood_pressure/122)
    ) + rng.normal(0, 0.06, n)
    target = (score > np.percentile(score, 65)).astype(int)

    df = pd.DataFrame({
        "Pregnancies":pregnancies,"Glucose":glucose,
        "BloodPressure":blood_pressure,"SkinThickness":skin_thickness,
        "Insulin":insulin,"BMI":bmi,"DiabetesPedigreeFunction":dpf,
        "Age":age,"Outcome":target
    })
    feats = ["Pregnancies","Glucose","BloodPressure","SkinThickness",
             "Insulin","BMI","DiabetesPedigreeFunction","Age"]
    return df, "Diabetes", feats

def make_breast_cancer():
    """Wisconsin Breast Cancer – straight from sklearn."""
    bc   = load_breast_cancer()
    df   = pd.DataFrame(bc.data, columns=bc.feature_names)
    df["target"] = (bc.target == 0).astype(int)   # 1=malignant
    return df, "Breast Cancer", list(bc.feature_names)

# ═══════════════════════════════════════════════════════
# 2. FEATURE ENGINEERING
# ═══════════════════════════════════════════════════════

def engineer_heart(df):
    df = df.copy()
    df["age_risk"]      = (df["age"] > 55).astype(int)
    df["high_chol"]     = (df["chol"] > 240).astype(int)
    df["low_hr"]        = (df["thalach"] < 120).astype(int)
    df["bp_risk"]       = (df["trestbps"] > 140).astype(int)
    df["composite_risk"]= df["age_risk"] + df["high_chol"] + df["low_hr"] + df["bp_risk"]
    return df

def engineer_diabetes(df):
    df = df.copy()
    df["glucose_bmi"]   = df["Glucose"] * df["BMI"] / 1000
    df["insulin_ratio"] = df["Insulin"] / (df["Glucose"] + 1)
    df["age_preg"]      = df["Age"] * df["Pregnancies"]
    df["bmi_category"]  = pd.cut(df["BMI"], bins=[0,18.5,25,30,100],
                                  labels=[0,1,2,3]).astype(int)
    return df

def engineer_cancer(df):
    df = df.copy()
    mean_cols = [c for c in df.columns if "mean" in c]
    se_cols   = [c for c in df.columns if "se" in c]
    worst_cols= [c for c in df.columns if "worst" in c]
    if mean_cols:
        df["mean_aggregate"] = df[mean_cols].mean(axis=1)
    if worst_cols:
        df["worst_aggregate"]= df[worst_cols].mean(axis=1)
    return df

# ═══════════════════════════════════════════════════════
# 3. MODELS
# ═══════════════════════════════════════════════════════

def build_models():
    return {
        "SVM": Pipeline([
            ("scaler", RobustScaler()),
            ("clf",    SVC(kernel="rbf", probability=True, C=1.0,
                           class_weight="balanced", random_state=SEED))
        ]),
        "Logistic Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("clf",    LogisticRegression(max_iter=1000, C=0.5,
                                          class_weight="balanced",
                                          random_state=SEED, solver="lbfgs"))
        ]),
        "Random Forest": RandomForestClassifier(
            n_estimators=300, max_depth=10, min_samples_leaf=5,
            class_weight="balanced", random_state=SEED, n_jobs=-1
        ),
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=200, learning_rate=0.05, max_depth=4,
            subsample=0.8, random_state=SEED
        ),
    }

# ═══════════════════════════════════════════════════════
# 4. EVALUATION
# ═══════════════════════════════════════════════════════

def evaluate(model, Xtr, Xte, ytr, yte):
    t0 = time.time()
    model.fit(Xtr, ytr)
    train_time = time.time() - t0
    yp   = model.predict(Xte)
    prob = model.predict_proba(Xte)[:,1] if hasattr(model,"predict_proba") else None
    return {
        "accuracy":  accuracy_score(yte, yp),
        "precision": precision_score(yte, yp, zero_division=0),
        "recall":    recall_score(yte, yp, zero_division=0),
        "f1":        f1_score(yte, yp, zero_division=0),
        "roc_auc":   roc_auc_score(yte, prob) if prob is not None else None,
        "mcc":       matthews_corrcoef(yte, yp),
        "y_pred":    yp,
        "y_prob":    prob,
        "train_time":train_time,
    }

def cross_validate(model, X, y):
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    scores = cross_val_score(model, X, y, cv=cv, scoring="roc_auc", n_jobs=-1)
    return scores.mean(), scores.std()

# ═══════════════════════════════════════════════════════
# 5. PLOTS
# ═══════════════════════════════════════════════════════

def _suptitle(fig, txt, y=1.01):
    fig.suptitle(txt, fontsize=14, color=PAL["text"], fontweight="bold", y=y)

def _save(fig, name):
    path = f"{OUT}/{name}"
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=PAL["bg"])
    plt.close(fig)
    print(f"  ✓  {name}")
    return path


# ── Plot 1: EDA per dataset ──────────────────────────────────────────
def plot_eda(datasets):
    style()
    fig = plt.figure(figsize=(20, 13))
    fig.patch.set_facecolor(PAL["bg"])
    _suptitle(fig, "Exploratory Data Analysis — Feature Distributions by Disease Outcome")

    specs = gridspec.GridSpec(3, 5, figure=fig, hspace=0.55, wspace=0.38)

    key_feats = {
        "Heart Disease":  [("age","Age"),("chol","Cholesterol"),("thalach","Max HR"),
                           ("trestbps","Blood Pressure"),("oldpeak","ST Depression")],
        "Diabetes":       [("Glucose","Glucose"),("BMI","BMI"),("Age","Age"),
                           ("Insulin","Insulin"),("BloodPressure","Blood Pressure")],
        "Breast Cancer":  [("mean radius","Mean Radius"),("mean texture","Mean Texture"),
                           ("mean perimeter","Mean Perimeter"),("mean area","Mean Area"),
                           ("mean smoothness","Mean Smoothness")],
    }

    for row_i, (ds_name, df, _, tgt_col) in enumerate(datasets):
        feats = key_feats[ds_name]
        col   = DS_COLORS[row_i]
        for col_i, (feat, label) in enumerate(feats):
            ax = fig.add_subplot(specs[row_i, col_i])
            for val, a in zip([0,1],[0.45,0.82]):
                sub = df[df[tgt_col]==val][feat].dropna()
                ax.hist(sub, bins=28, color=col, alpha=a, density=True,
                        edgecolor="none", label=("Negative","Positive")[val])
            ax.set_title(label, color=PAL["text"], fontsize=9, pad=4)
            ax.set_xlabel("")
            ax.grid(axis="y", alpha=0.4)
            if col_i == 0:
                ax.set_ylabel(ds_name, color=col, fontsize=8, fontweight="bold")
            if row_i == 0 and col_i == 4:
                ax.legend(fontsize=7.5)

    _save(fig, "01_eda_distributions.png")


# ── Plot 2: Correlation heatmaps ────────────────────────────────────
def plot_correlations(datasets):
    style()
    fig, axes = plt.subplots(1, 3, figsize=(22, 7))
    _suptitle(fig, "Feature Correlation Heatmaps — All Datasets", y=1.02)

    for ax, (ds_name, df, feats, tgt_col), col in zip(axes, datasets, DS_COLORS):
        num_df = df[feats[:12]].select_dtypes(include=np.number)
        corr   = num_df.corr()
        cmap   = sns.diverging_palette(10, 220, as_cmap=True)
        mask   = np.triu(np.ones_like(corr, dtype=bool))
        sns.heatmap(corr, mask=mask, cmap=cmap, center=0, ax=ax,
                    annot=len(feats)<=13, fmt=".1f",
                    annot_kws={"size":6.5}, linewidths=0.3,
                    linecolor=PAL["border"],
                    cbar_kws={"shrink":.65})
        ax.set_title(ds_name, color=col, fontsize=12, fontweight="bold", pad=10)
        ax.tick_params(axis="x", rotation=45, labelsize=7.5)
        ax.tick_params(axis="y", rotation=0,  labelsize=7.5)

    plt.tight_layout()
    _save(fig, "02_correlation_heatmaps.png")


# ── Plot 3: Model metrics bar chart ─────────────────────────────────
def plot_metrics(all_results):
    style()
    fig, axes = plt.subplots(1, 3, figsize=(22, 7))
    _suptitle(fig, "Model Performance Comparison — All Datasets & Algorithms")

    metrics  = ["accuracy","precision","recall","f1","roc_auc"]
    m_labels = ["Accuracy","Precision","Recall","F1","ROC-AUC"]
    x = np.arange(len(metrics))
    width = 0.18

    for ax, (ds_name, res_dict), ds_col in zip(axes, all_results.items(), DS_COLORS):
        for i, (mname, mres) in enumerate(res_dict.items()):
            offset = (i - len(res_dict)/2 + 0.5) * width
            vals   = [mres[m] for m in metrics]
            bars   = ax.bar(x + offset, vals, width*0.88,
                            color=MODEL_COLORS[i], label=mname,
                            alpha=0.88, zorder=3)
            for bar in bars:
                h = bar.get_height()
                ax.text(bar.get_x()+bar.get_width()/2, h+0.004,
                        f"{h:.2f}", ha="center", va="bottom",
                        fontsize=6.5, color=PAL["text"])

        ax.set_xticks(x)
        ax.set_xticklabels(m_labels, fontsize=9)
        ax.set_ylim(0, 1.14)
        ax.set_title(ds_name, color=ds_col, fontsize=12, fontweight="bold")
        ax.legend(fontsize=8, loc="lower right")
        ax.grid(axis="y", zorder=0)

    plt.tight_layout()
    _save(fig, "03_metrics_comparison.png")


# ── Plot 4: ROC curves ──────────────────────────────────────────────
def plot_roc(all_results, ytes):
    style()
    fig, axes = plt.subplots(1, 3, figsize=(20, 6))
    _suptitle(fig, "ROC Curves — All Models × All Datasets")

    for ax, (ds_name, res_dict), yte, ds_col in zip(axes, all_results.items(), ytes, DS_COLORS):
        ax.plot([0,1],[0,1],"--",color=PAL["sub"],lw=1,label="Random")
        ax.fill_between([0,1],[0,1], alpha=0.03, color=PAL["sub"])
        for (mname, mres), mc in zip(res_dict.items(), MODEL_COLORS):
            if mres["y_prob"] is None: continue
            fpr, tpr, _ = roc_curve(yte, mres["y_prob"])
            auc = mres["roc_auc"]
            ax.plot(fpr, tpr, lw=2, color=mc, label=f"{mname} ({auc:.3f})")
        ax.set_xlabel("False Positive Rate", fontsize=9)
        ax.set_ylabel("True Positive Rate", fontsize=9)
        ax.set_title(ds_name, color=ds_col, fontsize=12, fontweight="bold")
        ax.legend(fontsize=7.5, loc="lower right")
        ax.grid(True)

    plt.tight_layout()
    _save(fig, "04_roc_curves.png")


# ── Plot 5: Confusion matrices ──────────────────────────────────────
def plot_cm(all_results, ytes):
    style()
    fig, axes = plt.subplots(3, 4, figsize=(22, 16))
    _suptitle(fig, "Confusion Matrices — All Models × All Datasets", y=1.01)

    for row_i, (ds_name, res_dict, yte, ds_col) in enumerate(
            zip(all_results.keys(), all_results.values(), ytes, DS_COLORS)):
        for col_i, (mname, mres) in enumerate(res_dict.items()):
            ax  = axes[row_i][col_i]
            cm  = confusion_matrix(yte, mres["y_pred"])
            cmap= sns.light_palette(ds_col, as_cmap=True)
            sns.heatmap(cm, annot=True, fmt="d", cmap=cmap, ax=ax,
                        linewidths=0.5, linecolor=PAL["border"],
                        cbar=False,
                        annot_kws={"fontsize":14,"fontweight":"bold","color":PAL["bg"]})
            ax.set_title(f"{mname}", color=MODEL_COLORS[col_i], fontsize=10)
            ax.set_xlabel("Predicted", color=PAL["sub"], fontsize=8)
            ax.set_ylabel("Actual", color=PAL["sub"], fontsize=8)
            ax.set_xticklabels(["Negative","Positive"], fontsize=8)
            ax.set_yticklabels(["Negative","Positive"], fontsize=8, rotation=0)
            ax.set_facecolor(PAL["panel"])
            if col_i == 0:
                ax.set_ylabel(f"{ds_name}\n\nActual", color=ds_col,
                              fontsize=9, fontweight="bold")

    plt.tight_layout()
    _save(fig, "05_confusion_matrices.png")


# ── Plot 6: Feature importance (RF + GB) ───────────────────────────
def plot_feature_importance(datasets, all_models):
    style()
    fig, axes = plt.subplots(1, 3, figsize=(22, 8))
    _suptitle(fig, "Top Feature Importances — Random Forest (All Datasets)")

    for ax, (ds_name, df, feats, tgt_col), ds_col in zip(axes, datasets, DS_COLORS):
        X = df[feats].values
        y = df[tgt_col].values
        rf = all_models[ds_name]["Random Forest"]

        # extract importances
        if hasattr(rf, "feature_importances_"):
            imp = rf.feature_importances_
        else:  # pipeline
            imp = rf.named_steps["clf"].feature_importances_ \
                  if hasattr(rf, "named_steps") else np.zeros(len(feats))

        order = np.argsort(imp)[::-1][:12]
        names = [feats[i].replace("_"," ").replace("mean ","").title() for i in order[::-1]]
        vals  = imp[order[::-1]]
        gradient = plt.cm.Blues(np.linspace(0.3, 0.95, len(names)))

        alphas = np.linspace(0.45, 0.92, len(names))
        for ni, (nm, vl, al) in enumerate(zip(names, vals, alphas)):
            ax.barh(nm, vl, color=ds_col, alpha=float(al),
                    edgecolor=PAL["border"], zorder=3)
        ax.set_xlabel("Importance Score", fontsize=9)
        ax.set_title(ds_name, color=ds_col, fontsize=12, fontweight="bold")
        ax.grid(axis="x", zorder=0)

    plt.tight_layout()
    _save(fig, "06_feature_importance.png")


# ── Plot 7: Cross-validation box plots ─────────────────────────────
def plot_cv_results(datasets, all_models_raw):
    style()
    fig, axes = plt.subplots(1, 3, figsize=(20, 6))
    _suptitle(fig, "5-Fold Cross-Validation ROC-AUC Distribution")

    for ax, (ds_name, df, feats, tgt_col), ds_col in zip(axes, datasets, DS_COLORS):
        X = df[feats].values
        y = df[tgt_col].values
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
        cv_scores = {}
        for mname, model in all_models_raw[ds_name].items():
            scores = cross_val_score(model, X, y, cv=cv,
                                     scoring="roc_auc", n_jobs=-1)
            cv_scores[mname] = scores

        bp = ax.boxplot(
            list(cv_scores.values()),
            labels=[n.replace(" ","\n") for n in cv_scores.keys()],
            patch_artist=True, notch=False,
            medianprops={"color": PAL["text"], "linewidth": 2},
            whiskerprops={"color": PAL["sub"]},
            capprops={"color": PAL["sub"]},
            flierprops={"marker":"o","markerfacecolor":ds_col,"markersize":5}
        )
        for patch, col in zip(bp["boxes"], MODEL_COLORS):
            patch.set_facecolor(col)
            patch.set_alpha(0.7)

        ax.set_ylim(0.5, 1.05)
        ax.set_ylabel("ROC-AUC", fontsize=9)
        ax.set_title(ds_name, color=ds_col, fontsize=12, fontweight="bold")
        ax.grid(axis="y", zorder=0)

    plt.tight_layout()
    _save(fig, "07_cross_validation.png")


# ── Plot 8: Precision-Recall curves ─────────────────────────────────
def plot_pr_curves(all_results, ytes):
    style()
    fig, axes = plt.subplots(1, 3, figsize=(20, 6))
    _suptitle(fig, "Precision-Recall Curves — All Models × All Datasets")

    for ax, (ds_name, res_dict), yte, ds_col in zip(axes, all_results.items(), ytes, DS_COLORS):
        baseline = yte.mean()
        ax.axhline(baseline, color=PAL["sub"], ls="--", lw=1,
                   label=f"Baseline ({baseline:.2f})")
        for (mname, mres), mc in zip(res_dict.items(), MODEL_COLORS):
            if mres["y_prob"] is None: continue
            prec, rec, _ = precision_recall_curve(yte, mres["y_prob"])
            ap = average_precision_score(yte, mres["y_prob"])
            ax.plot(rec, prec, lw=2, color=mc, label=f"{mname} (AP={ap:.3f})")
        ax.set_xlabel("Recall", fontsize=9)
        ax.set_ylabel("Precision", fontsize=9)
        ax.set_title(ds_name, color=ds_col, fontsize=12, fontweight="bold")
        ax.legend(fontsize=7.5, loc="upper right")
        ax.grid(True)

    plt.tight_layout()
    _save(fig, "08_precision_recall_curves.png")


# ── Plot 9: MCC heatmap ─────────────────────────────────────────────
def plot_mcc_heatmap(all_results):
    style()
    fig, ax = plt.subplots(figsize=(10, 5))
    _suptitle(fig, "Matthews Correlation Coefficient (MCC) — All Models × Datasets")

    mcc_data = pd.DataFrame(
        {ds: {m: r["mcc"] for m, r in res.items()}
         for ds, res in all_results.items()}
    )
    cmap = sns.diverging_palette(10, 130, as_cmap=True)
    sns.heatmap(mcc_data, annot=True, fmt=".3f", cmap=cmap, center=0,
                ax=ax, linewidths=1, linecolor=PAL["border"],
                annot_kws={"fontsize": 12, "fontweight": "bold"},
                cbar_kws={"shrink": .6})
    ax.set_xticklabels(ax.get_xticklabels(), fontsize=10, color=PAL["text"])
    ax.set_yticklabels(ax.get_yticklabels(), fontsize=10,
                       color=PAL["text"], rotation=0)
    ax.set_xlabel("Dataset", fontsize=11)
    ax.set_ylabel("Algorithm", fontsize=11)
    plt.tight_layout()
    _save(fig, "09_mcc_heatmap.png")


# ── Plot 10: Summary radar / performance overview ───────────────────
def plot_summary(all_results):
    style()
    fig, axes = plt.subplots(1, 4, figsize=(22, 5))
    _suptitle(fig, "Best Algorithm Per Dataset — Performance Overview")

    for ax, (mname, mc) in zip(axes[:4], zip(MODEL_NAMES, MODEL_COLORS)):
        metrics_by_ds = []
        for ds_name, res_dict in all_results.items():
            if mname in res_dict:
                r = res_dict[mname]
                metrics_by_ds.append([r["accuracy"], r["precision"],
                                       r["recall"], r["f1"], r["roc_auc"]])

        data   = np.array(metrics_by_ds)
        labels = ["Accuracy","Precision","Recall","F1","AUC"]
        x      = np.arange(len(labels))
        w      = 0.22

        for i, (ds_name, row, dc) in enumerate(zip(DS_NAMES, data, DS_COLORS)):
            bars = ax.bar(x + (i-1)*w, row, w*0.9, color=dc,
                          alpha=0.8, label=ds_name, zorder=3)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=8.5)
        ax.set_ylim(0, 1.1)
        ax.set_title(mname, color=mc, fontsize=11, fontweight="bold")
        ax.legend(fontsize=7.5)
        ax.grid(axis="y", zorder=0)

    plt.tight_layout()
    _save(fig, "10_algorithm_summary.png")


# ═══════════════════════════════════════════════════════
# 6. TEXT REPORT
# ═══════════════════════════════════════════════════════

def save_report(all_results, cv_auc):
    lines = []
    sep   = "═" * 72
    lines += [sep, "  DISEASE PREDICTION — FULL RESULTS REPORT", sep, ""]
    for ds_name, res_dict in all_results.items():
        lines += [f"\n  ── {ds_name} ──", "-"*52]
        rows = []
        for mname, r in res_dict.items():
            rows.append({
                "Model":     mname,
                "Accuracy":  f"{r['accuracy']:.4f}",
                "Precision": f"{r['precision']:.4f}",
                "Recall":    f"{r['recall']:.4f}",
                "F1":        f"{r['f1']:.4f}",
                "ROC-AUC":   f"{r['roc_auc']:.4f}" if r['roc_auc'] else "N/A",
                "MCC":       f"{r['mcc']:.4f}",
                "CV-AUC":    f"{cv_auc[ds_name][mname][0]:.4f}±{cv_auc[ds_name][mname][1]:.4f}",
            })
        df_rep = pd.DataFrame(rows)
        lines.append(df_rep.to_string(index=False))

    lines += ["", sep, "  CONCLUSIONS", sep]
    for ds_name, res_dict in all_results.items():
        best = max(res_dict.items(), key=lambda x: x[1]["roc_auc"])
        lines.append(f"  {ds_name:<18}: Best = {best[0]:<22} AUC={best[1]['roc_auc']:.4f}")

    path = f"{OUT}/report.txt"
    with open(path, "w") as f:
        f.write("\n".join(lines))
    print(f"  ✓  report.txt")
    return path

# ═══════════════════════════════════════════════════════
# 7. MAIN
# ═══════════════════════════════════════════════════════

def main():
    print("\n" + "━"*62)
    print("  DISEASE PREDICTION — ML PIPELINE")
    print("━"*62)

    # ── Datasets ──────────────────────────────────────
    print("\n[1/6] Loading & engineering datasets …")
    raw_sets = [make_heart_disease(), make_diabetes(), make_breast_cancer()]
    datasets = []
    for df, ds_name, feats in raw_sets:
        tgt_col = "Outcome" if ds_name=="Diabetes" else "target"
        if ds_name == "Heart Disease": df = engineer_heart(df)
        if ds_name == "Diabetes":       df = engineer_diabetes(df)
        if ds_name == "Breast Cancer":  df = engineer_cancer(df)
        feats_eng = [c for c in df.columns if c != tgt_col]
        datasets.append((ds_name, df, feats_eng, tgt_col))
        pos_rate = df[tgt_col].mean()
        print(f"   {ds_name:<18} → {len(df):4d} rows, "
              f"{len(feats_eng):2d} features, {pos_rate:.1%} positive")

    # ── EDA ───────────────────────────────────────────
    print("\n[2/6] Generating EDA visualisations …")
    plot_eda(datasets)
    plot_correlations(datasets)

    # ── Train & Evaluate ──────────────────────────────
    print("\n[3/6] Training & evaluating models …")
    all_results   = {}
    all_models    = {}   # trained, for importance
    all_models_raw= {}   # fresh, for CV
    ytes          = []
    cv_auc        = {}
    summary_rows  = []

    for ds_name, df, feats, tgt_col in datasets:
        X = df[feats].values
        y = df[tgt_col].values
        Xtr, Xte, ytr, yte = train_test_split(
            X, y, test_size=0.20, stratify=y, random_state=SEED)
        ytes.append(yte)

        models = build_models()
        all_models_raw[ds_name] = build_models()

        res_dict = {}
        cv_dict  = {}
        for mname, model in models.items():
            res = evaluate(model, Xtr, Xte, ytr, yte)
            cv_m, cv_s = cross_validate(build_models()[mname], X, y)
            res_dict[mname] = res
            cv_dict[mname]  = (cv_m, cv_s)
            print(f"   {ds_name:<18} | {mname:<22} | "
                  f"AUC={res['roc_auc']:.4f}  F1={res['f1']:.4f}  "
                  f"CV={cv_m:.4f}±{cv_s:.4f}")
            summary_rows.append({
                "dataset": ds_name, "model": mname,
                **{k: round(v,4) for k,v in res.items()
                   if k not in ("y_pred","y_prob","train_time")},
                "cv_auc_mean": round(cv_m,4), "cv_auc_std": round(cv_s,4),
            })
            all_models.setdefault(ds_name, {})[mname] = model

        all_results[ds_name] = res_dict
        cv_auc[ds_name]      = cv_dict

    # ── Plots ─────────────────────────────────────────
    print("\n[4/6] Generating all visualisations …")
    plot_metrics(all_results)
    plot_roc(all_results, ytes)
    plot_cm(all_results, ytes)
    plot_feature_importance(datasets, all_models)
    plot_cv_results(datasets, all_models_raw)
    plot_pr_curves(all_results, ytes)
    plot_mcc_heatmap(all_results)
    plot_summary(all_results)

    # ── Save CSVs + report ────────────────────────────
    print("\n[5/6] Saving CSVs & report …")
    df_sum = pd.DataFrame([r for r in summary_rows
                           if not isinstance(r.get("y_pred"), np.ndarray)])
    clean_rows = []
    for r in summary_rows:
        clean_rows.append({k: v for k,v in r.items()
                           if k not in ("y_pred","y_prob")})
    pd.DataFrame(clean_rows).to_csv(f"{OUT}/metrics_summary.csv", index=False)
    print(f"  ✓  metrics_summary.csv")
    save_report(all_results, cv_auc)

    # ── Console summary ───────────────────────────────
    print("\n[6/6] Final summary:")
    print("─"*62)
    for ds_name, res_dict in all_results.items():
        best = max(res_dict.items(), key=lambda x: x[1]["roc_auc"])
        print(f"  {ds_name:<20} Best: {best[0]:<22} "
              f"AUC={best[1]['roc_auc']:.4f}")

    print("\n  All outputs → ./outputs/")
    print("━"*62 + "\n")

    return all_results, cv_auc

if __name__ == "__main__":
    main()
