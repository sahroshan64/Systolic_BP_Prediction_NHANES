from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from sklearn.svm import SVR

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
RESULTS_DIR = ROOT / "results"
FIG_DIR = ROOT / "figures"
CLEAN_FILE = PROCESSED_DIR / "nhanes_adults_clean.csv"
SPLIT_FILE = PROCESSED_DIR / "train_test_split.csv"
BEST_PARAMS_FILE = RESULTS_DIR / "best_params.json"

SEED = 42
TARGET = "SBP_MEAN"

MIN_READINGS = 2
INCLUDE_BP_HISTORY = False
INCLUDE_RACE = True 

NUMERIC = [
    "RIDAGEYR", "INDFMPIR", "DMDEDUC2",
    "BMXWT", "BMXHT", "BMXBMI", "BMXWAIST", "BMXHIP", "BMXARMC", "WAIST_HT_RATIO",
    "LBXGH", "LBXTC", "LBDHDD", "NON_HDL", "TC_HDL_RATIO",
    "DRINKS_PER_WEEK", "MOD_MIN_WEEK", "VIG_MIN_WEEK", "PAD680", "SLEEP_AVG",
]
SKEWED = ["DRINKS_PER_WEEK", "MOD_MIN_WEEK", "VIG_MIN_WEEK"]
CATEGORICAL = ["RIAGENDR", "RIDRETH3", "SMOKING_STATUS", "DIABETES_STATUS"]
BP_HISTORY = ["TOLD_HIGH_BP", "BP_MEDICATION"]

LABELS = {
    TARGET: "Systolic BP (mmHg)",
    "RIDAGEYR": "Age (years)", "INDFMPIR": "Income-to-poverty ratio", "DMDEDUC2": "Education level (1-5)",
    "BMXWT": "Weight (kg)", "BMXHT": "Height (cm)", "BMXBMI": "BMI (kg/m²)",
    "BMXWAIST": "Waist (cm)", "BMXHIP": "Hip (cm)", "BMXARMC": "Arm circumference (cm)",
    "WAIST_HT_RATIO": "Waist-to-height ratio",
    "LBXGH": "HbA1c (%)", "LBXTC": "Total cholesterol (mg/dL)", "LBDHDD": "HDL cholesterol (mg/dL)",
    "NON_HDL": "Non-HDL cholesterol (mg/dL)", "TC_HDL_RATIO": "Total/HDL cholesterol ratio",
    "DRINKS_PER_WEEK": "Alcoholic drinks per week", "MOD_MIN_WEEK": "Moderate activity (min/week)",
    "VIG_MIN_WEEK": "Vigorous activity (min/week)", "PAD680": "Sedentary time (min/day)",
    "SLEEP_AVG": "Average sleep (h/night)",
    "RIAGENDR": "Sex", "RIDRETH3": "Race/ethnicity", "SMOKING_STATUS": "Smoking status",
    "DIABETES_STATUS": "Diabetes status", "TOLD_HIGH_BP": "Ever told high BP",
    "BP_MEDICATION": "Taking BP medication",
}


def load_xpt(name):
    df = pd.read_sas(RAW_DIR / f"{name}.xpt", format="xport", encoding="infer")
    num = df.select_dtypes("number").columns
    df[num] = df[num].mask(df[num].abs() < 1e-10, 0.0)
    return df


def feature_lists(include_bp_history=INCLUDE_BP_HISTORY):
    """Return (numeric, categorical) feature names for the current group decisions."""
    categorical = [c for c in CATEGORICAL if INCLUDE_RACE or c != "RIDRETH3"]
    if include_bp_history:
        categorical = categorical + BP_HISTORY
    return list(NUMERIC), categorical


def load_train_test():
    """Load the clean data and the saved 80/20 split (made once in notebook 04)."""
    df = pd.read_csv(CLEAN_FILE)
    split = pd.read_csv(SPLIT_FILE)
    df = df.merge(split, on="SEQN", how="inner", validate="one_to_one")
    numeric, categorical = feature_lists()
    features = numeric + categorical
    train, test = df[df["SET"] == "train"], df[df["SET"] == "test"]
    return (train[features], test[features], train[TARGET], test[TARGET],
            train, test, numeric, categorical)


def build_preprocessor(numeric, categorical):
    """One ColumnTransformer for all models; every feature is listed because remainder="drop" drops the rest."""
    plain = [c for c in numeric if c not in SKEWED]
    num_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="median", add_indicator=True)),
        ("scale", StandardScaler()),
    ])
    skewed_pipe = Pipeline([
        ("log1p", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
        ("impute", SimpleImputer(strategy="median", add_indicator=True)),
        ("scale", StandardScaler()),
    ])
    cat_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])
    return ColumnTransformer(
        [("num", num_pipe, plain), ("skewed", skewed_pipe, SKEWED), ("cat", cat_pipe, categorical)],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def make_models():
    """Fresh, untuned models. Each gets the same preprocessing in make_pipeline()."""
    return {
        "Baseline (mean)": DummyRegressor(strategy="mean"),
        "Linear Regression": LinearRegression(),
        "Ridge": Ridge(alpha=1.0),
        "SVR (RBF)": SVR(kernel="rbf"),
        "Random Forest": RandomForestRegressor(n_estimators=300, random_state=SEED, n_jobs=-1),
        "Gradient Boosting (HGB)": HistGradientBoostingRegressor(random_state=SEED),
    }


def make_pipeline(model, numeric, categorical, selector=None):
    """Preprocessing (+ optional feature selector) + model, fitted together inside CV."""
    steps = [("prep", build_preprocessor(numeric, categorical))]
    if selector is not None:
        steps.append(("select", selector))
    steps.append(("model", model))
    return Pipeline(steps)


def make_kfold():
    """The same 5 shuffled folds for every model, so comparisons are fair."""
    return KFold(n_splits=5, shuffle=True, random_state=SEED)


SCORING = {"rmse": "neg_root_mean_squared_error", "mae": "neg_mean_absolute_error", "r2": "r2"}


def summarise_cv(cv):
    """Turn cross_validate output into mean and SD per metric (errors made positive)."""
    out = {}
    for metric in ["rmse", "mae", "r2"]:
        sign = 1 if metric == "r2" else -1
        val = sign * cv[f"test_{metric}"]
        out[f"val_{metric}_mean"] = val.mean()
        out[f"val_{metric}_sd"] = val.std()
        if f"train_{metric}" in cv:
            out[f"train_{metric}_mean"] = (sign * cv[f"train_{metric}"]).mean()
    return out


def regression_metrics(y_true, y_pred, weights=None):
    """RMSE, MAE and R² (optionally weighted by survey weights)."""
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    w = np.ones_like(y_true) if weights is None else np.asarray(weights, float)
    err = y_true - y_pred
    rmse = np.sqrt(np.average(err ** 2, weights=w))
    mae = np.average(np.abs(err), weights=w)
    mean = np.average(y_true, weights=w)
    r2 = 1 - np.sum(w * err ** 2) / np.sum(w * (y_true - mean) ** 2)
    return {"RMSE": rmse, "MAE": mae, "R2": r2}


def age_band(age):
    return pd.cut(age, bins=[17, 39, 59, 120], labels=["18-39", "40-59", "60+"])


COLORS = {
    "blue": "#257de0", "orange": "#f47230", "red": "#ec4647", "gray": "#9e9e9e", "mid": "#efefef",
    "text": "#191919", "text2": "#666666", "grid": "#e7e7e7", "axis": "#c2c2c2",
}


def set_style():
    """Clean, slide-friendly matplotlib defaults (large text, light grid, no top/right spines)."""
    plt.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 200, "figure.facecolor": "white",
        "font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 12,
        "axes.titlesize": 15, "axes.titleweight": "bold", "axes.titlelocation": "left",
        "axes.labelsize": 12, "axes.labelcolor": COLORS["text2"],
        "axes.edgecolor": COLORS["axis"], "axes.linewidth": 1,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": COLORS["grid"], "grid.linewidth": 0.8,
        "axes.axisbelow": True,
        "xtick.color": COLORS["text2"], "ytick.color": COLORS["text2"],
        "legend.frameon": False, "legend.fontsize": 11,
        "text.color": COLORS["text"],
    })


def save_fig(fig, name):
    """Save a chart for the slides into figures/<name>.png."""
    FIG_DIR.mkdir(exist_ok=True)
    fig.savefig(FIG_DIR / f"{name}.png", bbox_inches="tight", facecolor="white")
