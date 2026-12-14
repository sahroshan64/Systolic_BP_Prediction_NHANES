import json
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.model_selection import cross_val_predict
from src import bp_tools as bt

st.set_page_config(page_title="Systolic BP estimate (NHANES class demo)", layout="wide")


@st.cache_resource(show_spinner="Fitting the model on the training set...")
def load_model():
    X_train, X_test, y_train, y_test, _, _, numeric, categorical = bt.load_train_test()
    best = json.loads(bt.BEST_PARAMS_FILE.read_text())
    name = best["chosen_model"]
    model = bt.make_pipeline(bt.make_models()[name], numeric, categorical)
    model.set_params(**best["params"][name])
    oof = cross_val_predict(model, X_train, y_train, cv=bt.make_kfold())
    interval = np.percentile(y_train - oof, [2.5, 97.5])
    model.fit(X_train, y_train)
    metrics = pd.read_csv(bt.RESULTS_DIR / "test_metrics.csv", index_col=0).loc[f"{name} (test)"]
    bands = pd.read_csv(bt.RESULTS_DIR / "error_by_bp_band.csv")
    params = {k.replace("model__", ""): v for k, v in best["params"][name].items()}
    return dict(model=model, name=name, features=numeric + categorical, X_test=X_test,
                y_test=y_test, n_train=len(X_train), metrics=metrics, bands=bands, params=params,
                interval=interval)


M = load_model()
MAE, RMSE, R2 = M["metrics"]["MAE"], M["metrics"]["RMSE"], M["metrics"]["R2"]
PI_LO, PI_HI = M["interval"]
USES_RACE = "RIDRETH3" in M["features"]
USES_BP_HISTORY = any(c in M["features"] for c in bt.BP_HISTORY)

RACES = ["Non-Hispanic White", "Non-Hispanic Black", "Mexican American", "Other Hispanic",
         "Non-Hispanic Asian", "Other/Multiracial"]
EDUCATION = {None: "Unknown", 1.0: "Less than 9th grade", 2.0: "9th-11th grade",
             3.0: "High school graduate / GED", 4.0: "Some college or AA degree",
             5.0: "College graduate or above"}
EDUCATION_CODE = {label: code for code, label in EDUCATION.items()}
YES_NO = ["Unknown", "No", "Yes"]
SMOKING = ["Unknown", "Never", "Former", "Current"]
DIABETES = ["Unknown", "No", "Borderline", "Yes"]

NUMBERS = {
    "BMXHT": ("Height (cm)", 120.0, 210.0, 0.5, "%.1f"),
    "BMXWT": ("Weight (kg)", 25.0, 260.0, 0.5, "%.1f"),
    "BMXWAIST": ("Waist (cm)", 50.0, 200.0, 0.5, "%.1f"),
    "BMXHIP": ("Hip (cm)", 60.0, 200.0, 0.5, "%.1f"),
    "BMXARMC": ("Upper-arm circumference (cm)", 14.0, 65.0, 0.5, "%.1f"),
    "LBXGH": ("HbA1c (%)", 3.0, 18.0, 0.1, "%.1f"),
    "LBXTC": ("Total cholesterol (mg/dL)", 50.0, 450.0, 1.0, "%.0f"),
    "LBDHDD": ("HDL cholesterol (mg/dL)", 15.0, 170.0, 1.0, "%.0f"),
    "DRINKS_PER_WEEK": ("Alcoholic drinks per week", 0.0, 120.0, 0.5, "%.1f"),
    "MOD_MIN_WEEK": ("Moderate exercise (minutes per week)", 0.0, 7000.0, 10.0, "%.0f"),
    "VIG_MIN_WEEK": ("Vigorous exercise (minutes per week)", 0.0, 7000.0, 10.0, "%.0f"),
    "PAD680": ("Sitting time (minutes per day)", 0.0, 1440.0, 10.0, "%.0f"),
    "SLEEP_AVG": ("Average sleep (hours per night)", 2.0, 14.0, 0.5, "%.1f"),
    "INDFMPIR": ("Family income-to-poverty ratio (0-5)", 0.0, 5.0, 0.1, "%.2f"),
}
DEFAULTS = {**dict.fromkeys(NUMBERS),
            "RIDAGEYR": 45, "RIAGENDR": "Female", "RIDRETH3": "Non-Hispanic White",
            "BMXHT": 168.0, "BMXWT": 75.0, "DMDEDUC2": "Unknown", "SMOKING_STATUS": "Unknown",
            "DIABETES_STATUS": "Unknown", "TOLD_HIGH_BP": "Unknown", "BP_MEDICATION": "Unknown"}

for k, v in DEFAULTS.items():
    st.session_state.setdefault(k, v)
st.session_state.setdefault("loaded", None)
st.session_state.setdefault("measured", None)


def reset():
    for k, v in DEFAULTS.items():
        st.session_state[k] = v
    st.session_state["loaded"] = None
    st.session_state["measured"] = None


def load_test_person():
    X, y = M["X_test"], M["y_test"]
    i = np.random.default_rng().integers(len(X))
    row = X.iloc[i]

    def num(c):
        return None if pd.isna(row[c]) else float(row[c])

    def cat(c):
        return "Unknown" if pd.isna(row[c]) else row[c]

    st.session_state["RIDAGEYR"] = int(row["RIDAGEYR"])
    st.session_state["RIAGENDR"] = row["RIAGENDR"]
    for k in NUMBERS:
        st.session_state[k] = num(k)
    st.session_state["DMDEDUC2"] = EDUCATION[num("DMDEDUC2")]
    for k in ["RIDRETH3", "SMOKING_STATUS", "DIABETES_STATUS", *bt.BP_HISTORY]:
        if k in row.index:
            st.session_state[k] = cat(k)
    st.session_state["loaded"] = current_inputs()
    st.session_state["measured"] = float(y.iloc[i])


def current_inputs():
    keys = ["RIDAGEYR", "RIAGENDR", "RIDRETH3", "DMDEDUC2", "SMOKING_STATUS", "DIABETES_STATUS",
            *bt.BP_HISTORY, *NUMBERS]
    return {k: st.session_state.get(k) for k in keys}


def to_features(v):
    f = {k: (np.nan if v[k] is None else v[k]) for k in NUMBERS}
    f["RIDAGEYR"] = float(v["RIDAGEYR"])
    edu = EDUCATION_CODE[v["DMDEDUC2"]]
    f["DMDEDUC2"] = np.nan if edu is None else edu
    f["BMXBMI"] = round(f["BMXWT"] / (f["BMXHT"] / 100) ** 2, 1)
    f["WAIST_HT_RATIO"] = f["BMXWAIST"] / f["BMXHT"]
    f["NON_HDL"] = f["LBXTC"] - f["LBDHDD"]
    f["TC_HDL_RATIO"] = f["LBXTC"] / f["LBDHDD"]
    for c in ["RIAGENDR", "RIDRETH3", "SMOKING_STATUS", "DIABETES_STATUS", *bt.BP_HISTORY]:
        f[c] = np.nan if v.get(c) in (None, "Unknown") else v[c]
    return pd.DataFrame([f])[M["features"]]

def number(key):
    label, lo, hi, step, fmt = NUMBERS[key]
    st.number_input(label, min_value=lo, max_value=hi, value=None, step=step, format=fmt, key=key,
                    placeholder="Unknown")

st.title("How close can a model get to a blood-pressure reading?")
st.markdown(f"This estimates systolic blood pressure from age, body measures, blood tests and lifestyle "
            f"answers. It was trained on {M['n_train']:,} US adults from NHANES 2021–2023 as a university "
            f"project. It is not a medical tool: only a blood-pressure cuff can measure blood pressure.")

left, right = st.columns([5, 6], gap="large")

with left:
    b1, b2 = st.columns(2)
    b1.button("Load a person from the test set", on_click=load_test_person, width="stretch",
              help="A real NHANES participant the model never saw in training. "
                   "Their measured BP appears next to the estimate.")
    b2.button("Start again", on_click=reset, width="stretch")
    st.caption("Fields marked * are required. Leave any other box empty if it's unknown: the model fills "
               "the gap the same way it did in training, with the training median.")

    st.markdown("#### The person")
    st.slider("Age (years) *", 18, 80, key="RIDAGEYR", help="80 means 80 or over, as in NHANES.")
    c1, c2 = st.columns(2)
    c1.radio("Sex *", ["Female", "Male"], key="RIAGENDR", horizontal=True)
    if USES_RACE:
        c2.selectbox("Race/ethnicity *", RACES, key="RIDRETH3")
    c1, c2 = st.columns(2)
    with c1:
        st.selectbox("Education", list(EDUCATION.values()), key="DMDEDUC2")
    with c2:
        number("INDFMPIR")

    st.markdown("#### Body measures")
    c1, c2 = st.columns(2)
    with c1:
        number("BMXHT"); number("BMXWAIST"); number("BMXARMC")
    with c2:
        number("BMXWT"); number("BMXHIP")
    ht, wt = st.session_state["BMXHT"], st.session_state["BMXWT"]
    st.caption(f"BMI, calculated from height and weight: {wt / (ht / 100) ** 2:.1f} kg/m²" if ht and wt
               else "BMI is calculated from height and weight once both are filled in.")

    st.markdown("#### Blood tests")
    c1, c2 = st.columns(2)
    with c1:
        number("LBXGH"); number("LBXTC")
    with c2:
        st.selectbox("Diabetes (ever told by a doctor)", DIABETES, key="DIABETES_STATUS")
        number("LBDHDD")

    st.markdown("#### Lifestyle")
    c1, c2 = st.columns(2)
    with c1:
        st.selectbox("Smoking", SMOKING, key="SMOKING_STATUS")
        number("MOD_MIN_WEEK"); number("PAD680")
    with c2:
        number("DRINKS_PER_WEEK"); number("VIG_MIN_WEEK"); number("SLEEP_AVG")

    if USES_BP_HISTORY:
        st.markdown("#### Blood-pressure history")
        c1, c2 = st.columns(2)
        c1.selectbox("Ever told you have high BP", YES_NO, key="TOLD_HIGH_BP")
        c2.selectbox("Taking BP medication", YES_NO, key="BP_MEDICATION")

values = current_inputs()
pred = float(M["model"].predict(to_features(values))[0])
measured = st.session_state["measured"] if values == st.session_state["loaded"] else None

with right:
    st.metric("Estimated systolic blood pressure", f"{pred:.0f} mmHg")
    st.caption(f"95% prediction interval: {pred + PI_LO:.0f} to {pred + PI_HI:.0f} mmHg, from the model's "
               f"cross-validated errors on the training set.")
    if measured is not None:
        diff = measured - pred
        st.markdown(f"This person's **measured** systolic BP was **{measured:.0f} mmHg**, so the "
                    f"estimate is **{abs(diff):.0f} mmHg too {'low' if diff > 0 else 'high'}**.")
    elif st.session_state["loaded"] is not None:
        st.caption("You changed this test-set person's details, so their measured BP no longer applies.")

    b = M["bands"].set_index("band")
    table = pd.DataFrame({
        "Measured BP (mmHg)": b.index,
        "Test adults": b["n"].values,
        "Average error": [f"{v:+.1f}" for v in b["mean_residual"]],
        "Average size of error": [f"{v:.1f}" for v in b["MAE"]],
    })
    st.dataframe(table, hide_index=True, width="stretch")
    st.caption("Average error = measured − estimate, in mmHg. Positive means the estimate was too low.")

    with st.expander("About the model"):
        st.markdown(
            f"- **Model:** {M['name']} in a scikit-learn pipeline (imputation, log transform, scaling, "
            f"one-hot encoding), tuned with 5-fold cross-validation.\n"
            f"- **Settings:** " + ", ".join(f"`{k}` = {v}" for k, v in M['params'].items()) + "\n"
            f"- **Trained on:** {M['n_train']:,} adults (80% of the sample). "
            f"**Tested on:** {len(M['y_test']):,} adults it never saw.\n"
            f"- **Test result:** RMSE {RMSE:.2f} mmHg, MAE {MAE:.2f} mmHg, R² {R2:.3f}.\n"
            f"- **Data:** NHANES August 2021 – August 2023, US CDC / NCHS. Results describe the "
            f"survey sample; the model was trained without survey weights.\n"
            f"- **Not used as inputs:** diastolic BP and pulse (measured with the target)"
            + ("" if USES_BP_HISTORY else
               ", blood-pressure history and medication (excluded for a screening use case)") + ".")
