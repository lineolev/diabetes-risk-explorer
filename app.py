"""Diabetes Risk Explorer (Streamlit demo).

Run it on your computer:   streamlit run app.py
Needs these files (saved from the notebook):
    models/diabetes_pipeline.pkl      the whole Pipeline: fill blanks -> scale -> Random Forest
    results/test_predictions.csv      true label + model score of the 154 test patients
"""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

# ---------------------------------------------------------------
# Settings you can change later
# ---------------------------------------------------------------
THRESHOLD = 0.5  # a score ABOVE this is "flagged". 0.5 is what the notebook evaluated.

# Must be the SAME order as the columns the model was trained on.
FEATURES = ["Pregnancies", "Glucose", "BloodPressure", "SkinThickness",
            "Insulin", "BMI", "DiabetesPedigreeFunction", "Age"]

# Starting values shown in the boxes (close to the typical patient in the training data).
# They are only a starting point: if someone ticks "I don't know", the app sends a blank
# and the model's own fill step uses the typical value it learned from the training patients.
DEFAULTS = {"SkinThickness": 29, "Insulin": 125, "DiabetesPedigreeFunction": 0.3725}

# (min, max) the model saw during training. Outside this, the result is less reliable.
TRAINED_RANGE = {
    "Pregnancies": (0, 17), "Glucose": (44, 199), "BloodPressure": (24, 122),
    "SkinThickness": (7, 99), "Insulin": (14, 846), "BMI": (18.2, 67.1),
    "DiabetesPedigreeFunction": (0.078, 2.42), "Age": (21, 81),
}

MODEL_PATH = Path(__file__).parent / "models" / "diabetes_pipeline.pkl"
RESULTS_PATH = Path(__file__).parent / "results" / "test_predictions.csv"


@st.cache_resource  # load the file once, not on every click
def load_model():
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_test_results():
    return pd.read_csv(RESULTS_PATH)


st.set_page_config(page_title="Diabetes Risk Explorer", layout="centered")

st.title("Diabetes Risk Explorer")
st.warning(
    "This is a student learning project. It is **not** medical advice and **not** a diagnosis. "
    "Only a clinician with a blood test can tell you if you have diabetes."
)
st.caption(
    "The model learned from 768 women aged 21+ from the Pima Indians dataset. "
    "It may not work well for men, younger people, or other populations."
)

try:
    model = load_model()
except FileNotFoundError:
    st.error("Model file not found. Put diabetes_pipeline.pkl inside the 'models' folder.")
    st.stop()

# ---------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------
st.subheader("1. Enter the values")
with st.form("patient_form"):
    left, right = st.columns(2)

    with left:
        age = st.number_input("Age (years)", 21, 100, 35)
        pregnancies = st.number_input("Number of pregnancies", 0, 20, 1)
        glucose = st.number_input(
            "Glucose, 2 hours after a sugar drink (mg/dL)", 40, 300, 120,
            help="Blood sugar measured 2 hours after drinking a glucose solution (glucose tolerance test). "
                 "Do not enter a fasting or random value: those are lower and would give a misleadingly low score. "
                 "If your lab reports mmol/L, multiply by 18.")
        st.caption("Use the 2-hour value from a glucose tolerance test, not a fasting value. "
                   "Lab report in mmol/L? Multiply by 18.")
        blood_pressure = st.number_input(
            "Blood pressure (mm Hg)", 30, 150, 72, help="The lower number (diastolic).")
        bmi = st.number_input(
            "BMI", 15.0, 70.0, 32.0, step=0.1, help="Weight in kg divided by height in metres, squared.")

    with right:
        skin = st.number_input(
            "Skin-fold thickness (mm)", 5, 100, DEFAULTS["SkinThickness"],
            help="Thickness of the skin fold at the back of the upper arm. Most people have never had this "
                 "measured: ticking \"I don't know\" is fine.")
        skin_unknown = st.checkbox("I don't know this one (use a typical value)")
        insulin = st.number_input(
            "Insulin (mu U/ml)", 10, 900, DEFAULTS["Insulin"],
            help="Insulin level in the blood 2 hours after the glucose test. Most people have never had this "
                 "measured: ticking \"I don't know\" is fine.")
        insulin_unknown = st.checkbox("I don't know this one (use a typical value)", key="ins")
        dpf = st.number_input(
            "Family-history score", 0.05, 2.5, DEFAULTS["DiabetesPedigreeFunction"], step=0.01,
            help="A score (about 0.1 to 2.4) that summarises how much diabetes runs in the family. Higher = more.")
        dpf_unknown = st.checkbox("I don't know this one (use a typical value)", key="dpf")

    submitted = st.form_submit_button("Check this profile")

# ---------------------------------------------------------------
# Result
# ---------------------------------------------------------------
if submitted:
    # "I don't know" = a blank (NaN). The Pipeline's fill step replaces it with the
    # median it learned from the training patients, exactly as during training.
    values = {
        "Pregnancies": pregnancies, "Glucose": glucose, "BloodPressure": blood_pressure,
        "SkinThickness": np.nan if skin_unknown else skin,
        "Insulin": np.nan if insulin_unknown else insulin,
        "BMI": bmi,
        "DiabetesPedigreeFunction": np.nan if dpf_unknown else dpf,
        "Age": age,
    }
    patient = pd.DataFrame([values], columns=FEATURES)   # one row, same columns as training
    score = float(model.predict_proba(patient)[0, 1])    # 0 to 1: how much it resembles diabetic patients

    # Blanks are skipped here: only values someone actually typed can be out of range.
    outside = [name for name, (lo, hi) in TRAINED_RANGE.items()
               if pd.notna(values[name]) and not lo <= values[name] <= hi]
    left_blank = [name for name, flag in [("skin-fold thickness", skin_unknown),
                                          ("insulin", insulin_unknown),
                                          ("family-history score", dpf_unknown)] if flag]
    # Remember the result, so it stays on screen when someone moves the slider below.
    st.session_state["last_result"] = {"score": score, "outside": outside, "left_blank": left_blank}

last = st.session_state.get("last_result")
if last:
    score = last["score"]
    flagged = score > THRESHOLD

    st.subheader("2. Result")
    st.progress(score)
    st.write(f"**Model score: {score:.2f}** (the flag line is {THRESHOLD:.2f})")

    if flagged:
        st.warning(
            "**Flagged.** This profile looks similar to patients who had diabetes in the data the model "
            "learned from. That is not a diagnosis. Consider asking a clinician about a blood-sugar test.")
    else:
        st.info(
            "**Not flagged.** This profile looks less similar to patients with diabetes. "
            "That is not a reassurance either: this model misses about 4 in 10 people who do have diabetes.")
    st.caption("The score is how much a profile resembles diabetic patients in the data. "
               "It is not your personal chance of having diabetes, and changing a value such as BMI "
               "does not show what would happen if your weight changed.")
    st.info(
        "**Whatever the score:** a fasting glucose of 126 mg/dL (7.0 mmol/L) or higher, a 2-hour glucose of "
        "200 mg/dL (11.1 mmol/L) or higher, or an HbA1c of 6.5% or higher can indicate diabetes on its own. "
        "If you have any of these results, talk to a clinician.")

    if last["left_blank"]:
        st.caption("Left blank, so the model filled in a typical value from its training data: "
                   + ", ".join(last["left_blank"]) + ".")
    if last["outside"]:
        st.error("These values are outside what the model learned from, so treat the result with extra "
                 "caution: " + ", ".join(last["outside"]) + ".")

# ---------------------------------------------------------------
# Explore the flag line (reads the notebook's test results)
# ---------------------------------------------------------------
st.divider()
st.subheader("Explore: what if the flag line moved?")
try:
    tests = load_test_results()
except FileNotFoundError:
    st.info("Put test_predictions.csv inside the 'results' folder to see this section.")
else:
    cutoff = st.slider(
        "Flag line (a profile is flagged when its score is above this)",
        0.10, 0.90, THRESHOLD, 0.05)

    has_diabetes = tests["actual"] == 1
    flag = tests["rf_score"] > cutoff
    n_with, n_without = int(has_diabetes.sum()), int((~has_diabetes).sum())
    caught = int((flag & has_diabetes).sum())
    missed = int((~flag & has_diabetes).sum())
    false_alarms = int((flag & ~has_diabetes).sum())

    c1, c2, c3 = st.columns(3)
    c1.metric("Caught", f"{caught} of {n_with}", help="Patients who had diabetes and were flagged.")
    c2.metric("Missed", f"{missed} of {n_with}", help="Patients who had diabetes but were not flagged.")
    c3.metric("False alarms", f"{false_alarms} of {n_without}",
              help="Patients without diabetes who were flagged anyway.")

    st.write(
        f"At a flag line of **{cutoff:.2f}**, the model would have caught **{caught} of the {n_with}** "
        f"patients with diabetes and missed {missed}. It would also have flagged **{false_alarms} of the "
        f"{n_without}** patients without diabetes.")
    if last:
        verdict = "flagged" if last["score"] > cutoff else "not flagged"
        st.write(f"Your last profile scored {last['score']:.2f}, so at this flag line it would be **{verdict}**.")
    st.caption(
        "Lowering the line catches more people with diabetes but gives more false alarms; raising it does the "
        "opposite. The result above always uses 0.50, the line the notebook evaluated. This is for exploring "
        "only: these same 154 patients were used to measure the model, so a line picked here would look "
        "better than it really is.")

# ---------------------------------------------------------------
# Explanations for non-technical readers
# ---------------------------------------------------------------
st.divider()
with st.container(border=True):
    st.markdown("**Limitations: what this model cannot do**")
    st.markdown(
        "- **Who the data covers:** 768 women aged 21 or older of Pima Indian heritage. "
        "It may not work for men, younger people or other populations.\n"
        "- **What it misses:** on 154 test patients it caught about 6 in 10 people who had diabetes "
        "and missed about 4 in 10.\n"
        "- **False alarms:** it flagged 14 of the 100 test patients who did not have diabetes.\n"
        "- **Gaps in the data:** about half of the insulin values and 3 in 10 skin-fold values were "
        "missing and had to be filled in, so answers with those left blank are less reliable.\n"
        "- **Small sample:** with only 154 test patients, every number here is approximate.\n"
        "- **Not medical advice:** a real diagnosis needs a clinician and a blood test.")

with st.expander("How reliable is this?"):
    st.write(
        "Tested on 154 patients the model had never seen (from the project notebook):\n"
        "- **About 3 in 4** predictions were correct overall (accuracy 77%).\n"
        "- It **caught about 6 in 10** people who really had diabetes (recall 61%), so it misses about 4 in 10.\n"
        "- When it flagged someone, it was right about **7 in 10** times (precision 70%).\n"
        "- It was decent at ranking higher-risk above lower-risk profiles (AUC 0.82; 0.5 is a coin flip, 1.0 is perfect).\n\n"
        "It is a screening aid for learning, not a diagnostic tool.")

with st.expander("What does the model pay attention to?"):
    forest = model.named_steps["model"]   # the Random Forest inside the Pipeline
    importance = pd.Series(forest.feature_importances_, index=FEATURES).sort_values()
    st.bar_chart(importance, horizontal=True)
    st.caption("This shows what the model relies on in general. It does not explain this one result.")

with st.expander("About this project"):
    st.write(
        "Four models (Logistic Regression, a Decision Tree, a shallower Decision Tree and a Random Forest) "
        "were trained and compared. When the comparison was repeated 50 times on all 768 patients, Logistic "
        "Regression and the Random Forest were practically tied (AUC 0.84 and 0.83). The Random Forest was kept "
        "because it catches slightly more patients with diabetes (recall 60% against 56%). "
        "In the original data, missing measurements were hidden as zeros. They were "
        "turned into blanks and filled with the median of the training patients inside the model's "
        "pipeline, so the test patients never influenced the fill.")
