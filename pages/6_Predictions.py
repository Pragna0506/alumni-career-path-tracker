from pathlib import Path
import subprocess
import sys

import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Career Prediction Center", page_icon="🧠", layout="wide")

ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data3"
MODEL_DIR = ROOT_DIR / "models"

st.title("🧠 Career Prediction Center")
st.caption("Explore estimated career outcomes using the project's trained machine-learning models.")
st.info(
    "Predictions are estimates based on the supplied datasets. They are not guarantees of placement, salary, promotion or satisfaction."
)

MODEL_FILES = {
    "salary": MODEL_DIR / "salary_model.pkl",
    "promotion": MODEL_DIR / "promotion_model.pkl",
    "satisfaction": MODEL_DIR / "satisfaction_model.pkl",
    "placement": MODEL_DIR / "placement_model.pkl",
}

@st.cache_resource
def load_models():
    """Load the models; if old pickle files are incompatible, retrain in this runtime."""
    def load_all():
        loaded = {}
        for key, path in MODEL_FILES.items():
            if not path.exists():
                raise FileNotFoundError(f"Missing model file: {path.name}")
            loaded[key] = joblib.load(path)
        return loaded

    try:
        return load_all()
    except Exception as old_model_error:
        # This also repairs old scikit-learn pickle files that fail during joblib.load().
        result = subprocess.run(
            [sys.executable, str(ROOT_DIR / "train_models.py")],
            cwd=str(ROOT_DIR),
            capture_output=True,
            text=True,
            check=False,
        )
        if result.returncode != 0:
            raise RuntimeError(
                "Existing model files could not be loaded and automatic retraining failed.\n"
                f"Original model-loading error: {old_model_error}\n"
                f"Training output: {result.stdout}\n{result.stderr}"
            )
        return load_all()

try:
    models = load_models()
except Exception as exc:
    st.error("The prediction models could not be loaded or retrained.")
    st.code(str(exc))
    st.markdown(
        "Check that both CSV datasets are present in `data3/` and that `requirements.txt` "
        "installs successfully. The app attempts to retrain incompatible old model files automatically."
    )
    st.stop()

# Read the actual dataset to populate category choices, so the app and training data stay aligned.
try:
    education_df = pd.read_csv(DATA_DIR / "education_career_success.csv")
    placement_df = pd.read_csv(DATA_DIR / "job_placement.csv")
except Exception as exc:
    st.error(f"Could not read the project datasets: {exc}")
    st.stop()

def choices(df, column, fallback):
    if column not in df.columns:
        return fallback
    values = sorted(df[column].dropna().astype(str).unique().tolist())
    return values or fallback

st.subheader("1. Education and Career Profile")
with st.form("career_profile_form"):
    left, right = st.columns(2)
    with left:
        age = st.slider("Age", 18, 40, 23)
        gender = st.selectbox("Gender", choices(education_df, "Gender", ["Female", "Male"]))
        high_school_gpa = st.slider("High School GPA", 0.0, 4.0, 3.6, 0.1)
        sat_score = st.slider("SAT Score", 800, 1600, 1380, 10)
        university_gpa = st.slider("University GPA", 0.0, 4.0, 3.4, 0.1)
        field_of_study = st.selectbox("Field of Study", choices(education_df, "Field_of_Study", ["Computer Science"]))
        current_job_level = st.selectbox("Current Job Level", choices(education_df, "Current_Job_Level", ["Entry", "Mid", "Senior"]))
    with right:
        internships = st.slider("Internships Completed", 0, 10, 2)
        projects = st.slider("Projects Completed", 0, 20, 5)
        certifications = st.slider("Certifications", 0, 10, 2)
        soft_skills = st.slider("Soft Skills Score", 0, 10, 7)
        networking = st.slider("Networking Score", 0, 10, 6)
        job_offers = st.slider("Job Offers", 0, 10, 2)
        work_life_balance = st.slider("Work-Life Balance", 0, 10, 6)
        current_or_expected_salary = st.number_input("Current / Expected Salary (dataset units)", min_value=0.0, max_value=1000000.0, value=70000.0, step=1000.0)
    career_submitted = st.form_submit_button("🚀 Predict Career Outcomes", use_container_width=True)

if career_submitted:
    education_input = {
        "Age": age,
        "Gender": gender,
        "High_School_GPA": high_school_gpa,
        "SAT_Score": sat_score,
        "University_GPA": university_gpa,
        "Field_of_Study": field_of_study,
        "Internships_Completed": internships,
        "Projects_Completed": projects,
        "Certifications": certifications,
        "Soft_Skills_Score": soft_skills,
        "Networking_Score": networking,
        "Job_Offers": job_offers,
        "Current_Job_Level": current_job_level,
        "Work_Life_Balance": work_life_balance,
    }

    salary_input = pd.DataFrame([education_input])
    promotion_input = pd.DataFrame([{**education_input, "Starting_Salary": current_or_expected_salary}])
    satisfaction_input = pd.DataFrame([{**education_input, "Starting_Salary": current_or_expected_salary}])

    st.subheader("2. Career Prediction Results")
    c1, c2, c3 = st.columns(3)
    with c1:
        salary_value = float(models["salary"].predict(salary_input)[0])
        st.metric("Estimated Salary", f"{salary_value:,.0f}", help="Displayed in the same units as the training dataset.")
    with c2:
        promotion_value = float(models["promotion"].predict(promotion_input)[0])
        st.metric("Estimated Years to Promotion", f"{promotion_value:.1f} years")
    with c3:
        satisfaction_value = float(models["satisfaction"].predict(satisfaction_input)[0])
        st.metric("Estimated Career Satisfaction", f"{satisfaction_value:.1f} / 10")

    st.subheader("3. Career Readiness Score")
    readiness = (
        (university_gpa / 4.0) * 30
        + (soft_skills / 10.0) * 20
        + (networking / 10.0) * 15
        + (min(internships, 5) / 5.0) * 15
        + (min(projects, 10) / 10.0) * 10
        + (min(certifications, 5) / 5.0) * 10
    )
    st.progress(int(round(readiness)))
    st.metric("Career Readiness", f"{readiness:.0f} / 100")
    if readiness >= 75:
        st.success("Strong readiness profile. Continue building practical experience.")
    elif readiness >= 50:
        st.info("Developing profile. Focus on the improvement suggestions below.")
    else:
        st.warning("There are several areas to strengthen before applying for opportunities.")

    st.subheader("4. Suggested Improvement Roadmap")
    suggestions = []
    if soft_skills < 7:
        suggestions.append("Practise communication, teamwork and presentation skills.")
    if networking < 6:
        suggestions.append("Build professional connections through events, alumni and communities.")
    if internships < 2:
        suggestions.append("Apply for internships or practical industry experience.")
    if projects < 3:
        suggestions.append("Build and document more practical projects.")
    if certifications < 2:
        suggestions.append("Complete relevant certifications aligned with your target role.")
    if university_gpa < 3.0:
        suggestions.append("Strengthen core academic subjects and maintain a consistent study plan.")
    if not suggestions:
        suggestions.append("Your selected profile is balanced. Keep learning and update your projects and skills regularly.")
    for item in suggestions:
        st.write(f"• {item}")
    st.caption("Career readiness is a transparent rule-based indicator created for this dashboard; it is not a trained ML prediction.")

st.divider()
st.subheader("5. Placement Prediction")
st.write("Enter a placement profile based on the job placement dataset.")
with st.form("placement_form"):
    p1, p2 = st.columns(2)
    with p1:
        placement_age = st.slider("Placement Profile Age", 18, 40, 24)
        placement_gender = st.selectbox("Placement Profile Gender", choices(placement_df, "gender", ["Female", "Male"]))
        degree = st.selectbox("Degree", choices(placement_df, "degree", ["Bachelor's"]))
        stream = st.selectbox("Stream", choices(placement_df, "stream", ["Computer Science"]))
    with p2:
        college = st.selectbox("College", choices(placement_df, "college_name", ["Unknown"]))
        placement_gpa = st.slider("Placement GPA", 0.0, 4.0, 3.5, 0.1)
        experience = st.slider("Years of Experience", 0.0, 10.0, 1.0, 0.5)
    placement_submitted = st.form_submit_button("🎯 Predict Placement", use_container_width=True)

if placement_submitted:
    placement_input = pd.DataFrame([{
        "age": placement_age,
        "gender": placement_gender,
        "degree": degree,
        "stream": stream,
        "college_name": college,
        "gpa": placement_gpa,
        "years_of_experience": experience,
    }])
    placement_class = models["placement"].predict(placement_input)[0]
    class_label = str(placement_class)
    if hasattr(models["placement"], "predict_proba"):
        probabilities = models["placement"].predict_proba(placement_input)[0]
        class_names = [str(c) for c in models["placement"].classes_]
        probability_map = dict(zip(class_names, probabilities))
        placed_probability = probability_map.get("Placed", 0.0)
        st.metric("Estimated Placement Probability", f"{placed_probability:.1%}")
    if class_label.lower() == "placed":
        st.success("The model predicts: Placed")
    else:
        st.warning(f"The model predicts: {class_label}")
