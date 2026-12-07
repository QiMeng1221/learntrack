
import streamlit as st
import pandas as pd
import numpy as np
import joblib
from pathlib import Path

# =====================================================
# 1. Page configuration
# =====================================================

st.set_page_config(
    page_title="LearnTrack",
    page_icon="🎓",
    layout="wide"
)

BASE_DIR = Path(__file__).resolve().parent

# =====================================================
# 2. Load deployment artifacts
# =====================================================

@st.cache_resource
def load_artifacts():
    return joblib.load(
        BASE_DIR / "dashboard_artifacts.joblib"
    )


@st.cache_data
def load_reference_data():

    benchmarks = pd.read_csv(
        BASE_DIR / "course_benchmarks.csv"
    )

    shap_importance = pd.read_csv(
        BASE_DIR / "shap_importance.csv"
    )

    return benchmarks, shap_importance


artifacts = load_artifacts()

benchmarks, shap_importance = load_reference_data()

kmeans = artifacts["kmeans"]
scaler = artifacts["scaler"]

cluster_features = artifacts["cluster_features"]
numerical_features = artifacts["numerical_features"]

cluster_names = artifacts["cluster_names"]
cluster_profiles = artifacts["cluster_profiles"]

dashboard_features = artifacts["dashboard_features"]

# =====================================================
# 3. Define dashboard indicators and recommendations
# =====================================================

indicator_names = {
    "nevents": "Activity Intensity",
    "ndays_act": "Participation Persistence",
    "nchapters": "Content Coverage"
}

indicator_units = {
    "nevents": "events",
    "ndays_act": "days",
    "nchapters": "chapters"
}

recommendations = {

    "nevents": (
        "Increase meaningful interaction with course "
        "materials by completing exercises, reviewing "
        "examples, and participating in learning activities."
    ),

    "ndays_act": (
        "Distribute your learning activities across "
        "more days. Establish a manageable learning "
        "schedule and return to the course regularly."
    ),

    "nchapters": (
        "Review available course chapters that you "
        "have not yet explored. Prioritize relevant "
        "content and check your understanding."
    )
}

profile_recommendations = {

    0: (
        "Start with manageable learning activities. "
        "Explore the course materials and establish "
        "a sustainable participation routine."
    ),

    1: (
        "Maintain your engagement and identify "
        "specific learning behaviors that could "
        "be strengthened."
    ),

    2: (
        "Continue meaningful forum participation, "
        "while balancing discussion activities with "
        "course content and exercises."
    ),

    3: (
        "Maintain your engagement while focusing "
        "on learning quality, comprehension, "
        "and sustainable study habits."
    )
}

# Extract global SHAP weights
shap_weights = (
    shap_importance
    .set_index("Feature")["Importance_Pct"]
    .to_dict()
)

# =====================================================
# 4. Define learner classification function
# =====================================================

def identify_learner(input_data):

    X_new = pd.DataFrame(
        [input_data],
        columns=cluster_features
    ).astype(float)

    # Apply the original clustering preprocessing
    X_new[numerical_features] = scaler.transform(
        X_new[numerical_features]
    )

    # Predict learner type
    cluster_id = int(kmeans.predict(X_new)[0])

    return cluster_id

# =====================================================
# 5. Define engagement assessment function
# =====================================================

def assess_engagement(course_id, input_data):

    assessment = []

    for feature in dashboard_features:

        course_reference = benchmarks.loc[
            (benchmarks["course_id"] == course_id)
            & (benchmarks["Feature"] == feature)
        ]

        active_median = float(
            course_reference.loc[
                course_reference["Reference_Group"] == "Active",
                "Median"
            ].iloc[0]
        )

        certified_median = float(
            course_reference.loc[
                course_reference["Reference_Group"] == "Certified",
                "Median"
            ].iloc[0]
        )

        current_value = input_data[feature]

        # Calculate relative engagement gap
        if certified_median > 0:

            reference_ratio = (
                current_value / certified_median
            )

            gap = max(
                0.0,
                1.0 - reference_ratio
            )

        else:
            reference_ratio = np.nan
            gap = 0.0

        # SHAP-informed recommendation priority
        shap_weight = shap_weights[feature] / 100

        priority_score = gap * shap_weight

        assessment.append({

            "Feature": feature,

            "Indicator": indicator_names[feature],

            "Current": current_value,

            "Active_Median": active_median,

            "Certified_Median": certified_median,

            "Reference_Ratio": reference_ratio,

            "Gap": gap,

            "SHAP_Importance": shap_weights[feature],

            "Priority": priority_score
        })

    return pd.DataFrame(assessment)

# =====================================================
# 6. Dashboard title and introduction
# =====================================================

st.title("🎓 LearnTrack")

st.subheader(
    "Explainable Learning Behavior Dashboard"
)

st.write(
    "Understand your learning profile, assess your "
    "engagement, and receive personalized learning "
    "recommendations."
)

st.info(
    "This research prototype uses historical "
    "whole-course learning activities. Its benchmarks "
    "are descriptive references, not validated "
    "real-time progress targets."
)

# =====================================================
# 7. Sidebar: learning behavior input
# =====================================================

st.sidebar.header("Learning Activity Input")

with st.sidebar.form("learning_input"):

    course_id = st.selectbox(
        "Select your course",
        sorted(benchmarks["course_id"].unique())
    )

    viewed = st.selectbox(
        "Viewed course content?",
        options=[0, 1],
        index=1,
        format_func=lambda x: "Yes" if x == 1 else "No"
    )

    explored = st.selectbox(
        "Explored substantial course content?",
        options=[0, 1],
        format_func=lambda x: "Yes" if x == 1 else "No"
    )

    nevents = st.number_input(
        "Number of learning events",
        min_value=0,
        value=150,
        step=1
    )

    ndays_act = st.number_input(
        "Number of active learning days",
        min_value=0,
        value=12,
        step=1
    )

    nplay_video = st.number_input(
        "Number of video plays",
        min_value=0,
        value=20,
        step=1
    )

    nchapters = st.number_input(
        "Number of chapters explored",
        min_value=0,
        value=8,
        step=1
    )

    nforum_posts = st.number_input(
        "Number of forum posts",
        min_value=0,
        value=0,
        step=1
    )

    submitted = st.form_submit_button(
        "Analyze My Learning",
        use_container_width=True
    )

# Store submitted values
if submitted:

    st.session_state["learning_data"] = {

        "viewed": viewed,
        "explored": explored,
        "nevents": nevents,
        "ndays_act": ndays_act,
        "nplay_video": nplay_video,
        "nchapters": nchapters,
        "nforum_posts": nforum_posts
    }

    st.session_state["selected_course"] = course_id

# =====================================================
# 8. Display dashboard results
# =====================================================

if "learning_data" not in st.session_state:

    st.write(
        "Enter your learning activity information "
        "in the sidebar and click "
        "**Analyze My Learning** to get started."
    )

else:

    input_data = st.session_state["learning_data"]
    selected_course = st.session_state["selected_course"]

    # Check obvious inconsistencies in user inputs
    if (
        input_data["explored"] == 1
        and input_data["viewed"] == 0
    ):

        st.error(
            "Please check your inputs: substantial "
            "course exploration normally requires "
            "viewing course content."
        )

        st.stop()

    st.caption(f"Selected course: {selected_course}")

    # -------------------------------------------------
    # 8.1 Learner profile identification
    # -------------------------------------------------

    cluster_id = identify_learner(input_data)

    learner_type = cluster_names[cluster_id]

    profile = cluster_profiles.loc[cluster_id]

    st.header("1. Your Learning Profile")

    st.subheader(learner_type)

    st.write(profile_recommendations[cluster_id])

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Historical profile size",
        f"{profile['Percentage']:.2f}%"
    )

    col2.metric(
        "Historical mean grade",
        f"{profile['grade']:.2f}"
    )

    col3.metric(
        "Historical certification rate",
        f"{profile['certified'] * 100:.2f}%"
    )

    st.caption(
        "These statistics describe historical enrollment "
        "records in the assigned cluster. They are not "
        "individual grade or certification predictions."
    )

    # -------------------------------------------------
    # 8.2 Engagement assessment
    # -------------------------------------------------

    st.divider()

    st.header("2. Your Engagement Status")

    assessment = assess_engagement(
        selected_course,
        input_data
    )

    cols = st.columns(3)

    for i, (_, row) in enumerate(
        assessment.iterrows()
    ):

        with cols[i]:

            st.subheader(row["Indicator"])

            st.metric(
                "Your activity",
                f"{row['Current']:,.0f}"
            )

            ratio = row["Reference_Ratio"]

            if np.isfinite(ratio):

                st.progress(
                    float(np.clip(ratio, 0, 1))
                )

                st.write(
                    f"**{ratio * 100:.1f}%** of "
                    "certified learner median"
                )

            st.write(
                f"Active learner median: "
                f"{row['Active_Median']:,.1f}"
            )

            st.write(
                f"Certified learner median: "
                f"{row['Certified_Median']:,.1f}"
            )

            st.caption(
                f"Global SHAP importance: "
                f"{row['SHAP_Importance']:.2f}%"
            )

    st.caption(
        "Progress bars represent ratios to historical "
        "reference values, not course completion percentages."
    )

    # -------------------------------------------------
    # 8.3 Visual comparison with historical benchmarks
    # -------------------------------------------------

    st.subheader("Comparison with Historical Learners")

    # Normalize all indicators to the certified median
    comparison = assessment.loc[
        assessment["Certified_Median"] > 0
    ].copy()

    comparison["Your Activity"] = (
        comparison["Current"]
        / comparison["Certified_Median"] * 100
    )

    comparison["Active Learners"] = (
        comparison["Active_Median"]
        / comparison["Certified_Median"] * 100
    )

    comparison["Certified Learners"] = 100.0

    chart_data = comparison.set_index("Indicator")[
        [
            "Your Activity",
            "Active Learners",
            "Certified Learners"
        ]
    ]

    st.bar_chart(
        chart_data,
        stack=False,
        y_label="Percentage of certified learner median"
    )

    # -------------------------------------------------
    # 8.4 Personalized recommendations
    # -------------------------------------------------

    st.divider()

    st.header("3. Personalized Recommendations")

    priority_table = assessment.sort_values(
        "Priority",
        ascending=False
    )

    priority_table = priority_table.loc[
        priority_table["Priority"] > 0
    ]

    if priority_table.empty:

        st.success(
            "You have reached or exceeded the available "
            "certified learner reference values for all "
            "three core indicators. Continue focusing "
            "on meaningful learning and comprehension."
        )

    else:

        for rank, (_, row) in enumerate(
            priority_table.iterrows(),
            start=1
        ):

            feature = row["Feature"]

            with st.container(border=True):

                st.markdown(
                    f"**Priority {rank}: "
                    f"{row['Indicator']}**"
                )

                st.write(recommendations[feature])

                st.caption(
                    f"Relative benchmark gap: "
                    f"{row['Gap'] * 100:.1f}% | "
                    f"SHAP importance: "
                    f"{row['SHAP_Importance']:.2f}%"
                )

    st.caption(
        "Recommendation priorities combine relative "
        "engagement gaps with global SHAP importance. "
        "This is a research-informed heuristic, not "
        "a validated intervention algorithm."
    )

# =====================================================
# 9. Explainable AI: research evidence
# =====================================================

st.divider()

st.header("4. Why These Behaviors Matter")

st.write(
    "XGBoost and SHAP analysis identified overall "
    "learning activity, active learning days, and "
    "chapter exploration as the three most important "
    "behavioral predictors of learning performance."
)

importance_plot = (
    shap_importance
    .sort_values("Importance_Pct", ascending=False)
    .set_index("Feature")[["Importance_Pct"]]
)

st.bar_chart(
    importance_plot,
    y_label="Relative SHAP importance (%)"
)

st.write(
    "Together, these three indicators account for "
    "approximately 74.73% of the total normalized "
    "mean absolute SHAP importance."
)

# =====================================================
# 10. Research methodology and limitations
# =====================================================

with st.expander("About the Research and Methodology"):

    st.markdown("""
    **Research dataset**

    - 260,832 enrollment records for learner clustering.
    - Five HarvardX online courses.
    - 235,174 enrollment records with observed grades
      for XGBoost analysis.

    **Machine learning methods**

    - K-means clustering identified four learner types.
    - XGBoost regression modeled learning performance.
    - Student-level 70/20/10 data splitting prevented
      student overlap across datasets.
    - SHAP analysis identified important predictors.

    **XGBoost test performance**

    - RMSE: 7.5489 grade points.
    - MAE: 1.6467 grade points.
    - R-squared: 0.7518.

    **Limitations**

    - Learning behaviors are whole-course cumulative data.
    - Historical benchmarks are not validated
      course-stage-specific targets.
    - Grades are highly zero-inflated, and prediction
      errors differ substantially across grade groups.
    - SHAP importance does not establish causal effects.
    - Learner profiles describe behavioral patterns,
      not fixed learner characteristics.
    - The effectiveness of the recommendations has
      not been evaluated through an intervention study.
    """)

st.divider()

st.caption(
    "LearnTrack | Explainable Learning Analytics "
    "| Educational Research Prototype"
)
