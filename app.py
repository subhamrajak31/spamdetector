
"""
SpamDetector
A lightweight SMS spam classification application.
"""

from pathlib import Path
import json
import sys

import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st


# ==========================================
# 1. PROJECT CONFIGURATION
# ==========================================

ROOT = Path(__file__).resolve().parent

# Ensure the src package is importable
sys.path.insert(0, str(ROOT / "src"))

from spamguard.prediction import load_predictor


MODEL_PATH = ROOT / "models" / "spamdetector_model.joblib"
METADATA_PATH = ROOT / "models" / "model_metadata.json"

REPORT_DIR = ROOT / "reports" / "phase2"

st.set_page_config(
    page_title="SpamDetector",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ==========================================
# 2. LOAD MODEL AND METADATA
# ==========================================

@st.cache_resource
def get_predictor():
    """Load the fitted ML pipeline once."""
    return load_predictor(MODEL_PATH)


@st.cache_data
def load_metadata():
    """Read saved model metadata."""
    if not METADATA_PATH.exists():
        return {}

    with open(METADATA_PATH, "r", encoding="utf-8") as file:
        return json.load(file)


@st.cache_data
def load_report(filename):
    """Load an evaluation report when available."""
    path = REPORT_DIR / filename

    if not path.exists():
        return pd.DataFrame()

    return pd.read_csv(path)


try:
    predictor = get_predictor()
    metadata = load_metadata()

except Exception as exc:
    st.error("Unable to load the trained SpamDetector model.")
    st.exception(exc)
    st.stop()


# ==========================================
# 3. SIDEBAR
# ==========================================

st.sidebar.title("🛡️ SpamDetector")

st.sidebar.caption(
    "Machine Learning Powered SMS Classification"
)

page = st.sidebar.radio(
    "Navigation",
    [
        "Spam Detection",
        "Model Dashboard",
        "About Project"
    ]
)

st.sidebar.divider()

st.sidebar.success("ML Model Loaded Successfully")

st.sidebar.caption(
    "Classification: HAM / SPAM"
)

st.sidebar.caption(
    "Your messages are not stored or transmitted externally."
)


# ==========================================
# 4. APPLICATION HEADER
# ==========================================

st.title("🛡️ SpamDetector")

st.markdown(
    "An intelligent SMS classification system "
    "powered by Natural Language Processing and Machine Learning."
)

st.divider()


# ==========================================
# 5. SPAM DETECTION PAGE
# ==========================================

if page == "Spam Detection":

    st.subheader("Analyze Your Message")

    st.write(
        "Enter an SMS message below. "
        "SpamDetector will determine whether it is legitimate or spam."
    )

    with st.form("prediction_form"):

        message = st.text_area(
            "SMS Message",
            placeholder=(
                "Example: Congratulations! You have won "
                "a free prize. Claim now!"
            ),
            height=170,
            max_chars=10000
        )

        submitted = st.form_submit_button(
            "🔍 Analyze Message",
            use_container_width=True
        )

    if submitted:

        try:
            result = predictor.predict(message)

            st.divider()
            st.subheader("Classification Result")

            if result.is_spam:

                st.error(
                    "🚨 SPAM DETECTED"
                )

                st.write(
                    "This message has been classified as "
                    "SPAM by the trained machine learning model."
                )

            else:

                st.success(
                    "✅ HAM — LEGITIMATE MESSAGE"
                )

                st.write(
                    "This message has been classified as "
                    "HAM by the trained machine learning model."
                )

            with st.expander("Technical prediction details"):

                st.write(
                    f"Decision score: {result.decision_score:.6f}"
                )

                st.write(
                    f"Decision threshold: {result.threshold:.6f}"
                )

                st.caption(
                    "The decision score is not a probability "
                    "or calibrated confidence percentage."
                )

        except (ValueError, TypeError) as exc:

            st.warning(str(exc))

        except Exception:

            st.error(
                "An unexpected prediction error occurred. "
                "Please try again."
            )

    st.divider()

    st.caption(
        "Privacy: Messages are processed locally by the "
        "saved ML model. No message history is stored."
    )


# ==========================================
# 6. MODEL PERFORMANCE DASHBOARD
# ==========================================

elif page == "Model Dashboard":

    st.subheader("Model Performance Dashboard")

    st.write(
        "The following metrics were obtained from the "
        "untouched test dataset."
    )

    metrics = metadata.get("final_test_metrics", {})

    if not metrics:

        metric_df = load_report("final_test_metrics.csv")

        if not metric_df.empty:
            metrics = metric_df.set_index("metric")["value"].to_dict()

    metric_items = [
        ("Accuracy", "accuracy"),
        ("Spam Precision", "spam_precision"),
        ("Spam Recall", "spam_recall"),
        ("Spam F1", "spam_f1"),
        ("ROC-AUC", "roc_auc"),
        ("Average Precision", "average_precision")
    ]

    for start in range(0, len(metric_items), 3):

        cols = st.columns(3)

        for col, (label, key) in zip(
            cols,
            metric_items[start:start + 3]
        ):

            value = metrics.get(key)

            if value is not None:

                col.metric(
                    label,
                    f"{float(value) * 100:.2f}%"
                )

    st.divider()

    st.subheader("Confusion Matrix")

    confusion = metadata.get("confusion_matrix")

    if confusion is None:

        cm_df = load_report("confusion_matrix.csv")

        if not cm_df.empty:
            confusion = cm_df.values.tolist()

    if confusion is not None:

        fig, ax = plt.subplots(figsize=(7, 5))

        image = ax.imshow(confusion, cmap="Blues")

        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])

        ax.set_xticklabels(["HAM", "SPAM"])
        ax.set_yticklabels(["HAM", "SPAM"])

        ax.set_xlabel("Predicted Label")
        ax.set_ylabel("Actual Label")
        ax.set_title("SpamDetector Confusion Matrix")

        for i in range(2):
            for j in range(2):

                ax.text(
                    j,
                    i,
                    str(confusion[i][j]),
                    ha="center",
                    va="center",
                    fontsize=14
                )

        fig.colorbar(image, ax=ax)
        fig.tight_layout()

        st.pyplot(fig)
        plt.close(fig)

    else:

        st.info("Confusion matrix report is unavailable.")

    st.divider()

    st.subheader("Algorithm Comparison")

    comparison = load_report("tuned_model_comparison.csv")

    if not comparison.empty:

        st.dataframe(
            comparison,
            use_container_width=True,
            hide_index=True
        )

    else:

        st.info("Tuned model comparison report is unavailable.")

    st.caption(
        "Performance values describe the saved final evaluation. "
        "They are not live performance estimates."
    )


# ==========================================
# 7. ABOUT PROJECT
# ==========================================

elif page == "About Project":

    st.subheader("About SpamDetector")

    st.write(
        """
        SpamDetector is an end-to-end machine learning project
        developed to classify SMS messages into HAM and SPAM.

        It uses Natural Language Processing and a trained
        Scikit-learn classification pipeline.
        """
    )

    st.markdown("### Technology Stack")

    st.write(
        """
        - Python
        - Scikit-learn
        - Pandas and NumPy
        - TF-IDF Vectorization
        - LinearSVC
        - Streamlit
        - Joblib
        - Matplotlib
        """
    )

    st.markdown("### Selected Machine Learning Model")

    model_config = metadata.get(
        "model_configuration",
        {}
    )

    classifier_params = model_config.get(
        "classifier_parameters",
        {}
    )

    st.write("**Classifier:** LinearSVC")
    st.write("**Vectorizer:** TF-IDF")
    st.write("**N-gram range:** (1, 2)")
    st.write(
        f"**Minimum document frequency:** "
        f"{model_config.get('min_df', 2)}"
    )

    st.write("**Classifier parameters:**")
    st.json(classifier_params)

    st.write(
        f"**Decision threshold:** "
        f"{predictor.threshold:.4f}"
    )

    st.markdown("### Dataset")

    st.write(
        """
        SMS Spam Collection dataset.

        Final cleaned dataset:
        - 4,516 HAM messages.
        - 642 SPAM messages.
        - 5,158 total messages.
        """
    )

    st.markdown("### Project Architecture")

    st.code(
        """
Raw SMS
   |
Text Normalization
   |
TF-IDF Vectorization
   |
LinearSVC
   |
Decision Threshold
   |
HAM / SPAM
        """,
        language="text"
    )

    st.markdown("### GitHub Repository")

    st.markdown(
        "[View SpamDetector on GitHub]"
        "(https://github.com/subhamrajak31/spamdetector)"
    )

    st.caption(
        "Developed as an end-to-end machine learning engineering project."
    )


# ==========================================
# 8. FOOTER
# ==========================================

st.divider()

st.caption(
    "SpamDetector | NLP + Machine Learning | "
    "Built using Python and Scikit-learn"
)
