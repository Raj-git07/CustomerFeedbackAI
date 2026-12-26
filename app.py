
from pathlib import Path

import pandas as pd
import streamlit as st

from src.inference import get_analyzer


ROOT = Path(__file__).resolve().parent
REPORTS = ROOT / "reports"

st.set_page_config(
    page_title="CustomerFeedbackAI",
    page_icon="💬",
    layout="wide"
)

st.markdown("""
<style>
    .block-container {
        padding-top: 2rem;
        max-width: 1200px;
    }

    [data-testid="stMetric"] {
        border: 1px solid #80808040;
        padding: 18px;
        border-radius: 12px;
    }

    .stButton > button {
        border-radius: 8px;
        font-weight: 600;
    }
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_analyzer():

    return get_analyzer()


try:

    analyzer = load_analyzer()

except Exception as exc:

    st.error(f"Unable to load models: {exc}")
    st.stop()


st.title("💬 CustomerFeedbackAI")

st.caption(
    "Intelligent customer feedback analysis "
    "using NLP, machine learning and deep learning."
)


def display_prediction(title, prediction):

    st.metric(
        title,
        prediction["label"]
    )

    confidence = prediction.get("confidence")

    if confidence is not None:

        st.progress(
            min(1.0, max(0.0, confidence))
        )

        st.caption(
            f"Model score: {confidence:.2%}"
        )

    else:

        st.caption("Probability score unavailable")


def display_probabilities(prediction):

    probabilities = prediction.get(
        "probabilities"
    )

    if probabilities:

        frame = pd.DataFrame({
            "Class": list(probabilities.keys()),
            "Score": list(probabilities.values())
        })

        st.bar_chart(
            frame,
            x="Class",
            y="Score"
        )

    else:

        st.info(
            "This classifier does not provide probabilities."
        )


with st.sidebar:

    st.header("CustomerFeedbackAI")

    st.success("Models loaded")

    st.markdown("""
    **Prediction tasks**

    - Sentiment analysis
    - Complaint classification
    - Priority prediction
    """)

    st.divider()

    st.markdown("""
    **Technology stack**

    - Python
    - Scikit-learn
    - TensorFlow / Keras
    - TF-IDF
    - Streamlit
    - FastAPI
    """)

    st.divider()

    st.caption(
        "AI-assisted analysis. Priority predictions "
        "require human review."
    )


tab1, tab2, tab3, tab4 = st.tabs([
    "🔍 Analyze Feedback",
    "📁 Batch Analysis",
    "📊 Model Performance",
    "ℹ️ About"
])


with tab1:

    st.subheader("Analyze customer feedback")

    examples = [
        "",
        "My order arrived late and the packaging was damaged.",
        "Excellent product quality and fast delivery.",
        "I was charged twice for the same order.",
        "The application keeps crashing.",
        "Customer support resolved my issue quickly."
    ]

    example = st.selectbox(
        "Try an example",
        examples
    )

    text = st.text_area(
        "Enter customer feedback",
        value=example,
        height=160,
        max_chars=5000,
        key=f"feedback_{examples.index(example)}"
    )

    include_ann = st.checkbox(
        "Compare with experimental ANN"
    )

    metadata = None

    if include_ann:

        use_metadata = st.checkbox(
            "Include customer metadata"
        )

        if use_metadata:

            with st.expander(
                "Customer information",
                expanded=True
            ):

                encoder = analyzer.load_ann(True)[1]

                categories = (
                    encoder
                    .named_transformers_["categorical"]
                    .categories_
                )

                col1, col2 = st.columns(2)

                with col1:

                    channel = st.selectbox(
                        "Channel",
                        categories[0].tolist()
                    )

                    customer_type = st.selectbox(
                        "Customer type",
                        categories[1].tolist()
                    )

                with col2:

                    order_value = st.number_input(
                        "Order value",
                        min_value=0.0,
                        value=100.0
                    )

                    days = st.number_input(
                        "Days as customer",
                        min_value=0,
                        value=30,
                        step=1
                    )

                metadata = {
                    "channel": channel,
                    "customer_type": customer_type,
                    "order_value": order_value,
                    "days_as_customer": days
                }

    if st.button(
        "Analyze Feedback",
        type="primary",
        use_container_width=True
    ):

        try:

            with st.spinner("Analyzing feedback..."):

                result = analyzer.analyze(
                    text,
                    include_ann=include_ann,
                    metadata=metadata
                )

            st.session_state["analysis_result"] = result

        except Exception as exc:

            st.session_state.pop("analysis_result", None)
            st.error(str(exc))

    result = st.session_state.get("analysis_result")

    if result:

        st.divider()

        st.subheader("Analysis Results")

        st.caption(
            f"Analyzed feedback: {result['feedback']}"
        )

        c1, c2, c3 = st.columns(3)

        with c1:

            display_prediction(
                "Sentiment",
                result["sentiment"]
            )

        with c2:

            display_prediction(
                "Complaint Type",
                result["complaint_type"]
            )

        with c3:

            display_prediction(
                "Priority",
                result["priority"]
            )

        st.warning(
            "Priority classification has limited validation "
            "accuracy. Use this prediction as decision support, "
            "not automatic escalation."
        )

        st.caption(
            "Inference latency: "
            f"{result['latency_ms']} ms"
        )

        st.caption(
            "Model scores are not calibrated guarantees "
            "of prediction correctness."
        )

        with st.expander("Class probability distributions"):

            p1, p2, p3 = st.columns(3)

            with p1:

                st.markdown("**Sentiment**")

                display_probabilities(
                    result["sentiment"]
                )

            with p2:

                st.markdown("**Complaint**")

                display_probabilities(
                    result["complaint_type"]
                )

            with p3:

                st.markdown("**Priority**")

                display_probabilities(
                    result["priority"]
                )

        if "ann_priority" in result:

            st.subheader("Traditional ML vs ANN")

            a1, a2 = st.columns(2)

            with a1:

                display_prediction(
                    "Traditional ML",
                    result["priority"]
                )

            with a2:

                display_prediction(
                    result["ann_priority"]["model"],
                    result["ann_priority"]
                )

            if (
                result["priority"]["label"]
                != result["ann_priority"]["label"]
            ):

                st.info(
                    "The models disagree. Human review "
                    "is recommended."
                )

        with st.expander("Raw JSON response"):

            st.json(result)


with tab2:

    st.subheader("Batch Feedback Analysis")

    st.write(
        "Upload a CSV containing a feedback_text column. "
        "A maximum of 1000 rows is supported."
    )

    template = pd.DataFrame({
        "feedback_text": [
            "My product arrived damaged.",
            "Excellent customer service.",
            "I need a refund."
        ]
    })

    st.download_button(
        "Download sample CSV",
        template.to_csv(index=False),
        file_name="sample_feedback.csv",
        mime="text/csv"
    )

    uploaded = st.file_uploader(
        "Upload feedback CSV",
        type=["csv"]
    )

    if uploaded is not None:

        try:

            frame = pd.read_csv(uploaded)

            st.dataframe(
                frame.head(10),
                use_container_width=True
            )

            if "feedback_text" not in frame.columns:

                st.error(
                    "CSV must contain feedback_text."
                )

            elif len(frame) > 1000:

                st.error("Maximum 1000 rows allowed.")

            elif st.button(
                "Analyze Batch",
                type="primary"
            ):

                with st.spinner("Processing feedback..."):

                    texts = (
                        frame["feedback_text"]
                        .fillna("")
                        .astype(str)
                        .tolist()
                    )

                    predictions = analyzer.analyze_batch(
                        texts
                    )

                    output = pd.DataFrame(predictions)

                st.session_state["batch_result"] = output

        except Exception as exc:

            st.error(str(exc))

    output = st.session_state.get("batch_result")

    if output is not None:

        st.subheader("Batch Results")

        valid = output[
            output["error"].isna()
        ]

        c1, c2, c3 = st.columns(3)

        c1.metric("Total feedback", len(output))
        c2.metric("Successful", len(valid))
        c3.metric("Failed", len(output) - len(valid))

        st.dataframe(
            output,
            use_container_width=True
        )

        if not valid.empty:

            c1, c2 = st.columns(2)

            with c1:

                st.markdown("**Sentiment Distribution**")

                st.bar_chart(
                    valid["sentiment"].value_counts()
                )

            with c2:

                st.markdown("**Priority Distribution**")

                st.bar_chart(
                    valid["priority"].value_counts()
                )

            st.markdown("**Complaint Distribution**")

            st.bar_chart(
                valid["complaint_type"].value_counts()
            )

        st.download_button(
            "Download Analysis Results",
            output.to_csv(index=False),
            file_name="feedback_analysis.csv",
            mime="text/csv"
        )


with tab3:

    st.subheader("Model Evaluation")

    tuned_path = REPORTS / "tuned_model_results.csv"

    if tuned_path.exists():

        tuned = pd.read_csv(tuned_path)

        columns = [
            "task",
            "model",
            "accuracy",
            "precision",
            "recall",
            "f1"
        ]

        st.markdown("### Traditional ML — Validation")

        st.dataframe(
            tuned[columns].round(4),
            use_container_width=True
        )

        st.bar_chart(
            tuned,
            x="task",
            y=["accuracy", "f1"]
        )

    ann_path = REPORTS / "ann_comparison.csv"

    if ann_path.exists():

        comparison = pd.read_csv(ann_path)

        st.markdown("### Traditional ML vs ANN")

        st.dataframe(
            comparison[
                ["model", "accuracy", "f1"]
            ].round(4),
            use_container_width=True
        )

        st.bar_chart(
            comparison,
            x="model",
            y="f1"
        )

    test_path = REPORTS / "final_test_results.csv"

    if test_path.exists():

        st.markdown("### Held-out Test Evaluation")

        st.dataframe(
            pd.read_csv(test_path).round(4),
            use_container_width=True
        )

    figures = REPORTS / "figures"

    if figures.exists():

        st.markdown("### Evaluation Visualizations")

        for name in [
            "tuned_model_comparison.png",
            "ml_vs_ann.png",
            "priority_text_ann_training.png",
            "priority_combined_ann_training.png"
        ]:

            path = figures / name

            if path.exists():

                st.image(
                    str(path),
                    use_container_width=True
                )


with tab4:

    st.subheader("About CustomerFeedbackAI")

    st.markdown("""
    CustomerFeedbackAI is an end-to-end AI engineering
    project that automatically analyzes customer feedback.

    ### Dataset

    - 30,000 customer feedback records
    - 3 sentiment classes
    - 8 complaint categories
    - 3 priority classes

    ### Methodology

    1. Exploratory data analysis
    2. Text preprocessing
    3. Group-based dataset splitting
    4. TF-IDF feature extraction
    5. Traditional ML classification
    6. Group-aware cross-validation
    7. Hyperparameter tuning
    8. Keras ANN experimentation
    9. Model serving and application integration

    ### Limitations

    - Repeated feedback texts may have conflicting priority labels.
    - Near-duplicate text patterns may inflate evaluation metrics.
    - Priority classification requires human oversight.
    - Model probability scores are not calibrated.
    - Validation performance does not guarantee real-world accuracy.
    """)

    st.divider()

    st.caption("Developed by Raj Keshari | AI Engineering Capstone")
