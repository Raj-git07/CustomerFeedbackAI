"""Enterprise-style Streamlit interface for CustomerFeedbackAI."""
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.inference import get_analyzer

ROOT = Path(__file__).resolve().parent
REPORTS = ROOT / "reports"
NAVY = "#24466B"
INK = "#182534"
MUTED = "#64748B"
GRID = "#E2E8F0"
TASKS = {
    "sentiment": "Sentiment",
    "complaint_type": "Complaint category",
    "priority": "Priority",
}
LABEL_COLORS = {
    "Positive": "#367360",
    "Neutral": "#64748B",
    "Negative": "#A74948",
    "Low": "#367360",
    "Medium": "#8C6B39",
    "High": "#A74948",
}

st.set_page_config(
    page_title="CustomerFeedbackAI",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
    .stApp { background: #F5F7FA; color: #182534; }
    [data-testid="stHeader"] { background: #F5F7FA; }
    [data-testid="stSidebar"] {
        background: #EAF0F5;
        border-right: 1px solid #DCE4EC;
    }
    [data-testid="stSidebar"] .block-container { padding-top: 2rem; }
    .block-container { max-width: 1280px; padding: 2.1rem 2.5rem 3rem; }
    h1, h2, h3 { letter-spacing: -0.035em; font-weight: 650; }
    h1 { font-size: 2.15rem; line-height: 1.2; }
    h2 { font-size: 1.4rem; }
    h3 { font-size: 1.1rem; }
    [data-testid="stMetric"] { padding: 0.25rem 0; }
    [data-testid="stMetricLabel"] { color: #64748B; }
    [data-testid="stMetricValue"] {
        font-size: 1.65rem;
        font-weight: 650;
        letter-spacing: -0.035em;
    }
    div[data-testid="stVerticalBlockBorderWrapper"],
    div[data-testid="stVerticalBlock"]:has(> div[data-testid="stVerticalBlockBorderWrapper"]) {
        border-radius: 10px;
    }
    div[data-testid="stVerticalBlockBorderWrapper"] {
        background: #FFFFFF;
        border-color: #DCE4EC;
    }
    .stButton > button, .stDownloadButton > button {
        border-radius: 7px;
        font-weight: 600;
        min-height: 42px;
    }
    .stButton > button[kind="primary"] {
        background: #24466B;
        border-color: #24466B;
        color: #FFFFFF;
    }
    .stButton > button[kind="primary"]:hover {
        background: #193652;
        border-color: #193652;
        color: #FFFFFF;
    }
    [data-testid="stTextArea"] textarea {
        border-radius: 8px;
        line-height: 1.6;
    }
    [data-testid="stSidebar"] [role="radiogroup"] { gap: 0.35rem; }
    @media (max-width: 768px) {
        .block-container { padding: 1.5rem 1rem 2rem; }
        h1 { font-size: 1.65rem; }
    }
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_analyzer():
    return get_analyzer()


def read_report(name):
    path = REPORTS / name
    if not path.is_file():
        return None
    try:
        return pd.read_csv(path)
    except (OSError, pd.errors.ParserError, pd.errors.EmptyDataError):
        st.warning(f"Could not read {name}. Check the evaluation report.")
        return None


def chart(labels, values, *, percentage=False, colors=None, height=230):
    labels = list(labels)
    values = list(values)
    values = [float(v) * 100 if percentage else int(v) for v in values]
    suffix = "%" if percentage else ""
    display = [f"{v:.1f}%" if percentage else f"{v:,}" for v in values]
    fig = go.Figure(go.Bar(
        x=values,
        y=labels,
        orientation="h",
        marker_color=colors or NAVY,
        text=display,
        textposition="outside",
        cliponaxis=False,
        hovertemplate="%{y}: %{x:.1f}" + suffix + "<extra></extra>",
    ))
    max_value = max(values, default=0)
    fig.update_layout(
        height=height,
        margin=dict(l=8, r=50, t=8, b=8),
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        font=dict(family="Arial, sans-serif", size=12, color=INK),
        showlegend=False,
        bargap=0.35,
        xaxis=dict(
            showgrid=True,
            gridcolor=GRID,
            zeroline=False,
            range=[0, 115] if percentage else [0, max(1, max_value * 1.18)],
            ticksuffix=suffix,
            showticklabels=False,
        ),
        yaxis=dict(autorange="reversed", automargin=True, showgrid=False),
    )
    st.plotly_chart(fig, use_container_width=True,
                    config={"displayModeBar": False})


def metric_card(title, result):
    with st.container(border=True):
        st.caption(title)
        st.markdown("### " + str(result["label"]))
        confidence = result.get("confidence")
        if confidence is None:
            st.caption("Probability unavailable")
        else:
            score = min(1.0, max(0.0, float(confidence)))
            st.progress(score)
            st.caption(f"Model score · {score:.1%}")


def probabilities(title, result):
    scores = result.get("probabilities")
    with st.container(border=True):
        st.markdown(f"**{title}**")
        if not scores:
            st.caption("Probability scores are unavailable.")
            return
        ordered = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        labels = [x[0] for x in ordered]
        values = [x[1] for x in ordered]
        chart(labels, values, percentage=True,
              colors=[LABEL_COLORS.get(x, NAVY) for x in labels],
              height=max(165, 30 * len(labels) + 42))


def selected_metadata(analyzer):
    with st.container(border=True):
        st.markdown("**Customer context**")
        st.caption("Enter actual metadata for the combined ANN. It is not required for the primary predictions.")
        preprocessor = analyzer.load_ann(True)[1]
        categories = preprocessor.named_transformers_["categorical"].categories_
        c1, c2 = st.columns(2)
        channel = c1.selectbox("Channel", list(categories[0]), index=None)
        customer = c2.selectbox("Customer type", list(categories[1]), index=None)
        order = c1.number_input("Order value", min_value=0.0,
                                value=None, placeholder="Enter amount")
        days = c2.number_input("Days as customer", min_value=0,
                               value=None, step=1, placeholder="Enter days")
        if any(v is None for v in (channel, customer, order, days)):
            return None
        return {"channel": str(channel), "customer_type": str(customer),
                "order_value": float(order), "days_as_customer": int(days)}


def show_analysis(analyzer):
    st.title("Feedback analysis")
    st.caption("Classify customer sentiment, complaint category and handling priority.")

    examples = {
        "Select an example": "",
        "Delivery issue": "My order arrived two days late and I am disappointed.",
        "Billing issue": "I was charged twice for the same order.",
        "Positive feedback": "The product is excellent and customer support resolved my issue quickly.",
        "Technical issue": "The application keeps crashing when I try to sign in.",
    }

    with st.container(border=True):
        st.subheader("Analyze feedback")
        left, right = st.columns([3, 1], gap="large")
        with left:
            def choose_example():
                st.session_state["feedback_input"] = examples[st.session_state["example_key"]]

            st.selectbox("Load a sample", list(examples), key="example_key",
                         on_change=choose_example)
            text = st.text_area("Customer message",
                                placeholder="Paste or type customer feedback here...",
                                height=180, max_chars=5000, key="feedback_input")
        with right:
            st.markdown("**Analysis options**")
            mode = st.radio("Priority comparison", [
                "Primary model only", "Text-only ANN", "Combined ANN"
            ])
            st.caption("The primary model is selected on validation macro F1.")
        meta = None
        if mode == "Combined ANN":
            try:
                meta = selected_metadata(analyzer)
            except Exception:
                st.error("The combined ANN artifacts could not be loaded.")
        clicked = st.button("Analyze feedback", type="primary",
                            use_container_width=True)
        if clicked:
            st.session_state.pop("analysis_result", None)
            if mode == "Combined ANN" and meta is None:
                st.error("Complete all customer context fields before analyzing.")
            else:
                try:
                    with st.spinner("Analyzing feedback..."):
                        result = analyzer.analyze(
                            text, include_ann=mode != "Primary model only",
                            metadata=meta,
                        )
                    st.session_state["analysis_result"] = result
                except ValueError as exc:
                    st.error(str(exc))
                except Exception:
                    st.error("Analysis failed. Check the model artifacts and terminal logs.")

    result = st.session_state.get("analysis_result")
    if not result:
        return

    st.subheader("Analysis results")
    st.caption("Last submitted message")
    st.text(result["feedback"])
    columns = st.columns(3)
    for col, (key, name) in zip(columns, TASKS.items()):
        with col:
            metric_card(name, result[key])

    st.caption(f"Inference time: {result['latency_ms']:.2f} ms. "
               "Model scores are not calibrated probabilities of correctness.")
    st.warning("Priority predictions have limited reliability and require human review.")

    with st.expander("Class score breakdown", expanded=True):
        a, b = st.columns([1, 1.4])
        with a:
            probabilities("Sentiment", result["sentiment"])
            probabilities("Priority", result["priority"])
        with b:
            probabilities("Complaint category", result["complaint_type"])

    if "ann_priority" in result:
        st.subheader("Priority model comparison")
        a, b = st.columns(2)
        with a:
            metric_card("Primary · Traditional ML", result["priority"])
        with b:
            metric_card(result["ann_priority"]["model"], result["ann_priority"])
        if result["priority"]["label"] != result["ann_priority"]["label"]:
            st.info("The two models disagree. Route this feedback for human review.")
    with st.expander("Structured response"):
        st.json(result)


def safe_csv(frame):
    """Prevent user-supplied feedback from running as spreadsheet formulas."""
    cleaned = frame.copy()
    for column in cleaned.select_dtypes(include=["object", "string"]).columns:
        cleaned[column] = cleaned[column].map(
            lambda x: "'" + x if isinstance(x, str) and
            x.lstrip().startswith(("=", "+", "-", "@")) else x
        )
    return cleaned.to_csv(index=False).encode("utf-8")


def show_batch(analyzer):
    st.title("Batch analysis")
    st.caption("Upload a CSV to classify up to 1,000 feedback records.")
    with st.container(border=True):
        sample = pd.DataFrame({"feedback_text": [
            "My order arrived late.", "Excellent customer support."
        ]})
        st.download_button("Download CSV template", safe_csv(sample),
                           "sample_feedback.csv", "text/csv")
        uploaded = st.file_uploader("Feedback CSV", type=["csv"],
                                    help="Required column: feedback_text")
        if uploaded is not None:
            try:
                frame = pd.read_csv(uploaded)
                if "feedback_text" not in frame:
                    st.error("The CSV must contain a feedback_text column.")
                elif not 1 <= len(frame) <= 1000:
                    st.error("Upload between 1 and 1,000 records.")
                else:
                    st.caption(f"{len(frame):,} records ready for analysis")
                    st.dataframe(frame[["feedback_text"]].head(5),
                                 hide_index=True, use_container_width=True)
                    if st.button("Analyze batch", type="primary"):
                        st.session_state.pop("batch_result", None)
                        with st.spinner("Processing feedback records..."):
                            texts = frame["feedback_text"].fillna("").astype(str).tolist()
                            output = pd.DataFrame(analyzer.analyze_batch(texts))
                        st.session_state["batch_result"] = (uploaded.name, output)
            except (UnicodeError, pd.errors.ParserError, pd.errors.EmptyDataError):
                st.error("The file could not be read as CSV.")
            except Exception:
                st.error("Batch analysis failed. Check the terminal logs.")

    saved = st.session_state.get("batch_result")
    if saved is None:
        return
    filename, output = saved
    st.subheader("Batch results")
    st.caption(f"Last analyzed file: {filename}")
    valid = output[output["error"].isna()]
    cols = st.columns(3)
    for col, title, value in zip(cols, ["Records", "Succeeded", "Failed"],
                                 [len(output), len(valid), len(output)-len(valid)]):
        with col:
            with st.container(border=True):
                st.metric(title, f"{value:,}")
    if not valid.empty:
        a, b = st.columns(2)
        with a:
            with st.container(border=True):
                st.markdown("**Sentiment distribution**")
                counts = valid["sentiment"].value_counts()
                chart(counts.index, counts.values,
                      colors=[LABEL_COLORS.get(x, NAVY) for x in counts.index])
        with b:
            with st.container(border=True):
                st.markdown("**Priority distribution**")
                counts = valid["priority"].value_counts()
                chart(counts.index, counts.values,
                      colors=[LABEL_COLORS.get(x, NAVY) for x in counts.index])
        with st.container(border=True):
            st.markdown("**Complaint categories**")
            counts = valid["complaint_type"].value_counts()
            chart(counts.index, counts.values, height=300)
    st.dataframe(output, hide_index=True, use_container_width=True)
    st.download_button("Export analysis CSV", safe_csv(output),
                       "feedback_analysis.csv", "text/csv")


def show_performance():
    st.title("Model performance")
    st.caption("Evaluation results from the saved project reports.")
    test = read_report("final_test_results.csv")
    validation = read_report("tuned_model_results.csv")
    ann = read_report("ann_comparison.csv")
    if test is not None:
        primary_models = {
            "sentiment": "LogisticRegression",
            "complaint_type": "LogisticRegression",
            "priority": "MultinomialNB",
        }
        st.subheader("Held-out test results")
        cols = st.columns(3)
        for col, (task, title) in zip(cols, TASKS.items()):
            rows = test[(test["task"] == task) &
                        (test["model"] == primary_models[task])]
            with col:
                with st.container(border=True):
                    st.caption(title)
                    if rows.empty:
                        st.markdown("—")
                    else:
                        r = rows.iloc[0]
                        st.metric("Accuracy", f"{r['accuracy']:.2%}")
                        st.caption(f"Macro F1 · {r['f1']:.4f}")
        st.caption("Perfect sentiment and complaint scores are dataset-specific, "
                   "not evidence of perfect real-world performance.")
        with st.container(border=True):
            st.markdown("**Priority classifiers · Test macro F1**")
            rows = test[test["task"] == "priority"].sort_values("f1", ascending=False)
            if not rows.empty:
                chart(rows["model"], rows["f1"], percentage=True,
                      height=max(240, len(rows)*36+45))
            st.caption("The primary priority classifier remains selected on validation results.")
        with st.expander("Full held-out test metrics"):
            st.dataframe(test.round(4), hide_index=True, use_container_width=True)
    else:
        st.info("Run src.evaluate_models to generate held-out test metrics.")

    if validation is not None:
        with st.container(border=True):
            st.markdown("**Validation metrics · Traditional ML**")
            st.dataframe(validation[["task", "model", "accuracy",
                                     "precision", "recall", "f1"]].round(4),
                         hide_index=True, use_container_width=True)

    if ann is not None:
        with st.container(border=True):
            st.markdown("**Validation metrics · ML versus ANN**")
            st.dataframe(ann[["model", "accuracy", "f1"]].round(4),
                         hide_index=True, use_container_width=True)

    figures = REPORTS / "figures"
    images = [
        ("priority_text_ann_training.png", "Text-only ANN training"),
        ("priority_combined_ann_training.png", "Combined ANN training"),
        ("final_priority_comparison.png", "Held-out priority model comparison"),
    ]
    available = [(figures / file, title) for file, title in images
                 if (figures / file).is_file()]
    if available:
        with st.expander("Training and evaluation figures"):
            for path, title in available:
                st.markdown(f"**{title}**")
                st.image(str(path), use_container_width=True)


def show_about():
    st.title("System information")
    st.caption("Model architecture, methodology and operating limitations.")
    with st.container(border=True):
        st.subheader("Prediction pipeline")
        st.code("Feedback → Text cleaning → TF-IDF → Classifiers → Predictions",
                language=None)
        st.table(pd.DataFrame([
            ["Sentiment", "Logistic Regression", "3"],
            ["Complaint category", "Logistic Regression", "8"],
            ["Priority", "Multinomial Naive Bayes", "3"],
            ["Experimental priority", "Keras ANN", "3"],
        ], columns=["Task", "Model", "Classes"]))
    with st.container(border=True):
        st.subheader("Evaluation methodology")
        st.markdown(
            "Group-based train/validation/test splitting; group-aware "
            "cross-validation; macro F1 model selection; held-out evaluation."
        )
        st.markdown(
            "- Dataset: 30,000 records, 2,154 unique feedback texts.\n"
            "- 2,093 unique texts have conflicting priority labels.\n"
            "- Exact cleaned-text overlap is prevented; near duplicates may remain.\n"
            "- Priority predictions require human oversight.\n"
            "- Model scores are not calibrated."
        )
        st.caption("FastAPI service is independent of this dashboard. "
                   "Start it separately to use the REST endpoints.")


with st.sidebar:
    st.markdown("## CustomerFeedbackAI")
    st.caption("Feedback intelligence")
    st.divider()
    page = st.radio("Workspace", [
        "Feedback analysis", "Batch analysis", "Model performance", "System information"
    ], label_visibility="collapsed")

    st.divider()
    try:
        analyzer = load_analyzer()
        st.caption("Models loaded")
    except Exception:
        analyzer = None
        st.caption("Models unavailable")
    st.caption("Local inference · v1.0")

if page == "Feedback analysis" or page == "Batch analysis":
    if analyzer is None:
        st.error("Unable to load the prediction models. Train or restore the required artifacts in models/.")
        st.stop()
    if page == "Feedback analysis":
        show_analysis(analyzer)
    else:
        show_batch(analyzer)
elif page == "Model performance":
    show_performance()
else:
    show_about()
