import streamlit as st
import pandas as pd
import json
import matplotlib.pyplot as plt
from pathlib import Path
from PIL import Image

# =====================================================
# PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="SiRax | Visual AI Evaluation",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# =====================================================
# PROJECT PATHS
# =====================================================

BASE_DIR = Path(__file__).resolve().parent

IMAGE_DIR = BASE_DIR / "Images" / "generated"
DATASET_FILE = BASE_DIR / "dataset" / "final_dataset.jsonl"

PREDICTION_FILE = (
    BASE_DIR / "model_testing" / "predictions"
    / "qwen3vl_4b_50_predictions.jsonl"
)

EVALUATION_FILE = (
    BASE_DIR / "evaluation"
    / "qwen3vl_4b_50_evaluation.csv"
)

CAPABILITY_FILE = (
    BASE_DIR / "results" / "graphs"
    / "capability_accuracy.csv"
)

GRAPH_DIR = BASE_DIR / "results" / "graphs"


# =====================================================
# PREMIUM SI RAX COLOUR THEME
# =====================================================

BG = "#F5F0FA"
CARD = "#FFFFFF"
PURPLE = "#8064B5"
DEEP_PURPLE = "#594078"
PINK = "#E879A8"
LAVENDER = "#E9DDF5"
TEXT = "#24202A"
GREY = "#756D7C"
BORDER = "#E6DDEC"


# =====================================================
# CUSTOM CSS
# =====================================================

st.markdown(f"""
<style>

.stApp {{
    background-color: {BG};
    color: {TEXT};
}}

.block-container {{
    padding-top: 2rem;
    padding-bottom: 2rem;
    max-width: 1450px;
}}

h1, h2, h3, h4 {{
    color: {TEXT} !important;
    font-weight: 750 !important;
}}

p, label, span, div {{
    color: inherit;
}}

[data-testid="stSidebar"] {{
    background: linear-gradient(
        180deg,
        #EDE3F6 0%,
        #F8EDF5 100%
    );
    border-right: 1px solid {BORDER};
}}

[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] p {{
    color: {TEXT} !important;
}}

div[data-testid="stMetric"] {{
    background: {CARD};
    border: 1px solid {BORDER};
    padding: 20px;
    border-radius: 16px;
    box-shadow: 0 4px 14px rgba(89,64,120,0.06);
}}

div[data-testid="stMetricLabel"] {{
    color: {GREY} !important;
}}

div[data-testid="stMetricValue"] {{
    color: {DEEP_PURPLE} !important;
    font-weight: 800;
}}

.stButton > button {{
    background: linear-gradient(
        90deg,
        {PURPLE},
        {PINK}
    );
    color: white !important;
    border: none;
    border-radius: 10px;
    padding: 0.6rem 1rem;
    font-weight: 650;
}}

.stButton > button:hover {{
    border: 1px solid {DEEP_PURPLE};
    color: white !important;
}}

div[data-testid="stDataFrame"] {{
    border: 1px solid {BORDER};
    border-radius: 12px;
}}

hr {{
    border-color: {BORDER};
}}

.sirax-card {{
    background: {CARD};
    border: 1px solid {BORDER};
    border-radius: 17px;
    padding: 22px;
    margin-bottom: 14px;
    box-shadow: 0 4px 15px rgba(89,64,120,0.05);
}}

.sirax-label {{
    color: {GREY};
    font-size: 13px;
    font-weight: 600;
}}

.sirax-value {{
    color: {DEEP_PURPLE};
    font-size: 27px;
    font-weight: 800;
}}

.sirax-subtitle {{
    color: {GREY};
    font-size: 13px;
}}

</style>
""", unsafe_allow_html=True)


# =====================================================
# DATA LOADING FUNCTIONS
# =====================================================

@st.cache_data
def load_jsonl(path_string):

    path = Path(path_string)

    if not path.exists():
        return []

    records = []

    with open(path, "r", encoding="utf-8") as file:
        for line in file:
            if line.strip():
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError:
                    continue

    return records


@st.cache_data
def load_csv(path_string):

    path = Path(path_string)

    if not path.exists():
        return pd.DataFrame()

    return pd.read_csv(path)


dataset = load_jsonl(str(DATASET_FILE))
predictions = load_jsonl(str(PREDICTION_FILE))
evaluation = load_csv(str(EVALUATION_FILE))
capability_data = load_csv(str(CAPABILITY_FILE))


# =====================================================
# GENERAL HELPER FUNCTIONS
# =====================================================

def first_value(record, keys, default="Not available"):

    for key in keys:
        value = record.get(key)

        if value is not None and str(value).strip():
            return value

    return default


def find_image(record):

    image_path = first_value(
        record,
        ["image_path", "image", "file_path"],
        default=None
    )

    if image_path:
        candidate = Path(str(image_path))

        if candidate.is_absolute() and candidate.exists():
            return candidate

        candidates = [
            BASE_DIR / candidate,
            IMAGE_DIR / candidate.name
        ]

        for path in candidates:
            if path.exists():
                return path

    image_id = first_value(
        record,
        ["image_id"],
        default=None
    )

    if image_id:
        image_id = str(image_id)

        for extension in [".png", ".jpg", ".jpeg", ".webp"]:
            path = IMAGE_DIR / f"{image_id}{extension}"

            if path.exists():
                return path

    return None


# Create prediction lookup
prediction_map = {
    item.get("question_id"): item
    for item in predictions
    if item.get("question_id")
}


# =====================================================
# SIDEBAR NAVIGATION
# =====================================================

st.sidebar.markdown("# 🧠 SiRax")

st.sidebar.caption(
    "SYNTHETIC VISUAL REASONING & ANALYSIS"
)

st.sidebar.divider()

page = st.sidebar.radio(
    "NAVIGATION",
    [
        "Dashboard",
        "Generate Task",
        "Evaluation",
        "About SiRax"
    ]
)

st.sidebar.divider()

st.sidebar.markdown("### PROJECT STATUS")

st.sidebar.write("Image Dataset")
st.sidebar.caption(
    f"{len(dataset)} records loaded"
)

st.sidebar.write("Qwen Predictions")
st.sidebar.caption(
    f"{len(predictions)} records loaded"
)

st.sidebar.write("Evaluation")
st.sidebar.caption(
    f"{len(evaluation)} records loaded"
)

st.sidebar.divider()

st.sidebar.caption(
    "SiRax | Visual AI Evaluation Platform"
)


# =====================================================
# PAGE 1: DASHBOARD
# =====================================================

if page == "Dashboard":

    st.title("Welcome to SiRax")
    st.caption(
        "Synthetic Visual Reasoning & AI Evaluation Platform"
    )

    st.markdown(
        "Generate visual tasks, inspect model predictions "
        "and analyse visual reasoning performance."
    )

    st.divider()

    # Metrics
    total_images = len({
        item.get("image_id")
        for item in dataset
        if item.get("image_id")
    })

    total_questions = len(dataset)

    correct = 0
    incorrect = 0
    accuracy = 0

    if not evaluation.empty and "result" in evaluation.columns:

        results = (
            evaluation["result"]
            .astype(str)
            .str.strip()
            .str.lower()
        )

        correct = (results == "correct").sum()
        incorrect = (results == "incorrect").sum()

        total_evaluated = correct + incorrect

        if total_evaluated:
            accuracy = correct / total_evaluated * 100

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Generated Images",
        total_images
    )

    c2.metric(
        "Dataset Questions",
        total_questions
    )

    c3.metric(
        "Evaluated Questions",
        correct + incorrect
    )

    c4.metric(
        "Qwen Accuracy",
        f"{accuracy:.1f}%"
    )

    st.divider()

    left, right = st.columns([1.2, 1])

    with left:

        st.subheader("Project Overview")

        st.markdown("""
        <div class="sirax-card">
            <h3>What is SiRax?</h3>
            <p>
            SiRax is a synthetic visual reasoning and analysis
            platform designed to generate visual tasks,
            formulate questions, establish verifiable answers
            and evaluate vision-language models.
            </p>
            <p>
            The platform helps analyse how AI systems understand
            and reason about visual information.
            </p>
        </div>
        """, unsafe_allow_html=True)

    with right:

        st.subheader("Current Model")

        st.markdown("""
        <div class="sirax-card">
            <div class="sirax-label">VISION-LANGUAGE MODEL</div>
            <div class="sirax-value">Qwen3-VL 4B</div>
            <br>
            <div class="sirax-label">EVALUATION DATA</div>
            <div class="sirax-value">50 Questions</div>
            <br>
            <div class="sirax-subtitle">
                Local model evaluation using Ollama
            </div>
        </div>
        """, unsafe_allow_html=True)

    st.subheader("Overall Model Performance")

    if not evaluation.empty:

        if (GRAPH_DIR / "SiRax_Evaluation_Dashboard.png").exists():

            st.image(
                str(GRAPH_DIR / "SiRax_Evaluation_Dashboard.png"),
                use_container_width=True
            )

        else:
            st.info(
                "Generate the combined evaluation graph "
                "to display it here."
            )

    else:
        st.warning(
            "Evaluation CSV not found. "
            "Run the evaluation script first."
        )


# =====================================================
# PAGE 2: GENERATE TASK / TASK EXPLORER
# =====================================================

elif page == "Generate Task":

    st.title("Visual Task Explorer")

    st.caption(
        "Explore the synthetic images and questions "
        "already generated by the SiRax pipeline."
    )

    if not dataset:

        st.error(
            "Dataset not found. Check dataset/final_dataset.jsonl."
        )

    else:

        categories = sorted({
            str(first_value(
                item,
                ["capability", "category", "task_type"],
                "Unknown"
            ))
            for item in dataset
        })

        selected_category = st.selectbox(
            "Filter by visual capability",
            ["All"] + categories
        )

        filtered = dataset

        if selected_category != "All":

            filtered = [
                item for item in dataset
                if str(first_value(
                    item,
                    ["capability", "category", "task_type"],
                    "Unknown"
                )) == selected_category
            ]

        st.write(
            f"Showing {len(filtered)} tasks"
        )

        task_ids = [
            str(first_value(
                item,
                ["question_id", "id"],
                f"Task {i + 1}"
            ))
            for i, item in enumerate(filtered)
        ]

        selected_id = st.selectbox(
            "Select a task",
            task_ids
        )

        selected_index = task_ids.index(selected_id)
        task = filtered[selected_index]

        st.divider()

        left, right = st.columns([1.15, 1])

        with left:

            st.subheader("Synthetic Visual Input")

            image_path = find_image(task)

            if image_path:

                st.image(
                    str(image_path),
                    use_container_width=True
                )

            else:

                st.warning(
                    "Image file could not be located. "
                    "Check the image_path or image_id in the dataset."
                )

        with right:

            st.subheader("Task Details")

            question = first_value(
                task,
                ["question", "question_text", "prompt"]
            )

            question_id = first_value(
                task,
                ["question_id", "id"]
            )

            image_id = first_value(
                task,
                ["image_id"]
            )

            capability = first_value(
                task,
                ["capability", "category", "task_type"]
            )

            st.markdown(
                f'<div class="sirax-card">'
                f'<div class="sirax-label">QUESTION ID</div>'
                f'<div class="sirax-value">{question_id}</div>'
                f'<br><b>Question</b><br>{question}'
                f'<br><br><b>Image ID:</b> {image_id}'
                f'<br><b>Capability:</b> {capability}'
                f'</div>',
                unsafe_allow_html=True
            )

            answer = first_value(
                task,
                ["ground_truth", "answer"],
                default=None
            )

            if answer is not None:
                with st.expander("View ground-truth answer"):
                    st.success(str(answer))

            model_prediction = prediction_map.get(question_id)

            if model_prediction:

                with st.expander("View Qwen prediction"):
                    st.write(
                        model_prediction.get(
                            "prediction",
                            "No prediction"
                        )
                    )


# =====================================================
# PAGE 3: EVALUATION
# =====================================================

elif page == "Evaluation":

    st.title("Model Evaluation & Analytics")

    st.caption(
        "Analyse Qwen3-VL 4B predictions against "
        "verified ground-truth answers."
    )

    if evaluation.empty:

        st.error(
            "Evaluation file not found. "
            "Run evaluation/evaluate_qwen_50.py first."
        )

    else:

        required = {"result"}

        if not required.issubset(evaluation.columns):

            st.error("Evaluation CSV is missing the result column.")

        else:

            results = (
                evaluation["result"]
                .astype(str)
                .str.strip()
                .str.lower()
            )

            correct = (results == "correct").sum()
            incorrect = (results == "incorrect").sum()

            total = correct + incorrect

            accuracy = (
                correct / total * 100
                if total else 0
            )

            a, b, c = st.columns(3)

            a.metric("Accuracy", f"{accuracy:.2f}%")
            b.metric("Correct Answers", correct)
            c.metric("Incorrect Answers", incorrect)

            st.divider()

            st.subheader("Overall Evaluation Dashboard")

            graph_path = (
                GRAPH_DIR / "SiRax_Evaluation_Dashboard.png"
            )

            if graph_path.exists():

                st.image(
                    str(graph_path),
                    use_container_width=True
                )

            else:
                st.info(
                    "Combined graph not found. "
                    "Generate it using create_graphs.py."
                )

            st.divider()

            st.subheader("Capability-Wise Analysis")

            capability_graph = (
                GRAPH_DIR / "capability_wise_accuracy.png"
            )

            if capability_graph.exists():

                st.image(
                    str(capability_graph),
                    use_container_width=True
                )

            elif not capability_data.empty:

                st.dataframe(
                    capability_data,
                    use_container_width=True,
                    hide_index=True
                )

            else:

                st.info(
                    "Capability analysis is not available yet."
                )

            st.divider()

            st.subheader("Question-Level Evaluation")

            if "result" in evaluation.columns:

                filter_option = st.selectbox(
                    "Filter results",
                    ["All", "Correct", "Incorrect"]
                )

                display_df = evaluation.copy()

                if filter_option != "All":

                    display_df = display_df[
                        display_df["result"].astype(str).str.lower()
                        == filter_option.lower()
                    ]

                st.dataframe(
                    display_df,
                    use_container_width=True,
                    hide_index=True
                )

                csv_data = display_df.to_csv(index=False).encode("utf-8")

                st.download_button(
                    "Download Evaluation CSV",
                    data=csv_data,
                    file_name="sirax_evaluation_results.csv",
                    mime="text/csv"
                )


# =====================================================
# PAGE 4: ABOUT
# =====================================================

elif page == "About SiRax":

    st.title("About SiRax")

    st.caption(
        "Synthetic Image Reasoning and Analysis"
    )

    st.markdown("""
    <div class="sirax-card">
        <h2>Our Mission</h2>
        <p>
        SiRax aims to investigate the visual reasoning
        capabilities of multimodal AI systems using
        synthetic images and automatically generated tasks.
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.subheader("Project Pipeline")

    pipeline = [
        ("01", "Synthetic Image Generation",
         "Create structured visual scenes containing objects."),
        ("02", "Question Generation",
         "Generate visual reasoning questions from images."),
        ("03", "Ground-Truth Generation",
         "Establish verifiable answers for each question."),
        ("04", "Model Testing",
         "Submit images and questions to vision-language models."),
        ("05", "Evaluation",
         "Compare model predictions with ground truth."),
        ("06", "Analysis",
         "Study model accuracy and visual capability weaknesses.")
    ]

    for number, title, description in pipeline:

        st.markdown(
            f"""
            <div class="sirax-card">
                <span style="
                    color:{PINK};
                    font-size:14px;
                    font-weight:800;
                ">{number}</span>
                <h3>{title}</h3>
                <p>{description}</p>
            </div>
            """,
            unsafe_allow_html=True
        )

    st.subheader("Technology Stack")

    st.write(
        "Python • Streamlit • Ollama • Qwen3-VL 4B "
        "• Pandas • Matplotlib • Pillow"
    )

    st.divider()

    st.markdown(
        "**SiRax | Synthetic Image Reasoning and Analysis**"
    )

    st.caption(
        "Research Prototype | Visual AI Evaluation Platform"
    )


# =====================================================
# FOOTER
# =====================================================

st.divider()

st.caption(
    "SiRax | Synthetic Image Reasoning and Analysis | Research Prototype"
)