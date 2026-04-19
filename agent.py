import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import io
import json
import time
import numpy as np
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()

llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash-lite",
    max_output_tokens=1024,
    temperature=0.3,
)

st.set_page_config(page_title="AI Data Analyst Pro", layout="wide", page_icon="📊")

st.markdown("""
<style>
.main { background-color: #f5f7f9; }
.block-container { padding-top: 2rem; }
</style>
""", unsafe_allow_html=True)

st.title("📊 AI Data Analyst Pro")
st.caption("Upload a CSV — get automated EDA, business insights, and an ML recommendation.")


# ─── Token-safe context builder ───────────────────────────────────────────────

def build_context_package(df: pd.DataFrame) -> dict:
    numeric_cols = df.select_dtypes(include=["int64", "float64"]).columns.tolist()
    categorical_cols = df.select_dtypes(include=["object", "category"]).columns.tolist()

    desc_cols = numeric_cols[:15]
    describe_str = df[desc_cols].describe().round(3).to_string() if desc_cols else "No numeric columns."

    top_corr = {}
    if len(numeric_cols) >= 2:
        corr = df[numeric_cols].corr().abs()
        pairs = (
            corr.where(~np.eye(len(corr), dtype=bool))
                .unstack()
                .dropna()
                .sort_values(ascending=False)
                .head(6)
        )
        top_corr = {str(k): round(float(v), 3) for k, v in pairs.items()}

    missing = {col: int(n) for col, n in df.isnull().sum().items() if n > 0}
    skew = df[numeric_cols].skew().round(2).head(10).to_dict() if numeric_cols else {}
    cardinality = {col: int(df[col].nunique()) for col in categorical_cols[:10]}

    return {
        "shape": df.shape,
        "columns": list(df.columns[:30]),
        "dtypes": {k: str(v) for k, v in df.dtypes.head(30).items()},
        "numeric_cols": numeric_cols[:15],
        "categorical_cols": categorical_cols[:10],
        "describe": describe_str,
        "top_correlations": top_corr,
        "missing_values": missing,
        "skewness": skew,
        "cardinality": cardinality,
        "sample_values": {col: df[col].dropna().head(3).tolist() for col in list(df.columns[:10])},
    }


# ─── LLM helpers ──────────────────────────────────────────────────────────────

def call_llm_with_retry(prompt: str, max_retries: int = 3) -> str:
    """Non-streaming call with exponential backoff for quota errors."""
    for attempt in range(max_retries):
        try:
            return llm.invoke(prompt).content
        except Exception as e:
            err = str(e).lower()
            is_quota = any(x in err for x in ["quota", "limit", "429", "resource exhausted", "rate"])
            if is_quota and attempt < max_retries - 1:
                wait = 2 ** attempt
                st.toast(f"Rate limit hit — retrying in {wait}s… (attempt {attempt + 1}/{max_retries})")
                time.sleep(wait)
            else:
                return f"__ERROR__: {str(e)}"
    return "__ERROR__: Max retries exceeded."


def render_ai_section(section_key: str, prompt: str, placeholder_msg: str = "Click Generate to run this section.") -> None:
    """
    Renders an independent AI section with:
    - Per-section session_state caching (results survive re-runs)
    - Streaming output with live cursor
    - Automatic retry with backoff on rate-limit errors
    - Regenerate button to re-run without refreshing the page
    """
    if section_key not in st.session_state:
        st.session_state[section_key] = None

    result = st.session_state[section_key]

    if result is None:
        btn_label = "▶  Generate"
    elif isinstance(result, str) and result.startswith("__ERROR__"):
        btn_label = "🔄  Retry"
    else:
        btn_label = "🔄  Regenerate"

    col_btn, col_hint = st.columns([1, 5])
    with col_btn:
        clicked = st.button(btn_label, key=f"btn_{section_key}")
    with col_hint:
        if result is None:
            st.caption(placeholder_msg)

    if clicked:
        output_box = st.empty()
        streamed = ""
        with st.spinner("Generating…"):
            try:
                for chunk in llm.stream(prompt):
                    streamed += chunk.content
                    output_box.markdown(streamed + "▌")
                output_box.markdown(streamed)
                st.session_state[section_key] = streamed

            except Exception as e:
                err_msg = str(e).lower()
                is_quota = any(x in err_msg for x in ["quota", "limit", "429", "resource exhausted", "rate"])
                if is_quota:
                    st.warning("⚠️ Streaming hit a rate limit — switching to retry mode…")
                    fallback = call_llm_with_retry(prompt)
                    if fallback.startswith("__ERROR__"):
                        st.error(f"Failed after retries: {fallback.replace('__ERROR__: ', '')}")
                        st.session_state[section_key] = fallback
                    else:
                        output_box.markdown(fallback)
                        st.session_state[section_key] = fallback
                else:
                    st.error(f"Unexpected error: {e}")
                    st.session_state[section_key] = f"__ERROR__: {e}"

    elif result is not None:
        if isinstance(result, str) and result.startswith("__ERROR__"):
            st.error(f"Previous attempt failed — {result.replace('__ERROR__: ', '')}. Click Retry above.")
        else:
            st.markdown(result)


# ─── File upload ──────────────────────────────────────────────────────────────

uploaded_file = st.file_uploader("Upload your CSV file", type=["csv"])

if not uploaded_file:
    st.info("👆 Upload a CSV to get started.")
    st.stop()

df = pd.read_csv(uploaded_file)
ctx = build_context_package(df)
numeric_cols = ctx["numeric_cols"]
categorical_cols = ctx["categorical_cols"]
missing_total = df.isnull().sum().sum()

# ─── Sidebar ──────────────────────────────────────────────────────────────────

with st.sidebar:
    st.header("Dataset Overview")
    st.metric("Rows", f"{df.shape[0]:,}")
    st.metric("Columns", df.shape[1])
    st.metric("Numeric columns", len(numeric_cols))
    st.metric("Categorical columns", len(categorical_cols))
    st.metric("Missing values", f"{missing_total:,}")
    st.divider()
    st.download_button(
        label="📥 Download stats CSV",
        data=df.describe().to_csv(),
        file_name="data_summary.csv",
        mime="text/csv",
    )
    st.divider()
    st.caption("💡 Each AI section loads independently. If one fails, just click Retry on that section only.")

# ─── Step 1: Raw preview ──────────────────────────────────────────────────────

with st.expander("🔍 Raw data preview", expanded=True):
    st.dataframe(df.head(10), use_container_width=True)
    st.caption(f"Showing 10 of {df.shape[0]:,} rows · {df.shape[1]} columns")

# ─── Step 2: Visual EDA ───────────────────────────────────────────────────────

st.header("📈 Visual EDA")

col1, col2 = st.columns(2)

with col1:
    if numeric_cols:
        selected_num = st.selectbox("Numeric column — distribution", numeric_cols, key="num_dist")
        fig, ax = plt.subplots(figsize=(5, 3.5))
        sns.histplot(df[selected_num].dropna(), kde=True, color="#4A90E2", ax=ax)
        ax.set_title(f"Distribution of {selected_num}", fontsize=12)
        ax.set_xlabel("")
        st.pyplot(fig)
        plt.close()

with col2:
    if categorical_cols:
        selected_cat = st.selectbox("Categorical column — top values", categorical_cols, key="cat_bar")
        fig, ax = plt.subplots(figsize=(5, 3.5))
        df[selected_cat].value_counts().head(10).plot(kind="bar", color="#50C878", ax=ax)
        ax.set_title(f"Top 10 values — {selected_cat}", fontsize=12)
        ax.set_xlabel("")
        plt.xticks(rotation=30, ha="right")
        st.pyplot(fig)
        plt.close()

if numeric_cols:
    st.subheader("📦 Box plots — outlier detection")
    cols_to_plot = numeric_cols[:8]
    fig, axes = plt.subplots(1, len(cols_to_plot), figsize=(max(10, len(cols_to_plot) * 2), 4))
    if len(cols_to_plot) == 1:
        axes = [axes]
    for ax, col in zip(axes, cols_to_plot):
        sns.boxplot(y=df[col].dropna(), ax=ax, color="#A9D9F7", width=0.5)
        ax.set_title(col, fontsize=9)
        ax.set_ylabel("")
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()

if len(numeric_cols) > 1:
    st.subheader("🔗 Correlation heatmap")
    corr_cols = numeric_cols[:15]
    fig, ax = plt.subplots(figsize=(min(12, len(corr_cols) * 0.9 + 2), 5))
    sns.heatmap(df[corr_cols].corr(), annot=True, fmt=".2f", cmap="RdBu_r", center=0, linewidths=0.4, ax=ax)
    ax.set_title("Feature correlations", fontsize=12)
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()

if missing_total > 0:
    st.subheader("🕳️ Missing value map")
    fig, ax = plt.subplots(figsize=(10, 3))
    sns.heatmap(df.isnull().T, cbar=False, yticklabels=True, cmap=["#f0f0f0", "#E24B4A"], ax=ax)
    ax.set_title("Red = missing", fontsize=11)
    ax.set_xlabel("Row index")
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()

if len(numeric_cols) >= 2 and ctx["top_correlations"]:
    top_pair_key = next(iter(ctx["top_correlations"]))
    try:
        pair_cols = list(eval(top_pair_key))
        if len(pair_cols) == 2 and pair_cols[0] != pair_cols[1]:
            st.subheader(f"🔵 Top correlated pair: {pair_cols[0]} vs {pair_cols[1]}")
            fig, ax = plt.subplots(figsize=(5, 4))
            ax.scatter(df[pair_cols[0]].dropna(), df[pair_cols[1]].dropna(), alpha=0.4, color="#4A90E2", s=15)
            ax.set_xlabel(pair_cols[0])
            ax.set_ylabel(pair_cols[1])
            st.pyplot(fig)
            plt.close()
    except Exception:
        pass

# ─── Step 3: AI Business Insights ─────────────────────────────────────────────

st.divider()
st.header("🧠 AI Executive Insights")
st.caption("Results are cached — navigating the page won't re-trigger the API.")

insight_context = json.dumps({
    "shape": ctx["shape"],
    "columns": ctx["columns"],
    "describe_summary": ctx["describe"][:1500],
    "top_correlations": ctx["top_correlations"],
    "missing_values": ctx["missing_values"],
    "skewness": ctx["skewness"],
    "cardinality": ctx["cardinality"],
}, indent=1)

insight_prompt = f"""You are a Senior Business Data Analyst. Dataset summary (JSON):

{insight_context}

Respond in exactly this structure (max 300 words total):

**Executive Summary**
2 sentences.

**Key Findings**
- 3 bullet points on trends, outliers, or data quality issues.

**Business Impact**
1 short paragraph.

**Actionable Next Steps**
- 3 specific recommendations.
"""

render_ai_section("insights", insight_prompt, "Press Generate to get AI-powered business insights.")

# ─── Step 4: Data Quality Report ──────────────────────────────────────────────

st.divider()
st.header("🔎 Data Quality Report")

quality_col1, quality_col2 = st.columns(2)

with quality_col1:
    st.subheader("Missing values")
    if ctx["missing_values"]:
        missing_df = pd.DataFrame(list(ctx["missing_values"].items()), columns=["Column", "Missing count"])
        missing_df["% missing"] = (missing_df["Missing count"] / df.shape[0] * 100).round(1)
        st.dataframe(missing_df, use_container_width=True, hide_index=True)
    else:
        st.success("No missing values.")

with quality_col2:
    st.subheader("Skewness (numeric cols)")
    if ctx["skewness"]:
        skew_df = pd.DataFrame(list(ctx["skewness"].items()), columns=["Column", "Skewness"])
        skew_df["Note"] = skew_df["Skewness"].apply(
            lambda x: "High positive skew" if x > 1 else ("High negative skew" if x < -1 else "Normal-ish")
        )
        st.dataframe(skew_df, use_container_width=True, hide_index=True)

# ─── Step 5: ML Roadmap ───────────────────────────────────────────────────────

st.divider()
st.header("🤖 ML Algorithm Recommendation")
st.caption("Results are cached — navigating the page won't re-trigger the API.")

ml_context = json.dumps({
    "columns": ctx["columns"],
    "dtypes": ctx["dtypes"],
    "shape": ctx["shape"],
    "cardinality": ctx["cardinality"],
    "skewness": ctx["skewness"],
    "sample_values": ctx["sample_values"],
}, indent=1)

ml_prompt = f"""You are an ML Engineer. Dataset metadata:

{ml_context}

Suggest ONE best-fit ML project. Max 220 words. Format:

**Recommended task**: (e.g., Binary classification / Regression / Clustering)
**Target column**: (best candidate and why)
**Best algorithm**: (e.g., XGBoost, Random Forest, K-Means)
**Preprocessing needed**:
- list steps
**Why this model**: 2 sentences.
**Quick-start code hint**: one-liner sklearn example.
"""

render_ai_section("ml_recommendation", ml_prompt, "Press Generate to get an ML algorithm recommendation.")

# ─── Step 6: Ask the data ─────────────────────────────────────────────────────

st.divider()
st.header("💬 Ask the data")
st.caption("Ask a specific question — each question is its own independent API call.")

user_question = st.text_input("Your question", placeholder="e.g. Which column is most useful for predicting churn?")

if user_question:
    qa_context = json.dumps(
        {k: ctx[k] for k in ["shape", "columns", "dtypes", "top_correlations", "missing_values"]},
        indent=1
    )[:1200]

    qa_prompt = f"""Dataset metadata (JSON):
{qa_context}

Statistical summary (truncated):
{ctx["describe"][:600]}

Question: {user_question}

Answer concisely in 3–5 sentences. Reference specific column names."""

    qa_key = f"qa_{hash(user_question)}"
    render_ai_section(qa_key, qa_prompt, "")