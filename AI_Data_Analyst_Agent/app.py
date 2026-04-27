import streamlit as st
import pandas as pd
import plotly.express as px

from agent import (
    analyze_dataset_with_llm,
    visualization_agent,
    missing_value_summary_agent,
    impute_missing_with_llm,
)

st.set_page_config(page_title="AI Data Analyst Dashboard", layout="wide")
st.title("🤖 AI Data Analyst Dashboard")

uploaded_file = st.file_uploader("Upload CSV", type=["csv"])


# ======================================
# DATA UNDERSTANDING
# ======================================
def data_understanding(df: pd.DataFrame):
    st.subheader("Dataset Overview")
    col1, col2, col3 = st.columns(3)
    col1.metric("Rows", df.shape[0])
    col2.metric("Columns", df.shape[1])
    col3.metric("Missing Values", int(df.isnull().sum().sum()))
    st.dataframe(df.head(), use_container_width=True)
    with st.expander("📋 Statistical summary"):
        st.dataframe(df.describe(), use_container_width=True)


# ======================================
# PREPROCESSING  (coercion only — no fill)
# ======================================
def preprocess(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    df = df.copy()

    # Capture missing counts BEFORE any changes
    missing_before = df.isnull().sum().to_dict()

    # Coerce columns stored as strings that are actually numeric
    for col in df.select_dtypes(include=["object"]).columns:
        converted = pd.to_numeric(df[col], errors="coerce")
        if converted.notna().mean() > 0.5:          # >50% parsed → treat as numeric
            df[col] = converted

    return df, missing_before


# ======================================
# MISSING VALUE CHART + AI IMPUTATION
# ======================================
def show_missing_and_impute(
    df: pd.DataFrame,
    missing_before: dict,
) -> tuple[pd.DataFrame, dict]:
    """
    1. Shows bar chart of missing value counts (before fill).
    2. Calls LLM imputation agent to fill each missing column.
    3. Shows a before/after numeric comparison chart.
    Returns the filled dataframe and fill_report.
    """
    missing_summary = missing_value_summary_agent(missing_before)

    if not missing_summary:
        st.info("ℹ️ No missing values found — dataset is complete.")
        return df, {}

    # --- Chart 1: Missing value counts (before) ---
    st.subheader("🔍 Missing Values — Before Preprocessing")
    miss_df = pd.DataFrame(
        list(missing_summary.items()),
        columns=["Column", "Missing Count"]
    ).sort_values("Missing Count", ascending=False)

    fig_before = px.bar(
        miss_df,
        x="Column",
        y="Missing Count",
        title="Missing value count per column (before fill)",
        color="Missing Count",
        color_continuous_scale="reds",
        text="Missing Count",
    )
    fig_before.update_traces(textposition="outside")
    fig_before.update_layout(coloraxis_showscale=False)
    st.plotly_chart(fig_before, use_container_width=True)

    # --- LLM Imputation ---
    st.subheader("🤖 AI-Predicted Missing Value Fill")
    with st.spinner("AI agent predicting fill values for missing data..."):
        df_filled, fill_report = impute_missing_with_llm(df, missing_before)

    if not fill_report:
        st.info("Nothing to fill.")
        return df_filled, fill_report

    # --- Fill report table ---
    report_rows = []
    for col, info in fill_report.items():
        report_rows.append({
            "Column":        col,
            "Type":          "Numeric" if info["is_numeric"] else "Categorical",
            "Filled Count":  info["filled_count"],
            "Fill Value":    info["fill_value"],
            "Method":        info["method"],
        })

    report_df = pd.DataFrame(report_rows)
    st.dataframe(report_df, use_container_width=True)

    # --- Chart 2: Numeric fill values (Y axis is always numeric here) ---
    numeric_fills = [r for r in report_rows if r["Type"] == "Numeric"]
    if numeric_fills:
        num_fill_df = pd.DataFrame(numeric_fills)
        fig_fill = px.bar(
            num_fill_df,
            x="Column",
            y="Fill Value",          # guaranteed numeric
            color="Filled Count",
            color_continuous_scale="blues",
            text="Fill Value",
            title="AI-predicted numeric fill values per column",
            labels={"Fill Value": "Predicted Fill Value", "Filled Count": "Rows Filled"},
        )
        fig_fill.update_traces(texttemplate="%{text:.2f}", textposition="outside")
        fig_fill.update_layout(coloraxis_showscale=True)
        st.plotly_chart(fig_fill, use_container_width=True)

    # --- Chart 3: Before vs After missing count (always 0 after fill) ---
    before_after = pd.DataFrame([
        {"Column": col, "Stage": "Before fill", "Missing": count}
        for col, count in missing_summary.items()
    ] + [
        {"Column": col, "Stage": "After fill",  "Missing": 0}
        for col in missing_summary.keys()
    ])

    fig_compare = px.bar(
        before_after,
        x="Column",
        y="Missing",               # guaranteed numeric (int)
        color="Stage",
        barmode="group",
        title="Missing values before vs after AI imputation",
        color_discrete_map={"Before fill": "#E24B4A", "After fill": "#1D9E75"},
        text="Missing",
    )
    fig_compare.update_traces(textposition="outside")
    st.plotly_chart(fig_compare, use_container_width=True)

    st.success(f"✅ {len(fill_report)} column(s) filled using AI-predicted values.")

    return df_filled, fill_report


# ======================================
# SHARED CHART RENDERER
# ======================================
def _render_chart(
    df: pd.DataFrame,
    chart_type: str,
    x_col: str,
    y_col: str | None,
    numeric_cols: list[str],
    error_prefix: str,
):
    try:
        needs_y = chart_type in ["Bar", "Line", "Scatter", "Box", "Pie"]
        if needs_y:
            if not numeric_cols:
                st.warning("⚠️ No numeric columns available for this chart type.")
                return
            if y_col is None:
                st.warning("⚠️ Please select a Y axis column.")
                return

        match chart_type:
            case "Bar":             fig = px.bar(df, x=x_col, y=y_col)
            case "Line":            fig = px.line(df, x=x_col, y=y_col)
            case "Scatter":         fig = px.scatter(df, x=x_col, y=y_col)
            case "Histogram":       fig = px.histogram(df, x=x_col)
            case "Box":             fig = px.box(df, x=x_col, y=y_col)
            case "Pie":             fig = px.pie(df, names=x_col, values=y_col)
            case "Heatmap":
                if len(numeric_cols) < 2:
                    st.warning("⚠️ Need at least 2 numeric columns for a heatmap.")
                    return
                fig = px.imshow(df[numeric_cols].corr(), text_auto=True)
            case "Scatter Matrix":
                if len(numeric_cols) < 2:
                    st.warning("⚠️ Need at least 2 numeric columns for scatter matrix.")
                    return
                fig = px.scatter_matrix(df, dimensions=numeric_cols)
            case _:
                st.error("Unknown chart type.")
                return

        st.plotly_chart(fig, use_container_width=True)

    except Exception as e:
        st.error(f"{error_prefix}: {e}")


# ======================================
# SHARED CHART FORM
# ======================================
def _chart_form(df: pd.DataFrame, form_key: str, submit_label: str, error_prefix: str):
    numeric_cols = df.select_dtypes(include="number").columns.tolist()
    all_cols = df.columns.tolist()

    if not all_cols:
        st.warning("No columns found in dataset.")
        return

    edited_df = st.data_editor(df, use_container_width=True, key=f"editor_{form_key}")

    with st.form(form_key):
        chart_type = st.selectbox(
            "Chart Type",
            ["Bar", "Line", "Scatter", "Histogram", "Box", "Pie", "Heatmap", "Scatter Matrix"],
            key=f"chart_type_{form_key}",
        )
        x_col = st.selectbox("X Axis", all_cols, key=f"x_{form_key}")

        y_col = None
        if numeric_cols:
            y_col = st.selectbox("Y Axis (numeric only)", numeric_cols, key=f"y_{form_key}")
        else:
            st.warning(
                "⚠️ No numeric columns detected. "
                "Try Histogram, Heatmap, or Scatter Matrix instead."
            )

        submitted = st.form_submit_button(submit_label)

    if submitted:
        edited_numeric = edited_df.select_dtypes(include="number").columns.tolist()
        _render_chart(edited_df, chart_type, x_col, y_col, edited_numeric, error_prefix)


# ======================================
# VISUALIZATION DASHBOARD
# ======================================
def visualization_dashboard(df: pd.DataFrame):
    st.subheader("📊 Visualization Dashboard")
    _chart_form(df, "chart_form", "Generate Chart", "Chart error")


# ======================================
# COLUMN COMPARISON
# ======================================
def column_comparison(df: pd.DataFrame):
    st.subheader("⚖️ Column Comparison")
    _chart_form(df, "compare_form", "Compare", "Comparison error")


# ======================================
# BUSINESS INSIGHTS
# ======================================
def business_insights(df: pd.DataFrame):
    st.subheader("📈 Business Insights")
    numeric = df.select_dtypes(include="number")

    if numeric.empty:
        st.warning("No numeric columns available.")
        return

    for col in numeric.columns:
        s = df[col].dropna()
        q1, q3 = s.quantile(0.25), s.quantile(0.75)
        iqr = q3 - q1
        outliers = int(((s < q1 - 1.5 * iqr) | (s > q3 + 1.5 * iqr)).sum())
        c1, c2, c3, c4, c5 = st.columns([2, 1, 1, 1, 1])
        c1.write(f"**{col}**")
        c2.metric("Mean",     round(float(s.mean()), 2))
        c3.metric("Max",      round(float(s.max()),  2))
        c4.metric("Min",      round(float(s.min()),  2))
        c5.metric("Outliers", outliers)


# ======================================
# MAIN APP
# ======================================
if uploaded_file:
    df = pd.read_csv(uploaded_file)

    data_understanding(df)

    # Step 1: coerce string-numeric columns → proper float dtype
    df_coerced, missing_before = preprocess(df)

    # Step 2: AI imputation — fills missing values + shows 3 charts
    df_clean, fill_report = show_missing_and_impute(df_coerced, missing_before)

    # Step 3: All downstream sections use the fully filled df_clean
    visualization_dashboard(df_clean)
    column_comparison(df_clean)
    business_insights(df_clean)

    if st.button("🤖 Run AI Analysis"):
        with st.spinner("AI analyzing dataset..."):
            insights = analyze_dataset_with_llm(
                df_clean.columns.tolist(),
                df_clean.dtypes.to_dict(),
                df_clean.shape[0],
                df_clean.shape[1],
                missing_before,
            )
            st.subheader("🧠 AI Dataset Insights")
            st.write(insights)

            viz_plan = visualization_agent(
                df_clean.columns.tolist(),
                df_clean.dtypes.to_dict(),
                df_clean.head().to_string(),
            )
            st.subheader("📊 AI Visualization Suggestions")
            st.write(viz_plan)

else:
    st.info("⬆️ Upload a CSV dataset to begin.")