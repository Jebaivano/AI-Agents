import os
import json
import pandas as pd
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, SystemMessage

load_dotenv()

groq_key = os.getenv("GROQ_API_KEY")
if not groq_key:
    raise ValueError("GROQ_API_KEY not found in .env file")

llm = ChatGroq(
    model="llama-3.1-8b-instant",
    temperature=0.3,
    api_key=groq_key,
)


def _invoke(system: str, user: str) -> str:
    try:
        response = llm.invoke([
            SystemMessage(content=system),
            HumanMessage(content=user),
        ])
        return response.content
    except Exception as e:
        return f"Agent error: {e}"


# ======================================
# 1️⃣ DATASET ANALYSIS AGENT
# ======================================

def analyze_dataset_with_llm(
    columns: list[str],
    dtypes: dict,
    rows: int,
    cols: int,
    missing_info: dict,
) -> str:
    if not columns:
        raise ValueError("columns must not be empty")

    dtypes_str = "\n".join(
        f"  {k}: {str(v).replace('dtype(', '').strip(')')}"
        for k, v in dtypes.items()
    )

    truly_missing = {k: v for k, v in missing_info.items() if v > 0}
    missing_str = (
        "\n".join(f"  {k}: {v} missing values" for k, v in truly_missing.items())
        if truly_missing else "  None — dataset is complete"
    )

    system = (
        "You are an expert data analyst. Be concise and specific. "
        "Always ground your insights in the column names and types provided. "
        "If there are no missing values, write 'No missing values — no action needed' "
        "under the MISSING VALUE STRATEGY section."
    )

    user = f"""Analyse this dataset and return exactly the sections below.

## Dataset overview
- Rows: {rows}
- Columns: {cols}
- Column names: {', '.join(columns)}

## Data types
{dtypes_str}

## Missing values (before preprocessing)
{missing_str}

---

Respond with these sections in order:

### DATASET SUMMARY
2–3 sentences describing what this dataset likely represents.

### IMPORTANT COLUMNS
List the 3–5 most analytically significant columns and explain why each matters.

### COLUMN COMPARISONS
List 3 column pairs worth comparing. Explain the expected relationship for each.

### VISUALIZATION IDEAS
Suggest 4 chart types suited to this data.
For each: chart type, which columns, and why.

### MISSING VALUE STRATEGY
For each column that had missing values, state which fill method was applied
(median for numeric, mode for categorical) and why that is appropriate.
If none, write "No missing values — no action needed."

### BUSINESS INSIGHTS
List 3 actionable insights an analyst should investigate first.
"""

    return _invoke(system, user)


# ======================================
# 2️⃣ VISUALIZATION AGENT
# ======================================

def visualization_agent(
    columns: list[str],
    dtypes: dict,
    sample_data: str,
) -> str:
    if not columns:
        raise ValueError("columns must not be empty")

    dtypes_str = "\n".join(
        f"  {k}: {str(v).replace('dtype(', '').strip(')')}"
        for k, v in dtypes.items()
    )

    system = (
        "You are a data visualisation expert. "
        "Only recommend charts appropriate for the actual column types provided. "
        "Never suggest a chart if the required column type is absent. "
        "For X and Y axis values, you MUST use exact column names from the list provided."
    )

    user = f"""Suggest the 4 best charts for this dataset.

## Columns
{', '.join(columns)}

## Data types
{dtypes_str}

## Sample data (first few rows)
{sample_data}

---

Return exactly 4 suggestions in this format:

### Chart 1
- Type: <chart type>
- X axis: <exact column name>
- Y axis: <exact column name or "N/A">
- Color / group by: <exact column name or "None">
- Purpose: <one sentence explaining what insight this reveals>

### Chart 2
...and so on up to Chart 4.
"""

    return _invoke(system, user)


# ======================================
# 3️⃣ MISSING VALUE CHART AGENT
# ======================================

def missing_value_summary_agent(missing_info: dict) -> dict:
    """
    Returns {column_name: missing_count} for columns that had missing values.
    Pure data preparation — does not call the LLM.
    """
    return {col: int(count) for col, count in missing_info.items() if count > 0}


# ======================================
# 4️⃣ MISSING VALUE IMPUTATION AGENT
# ======================================

def impute_missing_with_llm(df: pd.DataFrame, missing_info: dict) -> tuple[pd.DataFrame, dict]:
    """
    For each column that has missing values:
      - Numeric columns  → LLM predicts a fill value based on column stats
      - Categorical cols → LLM predicts the most likely fill value from existing values

    Returns:
      df_filled   : DataFrame with all missing values filled
      fill_report : dict of {column: {"method": str, "fill_value": any, "filled_count": int}}
                    Used by app.py to display what was filled and chart the results.
    """
    df = df.copy()
    fill_report = {}

    cols_with_missing = {col: int(count) for col, count in missing_info.items() if count > 0}

    if not cols_with_missing:
        return df, fill_report

    for col, missing_count in cols_with_missing.items():
        if col not in df.columns:
            continue

        series = df[col]
        is_numeric = pd.api.types.is_numeric_dtype(series)
        existing_values = series.dropna()

        if existing_values.empty:
            # Nothing to learn from — use 0 for numeric, "unknown" for categorical
            fill_val = 0 if is_numeric else "unknown"
            method = "default (all values missing)"
        elif is_numeric:
            # --- Ask LLM to predict best numeric fill value ---
            stats = {
                "mean":   round(float(existing_values.mean()),   4),
                "median": round(float(existing_values.median()), 4),
                "std":    round(float(existing_values.std()),    4),
                "min":    round(float(existing_values.min()),    4),
                "max":    round(float(existing_values.max()),    4),
                "sample": existing_values.dropna().head(10).tolist(),
            }

            system = (
                "You are a data imputation expert. "
                "Your job is to recommend a single numeric fill value for a column with missing data. "
                "Reply with ONLY a JSON object — no explanation, no markdown, no extra text. "
                'Example: {"fill_value": 42.5, "method": "median — symmetric distribution"}'
            )

            user = f"""Column name: {col}
Missing values: {missing_count}
Total rows: {len(df)}

Statistics of existing values:
  mean:   {stats['mean']}
  median: {stats['median']}
  std:    {stats['std']}
  min:    {stats['min']}
  max:    {stats['max']}
  sample: {stats['sample']}

Choose the best fill value and briefly state the method.
Return ONLY: {{"fill_value": <number>, "method": "<reason>"}}"""

            raw = _invoke(system, user)

            try:
                # Strip any accidental markdown fences before parsing
                clean = raw.strip().replace("```json", "").replace("```", "").strip()
                result = json.loads(clean)
                fill_val = float(result["fill_value"])
                method = result.get("method", "LLM predicted numeric fill")
            except Exception:
                # Fallback to median if LLM response can't be parsed
                fill_val = float(existing_values.median())
                method = "median (LLM parse failed, fallback)"

        else:
            # --- Ask LLM to predict best categorical fill value ---
            value_counts = existing_values.value_counts().head(10).to_dict()
            value_counts_str = "\n".join(f"  {k}: {v}" for k, v in value_counts.items())

            system = (
                "You are a data imputation expert. "
                "Your job is to recommend the best fill value for a categorical column with missing data. "
                "Reply with ONLY a JSON object — no explanation, no markdown, no extra text. "
                'Example: {"fill_value": "Male", "method": "mode — most frequent category"}'
            )

            user = f"""Column name: {col}
Missing values: {missing_count}
Total rows: {len(df)}

Top existing values (value: count):
{value_counts_str}

Choose the best categorical fill value.
Return ONLY: {{"fill_value": "<value>", "method": "<reason>"}}"""

            raw = _invoke(system, user)

            try:
                clean = raw.strip().replace("```json", "").replace("```", "").strip()
                result = json.loads(clean)
                fill_val = str(result["fill_value"])
                method = result.get("method", "LLM predicted categorical fill")
            except Exception:
                # Fallback to mode
                fill_val = str(existing_values.mode().iloc[0])
                method = "mode (LLM parse failed, fallback)"

        # Apply the fill
        df[col] = series.fillna(fill_val)

        fill_report[col] = {
            "method":       method,
            "fill_value":   fill_val,
            "filled_count": missing_count,
            "is_numeric":   is_numeric,
        }

    return df, fill_report