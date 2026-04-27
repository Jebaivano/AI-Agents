# 📊 AI Data Analyst Dashboard

An **AI-powered interactive data analysis dashboard** built using **Streamlit, Plotly, and Groq (LLM)**.  
This project allows users to upload datasets, visualize data, edit values, compare columns, and generate AI-driven insights.

---

# 🚀 Features

## 🤖 AI Agents
- **Dataset Analysis Agent**
  - Understands dataset structure
  - Suggests key insights
  - Recommends visualizations
  - Provides business insights

- **Visualization Recommendation Agent**
  - Suggests best chart types
  - Identifies useful column comparisons

---

## 📊 Data Visualization Dashboard
- Supports multiple chart types:
  - Bar Chart
  - Line Chart
  - Scatter Plot
  - Histogram
  - Box Plot
  - Pie Chart
  - Heatmap
  - Scatter Matrix

- Interactive features:
  - Select X and Y axis
  - Edit dataset before visualization
  - Generate charts dynamically

---

## ✏️ Data Editing
- Modify dataset directly in the UI
- Fix missing values and incorrect entries

---

## ⚖️ Column Comparison
- Compare multiple columns
- Visualize relationships between features

---

## 📈 Business Insights
- Automatic statistical summary
- AI-generated insights using Groq LLM

---

# 🧠 Tech Stack

- Frontend / UI:
  - Streamlit

- Visualization:
  - Plotly

- AI / LLM:
  - Groq API
  - LangChain

- Data Processing:
  - Pandas

---

# 📂 Project Structure


---

# ⚙️ Installation

### 1️⃣ Clone the repository
```bash
git clone <your-repo-link>
cd AI_Data_Analyst_Dashboard

pip install -r requirements.txt

GROQ_API_KEY=your_api_key_here

streamlit run app.py