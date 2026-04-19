This is the live running app
https://dataanalyst23i5u1p.streamlit.app/


# 📊 AI Data Analyst Pro

An AI-powered data analysis web app built with **Streamlit** and **Google Gemini**. Upload any CSV file and get automated exploratory data analysis (EDA), business insights, and a machine learning recommendation — all in one place.

---

## ✨ Features

| Section | What it does |
|---|---|
| **Raw Data Preview** | Shows the first 10 rows with column types and shape |
| **Distribution Plot** | Histogram + KDE for any numeric column |
| **Category Bar Chart** | Top 10 value counts for any categorical column |
| **Box Plots** | Outlier detection across all numeric columns |
| **Correlation Heatmap** | Pearson correlation matrix for numeric features |
| **Missing Value Map** | Heatmap highlighting null positions across the dataset |
| **Top Correlated Pair Scatter** | Scatter plot for the highest-correlated column pair |
| **Data Quality Report** | Missing value percentages + skewness analysis per column |
| **AI Executive Insights** | Gemini-generated summary, key findings, and actionable recommendations |
| **ML Algorithm Recommendation** | Best-fit ML task, target column, algorithm, and preprocessing steps |
| **Ask the Data** | Free-form Q&A — ask any question about your dataset |

---

## 🛠️ Tech Stack

- **[Streamlit](https://streamlit.io/)** — web app framework
- **[Google Gemini 2.5 Flash Lite](https://ai.google.dev/)** via `langchain-google-genai` — LLM for insights
- **[Pandas](https://pandas.pydata.org/)** — data loading and manipulation
- **[NumPy](https://numpy.org/)** — numerical operations
- **[Matplotlib](https://matplotlib.org/) + [Seaborn](https://seaborn.pydata.org/)** — visualizations
- **[python-dotenv](https://pypi.org/project/python-dotenv/)** — environment variable management

---

## 📁 Project Structure

```
project/
├── agent.py            # Main Streamlit application
├── .env              # Your API key (never commit this)
├── requirements.txt  # Python dependencies
└── README.md         # This file
```

---

## ⚙️ Setup & Installation

### 1. Clone the repository

```bash
git clone https://github.com/your-username/ai-data-analyst-pro.git
cd ai-data-analyst-pro
```

### 2. Create a virtual environment

```bash
python -m venv venv

# Windows
venv\Scripts\activate

# macOS / Linux
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Add your Google Gemini API key

Create a `.env` file in the project root:

```
GOOGLE_API_KEY=your_google_gemini_api_key_here
```

You can get a free API key at [https://aistudio.google.com/app/apikey](https://aistudio.google.com/app/apikey).

### 5. Run the app

```bash
streamlit run agent.py
```

The app will open at `http://localhost:8501`.

---

## 📦 requirements.txt

```
streamlit
pandas
numpy
matplotlib
seaborn
python-dotenv
langchain-google-genai
```

---

## 🔑 How It Works

### Token-safe context building
Instead of sending raw CSV rows to the LLM (which would quickly exceed token limits), the app builds a compact **context package** — only statistics, correlations, skewness, cardinality, and a truncated describe table are passed. This keeps every prompt well under the model's context window regardless of dataset size.

### Independent AI sections
Each AI section (Insights, ML Recommendation, Q&A) loads **independently** using Streamlit's `session_state`. Results are cached after the first generation — interacting with charts or dropdowns won't re-trigger the API. If one section fails, you can retry just that section without refreshing the whole page.

### Streaming output
AI responses stream token-by-token using `llm.stream()`, so you see the answer being written live rather than waiting for the full response.

### Automatic retry with backoff
If the API returns a rate limit or quota error, the app automatically retries up to 3 times with exponential backoff (1s → 2s → 4s), showing a toast notification on each retry.

---

## 🖥️ Usage

1. Open the app and upload a `.csv` file using the file uploader.
2. Browse the automated charts in the **Visual EDA** section.
3. Check the **Data Quality Report** for missing values and skewed columns.
4. Click **▶ Generate** in the AI Insights section to get business recommendations.
5. Click **▶ Generate** in the ML Recommendation section to get an algorithm suggestion.
6. Use the **Ask the data** input box to ask any specific question about your dataset.
7. Download a statistical summary CSV from the sidebar.

---

## ⚠️ Notes

- The app works best with structured, tabular CSV files (sales data, survey results, financial records, etc.).
- Very wide datasets (100+ columns) are automatically capped to the most relevant columns to avoid token overflow.
- The `.env` file containing your API key should never be committed to version control. Add it to `.gitignore`.

---

## 📄 License

MIT License. Feel free to use, modify, and distribute.
