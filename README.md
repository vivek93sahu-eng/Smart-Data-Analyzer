# Smart Data Analyzer

```
pip install -r requirements.txt
streamlit run main.py
```

Run from this folder so the dark theme in `.streamlit/config.toml` is applied.
Upload one or more CSV, XLSX or XLS files. Every sheet is listed as a table; tables that
share a key (such as OrderID) are linked into one dataset. Filters apply to every page.
Save charts as PNG with the camera icon on the chart.

## Gemini AI (optional)
1. Create an API key at https://aistudio.google.com/apikey.
2. Create `.streamlit/secrets.toml` in this folder (never commit it):
```toml
GEMINI_API_KEY = "your-key"
GEMINI_MODEL = "gemini-3.8-flash"
```
Or set both as environment variables. `.env.example` lists the names; a `.env` file
is not loaded automatically.

Use **Test Gemini Connection** in the sidebar, then the **AI Insights** page or
**Explain This Chart with AI**. Without a key, all other features work.

**Privacy:** raw rows are not sent, but column names, category labels (which can include
people's names, such as sales reps), dates, aggregates and your questions are. Personal
columns are skipped by name only, and small groups can reveal individual values.
