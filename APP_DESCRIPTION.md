# Smart Data Analyzer

A web app that turns CSV and Excel files into a dashboard, analysis and interactive charts, with optional AI insights from Google Gemini. It is not tied to fixed column names, so it works with different datasets.

## Key features

- **Upload:** one or more CSV, XLSX or XLS files. Related sheets can be linked on a shared key, such as `OrderID`.
- **Dashboard:** dark, card-based layout with summary cards, trends and category charts.
- **Data Explorer and Analysis:** column types, statistics, frequencies, missing values, duplicates, correlations and outliers.
- **Visualization Studio:** bar, line, area, pie, histogram, scatter, box and heatmap charts, with PNG download.
- **Filters and export:** filter by category, number or date, and download results as CSV or Excel.
- **AI Insights (optional):** data summary, chart explanations and a question box. A Gemini API key is required.

## Built with

Python, Streamlit, Pandas, NumPy, Plotly, OpenPyXL, xlrd (for `.xls`), and Google's `google-genai` SDK with `httpx2`.

## Run it

```
pip install -r requirements.txt
streamlit run main.py
```

Run these from the app folder so the dark theme loads. See `README.md` for the Gemini key setup.

## Privacy

Without Gemini use, the app sends your data to no AI service. When you use the AI features, raw rows are not sent, but column names, category labels (which can include people's names), dates, summary figures and your questions go to Google.
