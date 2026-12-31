"""Smart Data Analyzer & Visualization App. Run: streamlit run main.py"""
import csv
import io
import re

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

import combine
import dashboard_ui

try:
    import gemini_ai
except ImportError:  # the app still works without the AI packages
    gemini_ai = None

PAGES = ["Dashboard", "Data Explorer", "Data Analysis", "Visualization Studio", "Export & Download", "AI Insights"]
CHARTS = ["Bar", "Line", "Area", "Pie", "Histogram", "Scatter", "Box", "Correlation heatmap"]
COLORS = ["#1EA7FD", "#FF6B6B", "#2FBF71", "#FFA92B", "#8B7CF6", "#2F55F5"]
NA_TOKENS = ["", "na", "n/a", "nan", "null", "-"]
DATE_LIKE = r"^\s*(\d{4}[-/]\d{1,2}[-/]\d{1,2}|\d{1,2}[-/.]\d{1,2}[-/.]\d{2,4}|\d{1,2}[- ][A-Za-z]{3,9}[- ,]+\d{2,4}|[A-Za-z]{3,9} \d{1,2},? \d{4})([ T].*)?$"


LABEL_NAMES = r"phone|mobile|contact_?(no|number)?$|zip|pin_?code|postal"


# ---------- Extraction and cleaning ----------
def as_label(v):
    return str(int(v)) if isinstance(v, float) and v.is_integer() else str(v).strip()


@st.cache_data(show_spinner=False)
def sheet_names(data):
    return pd.ExcelFile(io.BytesIO(data)).sheet_names


def read_raw(data, name, sheet=None):
    """Read every cell without assuming where the header is."""
    if not name.lower().endswith(".csv"):
        return pd.read_excel(io.BytesIO(data), sheet_name=sheet, header=None,
                             keep_default_na=False, na_values=[""])
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = data.decode("cp1252", errors="replace")
    try:
        sep = csv.Sniffer().sniff(text[:10000], delimiters=",;\t|").delimiter
    except csv.Error:
        sep = ","
    rows = list(csv.reader(io.StringIO(text), delimiter=sep))
    return pd.DataFrame(rows)


def convert_column(s, dayfirst):
    if pd.api.types.is_numeric_dtype(s) or pd.api.types.is_datetime64_any_dtype(s):
        return s
    values = s.dropna()
    if values.empty:
        return s
    if values.map(lambda v: isinstance(v, (int, float))).all():
        return pd.to_numeric(s)
    text = values.astype(str).str.strip()
    plain = text.str.replace(r"(?<=\d),(?=\d{2,3}\b)", "", regex=True)
    numbers = pd.to_numeric(plain, errors="coerce")
    # Convert only if nothing is lost; keep codes such as 00123 as text.
    if numbers.notna().all() and not text.str.match(r"^0\d").any():
        return numbers.reindex(s.index)
    if text.str.match(DATE_LIKE).all():
        iso = text.str.match(r"^\d{4}")
        dates = pd.concat([
            pd.to_datetime(text[iso], errors="coerce", format="mixed"),
            pd.to_datetime(text[~iso], errors="coerce", format="mixed", dayfirst=dayfirst),
        ])
        if dates.notna().all() and pd.api.types.is_datetime64_any_dtype(dates):
            return dates.reindex(s.index)
    return text.reindex(s.index)


@st.cache_data(show_spinner="Reading file...")
def load_data(data, name, sheet, dayfirst):
    raw = read_raw(data, name, sheet)
    raw = raw.map(lambda v: np.nan if isinstance(v, str) and v.strip().lower() in NA_TOKENS else v)
    raw = raw.dropna(how="all").dropna(axis=1, how="all")
    if len(raw) < 2:
        raise ValueError("The file needs a header row and at least one data row.")
    header = int(raw.head(10).notna().sum(axis=1).to_numpy().argmax())  # first of the fullest rows
    names, seen = [], set()
    for i, value in enumerate(raw.iloc[header]):
        base = str(value).strip() if pd.notna(value) else f"Column {i + 1}"
        new, n = base, 2
        while new in seen:
            new, n = f"{base} ({n})", n + 1
        names.append(new)
        seen.add(new)
    df = raw.iloc[header + 1:].reset_index(drop=True)
    if df.empty:
        raise ValueError("No data rows were found below the header.")
    df.columns = names
    # Phone and postal numbers are labels, not quantities.
    return pd.DataFrame({c: df[c].map(as_label, na_action="ignore") if re.search(LABEL_NAMES, c, re.I)
                         else convert_column(df[c], dayfirst) for c in df.columns})


# ---------- Analysis ----------
def column_types(df):
    nums = [c for c in df if pd.api.types.is_numeric_dtype(df[c]) and not pd.api.types.is_bool_dtype(df[c])]
    dates = [c for c in df if pd.api.types.is_datetime64_any_dtype(df[c])]
    return nums, [c for c in df if c not in nums + dates], dates


def chart_columns(df):
    """Skip constants and ID-like columns when choosing what to chart."""
    nums, cats, dates = column_types(df)
    limit = min(50, max(2, len(df) // 2))
    return ([c for c in nums if df[c].nunique() > 1],
            [c for c in cats if 1 < df[c].nunique() <= limit], dates)


def mixed_case_labels(df):
    """Columns where labels differ only by capital letters, e.g. East and EAST."""
    found = []
    for c in column_types(df)[1]:
        labels = pd.Series(df[c].dropna().astype(str).unique(), dtype="object")
        for _, group in labels.groupby(labels.str.casefold()):
            if len(group) > 1:
                found.append(f"{c}: {', '.join(group)}")
    return found


def statistics(df, nums):
    if not nums:
        return pd.DataFrame()
    return df[nums].agg(["count", "mean", "median", "min", "max", "std"]).T


def outliers(df, nums):
    rows = []
    for c in nums:
        s = df[c].dropna()
        q1, q3 = s.quantile(0.25), s.quantile(0.75)
        low, high = q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1)
        rows.append({"Column": c, "Lower limit": low, "Upper limit": high,
                     "Outliers": int(((s < low) | (s > high)).sum())})
    return pd.DataFrame(rows)


# ---------- Filtering ----------
def apply_filters(df, key):
    nums, cats, dates = column_types(df)
    mask = pd.Series(True, index=df.index)
    with st.sidebar.expander("Filters"):
        chosen = st.multiselect("Columns to filter", [c for c in df if df[c].nunique() > 1], key=f"{key}cols")
        for c in chosen:
            k = f"{key}{c}"
            if c in nums:
                s = df[c].replace([np.inf, -np.inf], np.nan)
                low, high = float(s.min()), float(s.max())
                if low < high:
                    a = st.number_input(f"{c}: minimum", value=low, key=k + "a")
                    b = st.number_input(f"{c}: maximum", value=high, key=k + "b")
                    mask &= df[c].between(a, b)
            elif c in dates:
                low, high = df[c].min().date(), df[c].max().date()
                picked = st.date_input(c, (low, high), min_value=low, max_value=high, key=k)
                if len(picked) == 2:
                    mask &= df[c].dt.date.between(*picked)
            else:
                labels = df[c].astype(str).where(df[c].notna(), "(missing)")
                picked = st.multiselect(c, sorted(labels.unique()), key=k, placeholder="All values")
                if picked:
                    mask &= labels.isin(picked)
        if chosen:
            st.caption("Filtering a number or date column hides its missing values.")
    return df[mask]


# ---------- Visualization ----------
def suggestions(df):
    nums, cats, dates = chart_columns(df)
    out = []
    if dates and nums:
        out.append(f"Line or area: {nums[0]} over {dates[0]}")
    if cats and nums:
        out.append(f"Bar or box: {nums[0]} by {cats[0]}")
    if cats:
        out.append(f"Bar or pie: record count by {cats[0]}")
    if nums:
        out.append(f"Histogram: distribution of {nums[0]}")
    if len(nums) > 1:
        out.append(f"Scatter or heatmap: {nums[0]} against {nums[1]}")
    return out


def build_chart(df, kind, x, y, agg, title):
    opts = {"title": title, "color_discrete_sequence": COLORS}
    if kind == "Correlation heatmap":
        nums = column_types(df)[0]
        return px.imshow(df[nums].corr(), text_auto=".2f", zmin=-1, zmax=1,
                         color_continuous_scale="RdBu_r", title=title)
    if kind == "Histogram":
        return px.histogram(df, x=x, **opts)
    if kind == "Scatter":
        return px.scatter(df, x=x, y=y, **opts)
    if kind == "Box":
        return px.box(df, x=x, y=y, **opts)
    value = "Count" if agg == "count" else f"{agg.title()} of {y}"
    groups = df.groupby(x, dropna=True, observed=True)
    result = groups.size() if agg == "count" else (groups[y].sum(min_count=1) if agg == "sum" else groups[y].agg(agg))
    data = result.dropna().reset_index(name=value if value != x else "Value")
    value = data.columns[1]
    if kind in ("Bar", "Pie") and not pd.api.types.is_datetime64_any_dtype(df[x]):
        data = data.sort_values(value, ascending=False)
    if kind == "Pie":
        if (data[value] < 0).any():
            raise ValueError("Pie charts cannot show negative values. Use a bar chart.")
        if len(data) > 10:
            if agg not in ("count", "sum"):
                raise ValueError("Too many categories for a pie of averages. Use a bar chart.")
            data = pd.DataFrame({x: data[x].astype(str).head(9).tolist() + ["All others"],
                                 value: data[value].head(9).tolist() + [data[value].iloc[9:].sum()]})
        return px.pie(data, names=x, values=value, **opts)
    return {"Bar": px.bar, "Line": px.line, "Area": px.area}[kind](data, x=x, y=value, **opts)


# ---------- Export ----------
def to_csv(df, index=False):
    return safe_cells(df).to_csv(index=index).encode("utf-8-sig")


def safe_cells(df):
    """Stop text such as =cmd from running as a spreadsheet formula."""
    return df.map(lambda v: "'" + v if isinstance(v, str) and v.startswith(("=", "+", "-", "@")) else v)


def to_excel(df):
    buffer = io.BytesIO()
    safe_cells(df).to_excel(buffer, index=False, engine="openpyxl")
    return buffer.getvalue()


# ---------- Pages ----------
def table(data, **kwargs):
    st.dataframe(data, width="stretch", **kwargs)


def dashboard(df):
    dashboard_ui.render(df, *chart_columns(df))


def explorer(df):
    nums, cats, dates = column_types(df)
    st.subheader("Columns")
    table(pd.DataFrame({"Column": df.columns, "Type": [
        "Numeric" if c in nums else "Date/time" if c in dates else "Categorical" for c in df],
        "Missing": df.isna().sum().to_numpy(), "Unique": df.nunique().to_numpy()}), hide_index=True)
    st.subheader("Records")
    st.caption(f"Showing up to 1,000 of {len(df):,} rows.")
    table(df.head(1000), hide_index=True)


def analysis(df):
    nums, cats, _ = column_types(df)
    stats, freq, quality, corr, out = st.tabs(["Statistics", "Frequencies", "Missing and duplicates",
                                               "Correlation", "Outliers"])
    with stats:
        table(statistics(df, nums)) if nums else st.info("No numeric columns.")
    with freq:
        if cats:
            c = st.selectbox("Categorical column", cats)
            counts = df[c].value_counts(dropna=False).rename_axis(c).reset_index(name="Records")
            counts["Percent"] = (counts["Records"] / len(df) * 100).round(2)
            table(counts, hide_index=True)
        else:
            st.info("No categorical columns.")
    with quality:
        table(pd.DataFrame({"Missing": df.isna().sum(), "Percent": (df.isna().mean() * 100).round(2)}))
        for note in mixed_case_labels(df)[:20]:
            st.warning(f"Possibly the same label. {note}")
        dupes = df[df.duplicated(keep=False)]
        st.write(f"Extra copies of rows: {int(df.duplicated().sum()):,}")
        if len(dupes):
            table(dupes.head(500))
    with corr:
        if len(nums) > 1:
            st.plotly_chart(build_chart(df, CHARTS[-1], None, None, "count", "Pearson correlation"))
            st.caption("Correlation does not show that one column causes another.")
        else:
            st.info("At least two numeric columns are needed.")
    with out:
        if nums:
            st.caption("Values more than 1.5 × IQR beyond the middle 50% of the data.")
            table(outliers(df, nums), hide_index=True)
        else:
            st.info("No numeric columns.")


def studio(df, key):
    nums, cats, dates = column_types(df)
    with st.expander("Suggested charts", expanded=True):
        for s in suggestions(df):
            st.markdown(f"- {s}")
    allowed = [k for k in CHARTS if not (
        (k in ("Histogram", "Scatter", "Box") and not nums) or (k == "Correlation heatmap" and len(nums) < 2))]
    kind = st.selectbox("Chart type", allowed)
    x = y = None
    agg = "count"
    left, right = st.columns(2)
    if kind == "Histogram":
        x = left.selectbox("Numeric column", nums)
    elif kind == "Scatter":
        x = left.selectbox("X axis", nums)
        y = right.selectbox("Y axis", nums, index=min(1, len(nums) - 1))
    elif kind == "Box":
        y = right.selectbox("Values", nums)
        x = left.selectbox("Group by", [None] + chart_columns(df)[1], format_func=lambda v: v or "No grouping")
    elif kind != "Correlation heatmap":
        good = chart_columns(df)[1]
        order = dates + good + nums if kind in ("Line", "Area") else good + dates + nums
        order += [c for c in cats if c not in good]
        x = left.selectbox("Group by", order)
        measures = [n for n in nums if n != x]
        y = right.selectbox("Value", [None] + measures, index=1 if measures else 0,
                            format_func=lambda v: v or "Record count")
        if y:
            agg = st.radio("Summarise by", ["sum", "mean", "median"], horizontal=True)
    title = st.text_input("Chart title", placeholder="Automatic") or (
        kind if x is None and y is None else f"{kind}: " + " by ".join(str(v) for v in (y, x) if v))
    try:
        fig = build_chart(df, kind, x, y, agg, title)
        st.plotly_chart(fig, key=f"{key}chart", config={"displaylogo": False, "toImageButtonOptions": {
            "format": "png", "filename": re.sub(r"\W+", "_", title), "scale": 2}})
        st.caption("To save a PNG, use the camera icon above the chart.")
        if gemini_ai:
            plotted = None
            if kind in ("Bar", "Line", "Area", "Pie"):
                trace = fig.data[0]
                labels, values = (trace.labels, trace.values) if kind == "Pie" else (trace.x, trace.y)
                value = "Count" if agg == "count" else f"{agg} of {y}"
                plotted = pd.DataFrame({str(x): labels, value: values})
            gemini_ai.render_explain_chart(df, kind, x, y, plotted)
    except Exception as e:
        st.error(f"This chart could not be drawn: {e}")


def export(original, filtered):
    st.download_button("Original preview (first 100 rows, CSV)", to_csv(original.head(100)), "preview.csv")
    st.download_button("Filtered data (CSV)", to_csv(filtered), "filtered_data.csv")
    nums, cats, _ = column_types(filtered)
    if nums:
        st.download_button("Numeric summary (CSV)", to_csv(statistics(filtered, nums).rename_axis("Column").reset_index()),
                           "summary.csv")
    if cats:
        freq = pd.concat([filtered[c].value_counts().rename_axis("Value").reset_index(name="Records").assign(Column=c)
                          for c in cats])
        st.download_button("Category frequencies (CSV)", to_csv(freq), "frequencies.csv")
    if st.button("Prepare Excel file"):
        try:
            st.download_button("Filtered data (Excel)", to_excel(filtered), "filtered_data.xlsx")
        except Exception as e:
            st.error(f"Excel export failed ({e}). Download the CSV instead.")
    st.info("Charts are saved as PNG from the camera icon in Visualization Studio.")


def main():
    st.set_page_config(page_title="Smart Data Analyzer", page_icon="📊", layout="wide")
    st.markdown(dashboard_ui.CSS, unsafe_allow_html=True)
    st.sidebar.title("Smart Data Analyzer")
    icons = ["dashboard", "table", "analytics", "bar_chart", "download", "auto_awesome"]
    page = st.sidebar.radio("Navigation", PAGES,
                            format_func=lambda p: f":material/{icons[PAGES.index(p)]}: {p}")
    files = st.sidebar.file_uploader("Upload data", type=["csv", "xlsx", "xls"], accept_multiple_files=True)
    st.title(page)
    if gemini_ai:
        gemini_ai.render_status()
    if not files:
        st.info("Upload one or more CSV or Excel files from the sidebar to begin.")
        return
    try:
        sources = {}
        for f in files:
            data = f.getvalue()
            sheets = [None] if f.name.lower().endswith(".csv") else sheet_names(data)
            for sheet in sheets:
                label = f.name.rsplit(".", 1)[0] + (f" / {sheet}" if len(sheets) > 1 else "")
                while label in sources:
                    label += " (2)"
                sources[label] = (data, f.name, sheet, f.file_id)
        chosen = st.sidebar.multiselect("Tables to analyse", list(sources), default=list(sources))
        if not chosen:
            st.info("Choose at least one table in the sidebar.")
            return
        dayfirst = st.sidebar.checkbox("Dates are day-first (31/12/2026)", value=True)
        tables = {}
        for label in chosen:
            try:
                tables[label] = load_data(*sources[label][:3], dayfirst)
            except Exception as e:  # one bad or blank sheet must not block the others
                st.sidebar.warning(f"Skipped {label}: {e}")
        if not tables:
            st.error("None of the chosen tables could be read.")
            return
        if len(tables) > 1:
            original, notes, settings = combine.combine_ui(tables)
            with st.expander(f"Combined data: {len(original):,} rows, {original.shape[1]} columns"):
                for note in notes:
                    st.write(note)
            if any("not linked" in n or "multiply" in n or "no values match" in n for n in notes):
                st.warning("Some tables are not included. Open the combined data notes for details.")
        else:
            original, settings = next(iter(tables.values())), ""
        df = original
        if st.sidebar.checkbox("Remove duplicate rows"):
            df = df.drop_duplicates()
        key = "".join(sources[n][3] + n for n in tables) + settings + str(dayfirst)
        df = apply_filters(df, key)
        st.sidebar.caption(f"{len(df):,} of {len(original):,} rows selected")
        if page == PAGES[4]:
            export(original, df)
        elif df.empty:
            st.warning("No rows match. Change the filters in the sidebar.")
        elif page == PAGES[0]:
            dashboard(df)
        elif page == PAGES[1]:
            explorer(df)
        elif page == PAGES[2]:
            analysis(df)
        elif page == PAGES[3]:
            studio(df, key)
        elif gemini_ai:
            gemini_ai.render_insights(df)
            gemini_ai.render_chat(df)
        else:
            st.warning("AI packages are not installed. Run: pip install -r requirements.txt")
    except Exception as e:
        st.error(f"Could not process this file. Check that it is a valid, unprotected CSV or Excel file. Details: {e}")


if __name__ == "__main__":
    main()
