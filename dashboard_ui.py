"""Dark card dashboard. Every figure comes from the uploaded, filtered data."""
import re

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

BLUE, AMBER, CORAL, GREEN = "#1EA7FD", "#FFA92B", "#FF6B6B", "#2FBF71"
BUSINESS = r"sales|revenue|amount|profit|total"
AVERAGED = r"price|pct|percent|rate|margin|age|star|rating|score|discount|days|month|year"
CSS = """<style>
.block-container{padding-top:3rem;max-width:1400px}
[data-testid="stSidebar"]{border-right:1px solid #2C2F52}
[class*="st-key-card"]{background:#111226;border-radius:8px}
.band{background:linear-gradient(100deg,#F59E3F,#5BA4C9 55%,#1E9BFF);border-radius:10px;padding:20px 24px;
display:flex;flex-wrap:wrap;gap:32px;color:#fff}
.band>div{flex:1;min-width:260px}.band b{font-size:1.8rem;display:block}
.bars{display:flex;align-items:flex-end;gap:4px;height:70px;margin-top:8px}
.bars i{flex:1;background:rgba(255,255,255,.85);max-width:8px}
</style>"""


def show(fig, height=280, key=None):
    fig.update_layout(height=height, margin=dict(l=8, r=8, t=8, b=8), paper_bgcolor="rgba(0,0,0,0)",
                      plot_bgcolor="rgba(0,0,0,0)", font_color="#B9BDD8", legend_orientation="h")
    if height > 100:  # keep axis labels visible and gridlines quiet
        fig.update_xaxes(automargin=True, gridcolor="#2C2F52", zerolinecolor="#2C2F52")
        fig.update_yaxes(automargin=True, gridcolor="#2C2F52", zerolinecolor="#2C2F52")
    st.plotly_chart(fig, key=key, theme=None, config={"displaylogo": False})


def card(key, title=None):
    box = st.container(border=True, key=f"card_{key}", height="stretch")
    if title:
        box.markdown(f"**{title}**")
    return box


def spark(series, color, key):
    fig = go.Figure(go.Scatter(x=series.index, y=series.values, fill="tozeroy", line=dict(color=color, width=2)))
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)
    show(fig, 80, key)


def bars(series):
    s = series.dropna().tail(30).clip(lower=0)
    top = s.max() if len(s) and s.max() > 0 else 1
    return "<div class='bars'>" + "".join(f"<i style='height:{v / top * 100:.0f}%'></i>" for v in s) + "</div>"


def render(df, nums, cats, dates):
    """nums and cats must already exclude constant and ID-like columns."""
    nums = sorted(nums, key=lambda c: (bool(re.search(AVERAGED, c, re.I)), not re.search(BUSINESS, c, re.I)))
    a, b, c = st.columns(3)
    measure = a.selectbox("Measure", nums) if nums else None
    group = b.selectbox("Group by", cats) if cats else None
    period = c.radio("Period", ["Month", "Day", "Year"], horizontal=True) if dates else None
    how = "mean" if measure and re.search(AVERAGED, measure, re.I) else "sum"
    word = "Average" if how == "mean" else "Total"

    def by(grouper):
        if not measure:
            return df.groupby(grouper, observed=True).size()
        g = df.groupby(grouper, observed=True)[measure]
        return g.mean() if how == "mean" else g.sum(min_count=1)

    trend = counts = None
    if dates:
        stamp = df[dates[0]].dt.to_period({"Month": "M", "Day": "D", "Year": "Y"}[period])
        stamp = stamp.dt.to_timestamp()
        trend, counts = by(stamp).dropna(), df.groupby(stamp).size()

    label = f"{word} {measure}" if measure else "Records"
    complete = int((100 - df.isna().to_numpy().mean() * 100) * 100) / 100
    kpis = [("Records", f"{len(df):,}", counts, BLUE),
            (label, f"{getattr(df[measure], how)():,.2f}".removesuffix(".00") if measure else f"{len(df):,}",
             trend, AMBER),
            ("Duplicate rows", f"{int(df.duplicated().sum()):,}",
             df[df.duplicated()].groupby(stamp).size() if dates else None, CORAL),
            ("Data completeness", f"{complete:.2f}%",
             (100 - df.isna().mean(axis=1).groupby(stamp).mean() * 100) if dates else None, GREEN)]
    for i, (col, (name, value, series, color)) in enumerate(zip(st.columns(4), kpis)):
        with col, card(f"kpi{i}"):
            st.metric(name, value)
            if series is not None and len(series) > 1:
                spark(series, color, f"spark{i}")

    left, right = st.columns(2)
    with left, card("overview", f"{label} by {group}" if group else "Overview"):
        if group:
            data = by(group).dropna().sort_values(ascending=False).head(12)
            show(px.bar(x=data.index.astype(str), y=data.values, color_discrete_sequence=["#2F55F5"],
                        labels={"x": group, "y": label}), key="overview")
        else:
            st.info("No category column to group by.")
    with right, card("trend", f"{label} over time"):
        if trend is not None:
            show(px.line(x=trend.index, y=trend.values, markers=len(trend) < 60,
                         color_discrete_sequence=[CORAL], labels={"x": period, "y": label}), key="trend")
            st.caption("The first and last periods may be incomplete.")
        else:
            st.info("No date column in this data.")

    one, two, three = st.columns([1, 1, 2])
    with one, card("share", "Record share"):
        if cats:
            other = cats[1] if len(cats) > 1 else cats[0]
            data = df[other].value_counts().head(8)
            st.caption(f"By {other}, up to 8 groups")
            show(px.pie(names=data.index.astype(str), values=data.values, hole=.65,
                        color_discrete_sequence=[BLUE, CORAL, "#2F55F5", AMBER, GREEN]), key="share")
        else:
            st.info("No category column.")
    with two, card("spread", "Distribution"):
        if measure:
            st.caption(measure)
            show(px.histogram(df, x=measure, nbins=20, color_discrete_sequence=["#6FAE3A"]), key="spread")
        else:
            st.info("No numeric column.")
    with three, card("running", f"Running total of {measure}" if how == "sum" and measure else "Records over time"):
        if trend is not None:
            running = (trend if how == "sum" and measure else counts).cumsum()
            show(px.area(x=running.index, y=running.values, color_discrete_sequence=[BLUE],
                         labels={"x": period, "y": "Running total"}), 305, "running")
        else:
            st.info("No date column in this data.")

    if trend is not None:
        st.markdown(f"<div class='band'><div>Records, trend by {period.lower()}<b>{len(df):,}</b>{bars(counts)}</div>"
                    f"<div>{label.replace('<', '')} , trend by {period.lower()}<b>{kpis[1][1]}</b>{bars(trend)}</div></div>",
                    unsafe_allow_html=True)
    with st.expander("Data preview"):
        st.dataframe(df.head(20), hide_index=True, width="stretch")
