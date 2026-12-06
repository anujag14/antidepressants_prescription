"""
💊 NHS Antidepressant Prescribing — Trends, Drivers & Forecasts
Author: Anuja Gaikwad · MSc Data Science (Distinction), Coventry University

Data: NHSBSA Prescription Cost Analysis (PCA), England, Jan 2021 – Oct 2024, by NHS region and drug.
Contains public sector information licensed under the Open Government Licence v3.0.
"""

import warnings
from pathlib import Path

import holidays
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import shap
import streamlit as st
from plotly.subplots import make_subplots
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.statespace.sarimax import SARIMAX
from xgboost import XGBRegressor

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent
st.set_page_config(page_title="NHS Antidepressant Prescribing · Analytics & Forecasting",
                   page_icon="💊", layout="wide", initial_sidebar_state="expanded")

# ─────────────────────────────── Theme (NHS identity colours) ───────────────────────────────
NAVY, NAVY2 = "#0B1F3A", "#003087"
NHS_BLUE, LIGHT_BLUE, DARK_BLUE = "#005EB8", "#41B6E6", "#003087"
GREEN, ORANGE, RED, PLUM, AQUA, GREY = "#009639", "#ED8B00", "#DA291C", "#7C2855", "#00A499", "#768692"
PALETTE = [NHS_BLUE, ORANGE, GREEN, PLUM, AQUA, RED, LIGHT_BLUE, "#AE2573", GREY, "#FFB81C"]

st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;800&display=swap');
html, body, [class*="css"] {{ font-family: 'Inter', sans-serif; }}
.block-container {{ padding-top: 1.4rem; }}
.hero {{
  background: linear-gradient(-45deg, {NAVY}, {DARK_BLUE}, {NHS_BLUE}, #0F2A4A);
  background-size: 400% 400%; animation: grad 14s ease infinite;
  border-radius: 18px; padding: 2.2rem 2.4rem 1.8rem; color: #fff; margin-bottom: 1.2rem;
  box-shadow: 0 10px 30px rgba(0,48,135,.25); position: relative; overflow: hidden;
}}
.hero:after {{ content:""; position:absolute; right:-80px; top:-80px; width:280px; height:280px; border-radius:50%;
  background: radial-gradient(circle, rgba(65,182,230,.45), transparent 70%); animation: pulse 6s ease-in-out infinite; }}
@keyframes grad {{ 0%{{background-position:0% 50%}} 50%{{background-position:100% 50%}} 100%{{background-position:0% 50%}} }}
@keyframes pulse {{ 0%,100%{{transform:scale(1);opacity:.8}} 50%{{transform:scale(1.15);opacity:1}} }}
@keyframes fadeUp {{ from{{opacity:0;transform:translateY(12px)}} to{{opacity:1;transform:none}} }}
.hero h1 {{ font-size: 2.1rem; font-weight: 800; margin: 0 0 .4rem; color:#fff; animation: fadeUp .8s ease both; }}
.hero p {{ font-size: 1.02rem; opacity: .9; margin: 0; max-width: 950px; animation: fadeUp 1.1s ease both; }}
.hero .tag {{ display:inline-block; background: rgba(255,255,255,.12); border:1px solid rgba(255,255,255,.25);
  padding: .18rem .7rem; border-radius: 999px; font-size: .78rem; margin: .9rem .35rem 0 0; }}
.kpi {{ background:#fff; border-radius:14px; padding:1rem 1.1rem; border:1px solid #E6EAF0;
  border-top: 4px solid {NHS_BLUE}; box-shadow: 0 2px 10px rgba(0,48,135,.06); height: 100%; }}
.kpi .v {{ font-size:1.65rem; font-weight:800; color:{NAVY}; line-height:1.1; }}
.kpi .l {{ font-size:.78rem; color:#4C6272; text-transform:uppercase; letter-spacing:.04em; }}
.kpi .s {{ font-size:.78rem; color:#768692; margin-top:.2rem; }}
.kpi.up {{ border-top-color:{GREEN}; }} .kpi.down {{ border-top-color:{RED}; }} .kpi.amber {{ border-top-color:{ORANGE}; }}
.section {{ font-size:1.25rem; font-weight:800; color:{NAVY}; margin:1.2rem 0 .3rem;
  border-left:5px solid {NHS_BLUE}; padding-left:.6rem; }}
.note {{ background:#EEF5FB; border-left:4px solid {NHS_BLUE}; padding:.7rem 1rem; border-radius:8px;
  font-size:.9rem; color:#212B32; }}
.warn {{ background:#FFF4E5; border-left:4px solid {ORANGE}; padding:.7rem 1rem; border-radius:8px;
  font-size:.9rem; color:#212B32; }}
.logos {{ margin:.9rem 0 .2rem; }}
.logos span {{ display:inline-block; color:#fff; font-weight:700; font-size:.74rem; letter-spacing:.05em;
  text-transform:uppercase; padding:.32rem .7rem; border-radius:6px; margin:3px 6px 3px 0;
  box-shadow:0 2px 6px rgba(0,0,0,.12); }}
[data-testid="stSidebar"] {{ background: linear-gradient(180deg, {NAVY} 0%, {DARK_BLUE} 100%); }}
[data-testid="stSidebar"] * {{ color: #E8EEF6 !important; }}
.stTabs [data-baseweb="tab"] {{ font-weight:600; }}
</style>
""", unsafe_allow_html=True)


def kpi(col, value, label, sub="", tone=""):
    col.markdown(f'<div class="kpi {tone}"><div class="l">{label}</div><div class="v">{value}</div>'
                 f'<div class="s">{sub}</div></div>', unsafe_allow_html=True)


def style(fig, h=420):
    fig.update_layout(height=h, template="plotly_white", margin=dict(l=10, r=10, t=55, b=10),
                      font=dict(family="Inter, sans-serif", color="#212B32"),
                      title_font=dict(size=15, color=NAVY), legend_title_text="")
    return fig


def gbp(x, d=1):
    sign = "−" if x < 0 else ""
    x = abs(x)
    return sign + (f"£{x / 1e6:,.{d}f}m" if x >= 1e6 else f"£{x:,.0f}")


def anomaly_z(s):
    """Deviation from a centred 5-month rolling median, scaled by a robust spread (MAD, floored at 2% of level)."""
    base = s.rolling(5, center=True, min_periods=3).median()
    dev = s - base
    scale = max(1.4826 * (dev - dev.median()).abs().median(), 0.02 * s.median())
    return dev / scale, base


# ─────────────────────────────── Data ───────────────────────────────
@st.cache_data(show_spinner=False)
def load():
    d = pd.read_csv(ROOT / "data" / "BSA_ODP_PCA_REGIONAL_DRUG_SUMMARY.csv")
    d["date"] = pd.to_datetime(d["YEAR_MONTH"].astype(str), format="%Y%m")
    d["REGION"] = d["REGION_NAME"].str.title().str.replace(" And ", " & ")
    d["DRUG"] = d["BNF_CHEMICAL_SUBSTANCE"]
    d["SHORT"] = d["DRUG"].str.replace(r" (hydrochloride|hydrobromide|maleate|sulfate)$", "", regex=True)
    return d


@st.cache_data(show_spinner=False)
def working_days(start, end):
    hol = holidays.country_holidays("GB", subdiv="ENG", years=range(start.year, end.year + 1))
    idx = pd.date_range(start, end, freq="MS")
    return pd.Series([sum((x.weekday() < 5) and (x not in hol)
                          for x in pd.date_range(t, t + pd.offsets.MonthEnd(0))) for t in idx], index=idx)


df = load()
MONTHS = df["date"].nunique()
LAST = df["date"].max()
WD = working_days(df["date"].min(), LAST + pd.DateOffset(months=13))
JO = df[df["date"].dt.month <= 10]  # like-for-like Jan–Oct, because 2024 ends in October
REGIONS = sorted(df["REGION"].unique())
DRUGS_BY_ITEMS = df.groupby("SHORT")["ITEMS"].sum().sort_values(ascending=False).index.tolist()

nat = df.groupby("date")[["ITEMS", "COST"]].sum()
nat["CPI"] = nat["COST"] / nat["ITEMS"]
nat["WD"] = WD.reindex(nat.index)
lfl = JO.groupby("YEAR")[["ITEMS", "COST"]].sum()
lfl["CPI"] = lfl["COST"] / lfl["ITEMS"]
items_chg = lfl.loc[2024, "ITEMS"] / lfl.loc[2021, "ITEMS"] - 1
cost_chg = lfl.loc[2024, "COST"] / lfl.loc[2021, "COST"] - 1

# ─────────────────────────────── Sidebar ───────────────────────────────
with st.sidebar:
    st.markdown("## 💊 NHS Prescribing")
    st.markdown("**Anuja Gaikwad**  \nMSc Data Science — Distinction  \nCoventry University")
    st.markdown("---")
    st.markdown("**Dataset**")
    st.caption("NHSBSA Prescription Cost Analysis — antidepressants (BNF 4.3), England")
    st.markdown(f"- {len(df):,} region × drug × month rows\n- {MONTHS} months: Jan 2021 – Oct 2024\n"
                f"- 7 NHS regions · {df['DRUG'].nunique()} drugs\n- {df['ITEMS'].sum() / 1e6:,.0f}m items · "
                f"{gbp(df['COST'].sum(), 0)}")
    st.markdown("---")
    st.markdown("[📂 GitHub repo](https://github.com/anujag14/antidepressants_prescription)  \n"
                "[🔗 LinkedIn](https://www.linkedin.com/in/anujagaikwad)  \n"
                "[📊 NHSBSA Open Data](https://opendata.nhsbsa.net/dataset/prescription-cost-analysis-pca-monthly-data)")

# ─────────────────────────────── Hero ───────────────────────────────
st.markdown("""
<div class="hero">
  <h1>💊 NHS Antidepressant Prescribing — Trends, Drivers & Forecasts</h1>
  <p>Four years of real NHS England prescribing data: what is driving volume and cost, how regions differ,
  and what the next 12 months are likely to bring — with time-series forecasting, machine learning,
  SHAP explanations and a live budget planner.</p>
  <span class="tag">NHSBSA open data</span><span class="tag">Time-series forecasting</span>
  <span class="tag">SARIMAX · Holt-Winters</span><span class="tag">XGBoost + SHAP</span>
  <span class="tag">Anomaly detection</span><span class="tag">Budget scenario planning</span>
</div>
""", unsafe_allow_html=True)

c = st.columns(5)
kpi(c[0], f"{df['ITEMS'].sum() / 1e6:,.0f}m", "Items prescribed", f"{MONTHS} months · 7 regions")
kpi(c[1], gbp(df["COST"].sum(), 0), "Total cost", "net ingredient cost")
kpi(c[2], f"{items_chg:+.1%}", "Volume change", "Jan–Oct 2024 vs 2021", "up")
kpi(c[3], f"{cost_chg:+.1%}", "Cost change", "Jan–Oct 2024 vs 2021", "down")
kpi(c[4], f"£{lfl.loc[2021, 'CPI']:.2f} → £{lfl.loc[2024, 'CPI']:.2f}", "Cost per item", "2021 → 2024", "amber")

LOGOS = [("🏥 NHS England", NHS_BLUE), ("🐍 Python", "#3776AB"), ("🐼 Pandas", "#150458"),
         ("📈 statsmodels", "#4B8BBE"), ("⚡ XGBoost", "#FF6600"), ("🔍 SHAP", "#9B59B6"),
         ("📊 Plotly", "#3F4F75"), ("🎈 Streamlit", "#FF4B4B")]
st.markdown('<div class="logos">' + "".join(f'<span style="background:{c_}">{t}</span>' for t, c_ in LOGOS)
            + "</div>", unsafe_allow_html=True)

tabs = st.tabs(["📌 Overview", "📈 National Trends", "🗺️ Regional", "💊 Drug Explorer", "🔮 Forecasting",
                "🤖 ML & SHAP", "💷 Budget Planner", "🚨 Anomalies", "ℹ️ Data & Methods"])

# ─────────────────────────────── Overview ───────────────────────────────
with tabs[0]:
    sert = df[df.SHORT == "Sertraline"]
    sert_lfl = sert[sert.date.dt.month <= 10].groupby("YEAR")[["ITEMS", "COST"]].sum()
    sert_cpi = sert_lfl.COST / sert_lfl.ITEMS
    cost_drivers = (JO[JO.YEAR == 2024].groupby("SHORT").COST.sum()
                    .sub(JO[JO.YEAR == 2021].groupby("SHORT").COST.sum(), fill_value=0))
    reg_growth = (JO[JO.YEAR == 2024].groupby("REGION").ITEMS.sum() /
                  JO[JO.YEAR == 2021].groupby("REGION").ITEMS.sum() - 1)
    l, r = st.columns([1.15, 1])
    with l:
        st.markdown('<div class="section">Key findings</div>', unsafe_allow_html=True)
        st.markdown(f"""
- **More prescriptions, lower spend.** Items rose **{items_chg:+.1%}** while cost fell **{cost_chg:+.1%}**
  (Jan–Oct 2024 vs 2021) — the average cost per item dropped from **£{lfl.loc[2021, 'CPI']:.2f}** to
  **£{lfl.loc[2024, 'CPI']:.2f}**.
- **Sertraline drives both stories.** It is the most-prescribed antidepressant
  ({sert['ITEMS'].sum() / 1e6:,.0f}m items), and its cost per item fell from **£{sert_cpi[2021]:.2f}** to
  **£{sert_cpi[2022]:.2f}** between 2021 and 2022 — accounting for **{gbp(-cost_drivers['Sertraline'])}** of savings.
- **Venlafaxine is the biggest cost riser** (**{gbp(cost_drivers.max())}**), with the highest cost per item
  among the high-volume drugs.
- **Regional growth is uneven** — {reg_growth.idxmax()} **{reg_growth.max():+.1%}** vs
  {reg_growth.idxmin()} **{reg_growth.min():+.1%}**.
- **Working days matter.** Monthly volume tracks the number of GP working days: adding them to the same
  seasonal ARIMA model cuts its 10-month forecast error from **4.0% to 1.4%**.
""")
        st.markdown('<div class="warn">⚠️ <b>Data note:</b> 2024 only covers January–October. Comparing full-year '
                    'totals would wrongly suggest a fall in 2024, so this app compares <b>Jan–Oct</b> periods '
                    '(like-for-like) or monthly averages.</div>', unsafe_allow_html=True)
    with r:
        st.markdown('<div class="section">Volume up, cost down</div>', unsafe_allow_html=True)
        idx = lfl[["ITEMS", "COST", "CPI"]] / lfl.loc[2021, ["ITEMS", "COST", "CPI"]] * 100
        fig = go.Figure()
        for col, name, colr in [("ITEMS", "Items", NHS_BLUE), ("COST", "Cost", RED), ("CPI", "Cost per item", ORANGE)]:
            fig.add_trace(go.Scatter(x=idx.index, y=idx[col], name=name, mode="lines+markers+text",
                                     text=[f"{v:.0f}" for v in idx[col]], textposition="top center",
                                     line=dict(color=colr, width=3), marker=dict(size=9)))
        fig.add_hline(y=100, line_dash="dash", line_color=GREY)
        fig.update_layout(title="Index, Jan–Oct 2021 = 100", xaxis=dict(tickmode="array", tickvals=idx.index),
                          yaxis_title="index")
        st.plotly_chart(style(fig, 380), width="stretch")

# ─────────────────────────────── National trends ───────────────────────────────
with tabs[1]:
    st.markdown('<div class="section">Monthly items and cost — England</div>', unsafe_allow_html=True)
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(go.Bar(x=nat.index, y=nat.ITEMS, name="Items", marker_color=LIGHT_BLUE, opacity=.8), secondary_y=False)
    fig.add_trace(go.Scatter(x=nat.index, y=nat.COST, name="Cost (£)", line=dict(color=RED, width=3)), secondary_y=True)
    fig.update_yaxes(title_text="items", secondary_y=False)
    fig.update_yaxes(title_text="cost (£)", secondary_y=True, tickprefix="£")
    fig.update_layout(title="National monthly antidepressant items (bars) and cost (line)", hovermode="x unified")
    st.plotly_chart(style(fig, 430), width="stretch")

    l, r = st.columns(2)
    fig = px.line(nat.reset_index(), x="date", y="CPI", markers=True, title="Average cost per item (£)")
    fig.update_traces(line_color=ORANGE, line_width=3)
    fig.update_yaxes(tickprefix="£", title="")
    l.plotly_chart(style(fig, 360), width="stretch")
    lf = lfl.reset_index()
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(go.Bar(x=lf.YEAR, y=lf.ITEMS, name="Items", marker_color=NHS_BLUE,
                         text=[f"{v / 1e6:.1f}m" for v in lf.ITEMS], textposition="outside"), secondary_y=False)
    fig.add_trace(go.Scatter(x=lf.YEAR, y=lf.COST, name="Cost", mode="lines+markers",
                             line=dict(color=RED, width=3), marker=dict(size=10)), secondary_y=True)
    fig.update_layout(title="Like-for-like totals (Jan–Oct each year)", xaxis=dict(tickvals=lf.YEAR))
    fig.update_yaxes(tickprefix="£", secondary_y=True)
    r.plotly_chart(style(fig, 360), width="stretch")

    st.markdown('<div class="section">Seasonality and the working-day effect</div>', unsafe_allow_html=True)
    l, r = st.columns(2)
    nn = nat.reset_index()
    fig = px.scatter(nn, x="WD", y="ITEMS", color=nn.date.dt.year.astype(str), trendline="ols",
                     trendline_scope="overall", hover_data={"date": "|%b %Y"},
                     color_discrete_sequence=PALETTE, title="Items vs GP working days in the month")
    fig.update_layout(xaxis_title="working days (weekdays minus bank holidays)", yaxis_title="items")
    l.plotly_chart(style(fig, 380), width="stretch")
    nn["Items per working day"] = nn.ITEMS / nn.WD
    fig = px.line(nn, x="date", y="Items per working day", markers=True,
                  title="Items per working day — the underlying trend, without calendar noise")
    fig.update_traces(line_color=GREEN, line_width=3)
    r.plotly_chart(style(fig, 380), width="stretch")
    heat = nat.assign(Year=nat.index.year, Month=nat.index.strftime("%b")).pivot_table(
        index="Year", columns="Month", values="ITEMS")[pd.date_range("2024-01-01", periods=12, freq="MS").strftime("%b")]
    fig = px.imshow(heat / 1e6, text_auto=".2f", aspect="auto", color_continuous_scale="Blues",
                    title="Items (millions) by month and year — note the short-February dip")
    st.plotly_chart(style(fig, 300), width="stretch")

# ─────────────────────────────── Regional ───────────────────────────────
with tabs[2]:
    st.markdown('<div class="section">How the 7 NHS regions compare</div>', unsafe_allow_html=True)
    reg = df.groupby(["date", "REGION"])[["ITEMS", "COST"]].sum().reset_index()
    metric = st.radio("Metric", ["Items", "Cost (£)", "Cost per item (£)"], horizontal=True)
    reg["Cost per item (£)"] = reg.COST / reg.ITEMS
    reg = reg.rename(columns={"ITEMS": "Items", "COST": "Cost (£)"})
    fig = px.line(reg, x="date", y=metric, color="REGION", color_discrete_sequence=PALETTE,
                  title=f"Monthly {metric.lower()} by region")
    st.plotly_chart(style(fig, 430), width="stretch")

    l, r = st.columns(2)
    g = pd.DataFrame({"Items growth": reg_growth,
                      "Cost change": (JO[JO.YEAR == 2024].groupby("REGION").COST.sum() /
                                      JO[JO.YEAR == 2021].groupby("REGION").COST.sum() - 1)}).reset_index()
    gl = g.melt(id_vars="REGION", var_name="Measure", value_name="Change")
    fig = px.bar(gl, x="Change", y="REGION", color="Measure", barmode="group", orientation="h",
                 color_discrete_map={"Items growth": NHS_BLUE, "Cost change": RED},
                 text=gl.Change.map(lambda v: f"{v:+.1%}"), title="Change, Jan–Oct 2024 vs 2021")
    fig.update_xaxes(tickformat=".0%")
    l.plotly_chart(style(fig, 420), width="stretch")
    share = JO[JO.YEAR == 2024].groupby("REGION").agg(Items=("ITEMS", "sum"), Cost=("COST", "sum")).reset_index()
    share["Cost per item"] = share.Cost / share.Items
    fig = px.scatter(share, x="Items", y="Cost per item", size="Cost", color="REGION", text="REGION",
                     color_discrete_sequence=PALETTE, size_max=60,
                     title="2024 (Jan–Oct): volume vs cost per item (bubble = total cost)")
    fig.update_traces(textposition="top center")
    fig.update_layout(showlegend=False)
    fig.update_yaxes(tickprefix="£")
    r.plotly_chart(style(fig, 420), width="stretch")

    st.markdown('<div class="section">Regional drug mix</div>', unsafe_allow_html=True)
    top8 = DRUGS_BY_ITEMS[:8]
    mix = (JO[JO.YEAR == 2024].assign(Drug=lambda x: np.where(x.SHORT.isin(top8), x.SHORT, "Other"))
           .groupby(["REGION", "Drug"]).ITEMS.sum().reset_index())
    mix["Share"] = mix.ITEMS / mix.groupby("REGION").ITEMS.transform("sum")
    fig = px.bar(mix, x="Share", y="REGION", color="Drug", orientation="h", color_discrete_sequence=PALETTE,
                 category_orders={"Drug": top8 + ["Other"]}, title="Share of items by drug, 2024 (Jan–Oct)")
    fig.update_xaxes(tickformat=".0%")
    st.plotly_chart(style(fig, 400), width="stretch")
    st.caption("Population sizes differ between regions, so totals reflect both population and prescribing "
               "behaviour. Per-capita rates would need ONS population or GP list-size data.")

# ─────────────────────────────── Drug explorer ───────────────────────────────
with tabs[3]:
    st.markdown('<div class="section">Top drugs by volume vs by cost (Jan 2021 – Oct 2024)</div>',
                unsafe_allow_html=True)
    tot = df.groupby("SHORT")[["ITEMS", "COST"]].sum()
    l, r = st.columns(2)
    t = tot.nlargest(10, "ITEMS").sort_values("ITEMS")
    fig = px.bar(t, x="ITEMS", y=t.index, orientation="h", text=t.ITEMS.map(lambda v: f"{v / 1e6:.1f}m"),
                 color_discrete_sequence=[NHS_BLUE], title="Top 10 by items")
    l.plotly_chart(style(fig, 420).update_layout(yaxis_title="", xaxis_title="items"), width="stretch")
    t = tot.nlargest(10, "COST").sort_values("COST")
    fig = px.bar(t, x="COST", y=t.index, orientation="h", text=t.COST.map(lambda v: gbp(v, 0)),
                 color_discrete_sequence=[RED], title="Top 10 by cost")
    r.plotly_chart(style(fig, 420).update_layout(yaxis_title="", xaxis_title="cost (£)"), width="stretch")

    st.markdown('<div class="section">What drove the change? (Jan–Oct 2024 vs 2021)</div>', unsafe_allow_html=True)
    l, r = st.columns(2)
    for col, measure, colr_up, title in [(l, "COST", RED, "Cost change by drug (£)"),
                                         (r, "ITEMS", NHS_BLUE, "Items change by drug")]:
        ch = (JO[JO.YEAR == 2024].groupby("SHORT")[measure].sum()
              .sub(JO[JO.YEAR == 2021].groupby("SHORT")[measure].sum(), fill_value=0))
        big = ch.reindex(ch.abs().sort_values(ascending=False).index[:8])
        rest = ch.drop(big.index).sum()
        steps = pd.concat([big, pd.Series({"All others": rest})])
        base = JO[JO.YEAR == 2021][measure].sum()
        fig = go.Figure(go.Waterfall(
            x=["2021"] + steps.index.tolist() + ["2024"], measure=["absolute"] + ["relative"] * len(steps) + ["total"],
            y=[base] + steps.tolist() + [0],
            text=[gbp(base, 0) if measure == "COST" else f"{base / 1e6:.1f}m"] +
                 [(gbp(v) if measure == "COST" else f"{v / 1e6:+.2f}m") for v in steps] + [""],
            increasing=dict(marker_color=colr_up if measure == "COST" else GREEN),
            decreasing=dict(marker_color=GREEN if measure == "COST" else RED),
            totals=dict(marker_color=NAVY), connector=dict(line=dict(color="#C8D1DA"))))
        fig.update_layout(title=title, showlegend=False)
        col.plotly_chart(style(fig, 440), width="stretch")

    st.markdown('<div class="section">Explore a drug</div>', unsafe_allow_html=True)
    drug = st.selectbox("Drug", DRUGS_BY_ITEMS, index=0)
    dd = df[df.SHORT == drug]
    dn = dd.groupby("date")[["ITEMS", "COST"]].sum()
    dn["CPI"] = dn.COST / dn.ITEMS
    k = st.columns(4)
    kpi(k[0], f"{dd.ITEMS.sum() / 1e6:,.2f}m", "Items", f"{dd.ITEMS.sum() / df.ITEMS.sum():.1%} of all items")
    kpi(k[1], gbp(dd.COST.sum()), "Cost", f"{dd.COST.sum() / df.COST.sum():.1%} of all cost")
    kpi(k[2], f"£{dn.CPI.iloc[:12].mean():.2f} → £{dn.CPI.iloc[-12:].mean():.2f}", "Cost per item",
        "first 12 vs last 12 months", "amber")
    dl = dd[dd.date.dt.month <= 10].groupby("YEAR").ITEMS.sum()
    kpi(k[3], f"{dl.get(2024, 0) / dl.get(2021, 1) - 1:+.1%}" if dl.get(2021, 0) else "n/a",
        "Volume change", "Jan–Oct 2024 vs 2021", "up")
    l, r = st.columns(2)
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(go.Bar(x=dn.index, y=dn.ITEMS, name="Items", marker_color=LIGHT_BLUE), secondary_y=False)
    fig.add_trace(go.Scatter(x=dn.index, y=dn.CPI, name="Cost per item", line=dict(color=ORANGE, width=3)), secondary_y=True)
    fig.update_yaxes(tickprefix="£", secondary_y=True)
    fig.update_layout(title=f"{drug}: items and cost per item", hovermode="x unified")
    l.plotly_chart(style(fig, 400), width="stretch")
    dr = dd.groupby(["date", "REGION"]).ITEMS.sum().reset_index()
    fig = px.area(dr, x="date", y="ITEMS", color="REGION", color_discrete_sequence=PALETTE,
                  title=f"{drug}: items by region")
    r.plotly_chart(style(fig, 400), width="stretch")

# ─────────────────────────────── Forecasting ───────────────────────────────
with tabs[4]:
    st.markdown('<div class="section">12-month forecast with working-day adjustment</div>', unsafe_allow_html=True)
    a, b, c_ = st.columns(3)
    level = a.selectbox("Series", ["England"] + REGIONS)
    fdrug = b.selectbox("Drug", ["All antidepressants"] + DRUGS_BY_ITEMS[:12])
    measure = c_.radio("Measure", ["Items", "Cost (£)"], horizontal=True)

    @st.cache_data(show_spinner="Fitting forecasting models…")
    def forecast(level, fdrug, measure, horizon=12, holdout=10):
        s = df if level == "England" else df[df.REGION == level]
        s = s if fdrug == "All antidepressants" else s[s.SHORT == fdrug]
        y = s.groupby("date")["ITEMS" if measure == "Items" else "COST"].sum().asfreq("MS")
        w = WD.reindex(pd.date_range(y.index[0], periods=len(y) + horizon, freq="MS"))
        tr, te = y[:-holdout], y[-holdout:]
        wtr, wte = w[:len(tr)], w[len(tr):len(y)]
        res, preds = {}, {}
        preds["Seasonal naive"] = y.shift(12)[-holdout:].values
        try:
            hw = ExponentialSmoothing(tr, trend="add", seasonal="add", seasonal_periods=12).fit()
            preds["Holt-Winters"] = hw.forecast(holdout).values
        except Exception:
            pass
        try:
            preds["SARIMA (no working days)"] = SARIMAX(tr, order=(1, 1, 1), seasonal_order=(0, 1, 1, 12)) \
                .fit(disp=False).forecast(holdout).values
        except Exception:
            pass
        try:
            sx = SARIMAX(tr, exog=wtr, order=(1, 1, 1), seasonal_order=(0, 1, 1, 12)).fit(disp=False)
            preds["SARIMAX + working days"] = sx.forecast(holdout, exog=wte).values
        except Exception:
            pass
        for k_, p in preds.items():
            res[k_] = float(np.mean(np.abs((te.values - p) / te.values)) * 100)
        full = SARIMAX(y, exog=w[:len(y)], order=(1, 1, 1), seasonal_order=(0, 1, 1, 12)).fit(disp=False)
        fc = full.get_forecast(horizon, exog=w[len(y):].values.reshape(-1, 1))
        ci = fc.conf_int(alpha=0.05)
        out = pd.DataFrame({"forecast": fc.predicted_mean.values, "lo": ci.iloc[:, 0].values,
                            "hi": ci.iloc[:, 1].values}, index=w.index[len(y):])
        return y, te, preds, res, out

    y, te, preds, mape, fc = forecast(level, fdrug, measure)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=y.index, y=y, name="Actual", line=dict(color=NAVY, width=2.5)))
    fig.add_trace(go.Scatter(x=list(fc.index) + list(fc.index[::-1]), y=list(fc.hi) + list(fc.lo[::-1]),
                             fill="toself", fillcolor="rgba(0,94,184,.15)", line=dict(width=0), name="95% interval"))
    fig.add_trace(go.Scatter(x=fc.index, y=fc.forecast, name="Forecast (SARIMAX + working days)",
                             line=dict(color=NHS_BLUE, width=3, dash="dash")))
    fig.update_layout(title=f"{level} · {fdrug} · {measure} — 12-month forecast", hovermode="x unified")
    if measure != "Items":
        fig.update_yaxes(tickprefix="£")
    st.plotly_chart(style(fig, 460), width="stretch")

    k = st.columns(4)
    nxt12 = fc.forecast.sum()
    last12 = y[-12:].sum()
    fmt = (lambda v: gbp(v)) if measure != "Items" else (lambda v: f"{v / 1e6:,.2f}m")
    kpi(k[0], fmt(nxt12), "Next 12 months (forecast)", f"{fc.index[0]:%b %Y} – {fc.index[-1]:%b %Y}")
    kpi(k[1], fmt(last12), "Last 12 months (actual)", f"{y.index[-12]:%b %Y} – {y.index[-1]:%b %Y}")
    kpi(k[2], f"{nxt12 / last12 - 1:+.1%}", "Expected change", "", "up" if nxt12 > last12 else "down")
    best = min(mape, key=mape.get)
    kpi(k[3], f"{mape[best]:.1f}%", "Best back-test error (MAPE)", best, "amber")

    st.markdown('<div class="section">Back-test: how accurate are the models? (last 10 months held out)</div>',
                unsafe_allow_html=True)
    l, r = st.columns([1.4, 1])
    fig = go.Figure(go.Scatter(x=te.index, y=te.values, name="Actual", line=dict(color=NAVY, width=3)))
    for (n, p), col in zip(preds.items(), [GREY, ORANGE, PLUM, NHS_BLUE]):
        fig.add_trace(go.Scatter(x=te.index, y=p, name=n, line=dict(color=col, width=2, dash="dot")))
    fig.update_layout(title="Held-out months: actual vs model predictions", hovermode="x unified")
    l.plotly_chart(style(fig, 380), width="stretch")
    mt = pd.DataFrame({"Model": list(mape), "MAPE (%)": [round(v, 2) for v in mape.values()]}).sort_values("MAPE (%)")
    fig = px.bar(mt, x="MAPE (%)", y="Model", orientation="h", text="MAPE (%)", color="Model",
                 color_discrete_map={"Seasonal naive": GREY, "Holt-Winters": ORANGE,
                                     "SARIMA (no working days)": PLUM, "SARIMAX + working days": NHS_BLUE},
                 title="Mean absolute percentage error (lower is better)")
    r.plotly_chart(style(fig, 380).update_layout(showlegend=False, yaxis_title=""), width="stretch")
    st.markdown('<div class="note">Cost forecasts are less certain than volume forecasts: drug prices are set '
                'nationally (Drug Tariff) and can jump with supply shortages or price concessions, which no '
                'model can foresee from past data alone. Use the Budget Planner to test price scenarios.</div>',
                unsafe_allow_html=True)

# ─────────────────────────────── ML & SHAP ───────────────────────────────
with tabs[5]:
    st.markdown('<div class="section">XGBoost next-month model across all region × drug series</div>',
                unsafe_allow_html=True)

    FEATS = ["Items last month", "Items 2 months ago", "Items 3 months ago", "Items same month last year",
             "3-month average", "Working days", "Working days last month", "Month of year", "Time index",
             "Region", "Drug"]

    @st.cache_resource(show_spinner="Training XGBoost and computing SHAP values…")
    def ml_model():
        p = df.sort_values(["REGION", "DRUG", "date"]).copy()
        g = p.groupby(["REGION", "DRUG"]).ITEMS
        p["Items last month"], p["Items 2 months ago"] = g.shift(1), g.shift(2)
        p["Items 3 months ago"], p["Items same month last year"] = g.shift(3), g.shift(12)
        p["3-month average"] = g.transform(lambda s: s.shift(1).rolling(3).mean())
        p["Working days"] = p.date.map(WD)
        p["Working days last month"] = p.date.map(lambda t: WD.get(t - pd.DateOffset(months=1)))
        p["Month of year"] = p.date.dt.month
        p["Time index"] = (p.date.dt.year - 2021) * 12 + p.date.dt.month
        p["Region"] = p.REGION.astype("category").cat.codes
        p["Drug"] = p.DRUG.astype("category").cat.codes
        p = p.dropna(subset=["Items same month last year"])
        cut = pd.Timestamp("2024-01-01")
        tr, te = p[p.date < cut], p[p.date >= cut]
        m = XGBRegressor(n_estimators=400, learning_rate=0.05, max_depth=4, subsample=.9, random_state=42)
        m.fit(tr[FEATS], np.log1p(tr.ITEMS))
        te = te.assign(pred=np.expm1(m.predict(te[FEATS])))
        expl = shap.TreeExplainer(m)
        sample = te.sample(min(1500, len(te)), random_state=42)
        sv = expl.shap_values(sample[FEATS])
        return m, te, sample, sv

    model, te_ml, sample, sv = ml_model()
    natp = te_ml.groupby("date")[["ITEMS", "pred", "Items last month"]].sum()
    mape_ml = np.mean(np.abs(natp.pred / natp.ITEMS - 1)) * 100
    mape_naive = np.mean(np.abs(natp["Items last month"] / natp.ITEMS - 1)) * 100
    k = st.columns(4)
    kpi(k[0], f"{mape_ml:.1f}%", "XGBoost error (national)", "Jan–Oct 2024, next-month", "up")
    kpi(k[1], f"{mape_naive:.1f}%", "Naive error", "'same as last month'", "down")
    kpi(k[2], f"{te_ml.REGION.nunique() * te_ml.DRUG.nunique():,}", "Series modelled", "7 regions × drugs")
    kpi(k[3], f"{len(te_ml):,}", "Test predictions", "2024 region-drug-months")
    l, r = st.columns([1.3, 1])
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=natp.index, y=natp.ITEMS, name="Actual", line=dict(color=NAVY, width=3)))
    fig.add_trace(go.Scatter(x=natp.index, y=natp.pred, name="XGBoost", line=dict(color=NHS_BLUE, width=3, dash="dash")))
    fig.add_trace(go.Scatter(x=natp.index, y=natp["Items last month"], name="Naive (last month)",
                             line=dict(color=GREY, width=2, dash="dot")))
    fig.update_layout(title="National total of region × drug predictions, 2024", hovermode="x unified")
    l.plotly_chart(style(fig, 400), width="stretch")
    imp = pd.Series(np.abs(sv).mean(0), index=FEATS).sort_values()
    fig = px.bar(imp, orientation="h", text_auto=".3f", color=imp.values,
                 color_continuous_scale=[[0, "#B8D4EE"], [1, NHS_BLUE]], title="SHAP feature importance")
    r.plotly_chart(style(fig, 400).update_coloraxes(showscale=False)
                   .update_layout(showlegend=False, yaxis_title="", xaxis_title="mean |SHAP|"), width="stretch")
    rng = np.random.default_rng(1)
    order = imp.index.tolist()
    bees = pd.concat([pd.DataFrame({"SHAP": sv[:, j], "pos": order.index(f) + rng.uniform(-.33, .33, len(sample)),
                                    "Feature value": sample[f].rank(pct=True).values, "Feature": f,
                                    "Region": sample.REGION.values, "Drug": sample.SHORT.values})
                      for j, f in enumerate(FEATS)])
    fig = px.scatter(bees, x="SHAP", y="pos", color="Feature value", hover_data=["Feature", "Region", "Drug"],
                     color_continuous_scale=[[0, "#008BFB"], [.5, "#9B59B6"], [1, "#FF0051"]],
                     title="SHAP summary — each dot is one region-drug-month (red = high feature value)")
    fig.update_traces(marker=dict(size=3.5, opacity=.6))
    fig.update_yaxes(tickvals=list(range(len(order))), ticktext=order, title="")
    fig.add_vline(x=0, line_color=GREY)
    st.plotly_chart(style(fig, 470), width="stretch")
    st.markdown('<div class="note">The recent-history features dominate SHAP because they carry each series\' '
                'size — a London sertraline series is thousands of times larger than a rare drug in one region. '
                'Calendar effects such as working days are small per series but consistent; at national level '
                'they matter much more (see the Forecasting tab, where they cut error from about 4% to 1.4%).'
                '</div>', unsafe_allow_html=True)

# ─────────────────────────────── Budget planner ───────────────────────────────
with tabs[6]:
    st.markdown('<div class="section">💷 Budget scenario planner — next 12 months</div>', unsafe_allow_html=True)
    st.caption("Forecast volume per drug (SARIMAX with working days), multiply by recent cost per item, then "
               "apply your own scenario assumptions.")
    a, b = st.columns([1, 2])
    preg = a.selectbox("Area", ["England"] + REGIONS, key="b_reg")
    vol_adj = a.slider("Extra volume growth vs forecast", -10, 20, 0, 1, format="%d%%")
    pdrugs = b.multiselect("Drugs with a price change", DRUGS_BY_ITEMS[:15], default=["Sertraline"])
    price_adj = b.slider("Price change for those drugs", -50, 100, 0, 5, format="%d%%",
                         help="e.g. +40% to test a supply-shortage price concession, -30% for a price fall")

    @st.cache_data(show_spinner="Forecasting each drug…")
    def drug_forecasts(area):
        s = df if area == "England" else df[df.REGION == area]
        out = []
        for drug_ in DRUGS_BY_ITEMS:
            y_ = s[s.SHORT == drug_].groupby("date").ITEMS.sum().asfreq("MS").fillna(0)
            cpi_ = s[s.SHORT == drug_].groupby("date").COST.sum().asfreq("MS").fillna(0)
            last_cpi = cpi_[-6:].sum() / max(y_[-6:].sum(), 1)
            w_ = WD.reindex(pd.date_range(y_.index[0], periods=len(y_) + 12, freq="MS"))
            if y_[-12:].sum() > 50_000:
                try:
                    f_ = SARIMAX(y_, exog=w_[:len(y_)], order=(1, 1, 1), seasonal_order=(0, 1, 1, 12)) \
                        .fit(disp=False).forecast(12, exog=w_[len(y_):].values.reshape(-1, 1)).clip(lower=0).sum()
                except Exception:
                    f_ = y_[-12:].sum()
            else:
                f_ = y_[-12:].sum()
            out.append({"Drug": drug_, "Last 12m items": y_[-12:].sum(), "Last 12m cost": cpi_[-12:].sum(),
                        "Forecast items": f_, "Cost per item": last_cpi})
        return pd.DataFrame(out)

    bf = drug_forecasts(preg)
    bf["Scenario items"] = bf["Forecast items"] * (1 + vol_adj / 100)
    bf["Scenario cost per item"] = bf["Cost per item"] * np.where(bf.Drug.isin(pdrugs), 1 + price_adj / 100, 1)
    bf["Scenario cost"] = bf["Scenario items"] * bf["Scenario cost per item"]
    bf["Baseline cost"] = bf["Forecast items"] * bf["Cost per item"]
    k = st.columns(4)
    kpi(k[0], gbp(bf["Last 12m cost"].sum()), "Last 12 months spend", f"{preg}")
    kpi(k[1], gbp(bf["Baseline cost"].sum()), "Forecast spend (baseline)", "next 12 months")
    kpi(k[2], gbp(bf["Scenario cost"].sum()), "Scenario spend", f"volume {vol_adj:+d}% · price {price_adj:+d}%",
        "amber")
    delta = bf["Scenario cost"].sum() - bf["Last 12m cost"].sum()
    kpi(k[3], ("+" if delta >= 0 else "−") + gbp(abs(delta)), "Change vs last 12 months", "",
        "down" if delta > 0 else "up")
    top = bf.nlargest(12, "Scenario cost").sort_values("Scenario cost")
    fig = go.Figure()
    fig.add_trace(go.Bar(y=top.Drug, x=top["Last 12m cost"], name="Last 12 months", orientation="h",
                         marker_color="#B8D4EE"))
    fig.add_trace(go.Bar(y=top.Drug, x=top["Scenario cost"], name="Scenario, next 12 months", orientation="h",
                         marker_color=NHS_BLUE))
    fig.update_layout(barmode="group", title="Spend by drug: last 12 months vs scenario")
    fig.update_xaxes(tickprefix="£")
    st.plotly_chart(style(fig, 480), width="stretch")
    st.markdown('<div class="warn">This is a financial planning illustration built on public, aggregated data. '
                'It is not clinical guidance: prescribing decisions are made by clinicians with patients, '
                'following NICE guidance.</div>', unsafe_allow_html=True)

# ─────────────────────────────── Anomalies ───────────────────────────────
with tabs[7]:
    st.markdown('<div class="section">🚨 Unusual months — anomaly detection</div>', unsafe_allow_html=True)
    st.caption("Each month is compared with the median of the surrounding five months; months that deviate far "
               "more than usual (robust z-score) are flagged as anomalies.")
    a, b, c_ = st.columns(3)
    an_level = a.selectbox("Area", ["England"] + REGIONS, key="an_reg")
    an_drug = b.selectbox("Drug", ["All antidepressants"] + DRUGS_BY_ITEMS[:15], key="an_drug")
    an_metric = c_.radio("Metric", ["Cost per item", "Items per working day"], horizontal=True)
    zthr = st.slider("Sensitivity (robust z-score threshold)", 2.0, 5.0, 3.0, 0.5)
    s = df if an_level == "England" else df[df.REGION == an_level]
    s = s if an_drug == "All antidepressants" else s[s.SHORT == an_drug]
    ss = s.groupby("date")[["ITEMS", "COST"]].sum().asfreq("MS")
    series = ss.COST / ss.ITEMS if an_metric == "Cost per item" else ss.ITEMS / WD.reindex(ss.index)
    z, base = anomaly_z(series)
    flag = z.abs() > zthr
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=series.index, y=series, name=an_metric, line=dict(color=NAVY, width=2.5)))
    fig.add_trace(go.Scatter(x=series.index, y=base, name="Expected (rolling median)",
                             line=dict(color=LIGHT_BLUE, width=2, dash="dash")))
    fig.add_trace(go.Scatter(x=series.index[flag], y=series[flag], mode="markers", name="Anomaly",
                             marker=dict(color=RED, size=14, symbol="circle-open", line=dict(width=3))))
    fig.update_layout(title=f"{an_level} · {an_drug} · {an_metric}", hovermode="x unified")
    if an_metric == "Cost per item":
        fig.update_yaxes(tickprefix="£")
    st.plotly_chart(style(fig, 430), width="stretch")
    st.markdown(f"**{int(flag.sum())} anomalous month(s)** at |z| > {zthr}.")

    st.markdown('<div class="section">Biggest cost-per-item spikes across all regions and drugs</div>',
                unsafe_allow_html=True)

    @st.cache_data(show_spinner=False)
    def all_spikes():
        rows = []
        for (rg, dg), grp in df[df.SHORT.isin(DRUGS_BY_ITEMS[:15])].groupby(["REGION", "SHORT"]):
            gg = grp.groupby("date")[["COST", "ITEMS"]].sum()
            cp = (gg.COST / gg.ITEMS).asfreq("MS")
            if cp.isna().any() or len(cp) < 25:
                continue
            zz, _ = anomaly_z(cp)
            for t_, v in zz[zz.abs() > 4].items():
                rows.append({"Month": t_.strftime("%b %Y"), "Region": rg, "Drug": dg,
                             "Cost per item": round(cp[t_], 2), "Typical": round(cp.median(), 2),
                             "z-score": round(v, 1)})
        return pd.DataFrame(rows).sort_values("z-score", key=np.abs, ascending=False)

    sp = all_spikes()
    l, r = st.columns([1.3, 1])
    l.dataframe(sp.head(25), width="stretch", hide_index=True)
    if len(sp):
        cnt = sp.groupby("Month").size().reset_index(name="Flags")
        cnt["d"] = pd.to_datetime(cnt.Month, format="%b %Y")
        fig = px.bar(cnt.sort_values("d"), x="Month", y="Flags", color_discrete_sequence=[RED],
                     title="Flags per month — clusters point to national price events")
        r.plotly_chart(style(fig, 380), width="stretch")
    st.markdown('<div class="note">When the same drug spikes in all seven regions in the same month, the cause is '
                'national — typically a supply problem and a temporary price concession — rather than a local '
                'prescribing issue. That distinction tells a medicines-optimisation team where to look.</div>',
                unsafe_allow_html=True)

# ─────────────────────────────── Data & methods ───────────────────────────────
with tabs[8]:
    st.markdown('<div class="section">Data</div>', unsafe_allow_html=True)
    st.markdown(f"""
- **Source:** NHS Business Services Authority (NHSBSA) — *Prescription Cost Analysis (PCA)* monthly open data,
  antidepressant drugs (BNF section 4.3), aggregated by NHS region, as prepared for the NHS England *Digdata*
  programme. Contains public sector information licensed under the Open Government Licence v3.0.
- **Coverage:** {MONTHS} months (Jan 2021 – Oct 2024), 7 NHS regions, {df['DRUG'].nunique()} chemical substances,
  {len(df):,} rows. **ITEMS** = number of prescription items dispensed; **COST** = net ingredient cost (£).
- **Like-for-like comparisons:** 2024 ends in October, so year-on-year comparisons use January–October.
""")
    st.markdown('<div class="section">Methods</div>', unsafe_allow_html=True)
    st.markdown("""
- **Working days:** weekdays minus England bank holidays per month (`holidays` package) — the main driver of
  month-to-month variation in dispensing volume.
- **Forecasting:** seasonal naive, Holt-Winters (additive trend + seasonality) and SARIMAX(1,1,1)(0,1,1)₁₂ with
  working days as an external regressor; evaluated on the last 10 months held out (MAPE).
- **Machine learning:** one XGBoost model across all region × drug series with lag, rolling-mean, calendar and
  working-day features (log target), trained on 2022–2023 and tested on Jan–Oct 2024; explained with SHAP.
- **Anomalies:** deviation from a centred 5-month rolling median, scaled by the median absolute deviation
  (robust z-score).
- **Budget planner:** per-drug SARIMAX volume forecast × recent 6-month cost per item, with user scenario
  adjustments.
""")
    st.markdown('<div class="section">Limitations</div>', unsafe_allow_html=True)
    st.markdown("""
- Items are not patients: one patient can receive several items, and pack sizes vary.
- Regional totals are not population-adjusted.
- Cost per item depends on national prices (Drug Tariff, price concessions), not only on local prescribing.
""")
    st.download_button("⬇️ Download the dataset (CSV)", df.drop(columns=["date"]).to_csv(index=False).encode(),
                       "nhs_antidepressant_prescribing.csv", "text/csv")

st.markdown("---")
st.caption("Built with Streamlit · Anuja Gaikwad · MSc Data Science, Coventry University · "
           "Data: NHSBSA Prescription Cost Analysis (Open Government Licence v3.0)")
