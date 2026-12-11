'''
from datetime import date
from pathlib import Path
import pandas as pd
import streamlit as st
from src.predict import load_model, predict_startup

ROOT = Path(__file__).parent
st.set_page_config(page_title="AI Startup Co-Pilot", page_icon="🚀", layout="wide")

@st.cache_resource
def model():
    return load_model()

@st.cache_data
def data():
    path = ROOT.parent / "data" / "big_startup_secsees_dataset.csv"
    try:
        df = pd.read_csv(path)
    except UnicodeDecodeError:
        df = pd.read_csv(path, encoding="latin-1")
    df["funding_total_usd"] = pd.to_numeric(df["funding_total_usd"], errors="coerce")
    return df

def home():
    st.title("🚀 AI Startup Co-Pilot & Failure Predictor")
    st.write("Estimate whether a startup looks **operating, acquired, IPO or closed**, "
             "based on its market, location and funding history.")
    a, b, c = st.columns(3)
    a.metric("Companies", f"{len(data()):,}")
    b.metric("Test macro-F1", "0.50", "baseline 0.22", delta_color="off")
    c.metric("Macro ROC-AUC", "0.85")
    st.info("Open **Predict** in the sidebar to try your own startup.")

def eda():
    st.title("📊 Data explorer")
    df = data()
    st.subheader("Startups by status")
    st.bar_chart(df["status"].value_counts())
    st.subheader("Top 10 countries")
    st.bar_chart(df["country_code"].value_counts().head(10), horizontal=True)
    st.subheader("Top 10 categories")
    st.bar_chart(df["category_list"].dropna().str.split("|").explode().value_counts().head(10), horizontal=True)
    st.subheader("Median total funding (USD) by status")
    st.bar_chart(df.groupby("status")["funding_total_usd"].median())
    st.subheader("Sample rows")
    st.dataframe(df.head(50))

def results():
    st.title("🏆 Model results")
    st.write("Tuned **LightGBM** with softened class weights, tested on 13,100 unseen companies.")
    st.subheader("Model comparison (3-fold CV, macro-F1)")
    st.bar_chart(pd.Series({"Dummy": .222, "Logistic Regression": .375, "HistGradBoosting": .429,
                            "Random Forest": .486, "LightGBM": .489}), horizontal=True)
    st.subheader("Per class (test set)")
    st.table(pd.DataFrame({"precision": [.374, .364, .300, .889], "recall": [.515, .330, .405, .854],
                           "f1": [.434, .346, .345, .872]}, index=["acquired", "closed", "ipo", "operating"]))

def predict():
    st.title("🔮 Predict")
    with st.form("f"):
        a, b = st.columns(2)
        cats = a.text_input("Categories (separate with |)", "Software|Mobile")
        money = a.number_input("Total funding (USD, 0 = unknown)", 0, value=2_500_000, step=100_000)
        rounds = a.number_input("Funding rounds", 1, 20, 2)
        country = a.text_input("Country code (3 letters)", "USA")
        state = a.text_input("State code", "CA")
        region = b.text_input("Region", "SF Bay Area")
        city = b.text_input("City", "San Francisco")
        lo = date(1950, 1, 1)
        founded = b.date_input("Founded", date(2012, 3, 1), min_value=lo)
        first = b.date_input("First funding", date(2013, 1, 15), min_value=lo)
        last = b.date_input("Last funding", date(2014, 6, 30), min_value=lo)
        go = st.form_submit_button("Predict status", type="primary")
    if not go:
        return
    if not founded <= first <= last:
        st.error("Dates must be in order: founded, first funding, last funding.")
        return
    x = dict(category_list=cats or None, funding_total_usd=money or None, funding_rounds=rounds,
             country_code=country or None, state_code=state or None, region=region or None,
             city=city or None, founded_at=str(founded), first_funding_at=str(first),
             last_funding_at=str(last))
    p = predict_startup(model(), **x)
    top = max(p, key=p.get)
    st.success(f"Most likely status: **{top}**")
    for col, (name, v) in zip(st.columns(len(p)), p.items()):
        col.metric(name, f"{v:.0%}")
    st.bar_chart(pd.Series(p))
    st.subheader("🧭 Co-Pilot: what if?")
    scenarios = {"Current": {}, "One more round": {"funding_rounds": rounds + 1}}
    if money:
        scenarios["Double the funding"] = {"funding_total_usd": money * 2}
    st.dataframe(pd.DataFrame({k: predict_startup(model(), **{**x, **v}) for k, v in scenarios.items()}).T
                 .style.format("{:.1%}"))
    st.caption("Risk indicators from ~2015 Crunchbase data. Not calibrated probabilities, "
               "not cause and effect, and not investment advice.")

st.navigation([st.Page(home, title="Home", icon="🏠"), st.Page(eda, title="EDA", icon="📊"),
               st.Page(results, title="Results", icon="🏆"), st.Page(predict, title="Predict", icon="🔮")]).run()

'''
from datetime import date
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.predict import load_model, predict_startup

ROOT = Path(__file__).parent
st.set_page_config(page_title="AI Startup Co-Pilot", page_icon="🚀", layout="wide")

STATUS_COLORS = {
    "operating": "#22c55e",
    "acquired": "#3b82f6",
    "ipo": "#a855f7",
    "closed": "#ef4444",
}
STATUS_ORDER = ["operating", "acquired", "ipo", "closed"]
STATUS_EMOJI = {"operating": "🟢", "acquired": "🔵", "ipo": "🟣", "closed": "🔴"}

FUNDING_OPTIONS = {
    "Unknown": None, "$50K": 50_000, "$250K": 250_000, "$500K": 500_000, "$1M": 1_000_000,
    "$2.5M": 2_500_000, "$5M": 5_000_000, "$10M": 10_000_000, "$25M": 25_000_000,
    "$50M": 50_000_000, "$100M": 100_000_000, "$500M+": 500_000_000,
}

# --------------------------------------------------------------------------- #
# Styling
# --------------------------------------------------------------------------- #
st.markdown(
    """
<style>
.stApp {background: linear-gradient(180deg, #f5f3ff 0%, #fdf2f8 55%, #f0f9ff 100%); color: #1e1b4b;}
header[data-testid="stHeader"] {background: transparent;}
section[data-testid="stSidebar"] {background: #ffffffcc; backdrop-filter: blur(6px);}
.stApp h1, .stApp h2, .stApp h3, .stApp h4, .stApp p, .stApp label, .stApp li,
.stApp span, .stApp div[data-testid="stMarkdownContainer"] {color: #1e1b4b;}
.hero h1, .hero p, .hero span, .hero b {color: #ffffff !important;}
.result-box .label, .result-box .value {color: #ffffff !important;}
.stButton > button[kind="primary"] {color: #ffffff !important;}
.block-container {padding-top: 2rem; padding-bottom: 3rem; max-width: 1250px;}
.hero {
    background: linear-gradient(135deg, #4f46e5 0%, #7c3aed 50%, #db2777 100%);
    padding: 2.2rem 2.5rem; border-radius: 20px; color: white; margin-bottom: 1.5rem;
    box-shadow: 0 10px 30px rgba(79, 70, 229, .25);
}
.hero h1 {margin: 0; font-size: 2.3rem; color: white;}
.hero p {margin: .6rem 0 0 0; font-size: 1.05rem; opacity: .92;}
.card {
    background: #ffffff; border: 1px solid #e9e5ff; box-shadow: 0 4px 14px rgba(99,102,241,.08);
    border-radius: 16px; padding: 1.1rem 1.3rem; height: 100%;
}
.card h4 {margin: 0 0 .3rem 0; font-size: .85rem; opacity: .7; font-weight: 500;
          text-transform: uppercase; letter-spacing: .04em;}
.card .big {font-size: 2rem; font-weight: 700; line-height: 1.1;}
.card .sub {font-size: .8rem; opacity: .65; margin-top: .25rem;}
.result-box {
    border-radius: 18px; padding: 1.6rem 2rem; color: white; margin: 1rem 0 1.2rem 0;
    box-shadow: 0 8px 24px rgba(0,0,0,.18);
}
.result-box .label {font-size: .85rem; opacity: .85; text-transform: uppercase; letter-spacing: .06em;}
.result-box .value {font-size: 2.2rem; font-weight: 800;}
div[data-testid="stMetric"] {
    background: #ffffff; border: 1px solid #e9e5ff; box-shadow: 0 4px 14px rgba(99,102,241,.08);
    padding: .8rem 1rem; border-radius: 14px;
}
.stButton > button[kind="primary"] {
    background: linear-gradient(135deg, #4f46e5, #db2777); border: 0; border-radius: 12px;
    padding: .7rem 1.5rem; font-weight: 600; font-size: 1.05rem;
}
section[data-testid="stSidebar"] {border-right: 1px solid rgba(127,127,127,.18);}
</style>
""",
    unsafe_allow_html=True,
)


def hero(title: str, text: str):
    st.markdown(f'<div class="hero"><h1>{title}</h1><p>{text}</p></div>', unsafe_allow_html=True)


def card(title: str, big: str, sub: str = ""):
    st.markdown(
        f'<div class="card"><h4>{title}</h4><div class="big">{big}</div><div class="sub">{sub}</div></div>',
        unsafe_allow_html=True,
    )


def style(fig, height=380):
    fig.update_layout(
        height=height, margin=dict(l=10, r=10, t=40, b=10),
        paper_bgcolor="rgba(255,255,255,.85)", plot_bgcolor="rgba(255,255,255,0)", font=dict(color="#1e1b4b"),
        legend=dict(orientation="h", y=-0.15),
    )
    fig.update_xaxes(gridcolor="rgba(99,102,241,.10)")
    fig.update_yaxes(gridcolor="rgba(99,102,241,.10)")
    return fig


# --------------------------------------------------------------------------- #
# Data / model
# --------------------------------------------------------------------------- #
@st.cache_resource
def model():
    return load_model()


@st.cache_data
def data():
    path = ROOT.parent / "data" / "big_startup_secsees_dataset.csv"
    try:
        df = pd.read_csv(path)
    except UnicodeDecodeError:
        df = pd.read_csv(path, encoding="latin-1")
    df["funding_total_usd"] = pd.to_numeric(df["funding_total_usd"], errors="coerce")
    df["founded_year"] = pd.to_datetime(df["founded_at"], errors="coerce").dt.year
    return df


@st.cache_data
def options():
    """Every dropdown in the Predict page is built from the real dataset."""
    df = data()
    cats = (df["category_list"].dropna().str.split("|").explode().str.strip()
            .value_counts().head(200).index.tolist())
    countries = df["country_code"].dropna().value_counts().head(40).index.tolist()
    return cats, countries


def sub_options(df, col, **filters):
    d = df
    for k, v in filters.items():
        if v:
            d = d[d[k] == v]
    return d[col].dropna().value_counts().head(60).index.tolist()


# --------------------------------------------------------------------------- #
# Pages
# --------------------------------------------------------------------------- #
def home():
    df = data()
    hero("🚀 AI Startup Co-Pilot & Failure Predictor",
         "Estimate whether a startup looks <b>operating, acquired, IPO or closed</b> "
         "based on its market, location and funding history.")
    a, b, c, d = st.columns(4)
    with a:
        card("Companies", f"{len(df):,}", "in the training dataset")
    with b:
        card("Test macro-F1", "0.50", "baseline 0.22")
    with c:
        card("Macro ROC-AUC", "0.85", "on 13,100 unseen companies")
    with d:
        card("Countries", f"{df['country_code'].nunique()}", "covered by the data")

    st.write("")
    left, right = st.columns([1, 1])
    with left:
        counts = df["status"].value_counts().reindex(STATUS_ORDER).dropna()
        fig = px.pie(values=counts.values, names=counts.index, hole=.6,
                     color=counts.index, color_discrete_map=STATUS_COLORS,
                     title="Startup outcomes in the data")
        fig.update_traces(textinfo="percent+label")
        st.plotly_chart(style(fig, 360), use_container_width=True)
    with right:
        st.subheader("How it works")
        st.markdown(
            "1. **Pick** your startup's market, location and funding from the dropdowns.\n"
            "2. The tuned **LightGBM** model scores the four possible outcomes.\n"
            "3. The **Co-Pilot** shows how the scores change in what-if scenarios.\n\n"
            "Use the **Predict** page in the sidebar to try it."
        )
        st.info("Risk indicators from ~2015 Crunchbase data, not investment advice.")


def eda():
    df = data()
    hero("📈 Startup Insights", "Understand the startups the model learned from.")

    # --- Row 1: status + countries
    c1, c2 = st.columns(2)
    with c1:
        counts = df["status"].value_counts().reindex(STATUS_ORDER).dropna().reset_index()
        counts.columns = ["status", "count"]
        fig = px.bar(counts, x="status", y="count", color="status", text_auto=",",
                     color_discrete_map=STATUS_COLORS, title="Startups by status")
        fig.update_layout(showlegend=False)
        st.plotly_chart(style(fig), use_container_width=True)
    with c2:
        top = df["country_code"].value_counts().head(10).sort_values().reset_index()
        top.columns = ["country", "count"]
        fig = px.bar(top, x="count", y="country", orientation="h", text_auto=",",
                     title="Top 10 countries", color="count", color_continuous_scale="Purples")
        fig.update_coloraxes(showscale=False)
        st.plotly_chart(style(fig), use_container_width=True)

    # --- Row 2: categories + median funding
    c1, c2 = st.columns(2)
    with c1:
        cats = (df["category_list"].dropna().str.split("|").explode().value_counts()
                .head(10).sort_values().reset_index())
        cats.columns = ["category", "count"]
        fig = px.bar(cats, x="count", y="category", orientation="h", text_auto=",",
                     title="Top 10 categories", color="count", color_continuous_scale="Blues")
        fig.update_coloraxes(showscale=False)
        st.plotly_chart(style(fig), use_container_width=True)
    with c2:
        med = df.groupby("status")["funding_total_usd"].median().reindex(STATUS_ORDER).dropna().reset_index()
        fig = px.bar(med, x="status", y="funding_total_usd", color="status", text_auto=".3s",
                     color_discrete_map=STATUS_COLORS, title="Median total funding (USD) by status")
        fig.update_layout(showlegend=False, yaxis_title="USD")
        st.plotly_chart(style(fig), use_container_width=True)

    # --- Row 3: funding distribution + rounds vs closure
    c1, c2 = st.columns(2)
    with c1:
        f = df[df["funding_total_usd"] > 0]
        fig = px.box(f, x="status", y="funding_total_usd", color="status", log_y=True,
                     category_orders={"status": STATUS_ORDER}, color_discrete_map=STATUS_COLORS,
                     title="Funding distribution by status (log scale)")
        fig.update_layout(showlegend=False, yaxis_title="USD (log)")
        st.plotly_chart(style(fig), use_container_width=True)
    with c2:
        r = df.assign(rounds=df["funding_rounds"].clip(upper=10))
        share = (r.groupby("rounds")["status"].value_counts(normalize=True)
                 .rename("share").reset_index())
        fig = px.bar(share, x="rounds", y="share", color="status", barmode="stack",
                     category_orders={"status": STATUS_ORDER}, color_discrete_map=STATUS_COLORS,
                     title="Outcome mix by number of funding rounds (10 = 10+)")
        fig.update_yaxes(tickformat=".0%")
        st.plotly_chart(style(fig), use_container_width=True)

    # --- Row 4: founding year trend + outcome by country
    c1, c2 = st.columns(2)
    with c1:
        y = df[df["founded_year"].between(1990, 2014)]
        t = y.groupby(["founded_year", "status"]).size().rename("count").reset_index()
        fig = px.area(t, x="founded_year", y="count", color="status",
                      category_orders={"status": STATUS_ORDER}, color_discrete_map=STATUS_COLORS,
                      title="Startups founded per year (1990-2014)")
        st.plotly_chart(style(fig), use_container_width=True)
    with c2:
        top8 = df["country_code"].value_counts().head(8).index
        s = (df[df["country_code"].isin(top8)].groupby("country_code")["status"]
             .value_counts(normalize=True).rename("share").reset_index())
        fig = px.bar(s, x="country_code", y="share", color="status", barmode="stack",
                     category_orders={"status": STATUS_ORDER}, color_discrete_map=STATUS_COLORS,
                     title="Outcome mix in the top 8 countries")
        fig.update_yaxes(tickformat=".0%")
        st.plotly_chart(style(fig), use_container_width=True)

    # --- Row 5: time to first funding + data quality
    c1, c2 = st.columns(2)
    with c1:
        d = df.copy()
        d["years_to_first"] = (pd.to_datetime(d["first_funding_at"], errors="coerce")
                               - pd.to_datetime(d["founded_at"], errors="coerce")).dt.days / 365
        d = d[d["years_to_first"].between(0, 10)]
        fig = px.histogram(d, x="years_to_first", color="status", nbins=40, barmode="overlay",
                           opacity=.65, category_orders={"status": STATUS_ORDER},
                           color_discrete_map=STATUS_COLORS,
                           title="Years from founding to first funding")
        st.plotly_chart(style(fig), use_container_width=True)
    with c2:
        miss = (df[["category_list", "funding_total_usd", "country_code", "state_code",
                    "region", "city", "founded_at"]].isna().mean().sort_values().reset_index())
        miss.columns = ["column", "missing"]
        fig = px.bar(miss, x="missing", y="column", orientation="h", text_auto=".0%",
                     title="Missing values by column", color="missing",
                     color_continuous_scale="Reds")
        fig.update_xaxes(tickformat=".0%")
        fig.update_coloraxes(showscale=False)
        st.plotly_chart(style(fig), use_container_width=True)


def results():
    hero("🏆 Model results",
         "Tuned <b>LightGBM</b> with softened class weights, tested on 13,100 unseen companies.")

    a, b, c = st.columns(3)
    with a:
        card("Macro-F1", "0.50", "baseline (dummy) 0.22")
    with b:
        card("Macro ROC-AUC", "0.85", "one-vs-rest")
    with c:
        card("Best class", "operating", "F1 = 0.87")
    st.write("")

    c1, c2 = st.columns(2)
    with c1:
        comp = pd.Series({"Dummy": .222, "Logistic Regression": .375, "HistGradBoosting": .429,
                          "Random Forest": .486, "LightGBM": .489}).sort_values().reset_index()
        comp.columns = ["model", "macro_f1"]
        fig = px.bar(comp, x="macro_f1", y="model", orientation="h", text_auto=".3f",
                     color="macro_f1", color_continuous_scale="Viridis",
                     title="Model comparison (3-fold CV, macro-F1)")
        fig.update_coloraxes(showscale=False)
        st.plotly_chart(style(fig), use_container_width=True)
    with c2:
        per = pd.DataFrame({"precision": [.374, .364, .300, .889],
                            "recall": [.515, .330, .405, .854],
                            "f1": [.434, .346, .345, .872]},
                           index=["acquired", "closed", "ipo", "operating"])
        fig = px.imshow(per, text_auto=".2f", color_continuous_scale="Purples", aspect="auto",
                        title="Per-class metrics (test set)")
        st.plotly_chart(style(fig), use_container_width=True)

    per_long = per.reset_index().melt(id_vars="index", var_name="metric", value_name="score")
    fig = px.bar(per_long, x="index", y="score", color="metric", barmode="group",
                 text_auto=".2f", title="Precision / recall / F1 per class",
                 color_discrete_sequence=["#6366f1", "#ec4899", "#14b8a6"])
    fig.update_layout(xaxis_title="")
    st.plotly_chart(style(fig), use_container_width=True)
    st.caption("Minority classes (closed, IPO) are much harder than operating — "
               "treat the scores as risk indicators, not certainties.")


def predict():
    hero("🔮 Predict", "Choose your startup's details from the lists and press <b>Predict status</b>.")
    df = data()
    cats_all, countries = options()

    st.subheader("1. Market")
    default_cats = [c for c in ["Software", "Mobile"] if c in cats_all]
    cats = st.multiselect("Categories (up to 5)", cats_all, default=default_cats, max_selections=5)

    st.subheader("2. Location")
    l1, l2, l3, l4 = st.columns(4)
    country = l1.selectbox("Country", countries, index=countries.index("USA") if "USA" in countries else 0)
    states = sub_options(df, "state_code", country_code=country)
    state = l2.selectbox("State", states if states else ["Unknown"],
                         index=states.index("CA") if "CA" in states else 0)
    state_f = None if state == "Unknown" else state
    regions = sub_options(df, "region", country_code=country, state_code=state_f)
    region = l3.selectbox("Region", regions if regions else ["Unknown"],
                          index=regions.index("SF Bay Area") if "SF Bay Area" in regions else 0)
    region_f = None if region == "Unknown" else region
    cities = sub_options(df, "city", country_code=country, state_code=state_f, region=region_f)
    city = l4.selectbox("City", cities if cities else ["Unknown"],
                        index=cities.index("San Francisco") if "San Francisco" in cities else 0)

    st.subheader("3. Funding")
    f1, f2 = st.columns(2)
    with f1:
        funding_label = st.select_slider("Total funding raised", options=list(FUNDING_OPTIONS),
                                         value="$2.5M")
    with f2:
        rounds = st.slider("Funding rounds", 1, 15, 2)
    money = FUNDING_OPTIONS[funding_label]

    st.subheader("4. Timeline")
    t1, t2, t3 = st.columns(3)
    founded_year = t1.selectbox("Founded in", list(range(2014, 1989, -1)), index=2)
    gap1 = t2.selectbox("First funding after (years)", list(range(0, 11)), index=1)
    gap2 = t3.selectbox("Last funding after first (years)", list(range(0, 11)), index=1)
    founded = date(founded_year, 6, 1)
    first = date(founded_year + gap1, 6, 1)
    last = date(founded_year + gap1 + gap2, 6, 1)
    st.caption(f"📅 Founded {founded:%b %Y} → first funding {first:%b %Y} → last funding {last:%b %Y}")

    if not st.button("🔮 Predict status", type="primary", use_container_width=True):
        return
    if not cats:
        st.warning("Pick at least one category.")
        return

    x = dict(category_list="|".join(cats), funding_total_usd=money, funding_rounds=rounds,
             country_code=country, state_code=state_f, region=region_f,
             city=None if city == "Unknown" else city,
             founded_at=str(founded), first_funding_at=str(first), last_funding_at=str(last))
    p = predict_startup(model(), **x)
    top = max(p, key=p.get)
    color = STATUS_COLORS.get(top, "#6366f1")

    st.markdown(
        f'<div class="result-box" style="background:linear-gradient(135deg,{color},{color}cc);">'
        f'<div class="label">Most likely status</div>'
        f'<div class="value">{STATUS_EMOJI.get(top, "")} {top.title()} · {p[top]:.0%}</div></div>',
        unsafe_allow_html=True,
    )

    cols = st.columns(len(p))
    for col, (name, v) in zip(cols, p.items()):
        col.metric(f"{STATUS_EMOJI.get(name, '')} {name}", f"{v:.0%}")

    c1, c2 = st.columns(2)
    ps = pd.Series(p).reindex([s for s in STATUS_ORDER if s in p])
    with c1:
        fig = px.pie(values=ps.values, names=ps.index, hole=.55, color=ps.index,
                     color_discrete_map=STATUS_COLORS, title="Probability split")
        fig.update_traces(textinfo="percent+label")
        st.plotly_chart(style(fig, 340), use_container_width=True)
    with c2:
        fig = px.bar(x=ps.values, y=ps.index, orientation="h", color=ps.index,
                     color_discrete_map=STATUS_COLORS, text=[f"{v:.1%}" for v in ps.values],
                     title="Probability by status")
        fig.update_layout(showlegend=False, xaxis_title="", yaxis_title="")
        fig.update_xaxes(tickformat=".0%")
        st.plotly_chart(style(fig, 340), use_container_width=True)

    # --- Co-Pilot what-if
    st.subheader("🧭 Co-Pilot: what if?")
    scenarios = {"Current": {}, "+1 round": {"funding_rounds": rounds + 1},
                 "+3 rounds": {"funding_rounds": rounds + 3}}
    if money:
        scenarios["Double the funding"] = {"funding_total_usd": money * 2}
        scenarios["10x the funding"] = {"funding_total_usd": money * 10}
    table = pd.DataFrame({k: predict_startup(model(), **{**x, **v}) for k, v in scenarios.items()}).T
    table = table[[s for s in STATUS_ORDER if s in table.columns]]

    long = table.reset_index().melt(id_vars="index", var_name="status", value_name="prob")
    fig = px.bar(long, x="index", y="prob", color="status", barmode="group",
                 category_orders={"status": STATUS_ORDER}, color_discrete_map=STATUS_COLORS,
                 text_auto=".0%", title="How the probabilities move in each scenario")
    fig.update_layout(xaxis_title="")
    fig.update_yaxes(tickformat=".0%")
    st.plotly_chart(style(fig, 400), use_container_width=True)
    st.dataframe(table.style.format("{:.1%}").background_gradient(cmap="Purples", axis=None),
                 use_container_width=True)

    st.caption("Risk indicators from ~2015 Crunchbase data. Not calibrated probabilities, "
               "not cause and effect, and not investment advice.")


st.navigation([
    st.Page(home, title="Home", icon="🏠"),
    st.Page(eda, title="Insights", icon="📈"),
    st.Page(results, title="Results", icon="🏆"),
    st.Page(predict, title="Predict", icon="🔮"),
]).run()