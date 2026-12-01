
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from scipy.stats import binom, poisson, norm

st.set_page_config(
    page_title="India Smart Agriculture Risk Analysis",
    page_icon="🌾",
    layout="wide"
)

st.title("🌾 India Smart Agriculture Risk Analysis")
st.caption("Agricultural production analysis using probability and statistics | FAOSTAT")

# Load real dataset
@st.cache_data
def load_data():
    df = pd.read_csv(
        "data/india_dataset.csv",
        sep=None,
        engine="python",
        encoding="utf-8-sig"
    )

    df.columns = df.columns.str.strip()
    df["Year"] = pd.to_numeric(df["Year"], errors="coerce")
    df["Value"] = pd.to_numeric(df["Value"], errors="coerce")
    df = df.dropna(subset=["Year", "Value", "Item", "Element"])
    df["Year"] = df["Year"].astype(int)

    return df

try:
    raw = load_data()
except Exception as e:
    st.error(f"Dataset loading error: {e}")
    st.stop()

# Sidebar filters
st.sidebar.header("🌱 Analysis Filters")

crops = sorted(raw["Item"].dropna().unique())

selected_crop = st.sidebar.selectbox(
    "Select Crop",
    crops
)

crop_data = raw[raw["Item"] == selected_crop].copy()

available_years = sorted(crop_data["Year"].unique())

if not available_years:
    st.error("No year records available.")
    st.stop()

start_year, end_year = st.sidebar.select_slider(
    "Select Year Range",
    options=available_years,
    value=(available_years[0], available_years[-1])
)

crop_data = crop_data[
    crop_data["Year"].between(start_year, end_year)
]

# Convert long dataset to analysis table
data = crop_data.pivot_table(
    index="Year",
    columns="Element",
    values="Value",
    aggfunc="mean"
).reset_index()

data.columns.name = None

# Identify FAOSTAT elements
def find_column(keyword):
    matches = [
        c for c in data.columns
        if keyword.lower() in c.lower()
    ]
    return matches[0] if matches else None

production_col = find_column("Production")
area_col = find_column("Area harvested")
yield_col = find_column("Yield")

st.subheader(f"Analysis: {selected_crop}")

st.write(
    f"Country: India | Study period: {start_year}–{end_year}"
)

# KPI metrics
m1, m2, m3 = st.columns(3)

if production_col:
    latest = data.dropna(subset=[production_col]).iloc[-1]
    m1.metric(
        "Latest Production",
        f"{latest[production_col]:,.2f} {crop_data.loc[crop_data['Element'] == production_col, 'Unit'].iloc[0]}"
    )

if area_col:
    m2.metric(
        "Latest Harvested Area",
        f"{data[area_col].dropna().iloc[-1]:,.2f}"
    )

if yield_col:
    m3.metric(
        "Latest Yield",
        f"{data[yield_col].dropna().iloc[-1]:,.2f}"
    )

st.divider()

# Tabs
tabs = st.tabs([
    "Overview",
    "Pearson Correlation",
    "Covariance",
    "Binomial Distribution",
    "Poisson Distribution",
    "Normal Distribution",
    "Joint Probability",
    "Markov Chain",
    "Dataset"
])

# 1 Overview
with tabs[0]:
    st.subheader("Agricultural Performance")

    if production_col:
        fig = px.line(
            data,
            x="Year",
            y=production_col,
            markers=True,
            title="Annual Crop Production"
        )
        st.plotly_chart(fig, use_container_width=True)

    if yield_col:
        fig = px.bar(
            data,
            x="Year",
            y=yield_col,
            title="Annual Crop Yield"
        )
        st.plotly_chart(fig, use_container_width=True)

# Prepare paired numerical data
paired = pd.DataFrame()

if production_col and area_col:
    paired = data[[area_col, production_col]].dropna()

# 2 Pearson correlation
with tabs[1]:
    st.subheader("Pearson's Correlation Coefficient")

    st.latex(r"r = \\frac{\\operatorname{Cov}(X,Y)}{\\sigma_X\\sigma_Y}")

    st.write(
        "Measures the strength and direction of the linear "
        "relationship between harvested area and production."
    )

    if len(paired) >= 2:
        r = paired[area_col].corr(paired[production_col])

        st.metric("Pearson Correlation (r)", f"{r:.4f}")

        if r > 0:
            st.success("Positive correlation")
        elif r < 0:
            st.info("Negative correlation")
        else:
            st.info("Zero linear correlation")

        fig = px.scatter(
            paired,
            x=area_col,
            y=production_col,
            trendline="ols",
            title="Harvested Area vs Production"
        )
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.warning("Insufficient paired observations.")

# 3 Covariance
with tabs[2]:
    st.subheader("Covariance")

    st.latex(
        r"\\operatorname{Cov}(X,Y)="
        r"\\frac{\\sum (X_i-\\bar X)(Y_i-\\bar Y)}{n-1}"
    )

    if len(paired) >= 2:
        cov = paired[area_col].cov(paired[production_col])

        st.metric("Sample Covariance", f"{cov:,.3f}")

        if cov > 0:
            st.write("Both variables tend to move in the same direction.")
        elif cov < 0:
            st.write("The variables tend to move in opposite directions.")
        else:
            st.write("Sample covariance is zero.")

# Year-to-year changes
if production_col:
    yearly = data[["Year", production_col]].dropna().sort_values("Year")
    yearly["Growth"] = yearly[production_col].pct_change() * 100
    yearly["Increase"] = yearly["Growth"] > 0
else:
    yearly = pd.DataFrame()

# 4 Binomial
with tabs[3]:
    st.subheader("Binomial Distribution")

    st.latex(
        r"P(X=k)=\\binom{n}{k}p^k(1-p)^{n-k}"
    )

    st.write(
        "Success is defined as an increase in production "
        "compared with the previous available year."
    )

    changes = yearly.dropna(subset=["Growth"])

    if len(changes) > 0:
        p = changes["Increase"].mean()
        n = len(changes)

        k = st.slider(
            "Number of successful years (k)",
            0, n, min(2, n)
        )

        probability = binom.pmf(k, n, p)

        st.metric("Probability of exactly k successes",
                  f"{probability:.4f}")

        st.write(f"Number of comparisons (n): {n}")
        st.write(f"Success probability (p): {p:.4f}")
    else:
        st.warning("Not enough annual observations.")

# 5 Poisson
with tabs[4]:
    st.subheader("Poisson Distribution")

    st.latex(
        r"P(X=k)=\\frac{e^{-\\lambda}\\lambda^k}{k!}"
    )

    st.write(
        "Define an event as a production decline greater than 10% "
        "between consecutive available observations. The Poisson "
        "model estimates event counts using the observed average."
    )

    changes = yearly.dropna(subset=["Growth"])

    if len(changes) > 0:
        declines = (changes["Growth"] < -10).sum()
        lam = declines / len(changes) * 5

        k = st.slider(
            "Number of decline events in a five-comparison period",
            0, 10, 1
        )

        prob = poisson.pmf(k, lam)

        st.metric("Expected events (lambda)", f"{lam:.3f}")
        st.metric("Poisson probability", f"{prob:.4f}")
    else:
        st.warning("Not enough annual observations.")

# 6 Normal
with tabs[5]:
    st.subheader("Normal Distribution")

    if yield_col:
        values = data[yield_col].dropna()

        if len(values) >= 2:
            mean = values.mean()
            std = values.std()

            st.latex(
                r"f(x)=\\frac{1}{\\sigma\\sqrt{2\\pi}}"
                r"e^{-\\frac{(x-\\mu)^2}{2\\sigma^2}}"
            )

            st.metric("Mean yield (μ)", f"{mean:.3f}")
            st.metric("Standard deviation (σ)", f"{std:.3f}")

            if std > 0:
                x = st.number_input(
                    "Enter a yield value",
                    value=float(mean)
                )

                probability = norm.cdf(x, mean, std)

                st.metric(
                    "Probability yield is at or below this value",
                    f"{probability:.4f}"
                )

                fig = px.histogram(
                    x=values,
                    nbins=10,
                    title="Observed Yield Distribution"
                )
                st.plotly_chart(fig, use_container_width=True)

                st.caption(
                    "Normal distribution is a modelling assumption; "
                    "the histogram helps assess the observed shape."
                )
        else:
            st.warning("Insufficient yield observations.")
    else:
        st.warning("Yield data not available for this crop.")

# 7 Joint probability
with tabs[6]:
    st.subheader("Joint Probability")

    st.latex(r"P(A\\cap B)=P(A)P(B|A)")

    st.write(
        "A = production increased compared with the previous "
        "available observation. B = yield increased compared "
        "with the previous available observation."
    )

    if production_col and yield_col:
        joint = data[["Year", production_col, yield_col]].copy()
        joint = joint.sort_values("Year")
        joint["Production Change"] = joint[production_col].diff()
        joint["Yield Change"] = joint[yield_col].diff()
        joint = joint.dropna()

        if len(joint) > 0:
            A = joint["Production Change"] > 0
            B = joint["Yield Change"] > 0

            p_joint = (A & B).mean()

            st.metric(
                "Joint probability P(A and B)",
                f"{p_joint:.4f}"
            )

            st.write(f"P(A): {A.mean():.4f}")
            st.write(f"P(B): {B.mean():.4f}")
        else:
            st.warning("Insufficient observations.")

# 8 Markov chain
with tabs[7]:
    st.subheader("Markov Chain")

    st.latex(r"P(X_{t+1}=j\\mid X_t=i)")

    st.write(
        "Yield observations are classified as Low, Medium or High "
        "using the selected crop's yield tertiles. The transition "
        "matrix shows observed one-step transition probabilities."
    )

    if yield_col:
        markov_data = data[["Year", yield_col]].dropna().sort_values("Year")

        if len(markov_data) >= 4:
            q1 = markov_data[yield_col].quantile(1/3)
            q2 = markov_data[yield_col].quantile(2/3)

            def classify(value):
                if value <= q1:
                    return "Low"
                elif value <= q2:
                    return "Medium"
                return "High"

            markov_data["State"] = markov_data[yield_col].apply(classify)

            markov_data["Next Year"] = markov_data["Year"].shift(-1)
            markov_data["Next State"] = markov_data["State"].shift(-1)

            transitions = markov_data[
                markov_data["Next Year"] == markov_data["Year"] + 1
            ]

            matrix = pd.crosstab(
                transitions["State"],
                transitions["Next State"],
                normalize="index"
            ).reindex(
                index=["Low", "Medium", "High"],
                columns=["Low", "Medium", "High"],
                fill_value=0
            )

            st.write("One-step transition probability matrix")
            st.dataframe(matrix.style.format("{:.3f}"))

            fig = px.imshow(
                matrix,
                text_auto=".2f",
                aspect="auto",
                title="Yield State Transition Matrix"
            )
            st.plotly_chart(fig, use_container_width=True)

            st.caption(
                "Only consecutive calendar years are counted. "
                "Higher-step transition probabilities can be "
                "calculated by multiplying the transition matrix."
            )
        else:
            st.warning("Need at least four annual yield observations.")

# 9 Dataset
with tabs[8]:
    st.subheader("Original FAOSTAT Records")

    st.write("Number of records:", len(crop_data))
    st.dataframe(crop_data, use_container_width=True)

    csv = crop_data.to_csv(index=False).encode("utf-8")

    st.download_button(
        "Download selected crop data",
        csv,
        file_name="selected_crop_data.csv",
        mime="text/csv"
    )

st.divider()
st.caption(
    "Source: FAOSTAT | India crop production data. "
    "Results depend on the selected crop and available years."
)
