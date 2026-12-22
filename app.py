from pathlib import Path
import streamlit as st
from utils.ui import inject_global_styles
from src.economics import Terms
from src.views import display
from src.presentation import COVERAGE

st.set_page_config(
    page_title="Auto Insurance | Renewal Optimization",
    page_icon=":material/analytics:",
    layout="wide",
    initial_sidebar_state="auto",
)
inject_global_styles()
st.space("medium")
groups = {
    "Business overview": ["Executive Summary", "Canadian Market Intelligence"],
    "Data foundation": [
        "Data Pipeline & Quality",
        "Portfolio Analytics",
        "Feature Engineering",
    ],
    "Predictive modelling": [
        "Loss Cost Modelling",
        "Renewal Modelling",
        "Model Explainability",
    ],
    "Business decisions": [
        "Customer Lifetime Value",
        "Market Stress Testing",
        "Retention Optimization",
        "Individual Policy Explorer",
    ],
    "Operations": [
        "Experimentation & Causal Inference",
        "Deployment & Monitoring",
        "Methodology & Governance",
    ],
}
icons = "home public database pie_chart construction analytics autorenew search payments trending_down tune person science monitor_heart menu_book".split()
pages = []
nav = {}


def make(i, title):
    def view():
        display(i, title, pages, technical, t, n)

    return st.Page(
        view,
        title=title,
        icon=f":material/{icons[i]}:",
        url_path=title.split()[0].lower() + str(i),
        default=i == 0,
    )


for group, titles in groups.items():
    nav[group] = []
    for title in titles:
        page = make(len(pages), title)
        nav[group].append(page)
        pages.append(page)


# Keep existing deep links stable when adding the CLV backtest.
def clv_accuracy():
    display(15, "CLV Accuracy", pages, technical, t, n)


pages.append(
    st.Page(
        clv_accuracy,
        title="CLV Accuracy",
        icon=":material/fact_check:",
        url_path="clv-accuracy",
    )
)
nav["Business decisions"].insert(1, pages[-1])
current = st.navigation(nav, position="sidebar", expanded=True)
with st.sidebar:
    technical = (
        st.radio("Viewing mode", ["Business", "Technical"], horizontal=True)
        == "Technical"
    )
    with st.expander("Coverage glossary"):
        for code, description in COVERAGE.items():
            st.markdown(f"**{code}** · {description}")
    with st.expander("Scenario assumptions", expanded=False):
        n = st.slider("Eligible policies", 100, 10000, 10000, 100)
        horizon = st.select_slider("Years", options=[1, 3, 5], value=5)

        def pct(name, low, high, default):
            return st.slider(name, low, high, default, 0.05) / 100

        t = Terms(
            horizon,
            pct("Discount %", 0.0, 15.0, 5.0),
            pct("Premium growth %", -5.0, 15.0, 2.0),
            pct("Loss trend %", -5.0, 20.0, 2.65),
            pct("Operating expenses %", 0.0, 35.0, 15.0),
            pct("Commission %", 0.0, 25.0, 8.0),
            pct("Future persistence shift (pp)", -20.0, 10.0, 0.0),
            st.number_input("Monthly budget (€)", 0, 500000, 8000, 500),
            st.slider("Contact limit", 0, 10000, 800, 50),
            st.number_input("Cost per call (€)", 1, 100, 8),
            pct("Uplift (pp)", -5.0, 15.0, 3.0),
        )
    st.caption(
        "Independent study · Spanish policies in EUR · Canadian benchmarks in CAD"
    )
current.run()
