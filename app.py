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
# Stable routes are independent of the order of the walkthrough.
routes = [
    ("Executive Summary", "executive", "dashboard"),
    ("Canadian Market Intelligence", "canadian1", "public"),
    ("Data Pipeline & Quality", "data2", "database"),
    ("Portfolio Analytics", "portfolio3", "pie_chart"),
    ("Prediction Targets", "feature4", "construction"),
    ("Loss Cost Modelling", "loss5", "analytics"),
    ("Renewal Modelling", "renewal6", "autorenew"),
    ("Model Explainability", "model7", "search"),
    ("Customer Lifetime Value", "customer8", "payments"),
    ("Market Stress Testing", "market9", "trending_down"),
    ("Retention Optimization", "retention10", "tune"),
    ("Individual Policy Explorer", "individual11", "person"),
    ("Experimentation & Causal Inference", "experimentation12", "science"),
    ("Deployment & Monitoring", "deployment13", "monitor_heart"),
    ("Methodology & Governance", "methodology14", "menu_book"),
    ("CLV Accuracy", "clv-accuracy", "fact_check"),
    ("Portfolio Overview", "overview", "home"),
    ("Model Selection", "model-selection", "compare_arrows"),
    ("Early LTV & Censoring", "early-ltv", "timeline"),
]
walkthrough = [16, 4, 17, 8, 18, 15, 10]
market_path = [1, 9]
extra = {
    "Data & model details": [2, 3, 5, 6, 7, 11],
    "Testing & operations": [12, 13, 14],
}


def make(i, title, slug, icon):
    def view():
        if i in walkthrough or i in market_path:
            path = walkthrough if i in walkthrough else market_path
            j = path.index(i)
            flow = (
                "Policy lifetime value"
                if path is walkthrough
                else "Canadian market analysis"
            )
            st.caption(f"{flow}   /   Step {j+1} of {len(path)}")
            with st.container(horizontal=True):
                if j:
                    st.page_link(
                        pages[path[j - 1]],
                        label=routes[path[j - 1]][0],
                        icon=":material/arrow_back:",
                    )
                if j + 1 < len(path):
                    st.page_link(
                        pages[path[j + 1]],
                        label="Next · " + routes[path[j + 1]][0],
                        icon=":material/arrow_forward:",
                    )
                else:
                    st.page_link(
                        pages[0], label="Executive Summary", icon=":material/dashboard:"
                    )
        display(i, title, pages, technical, t, n)
        st.divider()
        if i in walkthrough[:-1]:
            nxt = walkthrough[walkthrough.index(i) + 1]
            st.page_link(
                pages[nxt],
                label="Continue to " + routes[nxt][0],
                icon=":material/arrow_forward:",
            )
        elif i == 10:
            st.write(
                "Before scaling the call list, a randomized pilot needs to establish whether outreach actually improves contribution."
            )
            st.page_link(pages[12], label="Design the pilot", icon=":material/science:")
        elif i == 1:
            st.page_link(
                pages[9],
                label="Apply the trends to projected policy value",
                icon=":material/arrow_forward:",
            )
        elif i in [5, 6, 7]:
            st.page_link(
                pages[17],
                label="Return to model selection",
                icon=":material/arrow_back:",
            )
        else:
            st.page_link(
                pages[8], label="Return to policy valuation", icon=":material/payments:"
            )

    return st.Page(
        view, title=title, icon=f":material/{icon}:", url_path=slug, default=i == 16
    )


pages = [make(i, *route) for i, route in enumerate(routes)]
current = st.navigation(pages, position="hidden")
with st.sidebar:
    st.markdown("**LTV case study**")
    for i in walkthrough:
        st.page_link(pages[i])
    st.page_link(pages[0])
    st.markdown("**Canadian market analysis**")
    for i in market_path:
        st.page_link(pages[i])
    for group, ids in extra.items():
        with st.expander(
            group, expanded=any(current.url_path == pages[k].url_path for k in ids)
        ):
            for i in ids:
                st.page_link(pages[i])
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
