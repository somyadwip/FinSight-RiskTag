from pathlib import Path

import streamlit as st

st.set_page_config(
    page_title="FinSight RiskTag — Smart B2B Payment Risk & Promise Tracker",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>
        #MainMenu, header, footer { visibility: hidden; height: 0; }
        .block-container { padding: 0 !important; max-width: 100% !important; }
        iframe { display: block; width: 100vw !important; height: 100vh !important; border: none; }
    </style>
    """,
    unsafe_allow_html=True,
)

html_path = Path(__file__).parent / "index.html"
if not html_path.is_file():
    st.error(f"Could not find the prototype HTML file: {html_path}")
    st.stop()

st.iframe(
    html_path,
    height=900,
    alt="Interactive FinSight RiskTag prototype for invoice risk, payment promises, and owner summaries.",
)
