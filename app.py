"""Entry point: sets up the page navigation. Run with `streamlit run app.py`."""
import streamlit as st

st.set_page_config(page_title="Steam hit predictor", page_icon="🎮", layout="wide")

pages = [
    st.Page("app_pages/0_Home.py", title="Home", icon=":material/home:", default=True),
    st.Page("app_pages/1_Data_explorer.py", title="Data explorer", icon=":material/query_stats:"),
    st.Page("app_pages/2_Preprocessing.py", title="Preprocessing", icon=":material/cleaning_services:"),
    st.Page("app_pages/3_Model_results.py", title="Model results", icon=":material/leaderboard:"),
    st.Page("app_pages/4_Predict.py", title="Predict", icon=":material/sports_esports:"),
]
st.navigation(pages).run()
