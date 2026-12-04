import streamlit as st

from utils import load_prepared, load_results, load_model_info

df = load_prepared()
results = load_results()
info = load_model_info()
best = info["model"]

st.title("Will a new Steam game be a hit?", text_alignment="center")
st.markdown(
    "Predicting a game's success from its store page, using only what a developer knows **before launch**.",
    text_alignment="center",
)
with st.container(horizontal=True, horizontal_alignment="center"):
    st.badge("Steam 2020–2024", icon=":material/calendar_month:", color="blue")
    st.badge(f"{len(df):,} games", icon=":material/stadia_controller:", color="violet")
    st.badge(f"Final model: {best}", icon=":material/forest:", color="green")

st.space("medium")
c1, c2, c3, c4 = st.columns(4)
c1.metric("Games analysed", f"{len(df):,}", border=True, icon=":material/database:")
c2.metric("Share of hits", f"{df['hit'].mean():.1%}", border=True, icon=":material/trophy:")
c3.metric("Final model F1", f"{results.loc[best, 'F1']:.3f}", border=True, icon=":material/target:")
c4.metric("Final model ROC-AUC", f"{results.loc[best, 'ROC-AUC']:.3f}", border=True, icon=":material/show_chart:")

st.space("medium")
st.header("How it works", divider="blue")
a, b, c = st.columns(3)
with a.container(border=True, height="stretch"):
    st.markdown("#### :blue[:material/database:] Data")
    st.markdown(
        "Steam games released January 2020 to June 2024, from *Steam Games Metadata and Player Reviews "
        "(2020–2024)* (Abdelqader, 2025, Mendeley Data, "
        "[DOI 10.17632/jxy85cr3th.2](https://doi.org/10.17632/jxy85cr3th.2), CC BY 4.0)."
    )
with b.container(border=True, height="stretch"):
    st.markdown("#### :orange[:material/trophy:] Target")
    st.markdown(
        f"A game counts as a **hit** if it received **{info['hit_cutoff_reviews']}+ reviews**, roughly the top 11%. "
        "Steam does not publish sales, so reviews are used as a proxy for popularity."
    )
with c.container(border=True, height="stretch"):
    st.markdown("#### :violet[:material/tune:] Features and models")
    st.markdown(
        f"**{len(info['features'])} pre-launch features** (price, genres, languages, store features, timing). "
        "Logistic Regression, Random Forest and Gradient Boosting, tuned with 5-fold cross-validation."
    )

st.space("medium")
st.header("Explore", divider="blue")
p1, p2, p3, p4 = st.columns(4)
p1.page_link("app_pages/1_Data_explorer.py", label="Data explorer", icon=":material/query_stats:", width="stretch")
p2.page_link("app_pages/2_Preprocessing.py", label="Preprocessing", icon=":material/cleaning_services:", width="stretch")
p3.page_link("app_pages/3_Model_results.py", label="Model results", icon=":material/leaderboard:", width="stretch")
p4.page_link("app_pages/4_Predict.py", label="Predict a game", icon=":material/sports_esports:", width="stretch")

st.space("large")
st.caption("Predictions show statistical patterns in past games, not guarantees.", text_alignment="center")
