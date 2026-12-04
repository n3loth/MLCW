import pandas as pd
import streamlit as st

from utils import load_prepared, label

st.title(":material/query_stats: Data explorer")
st.caption("Browse the cleaned games and see which factors go together with becoming a hit.")

df = load_prepared()

with st.sidebar:
    st.subheader(":material/filter_alt: Filters")
    years = st.slider("Release year", 2020, 2024, (2020, 2024))
    max_price = st.slider("Maximum price ($)", 0, 100, 100)
view = df[df["release_year"].between(*years) & (df["price"] <= max_price)]

c1, c2, c3 = st.columns(3)
c1.metric("Games", f"{len(view):,}", border=True, icon=":material/stadia_controller:")
c2.metric("Hits", f"{view['hit'].sum():,}", border=True, icon=":material/trophy:")
c3.metric("Hit rate", f"{view['hit'].mean():.1%}" if len(view) else "–", border=True, icon=":material/percent:")

if view.empty:
    st.warning("No games match these filters.")
    st.stop()

with st.expander("Sample of the data", icon=":material/table:"):
    cols = ["name", "release_date", "price", "n_languages", "n_genres", "n_categories", "n_reviews", "hit"]
    st.dataframe(view[cols].sample(min(200, len(view)), random_state=1), hide_index=True, width="stretch",
                 column_config={"release_date": st.column_config.DateColumn("released"),
                                "price": st.column_config.NumberColumn("price", format="$%.2f"),
                                "hit": st.column_config.CheckboxColumn("hit")})

st.header("What goes with a hit?", divider="blue")
st.caption(f"Overall hit rate in this selection: **{view['hit'].mean():.1%}**")

left, right = st.columns(2)
with left.container(border=True):
    st.markdown("**:blue[:material/sell:] Hit rate by price**")
    bands = pd.cut(view["price"], [-0.01, 0, 5, 10, 20, 40, 100],
                   labels=["Free", "$0-5", "$5-10", "$10-20", "$20-40", "$40-100"])
    st.bar_chart(view.groupby(bands, observed=True)["hit"].mean(), y_label="Hit rate", color="#4CC2FF")

with right.container(border=True):
    st.markdown("**:orange[:material/translate:] Hit rate by number of supported languages**")
    lb = pd.cut(view["n_languages"], [-1, 1, 3, 6, 10, 200], labels=["0-1", "2-3", "4-6", "7-10", "11+"])
    st.bar_chart(view.groupby(lb, observed=True)["hit"].mean(), y_label="Hit rate", color="#FFB547")

left, right = st.columns(2)
with left.container(border=True):
    st.markdown("**:violet[:material/calendar_month:] Hit rate by release month**")
    st.bar_chart(view.groupby("release_month")["hit"].mean(), y_label="Hit rate", color="#A78BFA")

with right.container(border=True):
    st.markdown("**:green[:material/today:] Hit rate by release weekday**")
    days = ["1 Mon", "2 Tue", "3 Wed", "4 Thu", "5 Fri", "6 Sat", "7 Sun"]
    wd = view.groupby("release_weekday")["hit"].mean()
    wd.index = [days[i] for i in wd.index]
    st.bar_chart(wd, y_label="Hit rate", color="#34D399")


def flag_rates(prefix):
    cols = [c for c in view.columns if c.startswith(prefix)]
    return pd.Series({label(c): view.loc[view[c] == 1, "hit"].mean() for c in cols}).sort_values(ascending=False)


left, right = st.columns(2)
with left.container(border=True):
    st.markdown("**:blue[:material/category:] Hit rate by genre**")
    st.bar_chart(flag_rates("genre_"), horizontal=True, x_label="Hit rate", color="#4CC2FF")
with right.container(border=True):
    st.markdown("**:orange[:material/extension:] Hit rate by store feature**")
    st.bar_chart(flag_rates("cat_"), horizontal=True, x_label="Hit rate", color="#FFB547")
