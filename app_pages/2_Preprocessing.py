import streamlit as st

from utils import load_cleaning_steps, load_prepared, load_model_info

st.title(":material/cleaning_services: Preprocessing")
st.caption("How 65,686 raw store pages became a clean, model-ready table.")

df = load_prepared()
info = load_model_info()
steps = load_cleaning_steps()

c1, c2, c3 = st.columns(3)
c1.metric("Raw games", f"{steps['Games left'].iloc[0]:,}", border=True, icon=":material/inventory_2:")
c2.metric("Removed", f"{steps['Removed'].sum():,}", border=True, icon=":material/delete_sweep:")
c3.metric("Clean games", f"{steps['Games left'].iloc[-1]:,}", border=True, icon=":material/task_alt:")

st.header("1. Cleaning", divider="blue")
st.info(
    "Before cleaning, prices of games that were on sale when the data was collected were converted back to "
    "their **base price**, because a temporary discount is not a launch decision.",
    icon=":material/sell:",
)
st.dataframe(steps, hide_index=True, width="stretch",
             column_config={"Removed": st.column_config.NumberColumn(format="%d"),
                            "Games left": st.column_config.ProgressColumn(
                                format="%d", min_value=0, max_value=int(steps["Games left"].max()))})

st.header("2. Target", divider="blue")
left, right = st.columns([1.4, 1], vertical_alignment="center")
with left:
    st.markdown(
        f"""
`hit` = **1** if the game received **{info['hit_cutoff_reviews']} or more reviews** (positive + negative), otherwise **0**.

Steam does not publish sales, so review counts are used as a proxy for popularity. They are used **only** to build
the target and are never given to the models.
"""
    )
with right:
    st.bar_chart(df["hit"].value_counts().rename({0: "Not hit", 1: "Hit"}), y_label="Games", color="#A78BFA",
                 height=220)

st.header("3. Feature engineering", divider="blue")
st.markdown(
    """
| Raw column | Became |
|---|---|
| `price`, `discount` | `price` (base price before any sale), `is_free` |
| `required_age` | `is_mature` (17+) |
| `supported_languages` | `n_languages`, `has_english` |
| `full_audio_languages` | `n_audio_languages` |
| `release_date` | `release_month`, `release_weekday` |
| `genres` | one yes/no column per main genre, `n_genres` |
| `categories` (store features) | one yes/no column per store feature, `n_categories` |
| `short_description` | `desc_length` |
"""
)

st.header("4. Excluded on purpose", divider="blue")
st.warning(
    """
- **Review counts, owners, playtime, player tags, peak players:** only known after launch (data leakage).
- **Steam Trading Cards:** Valve only grants them to games that already sell well (69% of games with cards are
  hits, against 9% without), so they are excluded as a feature and from the store-feature count.
- **Discount:** the price on the day the data was collected, not a launch decision.
- **Release year:** mostly measures how long a game has been on sale, and a new game's year is outside the
  training range.
""",
    icon=":material/block:",
)

with st.expander(f"Final features ({len(info['features'])})", icon=":material/list:"):
    st.write(", ".join(f"`{f}`" for f in info["features"]))

st.header("5. Train/test split", divider="blue")
st.markdown(
    "**80%** training, **20%** test, **stratified** so both keep the same share of hits. "
    "Scaling (for Logistic Regression) is done inside the model pipeline, so it only learns from training data."
)
