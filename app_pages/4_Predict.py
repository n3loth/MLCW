from datetime import datetime

import pandas as pd
import streamlit as st

from utils import load_model, load_model_info, load_prepared, label

st.title(":material/sports_esports: Predict a new game")
st.caption("Describe the game's store page. The model estimates its chance of becoming a hit (200+ reviews).")

info = load_model_info()
features = info["features"]
model = load_model()
base_rate = load_prepared()["hit"].mean()

genre_cols = [f for f in features if f.startswith("genre_")]
cat_cols = [f for f in features if f.startswith("cat_")]
months = ["January", "February", "March", "April", "May", "June", "July", "August",
          "September", "October", "November", "December"]
days = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]

# saved predictions live in the browser session (cleared when the page is refreshed)
if "history" not in st.session_state:
    st.session_state.history = []

with st.form("game", border=True):
    left, mid, right = st.columns(3)
    with left:
        st.markdown("**:blue[:material/sell:] Price and audience**")
        game_name = st.text_input("Game name (optional)", placeholder="My new game")
        price = st.number_input("Launch price ($, 0 = free)", min_value=0.0, max_value=100.0, value=14.99, step=1.0)
        is_mature = st.toggle("Mature content (17+)", value=False)
        desc_length = st.slider("Short description length (characters)", 0, 300, 200)
    with mid:
        st.markdown("**:orange[:material/translate:] Languages and release**")
        n_languages = st.slider("Supported languages", 1, 30, 5)
        n_audio = st.slider("Languages with full audio", 0, 30, 1)
        has_english = st.toggle("Supports English", value=True)
        month = st.selectbox("Release month", months, index=9)
        weekday = st.selectbox("Release weekday", days, index=3)
    with right:
        st.markdown("**:violet[:material/category:] Genres and store features**")
        genres = st.multiselect("Genres", [label(g) for g in genre_cols], default=["Indie", "Action"])
        cats = st.multiselect("Store features", [label(c) for c in cat_cols],
                              default=["Single player", "Steam Achievements"])
        other_cats = st.slider("Other store features not listed (e.g. Family Sharing)", 0, 5, 1,
                               help="Most games list about one extra store feature, usually Family Sharing.")
    submitted = st.form_submit_button("Predict", type="primary", icon=":material/rocket_launch:", width="stretch")

if submitted:
    if not genres:
        st.error("Choose at least one genre.", icon=":material/error:")
        st.stop()
    row = {f: 0 for f in features}
    row.update({
        "price": price, "is_free": int(price == 0), "is_mature": int(is_mature),
        "desc_length": desc_length, "n_languages": n_languages,
        "n_audio_languages": min(n_audio, n_languages), "has_english": int(has_english),
        "release_month": months.index(month) + 1, "release_weekday": days.index(weekday),
        "n_genres": len(genres), "n_categories": len(cats) + other_cats,
    })
    for g in genre_cols:
        row[g] = int(label(g) in genres)
    for c in cat_cols:
        row[c] = int(label(c) in cats)

    X = pd.DataFrame([row])[features]
    proba = model.predict_proba(X)[0, 1]
    likely = model.predict(X)[0] == 1

    with st.container(border=True):
        st.subheader("Result", text_alignment="center")
        with st.container(horizontal=True, horizontal_alignment="center"):
            if likely:
                st.badge("Likely hit", icon=":material/trending_up:", color="green")
            else:
                st.badge("Unlikely to be a hit", icon=":material/trending_down:", color="red")
        c1, c2 = st.columns(2)
        c1.metric("Chance of becoming a hit", f"{proba:.0%}", delta=f"{(proba - base_rate) * 100:+.0f} points vs. average",
                  border=True, icon=":material/casino:")
        c2.metric("Average game", f"{base_rate:.0%}", border=True, icon=":material/groups:")
        st.progress(float(proba), text=f"{proba:.0%} chance")

    st.session_state.history.append({
        "Game": game_name.strip() or f"Game {len(st.session_state.history) + 1}",
        "Chance of hit": round(float(proba), 3),
        "Verdict": "Likely hit" if likely else "Unlikely",
        "Price ($)": price,
        "Languages": n_languages,
        "Genres": ", ".join(genres),
        "Store features": ", ".join(cats),
        "Release": f"{month}, {weekday}",
        "Saved at": datetime.now().strftime("%H:%M:%S"),
    })
    st.toast("Prediction saved below", icon=":material/bookmark_added:")


def clear_history():
    st.session_state.history = []


st.header("Saved predictions", divider="blue")
if st.session_state.history:
    saved = pd.DataFrame(st.session_state.history)
    st.dataframe(saved, hide_index=True, width="stretch",
                 column_config={"Chance of hit": st.column_config.ProgressColumn(format="percent", min_value=0,
                                                                                max_value=1),
                                "Price ($)": st.column_config.NumberColumn(format="$%.2f")})
    with st.container(horizontal=True):
        st.download_button("Download as CSV", saved.to_csv(index=False), file_name="saved_predictions.csv",
                           mime="text/csv", icon=":material/download:")
        st.button("Clear all", on_click=clear_history, icon=":material/delete:")
    st.caption("Saved for this browser session only: refreshing the page clears the list, so download it to keep it.")
else:
    st.caption("Every prediction you make is saved here, so you can compare games and download them as a CSV.")
