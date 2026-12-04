import matplotlib.pyplot as plt
import streamlit as st
from sklearn.metrics import ConfusionMatrixDisplay

from utils import load_model, load_model_info, load_results, load_importance, test_split, label

results = load_results()
info = load_model_info()
best = info["model"]

st.title(":material/leaderboard: Model results")
st.caption("Three models compared on games they never saw during training.")
st.markdown(f"**Final model: :blue[{best}]** (test-set scores)")

c1, c2, c3, c4 = st.columns(4)
for col, metric, icon in [(c1, "F1", ":material/target:"), (c2, "Precision", ":material/verified:"),
                          (c3, "Recall", ":material/search:"), (c4, "ROC-AUC", ":material/show_chart:")]:
    col.metric(metric, f"{results.loc[best, metric]:.3f}", border=True, icon=icon)

st.header("Comparison", divider="blue")
st.dataframe(results.style.highlight_max(axis=0, color="#1F4E3D").format("{:.3f}"), width="stretch")
st.caption("CV F1 = average F1 in 5-fold cross-validation on the training set. All other columns are test-set scores.")
st.bar_chart(results[["Precision", "Recall", "F1", "ROC-AUC"]].T, stack=False, height=320,
             color=["#4CC2FF", "#A78BFA", "#FFB547"])

with st.expander("What do these metrics mean?", icon=":material/help:"):
    st.markdown(
        """
- **Precision:** of the games called hits, the share that really were hits.
- **Recall:** of the real hits, the share the model found.
- **F1:** balance of precision and recall (main metric).
- **ROC-AUC:** how well the model ranks hits above non-hits (0.5 = random, 1.0 = perfect).

A model that always says "not hit" is about 89% accurate but finds no hits, which is why accuracy is not used to
pick the model.
"""
    )

st.header(f"Final model: {best}", divider="blue")
st.success(
    f"Chosen for the best cross-validation F1 ({results.loc[best, 'CV F1']:.3f}), which balances finding hits "
    "against false alarms.",
    icon=":material/emoji_events:",
)

left, right = st.columns([1, 1.3])
with left.container(border=True):
    st.markdown("**:blue[:material/grid_view:] Confusion matrix (test set)**")
    X_test, y_test = test_split()
    fig, ax = plt.subplots(figsize=(4.5, 4))
    fig.patch.set_alpha(0)
    ConfusionMatrixDisplay.from_estimator(load_model(), X_test, y_test, display_labels=["Not hit", "Hit"],
                                          cmap="Blues", colorbar=False, ax=ax)
    for item in [ax.title, ax.xaxis.label, ax.yaxis.label, *ax.get_xticklabels(), *ax.get_yticklabels()]:
        item.set_color("#E6EDF3")
    st.pyplot(fig, width="stretch")

with right.container(border=True):
    st.markdown("**:orange[:material/insights:] What matters most (top 15 features)**")
    imp = load_importance().head(15)
    imp.index = [label(i) for i in imp.index]
    st.bar_chart(imp, horizontal=True, x_label="Drop in ROC-AUC when shuffled", color="#FFB547", height=420)
    st.caption("Permutation importance: association, not causation.")
