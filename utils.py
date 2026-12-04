"""Shared loading helpers for the Streamlit app."""
import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).parent
DATA = ROOT / "datasets"
MODELS = ROOT / "models"
RANDOM_STATE = 42


@st.cache_data
def load_prepared():
    """Cleaned games with the target and engineered features (output of the notebook)."""
    return pd.read_csv(DATA / "games_prepared.csv", parse_dates=["release_date"])


@st.cache_data
def load_cleaning_steps():
    """Cleaning steps and row counts saved by the notebook."""
    return pd.read_csv(DATA / "cleaning_steps.csv").fillna("")


@st.cache_data
def load_model_info():
    with open(MODELS / "model_info.json") as f:
        return json.load(f)


@st.cache_resource
def load_model():
    return joblib.load(MODELS / "best_model.joblib")


@st.cache_data
def load_results():
    return pd.read_csv(MODELS / "results.csv", index_col=0)


@st.cache_data
def load_importance():
    return pd.read_csv(MODELS / "feature_importance.csv", index_col=0)["importance"]


@st.cache_data
def test_split():
    """Recreate the notebook's test set (same size, stratification and random_state)."""
    df = load_prepared()
    features = load_model_info()["features"]
    _, X_test, _, y_test = train_test_split(
        df[features], df["hit"], test_size=0.2, stratify=df["hit"], random_state=RANDOM_STATE)
    return X_test, y_test


def label(feature):
    """genre_Massively_Multiplayer -> Massively Multiplayer"""
    for prefix in ("genre_", "cat_"):
        if feature.startswith(prefix):
            return feature[len(prefix):].replace("_", " ")
    return feature.replace("_", " ")
