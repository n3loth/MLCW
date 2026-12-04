# Predicting the success of new Steam games

Can a game's store page predict whether it will become a hit, **before launch**?
This project trains machine learning models on 52,623 Steam games released between January 2020 and June 2024,
using only information a developer knows before release: price, genres, supported languages, store features
(for example Steam Cloud, co-op, achievements) and release timing.

**Live app:** https://machinist.streamlit.app/

## Results

A game counts as a **hit** if it received **200+ reviews** (about the top 11%). Steam does not publish sales, so
review counts are used as a proxy for popularity.

| Model | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|
| Baseline (always "not hit") | – | 0.000 | 0.000 | – |
| Logistic Regression | 0.314 | 0.753 | 0.443 | 0.842 |
| **Random Forest (final model)** | **0.578** | 0.563 | **0.570** | 0.867 |
| Gradient Boosting | 0.372 | 0.731 | 0.493 | 0.870 |

Scores are on a held-out test set (20% of games). The final model was chosen by 5-fold cross-validation F1.
The most important factors are price, number of supported languages, and store features that signal a polished
game (Steam Cloud, Steam Achievements).

## Data

Abdelqader, H. (2025) *Steam Games Metadata and Player Reviews (2020–2024)*, Version 2. Mendeley Data.
https://doi.org/10.17632/jxy85cr3th.2 (licence: CC BY 4.0)

The raw `games.json` (269 MB) is too large for GitHub, so this repository contains smaller files produced by the
notebook:

| File | Contents |
|---|---|
| `datasets/games_slim.csv` | All 65,686 games, only the columns used in this project |
| `datasets/games_prepared.csv` | The 52,623 cleaned games with the target and features |
| `datasets/cleaning_steps.csv` | Rows removed at each cleaning step |

The notebook runs from `games_slim.csv` when `games.json` is not present. To rebuild everything from the raw data,
download the dataset from the link above and put `games.json` in `datasets/`.

## Repository structure

```
analysis.ipynb        full analysis: data quality, cleaning, features, EDA, models, evaluation
app.py                Streamlit app entry point (page navigation)
app_pages/            Streamlit app pages: home, data explorer, preprocessing, model results, predict
.streamlit/           app theme (colours and fonts)
utils.py              shared loading code for the app
models/               saved final model, feature list, results and feature importance
datasets/             data files (see above)
requirements.txt      exact package versions
```

## How to run

Requires Python 3.11 or newer.

```bash
python -m venv venv
venv\Scripts\activate            # Windows (macOS/Linux: source venv/bin/activate)
pip install -r requirements.txt
```

**Notebook:** open `analysis.ipynb` and run all cells (about 5–10 minutes, mostly model tuning). It recreates the
prepared data and the files in `models/`.

**App:**

```bash
streamlit run app.py
```

## Limitations

- Review counts are only a proxy for sales.
- Older games had more time to collect reviews.
- Only Steam games released between 2020 and mid-2024 are covered.
- The results show association, not causation: budget and marketing, which are not in the data, probably drive
  several of the important factors.

## Licence

Code: MIT (see `LICENSE`). Data: CC BY 4.0, Abdelqader (2025).
