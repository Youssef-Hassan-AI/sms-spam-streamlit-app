# SMS Spam / Ham — Streamlit app

## Run locally
```
pip install -r requirements.txt
streamlit run app.py
```

## Deploy on Streamlit Community Cloud
1. Push this folder to a GitHub repo (app.py at the repo root).
2. share.streamlit.io → New app → pick the repo → main file `app.py`.
3. No secrets or API keys needed.

## Layout
- `app.py` — the Streamlit app (prediction tab + data/cleaning/comparison tab)
- `models/` — saved models: MultinomialNB, LogisticRegression, LinearSVC, DecisionTree, RandomForest, KNN, Stacking
- `data/data_set_clean.csv` — cleaned dataset (5,166 messages)
- `data/common_split_indices.npz` — the fixed train/test split used by every model
- `data/SMSSpamCollection` — raw dataset, used for the cleaning counts
- `artifacts/tfidf_vectorizer.pkl` — TF-IDF vectorizer fitted on the training split

Every number shown in the app is computed at runtime from these files: the comparison table scores each saved model on the 1,034 held-out test messages, and the threshold panel recomputes sensitivity/specificity for the chosen model at the chosen threshold.

## Data source and licence
Dataset: SMS Spam Collection v.1, Almeida & Hidalgo (2011).
Source: https://archive.ics.uci.edu/dataset/228/sms+spam+collection
DOI: https://doi.org/10.24432/C5CC84
Licence: CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/)
The files data/SMSSpamCollection and data/data_set_clean.csv are the original corpus and a cleaned derivative of it, redistributed here under the same licence.
