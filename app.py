import string
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
DATA_CSV = BASE_DIR / "data" / "data_set_clean.csv"
SPLIT_NPZ = BASE_DIR / "data" / "common_split_indices.npz"
RAW_FILE = BASE_DIR / "data" / "SMSSpamCollection"
VECTORIZER_PATH = BASE_DIR / "artifacts" / "tfidf_vectorizer.pkl"

STOPWORDS = set(
    """a about above after again against ain all am an and any are aren aren't as at be because
    been before being below between both but by can couldn couldn't d did didn didn't do does
    doesn doesn't doing don don't down during each few for from further had hadn hadn't has hasn
    hasn't have haven haven't having he he'd he'll he's her here hers herself him himself his how
    i i'd i'll i'm i've if in into is isn isn't it it'd it'll it's its itself just ll m ma me
    mightn mightn't more most mustn mustn't my myself needn needn't now o of off on once only or
    other our ours ourselves out over own re s same shan shan't she she'd she'll she's should
    should've shouldn shouldn't so some such t than that that'll the their theirs them themselves
    then there these they they'd they'll they're they've this those through to too under until up
    ve very was wasn wasn't we we'd we'll we're we've were weren weren't what when where which
    while who whom why will with won won't wouldn wouldn't y you you'd you'll you're you've your
    yours yourself yourselves""".split()
)
PUNCTUATION = str.maketrans("", "", string.punctuation)


def clean_text(text: str) -> str:
    words = str(text).lower().translate(PUNCTUATION).split()
    return " ".join(word for word in words if word not in STOPWORDS)


@st.cache_resource(show_spinner="Loading data and the saved TF-IDF vectorizer...")
def load_project():
    df = pd.read_csv(DATA_CSV).set_index("original_index")
    split = np.load(SPLIT_NPZ)
    train_idx = split["train_idx"]
    test_idx = split["test_idx"]

    x_train = df.loc[train_idx, "message_clean"]
    x_test = df.loc[test_idx, "message_clean"]
    y_train = df.loc[train_idx, "y"]
    y_test = df.loc[test_idx, "y"]

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        vectorizer = joblib.load(VECTORIZER_PATH)

    x_train_tfidf = vectorizer.transform(x_train)
    x_test_tfidf = vectorizer.transform(x_test)

    return df, x_train, x_test, y_train, y_test, vectorizer, x_train_tfidf, x_test_tfidf


@st.cache_resource(show_spinner="Loading the saved models...")
def load_models():
    models = {}
    if not MODELS_DIR.exists():
        return models

    files = sorted(list(MODELS_DIR.glob("*.pkl")) + list(MODELS_DIR.glob("*.joblib")))
    for path in files:
        if "vectorizer" in path.stem.lower():
            continue
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                loaded = joblib.load(path)
        except Exception as exc:
            st.warning(f"Could not load {path.name}: {exc}")
            continue
        if isinstance(loaded, dict) and "model" in loaded:
            loaded = loaded["model"]
        if hasattr(loaded, "predict"):
            models[path.stem] = loaded
    return models


def spam_scores(model, matrix) -> np.ndarray:
    if hasattr(model, "predict_proba"):
        return model.predict_proba(matrix)[:, 1]
    if hasattr(model, "decision_function"):
        decision = model.decision_function(matrix)
        return 1.0 / (1.0 + np.exp(-decision))
    return model.predict(matrix).astype(float)


@st.cache_data(show_spinner="Scoring every saved model on the fixed test split...")
def model_comparison() -> pd.DataFrame:
    df, x_train, x_test, y_train, y_test, vectorizer, x_train_tfidf, x_test_tfidf = load_project()
    models = load_models()

    rows = []
    for name, model in models.items():
        train_pred = model.predict(x_train_tfidf)
        test_pred = model.predict(x_test_tfidf)
        tn, fp, fn, tp = confusion_matrix(y_test, test_pred).ravel()
        rows.append(
            {
                "Model": name,
                "Accuracy": round(float((tp + tn) / (tp + tn + fp + fn)), 4),
                "Precision": round(float(precision_score(y_test, test_pred, zero_division=0)), 4),
                "Sensitivity": round(float(recall_score(y_test, test_pred, zero_division=0)), 4),
                "Specificity": round(float(tn / (tn + fp)), 4),
                "F1": round(float(f1_score(y_test, test_pred, zero_division=0)), 4),
                "Train F1": round(float(f1_score(y_train, train_pred, zero_division=0)), 4),
                "TN": int(tn),
                "FP": int(fp),
                "FN": int(fn),
                "TP": int(tp),
            }
        )

    table = pd.DataFrame(rows)
    if table.empty:
        return table
    table["Gap"] = (table["Train F1"] - table["F1"]).round(4)
    return table.sort_values("F1", ascending=False).reset_index(drop=True)


@st.cache_data(show_spinner=False)
def dataset_facts() -> dict:
    df, x_train, x_test, y_train, y_test, vectorizer, _, _ = load_project()
    facts = {
        "cleaned_rows": int(len(df)),
        "spam_rows": int((df["y"] == 1).sum()),
        "ham_rows": int((df["y"] == 0).sum()),
        "train_rows": int(len(x_train)),
        "test_rows": int(len(x_test)),
        "features": int(len(vectorizer.vocabulary_)),
    }

    if RAW_FILE.exists():
        raw = pd.read_csv(RAW_FILE, sep="\t", header=None, names=["label", "message"])
        deduped = raw.drop_duplicates()
        rebuilt = deduped["message"].map(clean_text)
        rebuilt = rebuilt[rebuilt.str.strip().ne("")]
        facts["raw_rows"] = int(len(raw))
        facts["duplicates_removed"] = int(len(raw) - len(deduped))
        facts["empty_removed"] = int(len(deduped) - facts["cleaned_rows"])
        reference = df["message_clean"].reset_index(drop=True)
        candidate = rebuilt.reset_index(drop=True)
        matched = int((reference == candidate).sum()) if len(reference) == len(candidate) else 0
        facts["cleaning_matches"] = matched
    return facts


st.set_page_config(page_title="SMS Spam / Ham Classifier", page_icon="📩", layout="wide")

df, x_train, x_test, y_train, y_test, vectorizer, x_train_tfidf, x_test_tfidf = load_project()
models = load_models()
comparison = model_comparison()
facts = dataset_facts()

st.title("SMS Spam / Ham Classifier")
st.caption(
    f"TF-IDF + machine learning on the SMS Spam Collection · "
    f"{facts['cleaned_rows']} messages · fixed split {facts['train_rows']}/{facts['test_rows']} · "
    f"{facts['features']} features"
)

if not models:
    st.error(
        f"No saved models found in {MODELS_DIR.name}/. Put the .pkl model files there "
        "(MultinomialNB, LogisticRegression, LinearSVC, DecisionTree, RandomForest, KNN, Stacking)."
    )
    st.stop()

predict_tab, project_tab = st.tabs(["Prediction", "Data, cleaning & model comparison"])

with predict_tab:
    left, right = st.columns([3, 2])

    with left:
        message = st.text_area(
            "Message text",
            height=160,
            placeholder="Type or paste an SMS message here...",
        )
        ranked_models = list(comparison["Model"]) if not comparison.empty else list(models.keys())
        model_name = st.selectbox("Model", ranked_models, index=0)
        threshold = st.slider("Threshold for Spam", 0.05, 0.95, 0.50, 0.01)
        classify = st.button("Classify message", type="primary")

    model = models[model_name]

    with right:
        st.subheader("Prediction")
        if not classify:
            st.info("Type a message and press Classify.")
        elif not message.strip():
            st.warning("The message is empty.")
        else:
            vector = vectorizer.transform([clean_text(message)])
            spam_probability = float(spam_scores(model, vector)[0])
            is_spam = spam_probability >= threshold
            label = "Spam" if is_spam else "Ham"
            confidence = spam_probability if is_spam else 1.0 - spam_probability

            label_col, confidence_col = st.columns(2)
            label_col.metric("Label", label)
            confidence_col.metric("Confidence", f"{confidence * 100:.1f}%")
            st.progress(min(max(confidence, 0.0), 1.0))
            st.caption(
                f"P(spam) = {spam_probability:.3f} · threshold = {threshold:.2f} · model = {model_name}"
            )
            if not hasattr(model, "predict_proba"):
                st.caption(
                    "This model has no native probability output, so the score is the sigmoid "
                    "of its decision function."
                )
            if is_spam:
                st.success("This message is classified as Spam.")
            else:
                st.info("This message is classified as Ham (legitimate).")

            with st.expander("Text after cleaning (what the model actually sees)"):
                st.code(clean_text(message) or "(empty after cleaning)", language=None)

    st.divider()
    st.subheader("This model at this threshold, on the fixed test split")
    st.caption(
        f"{model_name} · {facts['test_rows']} held-out messages · threshold {threshold:.2f} · "
        "computed live from the saved model, not stored numbers."
    )
    test_probabilities = spam_scores(model, x_test_tfidf)
    test_predictions = (test_probabilities >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, test_predictions).ravel()

    metric_cols = st.columns(6)
    metric_cols[0].metric("Sensitivity", f"{tp / (tp + fn):.4f}")
    metric_cols[1].metric("Specificity", f"{tn / (tn + fp):.4f}")
    metric_cols[2].metric("Precision", f"{tp / max(tp + fp, 1):.4f}")
    metric_cols[3].metric("False Positives", int(fp))
    metric_cols[4].metric("False Negatives", int(fn))
    metric_cols[5].metric("Accuracy", f"{(tp + tn) / len(y_test):.4f}")

with project_tab:
    st.subheader("Dataset information")
    info_cols = st.columns(4)
    info_cols[0].metric("Messages (cleaned)", f"{facts['cleaned_rows']:,}")
    info_cols[1].metric("Spam", f"{facts['spam_rows']:,} ({facts['spam_rows'] / facts['cleaned_rows'] * 100:.1f}%)")
    info_cols[2].metric("Ham", f"{facts['ham_rows']:,} ({facts['ham_rows'] / facts['cleaned_rows'] * 100:.1f}%)")
    info_cols[3].metric("TF-IDF features", f"{facts['features']:,}")

    split_cols = st.columns(4)
    split_cols[0].metric("Train rows", f"{facts['train_rows']:,}")
    split_cols[1].metric("Test rows", f"{facts['test_rows']:,}")
    split_cols[2].metric("Average message length", f"{int(df['message_clean'].str.split().str.len().mean())} tokens")
    if "raw_rows" in facts:
        split_cols[3].metric("Raw rows", f"{facts['raw_rows']:,}")

    st.caption(
        "Source: UCI SMS Spam Collection (data/SMSSpamCollection), cleaned to data/data_set_clean.csv. "
        "The split in data/common_split_indices.npz is fixed and shared by every model, and the TF-IDF "
        "vectorizer in artifacts/tfidf_vectorizer.pkl was fitted on the training split only."
    )

    st.subheader("Cleaning and preprocessing steps")
    steps = [
        f"Loaded the raw tab-separated file: {facts.get('raw_rows', 'n/a')} messages with label and text.",
        f"Removed exact duplicate rows: {facts.get('duplicates_removed', 'n/a')} removed, "
        f"{facts.get('raw_rows', 0) - facts.get('duplicates_removed', 0) if 'raw_rows' in facts else 'n/a'} left.",
        "Lowercased the text, deleted punctuation, and removed English stopwords while keeping "
        '"not", "no" and "nor" so negation survives.',
        f"Dropped messages that became empty after cleaning: {facts.get('empty_removed', 'n/a')} removed, "
        f"{facts['cleaned_rows']} left.",
        "Mapped the labels to ham = 0 and spam = 1.",
        f"Split the data once into {facts['train_rows']} train / {facts['test_rows']} test rows "
        "(stratified, random_state = 42) and saved the indices so every model uses the same split.",
        f"Fitted TF-IDF on the training split only: {facts['features']} features, saved once and reused here "
        "without refitting.",
    ]
    for number, step in enumerate(steps, start=1):
        st.markdown(f"**{number}.** {step}")

    if "cleaning_matches" in facts:
        st.caption(
            f"Check: re-running these cleaning steps on the raw file reproduces the saved cleaned text "
            f"on {facts['cleaning_matches']}/{facts['cleaned_rows']} rows."
        )

    st.subheader("Model comparison")
    st.caption(
        "Every row is scored live from the model file in models/ on the "
        f"{facts['test_rows']} held-out test messages. Train F1 uses the {facts['train_rows']} training "
        "messages. Gap = Train F1 - Test F1."
    )
    score_columns = ["Accuracy", "Precision", "Sensitivity", "Specificity", "F1", "Train F1", "Gap"]
    st.dataframe(
        comparison[["Model"] + score_columns],
        width="stretch",
        hide_index=True,
        column_config={
            column: st.column_config.NumberColumn(column, format="%.4f") for column in score_columns
        },
    )
    st.dataframe(
        comparison[["Model", "TN", "FP", "FN", "TP"]],
        width="stretch",
        hide_index=True,
    )
    best = comparison.iloc[0]
    st.caption(
        f"Best saved model by test F1: {best['Model']} (F1 {best['F1']:.4f}, "
        f"sensitivity {best['Sensitivity']:.4f}, specificity {best['Specificity']:.4f})."
    )
