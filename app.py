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
APP_MODEL_ALLOWLIST = ("LinearSVC",)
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

    files = [MODELS_DIR / f"{name}.pkl" for name in APP_MODEL_ALLOWLIST]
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

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
:root {
  --red: #FF2437; --red-deep: #8E0714; --green: #22C55E;
  --bg: #050506; --line: rgba(255,255,255,.10); --line2: rgba(255,255,255,.16);
  --ink: #F5F5F7; --ink2: rgba(255,255,255,.62); --mute: rgba(255,255,255,.42); --mute2: rgba(255,255,255,.30);
}
html, body, .stApp, [data-testid="stAppViewContainer"] { background: var(--bg) !important; }
.stApp { font-family: 'Inter', sans-serif; color: var(--ink); }
.stApp::before { content: ""; position: fixed; top: -320px; left: 12%; width: 1240px; height: 700px;
  background: radial-gradient(closest-side, rgba(255,36,55,.19), rgba(255,36,55,.045) 58%, rgba(255,36,55,0) 80%);
  pointer-events: none; z-index: 0; }
header[data-testid="stHeader"] { display: none; }
#MainMenu, footer, [data-testid="stToolbar"] { visibility: hidden; height: 0; }
.block-container { max-width: 1400px; padding: 0 44px 46px !important; }
[data-testid="stVerticalBlock"] { gap: 0.55rem; }
p, li, span, div, label { font-family: 'Inter', sans-serif; }

/* header */
.top { display: flex; align-items: flex-start; justify-content: space-between; gap: 28px;
  padding: 34px 0 0; }
.brand { display: flex; gap: 15px; align-items: flex-start; }
.mark { width: 6px; height: 42px; border-radius: 3px; background: var(--red); margin-top: 4px;
  box-shadow: 0 0 22px rgba(255,36,55,.85); flex: none; }
.brand h1 { font-size: 29px; font-weight: 700; letter-spacing: -.028em; line-height: 1.12; margin: 0; }
.brand h1 em { font-style: normal; color: var(--red); font-weight: 600; padding: 0 2px; }
.brand .sub { font-size: 12.5px; color: rgba(255,255,255,.46); margin-top: 8px; }
.brand .sub b { color: var(--ink2); font-weight: 500; }
.brand .sub i { font-style: normal; color: rgba(255,36,55,.75); padding: 0 5px; }
.headright { display: flex; align-items: center; gap: 14px; margin-top: 6px; }
.legend { display: flex; align-items: center; gap: 7px; font-size: 11px; font-weight: 600;
  letter-spacing: .08em; text-transform: uppercase; color: rgba(255,255,255,.45); }
.legend i { width: 8px; height: 8px; border-radius: 2px; display: inline-block; }
.legend i.spam { background: var(--red); box-shadow: 0 0 10px rgba(255,36,55,.8); }
.legend i.ham { background: var(--green); box-shadow: 0 0 10px rgba(34,197,94,.6); margin-left: 12px; }
.status { display: flex; align-items: center; gap: 9px; border: 1px solid rgba(255,36,55,.45);
  background: rgba(255,36,55,.07); border-radius: 999px; padding: 8px 14px; font-size: 11px;
  font-weight: 600; letter-spacing: .10em; text-transform: uppercase; color: #FF8E99; white-space: nowrap; }
.status i { width: 6px; height: 6px; border-radius: 50%; background: var(--red);
  box-shadow: 0 0 10px rgba(255,36,55,.9); }

/* tabs */
[data-testid="stTabs"] [role="tablist"] { gap: 30px; border-bottom: 1px solid rgba(255,255,255,.09);
  padding: 18px 0 0; }
[data-testid="stTab"] { padding: 0 0 13px !important; background: transparent !important;
  border: 0 !important; min-height: 0; border-radius: 0; }
[data-testid="stTab"] p { font-size: 14px !important; font-weight: 600 !important; color: rgba(255,255,255,.40) !important;
  letter-spacing: -.005em; }
[data-testid="stTab"][aria-selected="true"] p { color: #fff !important; }
[data-testid="stTab"] .react-aria-SelectionIndicator { background: var(--red) !important; height: 3px !important;
  bottom: -1px !important; border-radius: 2px !important; box-shadow: 0 0 16px rgba(255,36,55,.75); }
[data-testid="stTabs"] [role="tablist"]::after, [data-testid="stTabs"] [role="tablist"]::before { display: none !important; }
[data-testid="stTabPanel"] { padding-top: 0; }

/* eyebrow labels */
.eyebrow { font-size: 10.5px; letter-spacing: .18em; text-transform: uppercase; color: var(--mute);
  font-weight: 700; margin: 22px 0 10px; }
.eyebrow .num { float: right; letter-spacing: -.01em; text-transform: none; font-size: 23px;
  font-weight: 800; color: var(--red); margin-top: -8px; text-shadow: 0 0 24px rgba(255,36,55,.45); }

/* message box */
[data-testid="stTextArea"] > div { border: 1px solid rgba(255,36,55,.55) !important; border-radius: 11px !important;
  background: rgba(0,0,0,.6) !important; box-shadow: 0 0 0 1px rgba(255,36,55,.22), 0 0 34px rgba(255,36,55,.13) !important; }
[data-testid="stTextArea"] [data-baseweb="textarea"] { background: transparent !important; border: 0 !important; }
[data-testid="stTextArea"] textarea { background: transparent !important; color: #F0F0F3 !important;
  font-family: 'Inter', sans-serif !important; font-size: 15px !important; line-height: 1.6 !important;
  padding: 16px 17px !important; }
[data-testid="stTextArea"] textarea::placeholder { color: rgba(255,255,255,.28) !important; }

/* small buttons */
.st-key-clearbtn button, .st-key-samplebtn button { border-radius: 8px !important; font-size: 11.5px !important;
  font-weight: 600 !important; min-height: 34px !important; height: 34px !important; padding: 0 12px !important; }
.st-key-clearbtn button { background: transparent !important; border: 1px solid var(--line2) !important;
  color: rgba(255,255,255,.55) !important; }
.st-key-samplebtn button { background: rgba(255,36,55,.12) !important; border: 1px solid rgba(255,36,55,.45) !important;
  color: #FF8E99 !important; }
.st-key-samplebtn button p, .st-key-clearbtn button p { font-size: 11.5px !important; font-weight: 600 !important; }
.st-key-samplebtn button:hover { border-color: var(--red) !important; }

/* model chips */
[data-testid="stRadioGroup"] { gap: 7px !important; flex-wrap: wrap; }
[data-testid="stRadioOption"] { background: rgba(255,255,255,.05); border: 1px solid var(--line2);
  border-radius: 8px; padding: 7px 11px; margin: 0 !important; }
[data-testid="stRadioOption"] > div { gap: 0 !important; }
[data-testid="stRadioOption"] > div > div:not([data-testid="stMarkdownContainer"]) { display: none !important; }
[data-testid="stRadioOption"] p { font-size: 11.5px !important; color: rgba(255,255,255,.60) !important; font-weight: 600 !important; }
[data-testid="stRadioOption"][data-selected="true"] { background: var(--red); border-color: var(--red);
  box-shadow: 0 8px 26px rgba(255,36,55,.38); }
[data-testid="stRadioOption"][data-selected="true"] p { color: #0A0A0B !important; font-weight: 800 !important; }

/* slider */
[data-testid="stSlider"] { padding-bottom: 20px; }
[data-testid="stSlider"] [data-testid="stSliderThumbValue"] { display: none; }
[data-testid="stSlider"] [data-testid="stSliderTickBar"] { display: flex !important; margin-top: 6px !important;
  padding-bottom: 2px !important; }
[data-testid="stSlider"] [data-testid="stSliderTickBar"] div, [data-testid="stSlider"] [data-testid="stSliderTickBar"] span {
  font-size: 10px !important; color: rgba(255,255,255,.30) !important; }
[data-testid="stSlider"] [data-testid="stSliderThumb"] { border-color: var(--red) !important; }

/* primary CTA */
.stButton button[kind="primary"], .stButton button[data-testid="stBaseButton-primary"] {
  background: var(--red) !important; color: #08080A !important; border: 0 !important;
  border-radius: 9px !important; font-weight: 800 !important; font-size: 12px !important;
  letter-spacing: .10em !important; text-transform: uppercase !important;
  min-height: 48px !important; box-shadow: 0 12px 34px rgba(255,36,55,.38) !important; }
.stButton button[kind="primary"]:hover, .stButton button[data-testid="stBaseButton-primary"]:hover {
  background: #FF4051 !important; color: #08080A !important; }
.stButton button[kind="primary"] p { color: #08080A !important; font-weight: 800 !important; }

/* verdict card */
.vcard { background: radial-gradient(120% 90% at 0% 0%, rgba(255,36,55,.20), rgba(255,36,55,.04) 55%,
  rgba(255,255,255,.015) 100%); border: 1px solid rgba(255,36,55,.42); border-radius: 16px;
  padding: 24px 26px; position: relative; overflow: hidden; margin-top: 22px; }
.vcard:before { content: ""; position: absolute; left: 0; right: 0; top: 0; height: 2px;
  background: linear-gradient(90deg, var(--red), rgba(255,36,55,0)); }
.vhead { display: flex; align-items: center; justify-content: space-between; }
.vlabel { font-size: 10.5px; letter-spacing: .18em; text-transform: uppercase; color: rgba(255,255,255,.45); font-weight: 700; }
.vtag { font-size: 10.5px; font-weight: 700; letter-spacing: .12em; text-transform: uppercase;
  color: #FF8E99; border: 1px solid rgba(255,36,55,.5); background: rgba(255,36,55,.10);
  border-radius: 6px; padding: 5px 9px; }
.vmain { display: flex; align-items: center; justify-content: space-between; gap: 18px; margin-top: 14px; }
.vword { font-size: 96px; line-height: .84; font-weight: 800; letter-spacing: -.05em; color: var(--red);
  text-shadow: 0 0 46px rgba(255,36,55,.45), 0 0 120px rgba(255,36,55,.18); }
.vcard.ham .vword { color: var(--green); text-shadow: 0 0 46px rgba(34,197,94,.42), 0 0 120px rgba(34,197,94,.16); }
.vdonut { position: relative; width: 128px; height: 128px; flex: none; }
.vpct { position: absolute; inset: 0; display: flex; flex-direction: column; align-items: center; justify-content: center; }
.vpct b { font-size: 23px; font-weight: 700; letter-spacing: -.02em; }
.vpct span { font-size: 8px; font-weight: 700; letter-spacing: .16em; text-transform: uppercase;
  color: rgba(255,255,255,.42); margin-top: 4px; }
.vline { margin-top: 18px; font-size: 11.5px; color: rgba(255,255,255,.40); letter-spacing: .02em; }
.vline b { color: #fff; font-weight: 600; }
.vscale { margin-top: 16px; }
.vshead { display: flex; justify-content: space-between; font-size: 9px; font-weight: 700;
  letter-spacing: .14em; text-transform: uppercase; color: rgba(255,255,255,.34); margin-bottom: 11px; }
.vstrack { position: relative; height: 6px; border-radius: 3px; background: rgba(255,255,255,.10); }
.vsfill { position: absolute; left: 0; top: 0; bottom: 0; border-radius: 3px;
  background: linear-gradient(90deg, rgba(255,36,55,.30), var(--red)); box-shadow: 0 0 18px rgba(255,36,55,.45); }
.vcard.ham .vsfill { background: linear-gradient(90deg, rgba(34,197,94,.35), var(--green));
  box-shadow: 0 0 18px rgba(34,197,94,.55); }
.vsstick { position: absolute; top: -5px; width: 2px; height: 16px; background: rgba(255,255,255,.80); border-radius: 1px; }
.vsmark { position: absolute; top: -4px; width: 14px; height: 14px; border-radius: 50%; background: #fff;
  border: 4px solid var(--red); box-shadow: 0 0 14px rgba(255,36,55,.85); }
.vcard.ham .vsmark { border-color: var(--green); box-shadow: 0 0 14px rgba(34,197,94,.85); }
.vsfoot { display: flex; justify-content: space-between; margin-top: 9px; font-size: 9.5px; color: rgba(255,255,255,.30); }
.vbanner { margin-top: 18px; background: var(--red); color: #08080A; font-size: 12.5px; font-weight: 800;
  letter-spacing: .12em; text-transform: uppercase; text-align: center; padding: 12px; border-radius: 8px;
  box-shadow: 0 10px 34px rgba(255,36,55,.30); }
.vbanner.ham { background: var(--green); color: #04180C; box-shadow: 0 10px 34px rgba(34,197,94,.28); }
.vcard.empty { border-color: var(--line2); background: rgba(255,255,255,.025); }
.vcard.empty:before { background: linear-gradient(90deg, rgba(255,255,255,.35), rgba(255,255,255,0)); }
.vempty { font-size: 14px; color: var(--ink2); line-height: 1.6; margin-top: 16px; }
.vempty b { color: var(--red); }

/* metric tiles */
.striphead { display: flex; align-items: baseline; justify-content: space-between; margin-top: 30px;
  border-top: 1px solid rgba(255,255,255,.09); padding-top: 22px; }
.striphead h3 { font-size: 17px; font-weight: 700; letter-spacing: -.015em; color: var(--ink); margin: 0; }
.striphead p { font-size: 11.5px; color: rgba(255,255,255,.40); margin: 0; }
.tiles { display: grid; grid-template-columns: repeat(6, 1fr); gap: 15px; margin-top: 18px; }
.tile { border-top: 2px solid var(--red); background: rgba(255,255,255,.03); border-radius: 0 0 10px 10px;
  padding: 15px 16px 17px; box-shadow: 0 -8px 26px -18px rgba(255,36,55,.9); }
.tile .k { font-size: 9.5px; font-weight: 700; letter-spacing: .14em; text-transform: uppercase;
  color: rgba(255,255,255,.45); line-height: 1.35; min-height: 26px; }
.tile .v { font-size: 30px; font-weight: 700; letter-spacing: -.03em; margin-top: 5px;
  font-variant-numeric: tabular-nums; color: var(--ink); }
.tile .v.err { color: #FF6675; text-shadow: 0 0 26px rgba(255,36,55,.4); }
.foot { display: flex; justify-content: space-between; margin-top: 20px; font-size: 10.5px; color: rgba(255,255,255,.30); }

/* second tab */
.h2 { font-size: 17px; font-weight: 700; letter-spacing: -.015em; color: var(--ink); margin: 26px 0 0; }
.note { font-size: 11.5px; color: rgba(255,255,255,.38); line-height: 1.55; margin: 7px 0 0; }
.note b { color: var(--ink2); font-weight: 500; }
.dtiles { display: grid; grid-template-columns: repeat(4, 1fr); gap: 15px; margin-top: 18px; }
.dtile { background: rgba(255,255,255,.03); border: 1px solid var(--line);
  border-left: 2px solid rgba(255,36,55,.75); border-radius: 4px 12px 12px 4px; padding: 16px 18px 18px; }
.dtile .k { font-size: 9.5px; font-weight: 700; letter-spacing: .14em; text-transform: uppercase;
  color: rgba(255,255,255,.45); }
.dtile .v { font-size: 32px; font-weight: 700; letter-spacing: -.03em; margin-top: 8px;
  font-variant-numeric: tabular-nums; }
.dtile .s { font-size: 11px; color: rgba(255,255,255,.36); margin-top: 5px; }
.dtile .s b { color: rgba(255,255,255,.66); font-weight: 500; }
.mini { display: flex; gap: 32px; margin-top: 15px; padding: 14px 18px; border: 1px solid var(--line);
  border-radius: 10px; background: rgba(255,255,255,.02); }
.mini div { display: flex; gap: 9px; align-items: baseline; }
.mini .k { font-size: 9.5px; font-weight: 700; letter-spacing: .12em; text-transform: uppercase;
  color: rgba(255,255,255,.40); }
.mini .v { font-size: 13px; font-weight: 700; color: #fff; font-variant-numeric: tabular-nums; }
.steps { margin-top: 4px; }
.steps .step { display: flex; gap: 13px; padding: 11px 0; border-bottom: 1px solid rgba(255,255,255,.07); }
.steps .step .n { flex: none; width: 21px; height: 21px; border-radius: 5px; background: rgba(255,36,55,.16);
  border: 1px solid rgba(255,36,55,.55); color: #FF8E99; font-size: 10px; font-weight: 800;
  display: flex; align-items: center; justify-content: center; margin-top: 1px; }
.steps .step p { font-size: 12px; line-height: 1.55; color: rgba(255,255,255,.60); margin: 0; }
.steps .step b { color: #fff; font-weight: 600; }

table.cmp { width: 100%; border-collapse: collapse; margin-top: 18px; }
table.cmp th { font-size: 9.5px; font-weight: 700; letter-spacing: .13em; text-transform: uppercase;
  color: rgba(255,255,255,.40); text-align: right; padding: 0 14px 11px;
  border-bottom: 1px solid rgba(255,255,255,.14); white-space: nowrap; }
table.cmp th:first-child { text-align: left; padding-left: 15px; }
table.cmp td { font-size: 12.5px; text-align: right; padding: 12px 14px; white-space: nowrap;
  border-bottom: 1px solid rgba(255,255,255,.07); color: rgba(255,255,255,.70);
  font-variant-numeric: tabular-nums; }
table.cmp td:first-child { text-align: left; color: rgba(255,255,255,.88); font-weight: 500; padding-left: 15px; }
table.cmp tr.best td { background: rgba(255,36,55,.12); color: #fff; }
table.cmp tr.best td:first-child { box-shadow: inset 3px 0 0 var(--red); font-weight: 700; }
table.cmp .badge { font-size: 8.5px; font-weight: 800; letter-spacing: .12em; text-transform: uppercase;
  color: #0A0A0B; background: var(--red); border-radius: 4px; padding: 2px 6px; margin-left: 9px; vertical-align: 1px; }
.bestbar { margin-top: 17px; display: flex; justify-content: space-between; align-items: center;
  background: rgba(255,36,55,.07); border: 1px solid rgba(255,36,55,.32); border-radius: 12px; padding: 15px 20px; }
.bestbar .k { font-size: 9.5px; font-weight: 700; letter-spacing: .14em; text-transform: uppercase;
  color: rgba(255,255,255,.42); }
.bestbar .v { font-size: 13px; color: rgba(255,255,255,.72); margin-top: 7px; }
.bestbar .v b { color: #fff; font-weight: 700; }
.cm { display: flex; gap: 28px; }
.cm div { text-align: right; }
.cm .v { font-size: 20px; font-weight: 700; margin-top: 4px; font-variant-numeric: tabular-nums; }
.cm .v.err { color: #FF6675; text-shadow: 0 0 22px rgba(255,36,55,.45); }

/* expander */
[data-testid="stExpander"] details { background: rgba(255,255,255,.02) !important; border: 1px solid var(--line) !important;
  border-radius: 10px !important; }
[data-testid="stExpander"] summary p { font-size: 12px !important; color: var(--ink2) !important; }
[data-testid="stExpander"] { margin-top: 18px; }
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)

df, x_train, x_test, y_train, y_test, vectorizer, x_train_tfidf, x_test_tfidf = load_project()
models = load_models()
comparison = model_comparison()
facts = dataset_facts()

if not models:
    st.error(
        f"No supported saved models found in {MODELS_DIR.name}/. Add one of the supported model files: "
        f"{', '.join(APP_MODEL_ALLOWLIST)}."
    )
    st.stop()

missing = [name for name in APP_MODEL_ALLOWLIST if name not in models]
if missing:
    st.warning(f"These saved models did not load and are left out of the picker: {', '.join(missing)}.")

ranked_models = list(comparison["Model"]) if not comparison.empty else list(models.keys())
st.session_state.setdefault("model_choice", ranked_models[0])
if st.session_state["model_choice"] not in ranked_models:
    st.session_state["model_choice"] = ranked_models[0]

SAMPLE_SPAM = (
    "Congrats! 1 year special cinema pass for 2 is yours. call 09061209465 now! "
    "C Suprman V, Matrix3, StarWars3, etc all 4 FREE! bx420-ip4-5we. 150pm. Dont miss out!"
)
SAMPLE_HAM = (
    "Hey, are we still meeting at the library at 6? I'll bring the notes from today's lecture."
)


def _set_message(text: str) -> None:
    st.session_state["message_text"] = text


st.markdown(
    f"""
<div class="top">
  <div class="brand">
    <div class="mark"></div>
    <div>
      <h1>SMS Spam <em>/</em> Ham Classifier</h1>
      <div class="sub">TF-IDF + machine learning on the SMS Spam Collection<i>·</i><b>{facts['cleaned_rows']:,}</b> messages<i>·</i>fixed split <b>{facts['train_rows']:,} / {facts['test_rows']:,}</b><i>·</i><b>{facts['features']:,}</b> features</div>
    </div>
  </div>
  <div class="headright">
    <div class="legend"><i class="spam"></i>Spam<i class="ham"></i>Ham</div>
    <div class="status"><i></i>live · {len(models)} models</div>
  </div>
</div>
""",
    unsafe_allow_html=True,
)

predict_tab, project_tab = st.tabs(["Prediction", "Data, cleaning & model comparison"])

with predict_tab:
    left, right = st.columns([1.34, 1], gap="large")

    with left:
        st.markdown('<div class="eyebrow">Message text</div>', unsafe_allow_html=True)
        message = st.text_area(
            "Message text",
            key="message_text",
            height=150,
            label_visibility="collapsed",
            placeholder="Paste the SMS exactly as received. Links and numbers are kept.",
        )
        bar_left, bar_sample, bar_clear = st.columns([2.2, 1.25, 0.8])
        with bar_left:
            st.markdown(
                f'<div style="font-size:11.5px;color:rgba(255,255,255,.34);padding-top:9px">'
                f'<b style="color:rgba(255,255,255,.62);font-weight:500">{len(message):,}</b> / 5,000 characters</div>',
                unsafe_allow_html=True,
            )
        with bar_sample:
            with st.container(key="samplebtn"):
                st.button("prize scam sample", on_click=_set_message, args=(SAMPLE_SPAM,))
        with bar_clear:
            with st.container(key="clearbtn"):
                st.button("clear", on_click=_set_message, args=("",))

        st.markdown('<div class="eyebrow">Model</div>', unsafe_allow_html=True)
        model_name = st.radio(
            "Model",
            ranked_models,
            horizontal=True,
            key="model_choice",
            label_visibility="collapsed",
        )

        st.markdown(
            f'<div class="eyebrow">Threshold for spam<span class="num">'
            f'{st.session_state.get("threshold", 0.50):.2f}</span></div>',
            unsafe_allow_html=True,
        )
        threshold = st.slider(
            "Threshold for Spam",
            0.05,
            0.95,
            0.50,
            0.01,
            key="threshold",
            label_visibility="collapsed",
        )
        classify = st.button("Classify message", type="primary")

    model = models[model_name]

    if classify:
        st.session_state["has_result"] = True

    with right:
        verdict_slot = st.empty()

    if st.session_state.get("has_result") and not message.strip():
        verdict_slot.markdown(
            '<div class="vcard empty"><div class="vlabel">Prediction</div>'
            '<div class="vempty">The message is empty. Type or paste an SMS first.</div></div>',
            unsafe_allow_html=True,
        )
    elif not st.session_state.get("has_result"):
        verdict_slot.markdown(
            '<div class="vcard empty"><div class="vlabel">Prediction</div>'
            '<div class="vempty">Type a message and press <b>Classify message</b>.</div></div>',
            unsafe_allow_html=True,
        )
    else:
        vector = vectorizer.transform([clean_text(message)])
        spam_probability = float(spam_scores(model, vector)[0])
        is_spam = spam_probability >= threshold
        label = "Spam" if is_spam else "Ham"
        confidence = spam_probability if is_spam else 1.0 - spam_probability
        ring = 2 * 3.14159265 * 52
        accent = "#FF2437" if is_spam else "#22C55E"
        glow = "rgba(255,36,55,.65)" if is_spam else "rgba(34,197,94,.65)"
        marker = min(max(spam_probability * 100, 0.6), 99.4)
        verdict_slot.markdown(
            f"""
<div class="vcard{' ham' if not is_spam else ''}">
  <div class="vhead">
    <div class="vlabel">Prediction</div>
    <div class="vtag">{model_name}</div>
  </div>
  <div class="vmain">
    <div class="vword">{label.upper()}</div>
    <div class="vdonut">
      <svg width="128" height="128" viewBox="0 0 128 128">
        <circle cx="64" cy="64" r="52" fill="none" stroke="rgba(255,255,255,.10)" stroke-width="11"/>
        <circle cx="64" cy="64" r="52" fill="none" stroke="{accent}" stroke-width="11" stroke-linecap="round"
                stroke-dasharray="{ring * confidence:.1f} {ring:.1f}" transform="rotate(-90 64 64)"
                style="filter:drop-shadow(0 0 10px {glow})"/>
      </svg>
      <div class="vpct"><b>{confidence * 100:.1f}%</b><span>confidence</span></div>
    </div>
  </div>
  <div class="vline"><b>P(spam) = {spam_probability:.3f}</b> · threshold = {threshold:.2f} · model = {model_name}</div>
  <div class="vscale">
    <div class="vshead"><span>Probability of spam</span><span>threshold {threshold:.2f}</span></div>
    <div class="vstrack">
      <div class="vsfill" style="width:{spam_probability * 100:.2f}%"></div>
      <div class="vsstick" style="left:{threshold * 100:.2f}%"></div>
      <div class="vsmark" style="left:calc({marker:.2f}% - 7px)"></div>
    </div>
    <div class="vsfoot"><span>0</span><span>1</span></div>
  </div>
  <div class="vbanner{' ham' if not is_spam else ''}">Classified as {label.lower()}</div>
</div>
""",
            unsafe_allow_html=True,
        )

    test_probabilities = spam_scores(model, x_test_tfidf)
    test_predictions = (test_probabilities >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, test_predictions).ravel()
    total = len(y_test)

    st.markdown(
        f"""
<div class="striphead">
  <h3>This model at this threshold, on the fixed test split</h3>
  <p>{model_name} · {total:,} held-out messages · threshold {threshold:.2f} · computed live from the saved model</p>
</div>
<div class="tiles">
  <div class="tile"><div class="k">Sensitivity</div><div class="v">{tp / max(tp + fn, 1):.4f}</div></div>
  <div class="tile"><div class="k">Specificity</div><div class="v">{tn / max(tn + fp, 1):.4f}</div></div>
  <div class="tile"><div class="k">Precision</div><div class="v">{tp / max(tp + fp, 1):.4f}</div></div>
  <div class="tile"><div class="k">False positives</div><div class="v err">{fp}</div></div>
  <div class="tile"><div class="k">False negatives</div><div class="v err">{fn}</div></div>
  <div class="tile"><div class="k">Accuracy</div><div class="v">{(tp + tn) / total:.4f}</div></div>
</div>
<div class="foot">
  <span>Every number re-computes when you move the threshold.</span>
  <span>UCI SMS Spam Collection · {facts['cleaned_rows']:,} cleaned messages · train {facts['train_rows']:,} / test {facts['test_rows']:,}</span>
</div>
""",
        unsafe_allow_html=True,
    )

    with st.expander("Text after cleaning (what the model actually sees)"):
        if message.strip():
            st.code(clean_text(message) or "(empty after cleaning)", language=None)
        else:
            st.caption("Type a message to see its cleaned form.")
        if not hasattr(model, "predict_proba"):
            st.caption(
                f"{model_name} has no native probability output, so the score is the sigmoid of its "
                "decision function."
            )

with project_tab:
    spam_pct = facts["spam_rows"] / facts["cleaned_rows"] * 100
    ham_pct = facts["ham_rows"] / facts["cleaned_rows"] * 100
    raw_rows = facts.get("raw_rows", 0)
    st.markdown(
        f"""
<div class="h2" style="margin-top:24px">Dataset information</div>
<div class="dtiles">
  <div class="dtile"><div class="k">Messages (cleaned)</div><div class="v">{facts['cleaned_rows']:,}</div>
    <div class="s">after dedupe and cleaning</div></div>
  <div class="dtile"><div class="k">Spam</div><div class="v">{facts['spam_rows']:,}</div>
    <div class="s"><b>{spam_pct:.1f}%</b> of the corpus</div></div>
  <div class="dtile"><div class="k">Ham</div><div class="v">{facts['ham_rows']:,}</div>
    <div class="s"><b>{ham_pct:.1f}%</b> of the corpus</div></div>
  <div class="dtile"><div class="k">TF-IDF features</div><div class="v">{facts['features']:,}</div>
    <div class="s">fitted on the training split only</div></div>
</div>
<div class="mini">
  <div><span class="k">Train rows</span><span class="v">{facts['train_rows']:,}</span></div>
  <div><span class="k">Test rows</span><span class="v">{facts['test_rows']:,}</span></div>
  <div><span class="k">Average message length</span><span class="v">{int(df['message_clean'].str.split().str.len().mean())} tokens</span></div>
  <div><span class="k">Raw rows</span><span class="v">{raw_rows:,}</span></div>
</div>
<div class="note">Source: UCI SMS Spam Collection (data/SMSSpamCollection), cleaned to data/data_set_clean.csv.
The split in data/common_split_indices.npz is fixed and shared by every model, and the TF-IDF vectorizer in
artifacts/tfidf_vectorizer.pkl was fitted on the training split only.</div>
""",
        unsafe_allow_html=True,
    )

    st.markdown('<div class="h2">Cleaning and preprocessing steps</div>', unsafe_allow_html=True)
    steps = [
        f"Loaded the raw tab-separated file: <b>{raw_rows:,}</b> messages with label and text.",
        f"Removed exact duplicate rows: <b>{facts.get('duplicates_removed', 0):,}</b> removed, "
        f"<b>{raw_rows - facts.get('duplicates_removed', 0):,}</b> left.",
        'Lowercased the text, deleted punctuation, and removed English stopwords while keeping '
        '"not", "no" and "nor" so negation survives.',
        f"Dropped messages that became empty after cleaning: <b>{facts.get('empty_removed', 0):,}</b> removed, "
        f"<b>{facts['cleaned_rows']:,}</b> left.",
        "Mapped the labels to ham = 0 and spam = 1.",
        f"Split the data once into <b>{facts['train_rows']:,}</b> train / <b>{facts['test_rows']:,}</b> test rows "
        "(stratified, random_state = 42) and saved the indices so every model uses the same split.",
        f"Fitted TF-IDF on the training split only: <b>{facts['features']:,}</b> features, saved once and "
        "reused here without refitting.",
    ]
    step_cols = st.columns(2, gap="large")
    for index, step in enumerate(steps, start=1):
        target = step_cols[0] if index <= 4 else step_cols[1]
        with target:
            st.markdown(
                f'<div class="steps"><div class="step"><span class="n">{index}</span><p>{step}</p></div></div>',
                unsafe_allow_html=True,
            )
    if "cleaning_matches" in facts:
        st.markdown(
            f'<div class="note">Check: re-running these cleaning steps on the raw file reproduces the saved '
            f'cleaned text on {facts["cleaning_matches"]:,}/{facts["cleaned_rows"]:,} rows.</div>',
            unsafe_allow_html=True,
        )

    st.markdown('<div class="h2">Model comparison</div>', unsafe_allow_html=True)
    st.markdown(
        f'<div class="note">Every row is scored live from the model file in models/ on the '
        f'{facts["test_rows"]:,} held-out test messages. Train F1 uses the {facts["train_rows"]:,} training '
        f'messages. Gap = Train F1 - Test F1.</div>',
        unsafe_allow_html=True,
    )
    score_columns = ["Accuracy", "Precision", "Sensitivity", "Specificity", "F1", "Train F1", "Gap"]
    header = "".join(f"<th>{column}</th>" for column in score_columns)
    body = ""
    for position, row in comparison.iterrows():
        best_class = ' class="best"' if position == 0 else ""
        badge = '<span class="badge">Best</span>' if position == 0 else ""
        cells = "".join(f"<td>{row[column]:.4f}</td>" for column in score_columns)
        body += f'<tr{best_class}><td>{row["Model"]}{badge}</td>{cells}</tr>'
    best = comparison.iloc[0]
    st.markdown(
        f"""
<table class="cmp">
  <thead><tr><th>Model</th>{header}</tr></thead>
  <tbody>{body}</tbody>
</table>
<div class="bestbar">
  <div>
    <div class="k">Best saved model by test F1</div>
    <div class="v"><b>{best["Model"]}</b> — F1 {best["F1"]:.4f} · sensitivity {best["Sensitivity"]:.4f} · specificity {best["Specificity"]:.4f}</div>
  </div>
  <div class="cm">
    <div><div class="k">TN</div><div class="v">{int(best["TN"])}</div></div>
    <div><div class="k">FP</div><div class="v err">{int(best["FP"])}</div></div>
    <div><div class="k">FN</div><div class="v err">{int(best["FN"])}</div></div>
    <div><div class="k">TP</div><div class="v">{int(best["TP"])}</div></div>
  </div>
</div>
""",
        unsafe_allow_html=True,
    )
