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
APP_MODEL_ALLOWLIST = ("Stacking", "LinearSVC", "RandomForest", "MultinomialNB")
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
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=Space+Grotesk:wght@500;600;700&display=swap');
:root { --spam: #FF5347; --ham: #3DDC84; --accent: #C8FF3D;
        --bg: #08090C; --panel: #0E1015; --line: #1C1F26; --line2: #22262F;
        --ink: #F2F4F7; --ink2: #AEB6C6; --mute: #6B7385; --mute2: #8A93A5; }
html, body, .stApp, [data-testid="stAppViewContainer"] { background: var(--bg) !important; }
.stApp { font-family: 'Inter', sans-serif; color: var(--ink); }
.stApp::before { content: ""; position: fixed; top: -260px; left: 40%; width: 900px; height: 520px;
  background: radial-gradient(ellipse at center, rgba(200,255,61,.14), rgba(200,255,61,0) 65%);
  pointer-events: none; z-index: 0; }
header[data-testid="stHeader"] { display: none; }
#MainMenu, footer, [data-testid="stToolbar"] { visibility: hidden; height: 0; }
.block-container { max-width: 1400px; padding: 0 44px 46px !important; }
[data-testid="stVerticalBlock"] { gap: 0.6rem; }
p, li, span, div, label { font-family: 'Inter', sans-serif; }

/* nav */
.nav { height: 74px; display: flex; align-items: center; gap: 26px; border-bottom: 1px solid var(--line); }
.nav .logo { width: 34px; height: 34px; border-radius: 9px; background: var(--accent); color: #08090C;
  display: flex; align-items: center; justify-content: center; font-family: 'Space Grotesk';
  font-weight: 700; font-size: 19px; }
.nav .word { font-family: 'Space Grotesk'; font-weight: 700; font-size: 17px; letter-spacing: .10em; color: var(--ink); }
.nav .word span { color: var(--accent); }
.nav .navright { margin-left: auto; display: flex; align-items: center; gap: 10px; }
.nav .tag { font-size: 11.5px; letter-spacing: .07em; text-transform: uppercase; color: var(--mute2);
  border: 1px solid #262A33; border-radius: 6px; padding: 6px 9px; }
.nav .tag b { color: var(--accent); font-weight: 600; }
.nav .live { display: flex; align-items: center; gap: 7px; font-size: 12px; color: var(--mute2); }
.nav .live i { width: 7px; height: 7px; border-radius: 50%; background: var(--accent);
  box-shadow: 0 0 0 4px rgba(200,255,61,.15); }

.eyebrow { font-size: 11.5px; letter-spacing: .16em; text-transform: uppercase; color: var(--mute);
  font-weight: 600; margin: 26px 0 10px; }
.eyebrow .num { color: var(--accent); letter-spacing: 0; text-transform: none; font-size: 14px;
  font-weight: 600; margin-left: 6px; }

/* tabs as nav pills */
[data-testid="stTabs"] [role="tablist"] { gap: 6px; background: transparent; border-bottom: 1px solid var(--line);
  padding: 10px 0 12px; }
[data-testid="stTab"] { padding: 8px 14px !important; border-radius: 8px; border: 1px solid transparent;
  background: transparent; min-height: 0; }
[data-testid="stTab"] p { font-size: 13px; color: var(--mute2); font-weight: 500; }
[data-testid="stTab"][aria-selected="true"] { background: #15181E; border-color: #262A33; }
[data-testid="stTab"][aria-selected="true"] p { color: var(--ink); }
[data-testid="stTab"] .react-aria-SelectionIndicator { display: none !important; }
[data-testid="stTabs"] [role="tablist"]::after, [data-testid="stTabs"] [role="tablist"]::before { display: none !important; }
[data-testid="stTabPanel"] { padding-top: 0; }

/* message box */
[data-testid="stTextArea"] > div { border: 1px solid var(--line2) !important; border-radius: 18px !important;
  background: var(--panel) !important; box-shadow: none !important; }
[data-testid="stTextArea"] [data-baseweb="textarea"] { background: transparent !important; border: 0 !important; }
[data-testid="stTextArea"] textarea { background: transparent !important; color: #E9ECF2 !important;
  font-family: 'Inter', sans-serif !important; font-size: 19px !important; line-height: 1.62 !important;
  padding: 22px 26px !important; }
[data-testid="stTextArea"] textarea::placeholder { color: #5C6474 !important; }
[data-testid="stTextArea"] > div:focus-within { border-color: rgba(200,255,61,.45) !important; }

/* small action buttons */
.st-key-clearbtn button { background: transparent !important; border: 1px solid #2A2F3A !important;
  border-radius: 999px !important; color: var(--ink2) !important; font-size: 12px !important;
  padding: 0 12px !important; min-height: 32px !important; height: 32px !important; }
.st-key-samplebtn button { background: rgba(200,255,61,.10) !important; border: 1px solid rgba(200,255,61,.35) !important;
  border-radius: 999px !important; color: var(--accent) !important; font-size: 12px !important;
  padding: 0 12px !important; min-height: 32px !important; height: 32px !important; }
.st-key-samplebtn button p { color: var(--accent) !important; }
.st-key-samplebtn button p, .st-key-clearbtn button p { font-size: 12px !important; }
.st-key-samplebtn button:hover, .st-key-clearbtn button:hover { border-color: var(--accent) !important;
  color: var(--accent) !important; }
.st-key-samplebtn button:hover p, .st-key-clearbtn button:hover p { color: var(--accent) !important; }

/* model chips */
[data-testid="stRadioGroup"] { gap: 7px !important; flex-wrap: wrap; }
[data-testid="stRadioOption"] { background: transparent; border: 1px solid #262A33; border-radius: 10px;
  padding: 8px 11px; margin: 0 !important; }
[data-testid="stRadioOption"] > div { gap: 0 !important; }
[data-testid="stRadioOption"] > div > div:not([data-testid="stMarkdownContainer"]) { display: none !important; }
[data-testid="stRadioOption"] p { font-size: 12.5px; color: var(--ink2); font-weight: 500; }
[data-testid="stRadioOption"][data-selected="true"] { background: var(--accent); border-color: var(--accent); }
[data-testid="stRadioOption"][data-selected="true"] p { color: #08090C; font-weight: 600; }

/* slider */
[data-testid="stSlider"] { padding-bottom: 20px; }
[data-testid="stSlider"] [data-testid="stSliderThumbValue"] { display: none; }
[data-testid="stSlider"] [data-testid="stSliderTickBar"] { display: none !important; }
[data-testid="stSlider"] label p { font-size: 11.5px; letter-spacing: .16em; text-transform: uppercase;
  color: var(--mute); font-weight: 600; }
[data-testid="stSlider"] [data-testid="stSliderTickBar"] { margin-top: 2px; }

/* primary CTA */
.stButton button[kind="primary"], .stButton button[data-testid="stBaseButton-primary"] {
  background: var(--accent) !important; color: #08090C !important; border: 0 !important;
  border-radius: 12px !important; font-weight: 700 !important; font-size: 16px !important;
  min-height: 54px !important; box-shadow: none !important; }
.stButton button[kind="primary"]:hover, .stButton button[data-testid="stBaseButton-primary"]:hover {
  background: #d4ff66 !important; color: #08090C !important; }

/* verdict card */
.verdict { background: linear-gradient(160deg, #131720 0%, #0C0E13 60%); border: 1px solid #2A3038;
  border-radius: 18px; padding: 22px 24px 20px; position: relative; overflow: hidden; margin-top: 12px; }
.verdict:after { content: ""; position: absolute; right: -70px; top: -110px; width: 340px; height: 340px;
  background: radial-gradient(circle at 60% 55%, var(--glow, rgba(200,255,61,.16)), transparent 62%); }
.verdict .vtop { display: flex; align-items: center; justify-content: space-between; }
.verdict .vlabel { font-size: 11.5px; letter-spacing: .16em; text-transform: uppercase; color: var(--mute); font-weight: 600; }
.verdict .big { font-family: 'Space Grotesk'; font-weight: 700; font-size: 76px; line-height: .95;
  letter-spacing: -.03em; color: var(--spam); margin-top: 16px; }
.verdict .conf { font-size: 13px; color: var(--mute2); margin-top: 10px; }
.verdict .conf b { color: var(--ink); font-weight: 600; font-size: 15px; }
.verdict .vmeta { display: flex; gap: 8px; margin-top: 18px; }
.verdict .chip2 { flex: 1; background: #0A0C10; border: 1px solid var(--line2); border-radius: 10px; padding: 10px 12px; }
.verdict .chip2 .k { font-size: 10.5px; letter-spacing: .1em; text-transform: uppercase; color: var(--mute); }
.verdict .chip2 .v { font-family: 'Space Grotesk'; font-size: 19px; font-weight: 600; margin-top: 4px; color: #E9ECF2; }
.verdict .chip2 .v.sm { font-size: 16px; }
.verdict.ham .big { color: var(--ham); }
.verdict.empty .vempty { font-size: 15px; color: var(--mute2); margin-top: 16px; line-height: 1.6; }

/* metric strip */
.striphead { display: flex; align-items: baseline; justify-content: space-between; margin-top: 34px;
  border-top: 1px solid var(--line); padding-top: 22px; }
.striphead h3 { font-family: 'Space Grotesk'; font-size: 17px; font-weight: 600; color: var(--ink); }
.striphead p { font-size: 12px; color: var(--mute); }
.cells { display: grid; grid-template-columns: repeat(6, 1fr); margin-top: 18px; border: 1px solid var(--line);
  border-radius: 14px; overflow: hidden; }
.cells.four { grid-template-columns: repeat(4, 1fr); }
.cells .cell { padding: 18px 18px 20px; border-right: 1px solid var(--line); background: #0B0D11; }
.cells .cell:last-child { border-right: 0; }
.cells .cell .k { font-size: 10.5px; letter-spacing: .13em; text-transform: uppercase; color: var(--mute); font-weight: 600; }
.cells .cell .v { font-family: 'Space Grotesk'; font-size: 30px; font-weight: 600; margin-top: 10px;
  letter-spacing: -.01em; font-variant-numeric: tabular-nums; color: var(--ink); }
.cells .cell .s { font-size: 11.5px; color: var(--mute); margin-top: 4px; }
.cells .cell.pos .v { color: var(--accent); }
.cells .cell.neg .v { color: #FF7A59; }
.foot { margin-top: 18px; font-size: 12px; color: #5C6474; display: flex; justify-content: space-between; }

/* second tab text */
.h2 { font-family: 'Space Grotesk'; font-size: 20px; font-weight: 600; color: var(--ink); margin: 34px 0 4px; }
.note { font-size: 12.5px; color: var(--mute); line-height: 1.6; margin: 8px 0 4px; }
.steps { counter-reset: s; margin-top: 10px; }
.steps .step { display: flex; gap: 14px; padding: 12px 0; border-bottom: 1px solid var(--line); font-size: 14px;
  color: var(--ink2); line-height: 1.55; }
.steps .step:last-child { border-bottom: 0; }
.steps .step .n { font-family: 'Space Grotesk'; color: var(--accent); font-weight: 600; min-width: 18px; }
[data-testid="stDataFrame"] { border: 1px solid var(--line); border-radius: 12px; }
[data-testid="stExpander"] details { background: #0B0D11; border: 1px solid var(--line2); border-radius: 12px; }
[data-testid="stExpander"] summary p { font-size: 12.5px; color: var(--mute2); }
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

ranked_models = list(comparison["Model"]) if not comparison.empty else list(models.keys())
st.session_state.setdefault("model_choice", ranked_models[0])
if st.session_state["model_choice"] not in ranked_models:
    st.session_state["model_choice"] = ranked_models[0]

SAMPLE_SPAM = (
    "CONGRATULATIONS! You have won a £2,000 cash prize. Call 09061701461 now to claim your "
    "reward. Claim code KL341. Valid 12 hours only."
)
SAMPLE_HAM = (
    "Hey, are we still meeting at the library at 6? I'll bring the notes from today's lecture."
)


def _set_message(text: str) -> None:
    st.session_state["message_text"] = text


st.markdown(
    f"""
<div class="nav">
  <div class="logo">S</div>
  <div class="word">SPAM<span>/</span>HAM</div>
  <div class="navright">
    <div class="tag">Model <b>{st.session_state["model_choice"]}</b></div>
    <div class="tag">TF-IDF <b>{facts['features']:,}</b></div>
    <div class="live"><i></i>live</div>
  </div>
</div>
""",
    unsafe_allow_html=True,
)

predict_tab, project_tab = st.tabs(["Classifier", "Data & models"])

with predict_tab:
    left, right = st.columns([1.55, 1], gap="large")

    with left:
        st.markdown('<div class="eyebrow">Message to screen</div>', unsafe_allow_html=True)
        message = st.text_area(
            "Message text",
            key="message_text",
            height=190,
            label_visibility="collapsed",
            placeholder="Paste the SMS exactly as received. Links and numbers are kept.",
        )
        bar_left, bar_sample, bar_clear = st.columns([2.4, 1.15, 0.75])
        with bar_left:
            st.markdown(
                f'<div style="font-size:12px;color:#6B7385;padding-top:9px">'
                f'<b style="color:#AEB6C6;font-weight:500">{len(message):,}</b> / 5,000 characters</div>',
                unsafe_allow_html=True,
            )
        with bar_sample:
            with st.container(key="samplebtn"):
                st.button("prize scam sample", on_click=_set_message, args=(SAMPLE_SPAM,))
        with bar_clear:
            with st.container(key="clearbtn"):
                st.button("clear", on_click=_set_message, args=("",))

    with right:
        verdict_slot = st.empty()

    ctl_left, ctl_right = st.columns([1.85, 1], gap="large")

    with ctl_left:
        st.markdown('<div class="eyebrow">Model</div>', unsafe_allow_html=True)
        model_name = st.radio(
            "Model",
            ranked_models,
            horizontal=True,
            key="model_choice",
            label_visibility="collapsed",
        )

    with ctl_right:
        st.markdown(
            f'<div class="eyebrow">Threshold<span class="num">{st.session_state.get("threshold", 0.50):.2f}</span></div>',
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
        classify = st.button("Classify message", type="primary", use_container_width=True)

    model = models[model_name]

    if classify:
        st.session_state["has_result"] = True

    if st.session_state.get("has_result") and not message.strip():
        verdict_slot.markdown(
            '<div class="verdict empty"><div class="vlabel">Verdict</div>'
            '<div class="vempty">The message is empty. Type or paste an SMS first.</div></div>',
            unsafe_allow_html=True,
        )
    elif not st.session_state.get("has_result"):
        verdict_slot.markdown(
            '<div class="verdict empty"><div class="vlabel">Verdict</div>'
            '<div class="vempty">Type a message and press <b style="color:#C8FF3D">Classify message</b>.</div></div>',
            unsafe_allow_html=True,
        )
    else:
        vector = vectorizer.transform([clean_text(message)])
        spam_probability = float(spam_scores(model, vector)[0])
        is_spam = spam_probability >= threshold
        label = "Spam" if is_spam else "Ham"
        confidence = spam_probability if is_spam else 1.0 - spam_probability
        ring = 2 * 3.14159265 * 36
        colour = "var(--spam)" if is_spam else "var(--ham)"
        glow = "rgba(255,83,71,.16)" if is_spam else "rgba(61,220,132,.16)"
        verdict_slot.markdown(
            f"""
<div class="verdict{' ham' if not is_spam else ''}" style="--glow:{glow}">
  <div class="vtop">
    <div class="vlabel">Verdict</div>
    <svg width="86" height="86" viewBox="0 0 86 86">
      <circle cx="43" cy="43" r="36" fill="none" stroke="#1C2028" stroke-width="8"/>
      <circle cx="43" cy="43" r="36" fill="none" stroke="{colour}" stroke-width="8" stroke-linecap="round"
              stroke-dasharray="{ring * confidence:.1f} {ring:.1f}" transform="rotate(-90 43 43)"/>
      <text x="43" y="48" text-anchor="middle" font-family="Space Grotesk" font-size="15" font-weight="600"
            fill="#F2F4F7">{confidence * 100:.1f}%</text>
    </svg>
  </div>
  <div class="big">{label.upper()}</div>
  <div class="conf">confidence <b>{confidence * 100:.1f}%</b> · threshold <b>{threshold:.2f}</b></div>
  <div class="vmeta">
    <div class="chip2"><div class="k">P(spam)</div>
      <div class="v" style="color:{'var(--spam)' if is_spam else '#E9ECF2'}">{spam_probability:.3f}</div></div>
    <div class="chip2"><div class="k">P(ham)</div>
      <div class="v" style="color:{'#E9ECF2' if is_spam else 'var(--ham)'}">{1.0 - spam_probability:.3f}</div></div>
    <div class="chip2"><div class="k">Model</div><div class="v sm">{model_name}</div></div>
  </div>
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
  <h3>{model_name} · threshold {threshold:.2f} · {total:,} held-out messages</h3>
  <p>scored live from the saved model file, not stored numbers</p>
</div>
<div class="cells">
  <div class="cell pos"><div class="k">Sensitivity</div><div class="v">{tp / max(tp + fn, 1):.4f}</div>
    <div class="s">{tp} / {tp + fn} spam caught</div></div>
  <div class="cell pos"><div class="k">Specificity</div><div class="v">{tn / max(tn + fp, 1):.4f}</div>
    <div class="s">{tn} / {tn + fp} ham kept</div></div>
  <div class="cell pos"><div class="k">Precision</div><div class="v">{tp / max(tp + fp, 1):.4f}</div>
    <div class="s">{tp} / {tp + fp} flagged</div></div>
  <div class="cell neg"><div class="k">False positives</div><div class="v">{fp}</div>
    <div class="s">ham marked spam</div></div>
  <div class="cell neg"><div class="k">False negatives</div><div class="v">{fn}</div>
    <div class="s">spam let through</div></div>
  <div class="cell pos"><div class="k">Accuracy</div><div class="v">{(tp + tn) / total:.4f}</div>
    <div class="s">{tp + tn:,} / {total:,} correct</div></div>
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
    st.markdown('<div class="h2">Dataset information</div>', unsafe_allow_html=True)
    spam_pct = facts["spam_rows"] / facts["cleaned_rows"] * 100
    ham_pct = facts["ham_rows"] / facts["cleaned_rows"] * 100
    st.markdown(
        f"""
<div class="cells four">
  <div class="cell pos"><div class="k">Messages (cleaned)</div><div class="v">{facts['cleaned_rows']:,}</div>
    <div class="s">after duplicates and empties</div></div>
  <div class="cell"><div class="k">Spam</div><div class="v">{facts['spam_rows']:,}</div>
    <div class="s">{spam_pct:.1f}% of the corpus</div></div>
  <div class="cell"><div class="k">Ham</div><div class="v">{facts['ham_rows']:,}</div>
    <div class="s">{ham_pct:.1f}% of the corpus</div></div>
  <div class="cell"><div class="k">TF-IDF features</div><div class="v">{facts['features']:,}</div>
    <div class="s">fitted on the training split</div></div>
</div>
<div class="cells four" style="margin-top:14px">
  <div class="cell"><div class="k">Train rows</div><div class="v">{facts['train_rows']:,}</div>
    <div class="s">fixed split, shared by every model</div></div>
  <div class="cell"><div class="k">Test rows</div><div class="v">{facts['test_rows']:,}</div>
    <div class="s">held out, never seen in training</div></div>
  <div class="cell"><div class="k">Average message length</div>
    <div class="v">{int(df['message_clean'].str.split().str.len().mean())}</div>
    <div class="s">tokens after cleaning</div></div>
  <div class="cell"><div class="k">Raw rows</div><div class="v">{facts.get('raw_rows', 'n/a') if isinstance(facts.get('raw_rows'), str) else f"{facts.get('raw_rows', 0):,}"}</div>
    <div class="s">before cleaning</div></div>
</div>
<div class="note">Source: UCI SMS Spam Collection (data/SMSSpamCollection), cleaned to data/data_set_clean.csv.
The split in data/common_split_indices.npz is fixed and shared by every model, and the TF-IDF vectorizer in
artifacts/tfidf_vectorizer.pkl was fitted on the training split only.</div>
""",
        unsafe_allow_html=True,
    )

    st.markdown('<div class="h2">Cleaning and preprocessing steps</div>', unsafe_allow_html=True)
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
    st.markdown(
        '<div class="steps">'
        + "".join(
            f'<div class="step"><span class="n">{number}</span><span>{step}</span></div>'
            for number, step in enumerate(steps, start=1)
        )
        + "</div>",
        unsafe_allow_html=True,
    )
    if "cleaning_matches" in facts:
        st.markdown(
            f'<div class="note">Check: re-running these cleaning steps on the raw file reproduces the saved '
            f'cleaned text on {facts["cleaning_matches"]}/{facts["cleaned_rows"]} rows.</div>',
            unsafe_allow_html=True,
        )

    st.markdown('<div class="h2">Model comparison</div>', unsafe_allow_html=True)
    st.markdown(
        f'<div class="note">Every row is scored live from the model file in models/ on the '
        f'{facts["test_rows"]} held-out test messages. Train F1 uses the {facts["train_rows"]} training '
        f'messages. Gap = Train F1 - Test F1.</div>',
        unsafe_allow_html=True,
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
    st.markdown(
        f'<div class="note">Best saved model by test F1: <b style="color:#F2F4F7">{best["Model"]}</b> '
        f'(F1 {best["F1"]:.4f}, sensitivity {best["Sensitivity"]:.4f}, specificity {best["Specificity"]:.4f}).</div>',
        unsafe_allow_html=True,
    )
