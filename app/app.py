import pickle
import datetime
from pathlib import Path
import numpy as np, pandas as pd
import streamlit as st
import plotly.graph_objects as go
import joblib
from scipy.signal import welch
from sklearn.metrics import classification_report
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.recommender import recommend

ROOT = Path(__file__).resolve().parent.parent
FS, WIN_S, STEP_S, BASE_S = 128, 4, 2, 3
CH = ["Fp1","AF3","F3","F7","FC5","FC1","C3","T7","CP5","CP1","P3","P7","PO3","O1","Oz","Pz",
      "Fp2","AF4","Fz","F4","F8","FC6","FC2","Cz","C4","T8","CP6","CP2","P4","P8","PO4","O2"]
BANDS = {"theta": (4, 8), "alpha": (8, 13), "beta": (13, 30), "gamma": (30, 45)}
CLASSES = ["Negative/Low", "Positive/High"]

st.set_page_config(page_title="EEG Emotion Recognition", layout="wide")

@st.cache_resource
def load_bundle():
    return joblib.load(ROOT / "models" / "final_valence_binary_lr.joblib")

@st.cache_data
def load_features():
    return pd.read_parquet(ROOT / "data" / "features.parquet")

@st.cache_data
def load_raw(subject):
    with open(ROOT / "data" / f"{subject}.dat", "rb") as f:
        d = pickle.load(f, encoding="latin1")
    return d["data"][:, :32, :]

bundle, df = load_bundle(), load_features()
feat_cols, pipe = bundle["feat_cols"], bundle["pipeline"]

def proba_for(rows, subject):
    mean, std = bundle["subject_stats"][subject]
    X = ((rows[feat_cols] - mean) / std).values
    return pipe.predict_proba(X)[:, 1]

def log_feedback(log_file, subject, trial, p_val, valence_state, energy_pref, goal, track, artist, feedback):
    record = {
        "timestamp": datetime.datetime.now().isoformat(),
        "subject": subject,
        "trial": trial,
        "p_valence_trial": round(p_val, 4),
        "valence_state": valence_state,
        "energy_pref": energy_pref,
        "goal": goal,
        "track": track,
        "artist": artist,
        "feedback": feedback,
    }
    log_df = pd.DataFrame([record])
    log_file.parent.mkdir(parents=True, exist_ok=True)
    if not log_file.exists():
        log_df.to_csv(log_file, index=False)
    else:
        log_df.to_csv(log_file, mode="a", header=False, index=False)

# ---------------- header & sidebar ----------------
st.title("EEG-Based Emotion Recognition")

sb = st.sidebar
sb.header("Select a sample")
subject = sb.selectbox("Subject", sorted(df["subject_id"].unique()))
ds = df[df["subject_id"] == subject]
trials = sorted(ds["trial_id"].unique())
trial = sb.selectbox("Trial (video)", trials)
dt = ds[ds["trial_id"] == trial].sort_values("window_id")
wins = list(dt["window_id"])
win = sb.selectbox("Window (4 s, 2 s step)", wins)
mode = sb.radio("Prediction mode", ["Whole trial (average of windows)", "Single window"])
chans = sb.multiselect("Channels to plot", CH, default=["F3", "F4", "Pz", "O1"])

# Compute trial-level prediction (|p - 0.5| < 0.05 is uncertain)
p_trial = float(proba_for(dt, subject).mean())
if abs(p_trial - 0.5) < 0.05:
    trial_valence_state = "uncertain"
elif p_trial > 0.5:
    trial_valence_state = "positive"
else:
    trial_valence_state = "negative"

tab1, tab2, tab3, tab4 = st.tabs([
    "Prediction", "Model performance", "About & limitations", "Music recommendation"
])

# ---------------- tab 1 ----------------
with tab1:
    if not (ROOT / "data" / f"{subject}.dat").exists():
        st.error(f"data/{subject}.dat not found")
        st.stop()
    raw = load_raw(subject)
    tpos, wpos = trials.index(trial), wins.index(win)
    start = (BASE_S + wpos * STEP_S) * FS
    seg = raw[tpos, :, start:start + WIN_S * FS]

    c1, c2 = st.columns([3, 2])
    with c1:
        st.subheader("EEG window")
        fig = go.Figure()
        t = np.arange(seg.shape[1]) / FS
        gap = 4 * seg.std() if seg.std() > 0 else 1
        for i, ch in enumerate(chans):
            y = seg[CH.index(ch)]
            fig.add_trace(go.Scatter(x=t, y=y - y.mean() + i * gap, mode="lines", name=ch))
        fig.update_layout(height=380, xaxis_title="seconds", yaxis_visible=False, margin=dict(t=10))
        st.plotly_chart(fig, width="stretch")
    with c2:
        st.subheader("Band power")
        f, psd = welch(seg, fs=FS, nperseg=128, axis=-1)
        fig2 = go.Figure()
        for ch in chans:
            vals = [np.log10(psd[CH.index(ch)][(f >= lo) & (f < hi)].mean() + 1e-12)
                    for lo, hi in BANDS.values()]
            fig2.add_trace(go.Bar(x=list(BANDS), y=vals, name=ch))
        fig2.update_layout(height=380, barmode="group", yaxis_title="log10 mean PSD", margin=dict(t=10))
        st.plotly_chart(fig2, width="stretch")

    # ---- prediction ----
    rows = dt if mode.startswith("Whole") else dt[dt["window_id"] == win]
    p_pos = float(proba_for(rows, subject).mean())
    pred = int(p_pos > 0.5)
    unsure = abs(p_pos - 0.5) < 0.05
    true = int(rows["valence_binary"].iloc[0])

    st.subheader("Prediction")
    m1, m2, m3 = st.columns(3)
    m1.metric("Predicted", "Uncertain" if unsure else CLASSES[pred])
    m2.metric("P(Positive/High)", f"{p_pos:.2f}")
    m3.metric("True label (self-rating)", CLASSES[true])
    st.progress(p_pos)
    st.caption("Probabilities near 0.5 mean the model is unsure; for a weak model most are.")

    pf_loso = ROOT / "reports" / "loso_predictions_valence_binary.csv"
    if pf_loso.exists():
        lp = pd.read_csv(pf_loso)
        sel = lp[lp["key"] == f"{subject}_{trial}"]
        if len(sel):
            p_h = float(sel["proba"].mean())
            st.info(f"Honest check (model trained WITHOUT {subject}): "
                    f"P(Positive/High) = {p_h:.2f} -> "
                    f"{'Uncertain' if abs(p_h - 0.5) < 0.05 else CLASSES[int(p_h > 0.5)]}. "
                    f"This is the number that reflects real performance on a new person.")

    # ---- feature contributions ----
    vt, sc = pipe.named_steps["variancethreshold"], pipe.named_steps["standardscaler"]
    skb, lr = pipe.named_steps["selectkbest"], pipe.named_steps["logisticregression"]
    names = np.array(feat_cols)[vt.get_support()][skb.get_support()]
    mean, std = bundle["subject_stats"][subject]
    x = ((rows[feat_cols] - mean) / std).values.mean(axis=0, keepdims=True)
    z = skb.transform(sc.transform(vt.transform(x)))[0]
    contrib = pd.DataFrame({"feature": names, "standardized value": z,
                            "coefficient": lr.coef_[0], "contribution": z * lr.coef_[0]})
    contrib = contrib.reindex(contrib["contribution"].abs().sort_values(ascending=False).index)
    st.subheader("Features driving this prediction (top 15)")
    st.dataframe(contrib.head(15).round(3), width="stretch", hide_index=True)
    st.caption("Positive contribution pushes toward Positive/High. Correlated features share credit, "
               "so read this as descriptive, not as neuroscience.")

# ---------------- tab 2 ----------------
with tab2:
    st.subheader("Model comparison (all runs)")
    parts = []
    for fpath in sorted((ROOT / "reports").glob("phase3_results_*.csv")):
        d = pd.read_csv(fpath)
        d["setup"] = fpath.stem.replace("phase3_results_", "")
        parts.append(d)
    if parts:
        all_res = pd.concat(parts)
        summ = (all_res.groupby(["setup", "protocol", "model"])[["accuracy", "macro_f1"]]
                .mean().round(3).reset_index())
        st.dataframe(summ, width="stretch", hide_index=True)
        st.caption("'Majority baseline' is what you get by always guessing the most common class. "
                   "Evaluation never mixes windows of one trial across train and test.")
    else:
        st.info("Run notebooks/03_evaluation.py first.")

    st.subheader("Final model: Logistic Regression, binary valence")
    pf = ROOT / "reports" / "loso_predictions_valence_binary.csv"
    if pf.exists():
        p = pd.read_csv(pf)
        st.markdown("**Leave-one-subject-out, window level**")
        st.code(classification_report(p["y"], (p["proba"] > 0.5).astype(int),
                                      target_names=CLASSES, digits=3))
        tt = p.groupby("key").agg(y=("y", "first"), p=("proba", "mean"))
        st.markdown("**Leave-one-subject-out, trial level (average of windows)**")
        st.code(classification_report(tt["y"], (tt["p"] > 0.5).astype(int),
                                      target_names=CLASSES, digits=3))
    else:
        st.info("Append the 'save LOSO predictions' cell to 05_final_model.py and re-run it.")
    g1, g2 = st.columns(2)
    cm = ROOT / "reports" / "figures" / "confusion_matrix_valence_binary.png"
    fi = ROOT / "reports" / "figures" / "feature_importance_valence_binary.png"
    if cm.exists():
        g1.image(str(cm), caption="Confusion matrix (LOSO)")
    if fi.exists():
        g2.image(str(fi), caption="Feature importance (descriptive only)")

# ---------------- tab 3 ----------------
with tab3:
    st.markdown("""
**What this is:** a dataset-based machine-learning prototype. EEG windows from the DEAP dataset
(12 of its 32 subjects) are turned into 449 time- and frequency-domain features and classified
with Logistic Regression, SVM, Random Forest and XGBoost.

**Main findings**
- Binary valence shows a small signal (about 62% within a subject, about 56% window / 59% trial level
  for unseen subjects vs about 53% baseline). Subject-level significance tests are weak.
- Three-class valence and arousal were not better than chance.

**Limitations**
- Only 12 subjects and 40 trials each; strong individual variability.
- The data was band-passed at 4-45 Hz, so the delta band is not available.
- All subjects watched the same 40 videos, so some cross-subject accuracy may reflect the stimuli.
- Scalp gamma power can contain muscle artifacts.
- Not validated clinically; not for diagnosis of any condition.
- Binary valence for unseen subjects (leave-one-subject-out) reached 59.4% trial-level accuracy (56.1% window level) against a per-subject majority baseline of 56.5%. The model was above baseline in 7 of 12 subjects (mean difference +2.9 points, Wilcoxon p = 0.53), so this improvement is not statistically significant. Trial-level accuracy varied between subjects from 45% to 77.5%.
""")

# ---------------- tab 4 ----------------
with tab4:
    st.header("Emotion-Aware Music Recommendation")
    st.info(
        "Arousal is not predicted by the model (no better than chance in our evaluation); "
        "energy is chosen by the user. Recommendations are a demonstration, not a validated mood intervention."
    )

    st.subheader(f"Trial Emotion State ({subject} — Trial {trial})")
    col_s1, col_s2, col_s3 = st.columns(3)
    col_s1.metric("Predicted Valence State", trial_valence_state.capitalize())
    col_s2.metric("Trial P(Positive/High)", f"{p_trial:.2f}")
    true_label = int(dt["valence_binary"].iloc[0])
    col_s3.metric("True Label (Self-Report)", CLASSES[true_label])

    # Controls
    col_in1, col_in2, col_in3 = st.columns(3)
    with col_in1:
        if trial_valence_state == "uncertain":
            valence_state_input = st.selectbox(
                "Current Valence State",
                ["Uncertain", "Negative", "Positive"],
                index=0,
                help="Model confidence is low (|p - 0.5| < 0.05). State your mood or keep neutral options."
            ).lower()
        else:
            valence_state_input = st.selectbox(
                "Current Valence State",
                [trial_valence_state.capitalize(), "Positive" if trial_valence_state == "negative" else "Negative", "Uncertain"],
                index=0
            ).lower()

    with col_in2:
        energy_pref = st.selectbox(
            "Energy Preference",
            ["calm", "medium", "energetic"],
            index=1,
            format_func=lambda x: x.capitalize(),
            help="User-selected energy preference (calm, medium, energetic)."
        )

    with col_in3:
        goal = st.selectbox(
            "Recommendation Goal",
            ["match", "improve"],
            index=0 if valence_state_input == "positive" else 1,
            format_func=lambda x: "Match current mood" if x == "match" else "Improve mood (uplifting)",
            help="Match: keep current valence tone. Improve: transition toward positive valence."
        )

    cat_path = ROOT / "data" / "music_catalog.csv"
    if not cat_path.exists():
        st.error("data/music_catalog.csv not found.")
    else:
        recs, msg = recommend(valence_state_input, energy_pref, goal, cat_path, n=5, return_message=True)
        if valence_state_input == "uncertain" and msg:
            st.warning(f"⚠️ {msg}")

        st.subheader("Recommended Tracks")
        st.caption("Track valence/energy values are illustrative (not official audio analysis).")
        log_file = ROOT / "reports" / "feedback_log.csv"

        for idx, row in recs.iterrows():
            with st.container():
                c_info, c_stats, c_vote = st.columns([4, 3, 2])
                with c_info:
                    st.markdown(f"**{row['track']}** — *{row['artist']}*")
                    st.caption(f"Genre: {row['genre']} | Tempo: {row['tempo_bpm']} BPM")
                with c_stats:
                    st.markdown(f"Valence: **{row['valence']:.2f}** | Energy: **{row['energy']:.2f}**")
                with c_vote:
                    btn_up, btn_down = st.columns(2)
                    up_k = f"up_{subject}_{trial}_{idx}_{row['track']}"
                    down_k = f"down_{subject}_{trial}_{idx}_{row['track']}"
                    if btn_up.button("👍", key=up_k):
                        log_feedback(log_file, subject, trial, p_trial, valence_state_input, energy_pref, goal, row['track'], row['artist'], "thumbs_up")
                        st.success(f"Liked '{row['track']}'! Logged to reports/feedback_log.csv")
                    if btn_down.button("👎", key=down_k):
                        log_feedback(log_file, subject, trial, p_trial, valence_state_input, energy_pref, goal, row['track'], row['artist'], "thumbs_down")
                        st.info(f"Disliked '{row['track']}'! Logged to reports/feedback_log.csv")
                st.divider()
