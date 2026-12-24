import sys
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).parent))
from inference import ComplaintClassifier, preprocess  # noqa: E402

MODEL_DIR = Path(__file__).parent / "model"

EXAMPLES = {
    "Debt I do not owe (fictional)": "A company keeps calling me about a debt that I do not owe. I never opened this account. "
    "I asked them to send proof of the debt in writing but I have not received anything.",
    "Letter missing information (fictional)": "I received a letter saying I owe money, but it does not say who the original creditor is "
    "or how much the balance was when the account was placed with collections.",
    "Threats (fictional)": "The collector told me they would sue me and take money from my paycheck unless I paid "
    "the full amount by the end of the day.",
}

st.set_page_config(page_title="Debt collection complaint classifier", layout="centered")


@st.cache_resource(show_spinner="Loading model...")
def load_model():
    return ComplaintClassifier(MODEL_DIR)


clf = load_model()
meta = clf.meta

st.title("Debt collection complaint classifier")
st.caption("Research prototype. Predicts the CFPB issue category of a debt collection complaint narrative.")

tab_classify, tab_about = st.tabs(["Classify", "About"])

with tab_classify:
    choice = st.selectbox("Start from a fictional example (optional)", ["(none)"] + list(EXAMPLES))
    text = st.text_area("Complaint narrative", value=EXAMPLES.get(choice, ""), height=200,
                        help="Do not paste real personal information.")
    run = st.button("Classify")

    if run:
        if not text.strip():
            st.warning("Please enter a complaint narrative.")
        else:
            probs = clf.predict([text])[0]
            order = probs.argsort()[::-1]
            top = order[0]

            st.subheader(clf.classes[top])
            st.metric("Calibrated confidence", f"{probs[top]:.0%}")

            if probs[top] < meta["low_confidence_threshold"]:
                st.info("Low confidence. This narrative may fit several categories, and the consumer-selected "
                        "label for a complaint like this could reasonably differ.")
            if clf.is_truncated(text):
                st.warning("Long narrative: only the first part (about 256 word pieces) is used by the model.")

            top3 = pd.DataFrame({"Category": [clf.classes[i] for i in order[:3]],
                                 "Probability": [f"{probs[i]:.1%}" for i in order[:3]]})
            st.table(top3)

            chart = pd.Series(probs, index=clf.classes).sort_values(ascending=True)
            st.bar_chart(chart, horizontal=True)

with tab_about:
    st.markdown(
        f"""
**Model.** Frozen `{meta['encoder']}` sentence embeddings with a small neural head, trained with a
class-normalised confidence-weighted loss (down-weights training examples whose given label the model doubts).

**Training data.** {meta['trained_on']}

**Reported performance** (single seed, evaluated on held-out 2025 complaints):
Macro-F1 {meta['test_macro_f1_2025']:.3f}, accuracy {meta['test_accuracy_2025']:.3f},
top-3 accuracy {meta['test_top3_accuracy_2025']:.3f}. See the research report for multi-seed results and confidence intervals.

**Probabilities** are temperature-scaled using 2024 validation data (T = {meta['temperature']:.2f}).

**Limitations**
- Issue categories are chosen by consumers and overlap heavily, so labels are noisy and some categories are hard to separate.
- Trained on 2024 complaints; performance drops on 2025 text because language and category mix change over time.
- Rare categories have much lower F1 than the largest category.
- Accuracy on held-out 2025 complaints was about 57% for narratives under 100 words and about 49% for narratives of 200 words or more.
- Not for legal, compliance or enforcement decisions. Do not enter real personal information.
"""
    )
