from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st


st.set_page_config(
    page_title="Negative Emotions in Primiparous Women",
    page_icon="📊",
    layout="centered",
)

FEATURE_NAMES = [
    "Resilience",
    "Family support",
    "Psychological birth trauma",
    "Intrapartum pain",
    "Postpartum pain",
]

CLASS_LABELS = {
    0: "Absence of negative emotions",
    1: "Presence of negative emotions",
}


@st.cache_resource
def load_model():
    model_path = Path(__file__).resolve().parent / "AdaBoost.pkl"
    return joblib.load(model_path)


st.title("Negative Emotions in Primiparous Women")
st.subheader("Individual Prediction")
st.caption(
    "Enter the participant's scores using the same scoring procedures "
    "and units applied during model development."
)

try:
    model = load_model()
except Exception as exc:
    st.error(f"The prediction model could not be loaded: {exc}")
    st.stop()


with st.form("prediction_form"):
    st.markdown("### Participant Characteristics")

    resilience = st.number_input(
        "Resilience",
        value=0.0,
        format="%.2f",
    )

    family_support = st.number_input(
        "Family support",
        value=0.0,
        format="%.2f",
    )

    psychological_birth_trauma = st.number_input(
        "Psychological birth trauma",
        value=0.0,
        format="%.2f",
    )

    intrapartum_pain = st.number_input(
        "Intrapartum pain",
        value=0.0,
        format="%.2f",
    )

    postpartum_pain = st.number_input(
        "Postpartum pain",
        value=0.0,
        format="%.2f",
    )

    submitted = st.form_submit_button(
        "Generate Prediction",
        use_container_width=True,
    )


if submitted:
    features = pd.DataFrame(
        [[
            resilience,
            family_support,
            psychological_birth_trauma,
            intrapartum_pain,
            postpartum_pain,
        ]],
        columns=FEATURE_NAMES,
    )

    try:
        model_input = (
            features
            if hasattr(model, "feature_names_in_")
            else features.to_numpy()
        )

        probabilities = np.asarray(
            model.predict_proba(model_input)[0]
        )
        classes = np.asarray(model.classes_)

        if set(classes.tolist()) != {0, 1}:
            raise ValueError(
                "The model must use class labels 0 and 1."
            )

        predicted_index = int(np.argmax(probabilities))
        predicted_class = int(classes[predicted_index])

        positive_index = int(np.flatnonzero(classes == 1)[0])
        positive_probability = float(probabilities[positive_index])

        st.divider()
        st.subheader("Prediction Results")

        st.metric(
            label="Predicted Probability of Negative Emotions",
            value=f"{positive_probability:.1%}",
        )

        st.markdown(
            f"**Predicted classification:** "
            f"{CLASS_LABELS[predicted_class]} "
            f"(Class {predicted_class})"
        )

        if predicted_class == 1:
            st.info(
                "Based on the entered characteristics, the model predicts "
                "that this primiparous woman experiences negative emotions."
            )
        else:
            st.info(
                "Based on the entered characteristics, the model predicts "
                "that this primiparous woman does not experience "
                "negative emotions."
            )

        st.caption(
            "The predicted classification corresponds to the class "
            "with the highest predicted probability."
        )

        probability_table = pd.DataFrame({
            "Class": [int(label) for label in classes],
            "Outcome": [
                CLASS_LABELS[int(label)] for label in classes
            ],
            "Predicted Probability": [
                f"{probability:.1%}"
                for probability in probabilities
            ],
        })

        st.markdown("#### Class Probabilities")
        st.dataframe(
            probability_table,
            hide_index=True,
            use_container_width=True,
        )

    except Exception as exc:
        st.error(f"The prediction could not be generated: {exc}")
