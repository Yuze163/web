from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st


st.set_page_config(page_title="AdaBoost 预测", page_icon="📊")

FEATURE_NAMES = [
    "Resilience",
    "Family support",
    "Psychological birth trauma",
    "Intrapartum pain",
    "Postpartum pain",
]


@st.cache_resource
def load_model():
    model_path = Path(__file__).resolve().parent / "AdaBoost.pkl"
    return joblib.load(model_path)


st.title("AdaBoost 预测")
st.caption("请按模型训练时的计分方式和单位输入各项特征。")

try:
    model = load_model()
except Exception as exc:
    st.error(f"模型加载失败：{exc}")
    st.stop()

with st.form("prediction_form"):
    resilience = st.number_input("心理韧性（Resilience）", value=0.0)
    family_support = st.number_input("家庭支持（Family support）", value=0.0)
    psychological_birth_trauma = st.number_input(
        "心理分娩创伤（Psychological birth trauma）", value=0.0
    )
    intrapartum_pain = st.number_input(
        "分娩期疼痛（Intrapartum pain）", value=0.0
    )
    postpartum_pain = st.number_input(
        "产后疼痛（Postpartum pain）", value=0.0
    )

    submitted = st.form_submit_button("开始预测")

if submitted:
    # 严格保持训练特征顺序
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
        # 训练时使用 DataFrame 的模型保留列名；
        # 训练时使用数组的模型传入数组。
        model_input = (
            features
            if hasattr(model, "feature_names_in_")
            else features.to_numpy()
        )

        probabilities = model.predict_proba(model_input)[0]
        classes = np.asarray(model.classes_)

        # 概率所在列对应 classes_ 中的类别
        predicted_index = int(np.argmax(probabilities))
        predicted_class = classes[predicted_index]

        st.success(f"预测类别：{predicted_class}")
        st.metric(
            "预测类别对应概率",
            f"{probabilities[predicted_index]:.2%}",
        )

        st.subheader("各类别预测概率")
        st.dataframe(
            pd.DataFrame({
                "类别": classes,
                "预测概率": [f"{p:.2%}" for p in probabilities],
            }),
            hide_index=True,
            use_container_width=True,
        )

    except Exception as exc:
        st.error(f"预测失败：{exc}")