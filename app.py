import streamlit as st
import torch
from transformers import AutoTokenizer
from modeling_bert import BertForSequenceClassification

MODEL_DIR = "Mimimy/disaster-tweet-bert"

st.set_page_config(page_title="灾难新闻检测", page_icon="📰")
st.title("灾难新闻检测")
st.write("输入英文新闻文本，模型将预测其类别。")

@st.cache_resource
def load_model():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
    model = BertForSequenceClassification.from_pretrained(MODEL_DIR)
    model.eval()
    return tokenizer, model

text = st.text_area("英文新闻文本", height=220, placeholder="Paste a news article here...")

if st.button("检测", type="primary"):
    if not text.strip():
        st.warning("请先输入新闻文本。")
    else:
        with st.spinner("正在分析…"):
            tokenizer, model = load_model()
            inputs = tokenizer(
                text,
                max_length=512,
                truncation=True,
                padding="max_length",
                return_tensors="pt",
            )
            with torch.inference_mode():
                probabilities = torch.softmax(model(**inputs).logits[0], dim=-1)
            labels = ["非灾难相关", "灾难相关"]
            result = {labels[i]: float(probabilities[i]) for i in range(len(labels))}
        predicted = max(result, key=result.get)
        st.subheader(f"预测结果：{predicted}")
        st.bar_chart(result)
        st.caption("类别编号按训练数据 target 的定义解释；请确认 0/1 与真实/虚假的对应关系。")

