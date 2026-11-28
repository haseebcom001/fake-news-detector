import streamlit as st
import joblib

model = joblib.load('model.pkl')
tfidf = joblib.load('tfidf.pkl')

st.title("Fake News Detector")
text = st.text_area("Paste a news article", height=250)

if st.button("Check"):
    if text.strip() == "":
        st.warning("Paste some text first")
    else:
        pred = model.predict(tfidf.transform([text]))[0]
        if pred == 1:
            st.success("Real News")
        else:
            st.error("Fake News")
