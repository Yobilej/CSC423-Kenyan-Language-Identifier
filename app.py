import streamlit as st
import joblib

model = joblib.load('language_model.pkl')

st.title('Kenyan Language Identification System')
st.write('Languages: English, Swahili, Sheng, Luo')

text = st.text_input('Enter short text')

if st.button('Predict'):
    if text.strip():
        pred = model.predict([text])[0]
        st.success(f'Predicted Language: {pred}')
    else:
        st.warning('Please enter text')