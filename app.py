from pathlib import Path
import json
import re
import joblib
import streamlit as st
from transformers import pipeline

ROOT=Path(__file__).resolve().parent
BASELINE=ROOT/'john_baseline'
CONFIG=json.loads((ROOT/'model_config.json').read_text(encoding='utf-8'))

st.set_page_config(page_title='Feedback Emotion Demo',page_icon='💬',layout='centered')
st.title('Feedback Emotion Classifier')
st.caption('Educational prototype. Predictions may be wrong and should not be treated as a person’s true emotional state.')

@st.cache_resource
def load_automl():
    model=joblib.load(BASELINE/'emotion_automl_model.joblib')
    vectorizer=joblib.load(BASELINE/'tfidf_vectorizer.joblib')
    mapping=json.loads((BASELINE/'label_mapping.json').read_text(encoding='utf-8'))
    return model,vectorizer,mapping

@st.cache_resource
def load_hf():
    return pipeline('text-classification',model=CONFIG['model_id'],revision=CONFIG['revision'])

message=st.text_area('Enter a feedback message',height=140,placeholder='For example: I am pleased with the service.')
choice=st.selectbox('Choose a model',['John AutoML','Hugging Face'])
if st.button('Predict emotion',type='primary'):
    if not message.strip():
        st.warning('Please enter a message first.')
    else:
        try:
            if choice=='John AutoML':
                model,vectorizer,mapping=load_automl()
                cleaned=re.sub(r'\s+',' ',message.lower()).strip()
                pred=int(model.predict(vectorizer.transform([cleaned]))[0])
                label=mapping[str(pred)].lower()
                st.success(f'Predicted emotion: {label}')
            else:
                classifier=load_hf()
                result=classifier(message,truncation=True)[0]
                label=str(result['label']).lower()
                st.success(f'Predicted emotion: {label}')
                st.write(f'Model score: {float(result["score"]):.1%}')
            st.caption(f'Model used: {choice}')
        except FileNotFoundError as exc:
            st.error(f'A required model file is missing: {exc.filename}')
        except Exception as exc:
            st.error(f'The prediction could not be completed: {exc}')
