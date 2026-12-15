import streamlit as st

import predictor

st.set_page_config(page_title='Feedback Emotion Demo',page_icon='💬',layout='centered')
st.title('Feedback Emotion Classifier')
st.caption('Educational prototype. Predictions may be wrong and should not be treated as a person’s true emotional state.')

try:
    CONFIG=predictor.load_config()
except predictor.ConfigError as exc:
    st.error(str(exc))
    st.stop()

@st.cache_resource
def load_automl():
    return predictor.load_automl_artifacts(labels=CONFIG['labels'])

@st.cache_resource
def load_hf():
    return predictor.load_hf_classifier(CONFIG)

message=st.text_area('Enter a feedback message',height=140,placeholder='For example: I am pleased with the service.')
choice=st.selectbox('Choose a model',['John AutoML','Hugging Face'])
if st.button('Predict emotion',type='primary'):
    if not message.strip():
        st.warning('Please enter a message first.')
    else:
        try:
            if choice=='John AutoML':
                model,vectorizer,mapping=load_automl()
                result=predictor.predict_automl(message,model,vectorizer,mapping,CONFIG['labels'])
                st.success(f'Predicted emotion: {result["label"]}')
            else:
                result=predictor.predict_hf(message,load_hf(),CONFIG['labels'])
                st.success(f'Predicted emotion: {result["label"]}')
                st.write(f'Model score: {result["score"]:.1%}')
            st.caption(f'Model used: {choice}')
        except predictor.PredictionError as exc:
            st.error(str(exc))
        except Exception as exc:
            st.error(f'The prediction could not be completed: {exc}')
