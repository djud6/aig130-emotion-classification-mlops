"""Streamlit smoke tests that drive app.py with the REAL models (no mocks)."""
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from conftest import ROOT

APP = str(ROOT / 'app.py')


@pytest.fixture(autouse=True)
def fresh_cache():
    st.cache_resource.clear()
    yield
    st.cache_resource.clear()


def predict(text, choice):
    at = AppTest.from_file(APP, default_timeout=600).run()
    at.text_area[0].input(text)
    at.selectbox[0].select(choice)
    at.button[0].click()
    return at.run()


@pytest.mark.integration
def test_app_real_automl_prediction():
    at = predict('i am happy with the result.', 'John AutoML')
    assert not at.exception and not at.error
    assert at.success[0].value == 'Predicted emotion: joy'
    assert 'Model used: John AutoML' in [c.value for c in at.caption]


@pytest.mark.hf
def test_app_real_hf_prediction():
    at = predict('i am happy with the result.', 'Hugging Face')
    assert not at.exception and not at.error
    assert at.success[0].value == 'Predicted emotion: joy'
    assert 'Model score: 97.5%' in [m.value for m in at.markdown]
