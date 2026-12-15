"""model_config.json loading and validation."""
import pytest

import predictor
from conftest import VALID_CONFIG


def test_project_config_is_valid():
    config = predictor.load_config()
    assert config['model_id'] == 'shivvamm/emotion-distilbert-finetuned'
    assert config['revision'] == 'f2b363b0bcfa07a37d153d2483475c6850b653b6'
    assert config['labels'] == ['sadness', 'joy', 'love', 'anger', 'fear', 'surprise']


def test_valid_config_loads(write_config):
    assert predictor.load_config(write_config(VALID_CONFIG)) == VALID_CONFIG


def test_missing_config_file(tmp_path):
    with pytest.raises(predictor.ConfigError, match='missing: model_config.json'):
        predictor.load_config(tmp_path / 'model_config.json')


@pytest.mark.parametrize('content', ['{not json', '', '{"model_id": "x",}'])
def test_invalid_json(write_config, content):
    with pytest.raises(predictor.ConfigError, match='not valid JSON'):
        predictor.load_config(write_config(content))


@pytest.mark.parametrize('content', ['[]', '"text"', '42'])
def test_config_must_be_object(write_config, content):
    with pytest.raises(predictor.ConfigError, match='JSON object'):
        predictor.load_config(write_config(content))


@pytest.mark.parametrize('key', ['model_id', 'revision', 'labels'])
def test_missing_required_key(write_config, key):
    config = {k: v for k, v in VALID_CONFIG.items() if k != key}
    with pytest.raises(predictor.ConfigError, match=f'missing required keys: {key}'):
        predictor.load_config(write_config(config))


@pytest.mark.parametrize('model_id', ['', '   ', None, 5])
def test_invalid_model_id(write_config, model_id):
    with pytest.raises(predictor.ConfigError, match='model_id'):
        predictor.load_config(write_config({**VALID_CONFIG, 'model_id': model_id}))


@pytest.mark.parametrize('revision', ['main', 'f2b363b', 'F2B363B0BCFA07A37D153D2483475C6850B653B6', '', None])
def test_revision_must_be_pinned_commit(write_config, revision):
    # A branch name or short hash would let the downloaded weights change without notice.
    with pytest.raises(predictor.ConfigError, match='40-character commit hash'):
        predictor.load_config(write_config({**VALID_CONFIG, 'revision': revision}))


@pytest.mark.parametrize('labels', [[], 'joy', ['joy', 'joy'], ['joy', ''], ['joy', 3]])
def test_invalid_labels(write_config, labels):
    with pytest.raises(predictor.ConfigError, match='labels'):
        predictor.load_config(write_config({**VALID_CONFIG, 'labels': labels}))
