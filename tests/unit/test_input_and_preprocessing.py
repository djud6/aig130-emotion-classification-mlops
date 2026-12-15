"""Text cleaning and input validation (pure functions, no models)."""
import pytest

import predictor


@pytest.mark.parametrize('raw, expected', [
    ('I am HAPPY', 'i am happy'),
    ('  leading and trailing  ', 'leading and trailing'),
    ('tabs\tand\nnew\r\nlines', 'tabs and new lines'),
    ('many     spaces', 'many spaces'),
    ('Punctuation, stays!', 'punctuation, stays!'),  # the vectorizer's token_pattern drops it
    ('already clean', 'already clean'),
])
def test_clean_text(raw, expected):
    assert predictor.clean_text(raw) == expected


def test_clean_text_is_idempotent():
    once = predictor.clean_text('  Mixed   CASE\ttext ')
    assert predictor.clean_text(once) == once


@pytest.mark.parametrize('bad', ['', ' ', '   \t\n  '])
def test_blank_input_rejected(bad):
    with pytest.raises(predictor.InvalidInputError, match='Please enter a message first'):
        predictor.validate_text(bad)


@pytest.mark.parametrize('bad', [None, 42, 3.5, b'bytes', ['a list'], {'text': 'dict'}])
def test_non_text_input_rejected(bad):
    with pytest.raises(predictor.InvalidInputError, match='Input must be text'):
        predictor.validate_text(bad)


def test_input_length_limit():
    limit = predictor.MAX_INPUT_CHARS
    assert predictor.validate_text('a' * limit) == 'a' * limit
    with pytest.raises(predictor.InvalidInputError, match='too long'):
        predictor.validate_text('a' * (limit + 1))


def test_valid_input_returned_unchanged():
    text = '  I am Happy  '
    assert predictor.validate_text(text) == text


def test_invalid_input_error_is_also_value_error():
    # Callers that only know about ValueError still catch it.
    assert issubclass(predictor.InvalidInputError, ValueError)
    assert issubclass(predictor.InvalidInputError, predictor.PredictionError)
