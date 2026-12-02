import pytest


@pytest.mark.skip(reason="Enable after Lesson 07")
def test_future_tokens_do_not_change_past_outputs():
    # change the last input token; earlier outputs must stay identical
    ...