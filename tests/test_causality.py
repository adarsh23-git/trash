import pytest

pytest.skip("Enable after Lesson 07", allow_module_level=True)


def test_future_tokens_do_not_change_past_outputs():
    # change the last input token; earlier outputs must stay identical
    ...
