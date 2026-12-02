import pytest


@pytest.mark.skip(reason="Enable after Lesson 12")
def test_top_k_keeps_only_k_tokens():
    # after top-k filtering only k tokens have non-zero probability
    ...