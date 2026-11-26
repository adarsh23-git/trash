import pytest

pytest.skip("Enable after Lesson 12", allow_module_level=True)


def test_top_k_keeps_only_k_tokens():
    # after top-k filtering only k tokens have non-zero probability
    ...
