import pytest

pytest.skip("Enable after Lesson 09", allow_module_level=True)


def test_output_shape():
    # logits shape == (batch, tokens, vocab_size)
    ...
