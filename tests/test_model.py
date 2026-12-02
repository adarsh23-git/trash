import pytest


@pytest.mark.skip(reason="Enable after Lesson 09")
def test_output_shape():
    # logits shape == (batch, tokens, vocab_size)
    ...