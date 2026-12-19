import pytest

from helm.benchmark.metrics.gpqa_chain_of_thought_metric import extract_answer


@pytest.mark.parametrize(
    "text, expected",
    [
        (r"The final answer is $\boxed{H}$.", "H"),
        ("Reasoning.\n" + r"The final answer is \boxed{J}", "J"),
        (r"The final answer is $\boxed{20}$.", None),
        (r"The final answer is $\boxed{K}$.", None),
        (r"The final answer is $\boxed{A}$ or $\boxed{B}$.", None),
        (r"The final answer is $\boxed{A}$. Actually, I'm unsure.", None),
        (r"The final answer is $\boxed{A}.", None),
        (r"An intermediate variable is $\boxed{A}$.", None),
        (r"The answer is (C). The final answer is $\boxed{A}$.", "C"),
    ],
)
def test_extract_boxed_final_answer(text: str, expected: str | None) -> None:
    assert extract_answer(text) == expected
