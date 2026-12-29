import pytest

from helm.benchmark.metrics.conv_fin_qa_calc_metrics import float_equiv


@pytest.mark.parametrize(
    "answer, reference, expected",
    [
        ("$1,234.50", "1234.5", 1.0),
        ("$1,234.50", "1", 0.0),
        ("1,234", "1,999", 0.0),
        ("-12,345,678.5", "-12345678.5", 1.0),
        ("+1,250e-2", "12.5", 1.0),
        ("-.25", "-0.25", 1.0),
        ("12,34", "1234", 0.0),
        ("1,2345", "1234", 0.0),
        ("1,234,56", "1234", 0.0),
        ("1, 234", "1", 1.0),
    ],
)
def test_float_equiv_thousands_separators(answer: str, reference: str, expected: float):
    assert float_equiv(answer, reference) == expected
