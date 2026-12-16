import pytest

from jua.weather import Variables


@pytest.mark.parametrize(
    ("variable", "unit"),
    [
        (Variables.PRECIPITATION_AMOUNT_SUM_1H, "mm"),
        (Variables.PRECIPITATION_AMOUNT_SUM_6H, "mm"),
    ],
)
def test_variable_unit(variable: Variables, unit: str) -> None:
    assert variable.unit == unit
