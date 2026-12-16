import pytest

from jua.weather import Variables


@pytest.mark.parametrize(
    ("variable", "unit"),
    [
        (Variables.PRECIPITATION_AMOUNT_SUM_1H, "mm"),
        (Variables.PRECIPITATION_AMOUNT_SUM_6H, "mm"),
        (Variables.RELATIVE_HUMIDITY_AT_HEIGHT_LEVEL_2M, "[0,1]"),
    ],
)
def test_variable_unit(variable: Variables, unit: str) -> None:
    assert variable.unit == unit
