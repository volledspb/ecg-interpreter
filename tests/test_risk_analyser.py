import allure
import pytest

from ecg_interpreter.ecg.risk_analyser import risk_score
from ecg_interpreter.models.ecg_data import STSegment


@allure.feature("Расчёт риска")
@allure.story("Формула из описания функции")
@allure.title("Для {reading_fixture} ожидаемый показатель риска — {expected_score}")
@pytest.mark.parametrize(
    ("reading_fixture", "expected_score"),
    [
        ("normal_reading", 0.0),
        ("bradycardia_reading", (25 + 5) * 1.2),
        ("tachycardia_reading", (25 + 5) * 1.2),
        ("arrhythmia_reading", 25 * 1.4),
        ("ischemia_reading", 25 * 1.5),
        ("previous_infarction_reading", 25 * 1.45),
        ("suspected_infarction_reading", 80 * 1.8),
        ("infarction_reading", 80 * 2.0),
    ],
)
def test_risk_score_matches_documented_formula(
    request: pytest.FixtureRequest, reading_fixture: str, expected_score: float
) -> None:
    """Проверяем формулу из docstring и коэффициенты из таблиц риска."""
    reading = request.getfixturevalue(reading_fixture)

    score = risk_score(reading)

    assert score == pytest.approx(expected_score), (
        f"Для {reading_fixture} по формуле (база + компонент ЧСС) × множитель "
        f"ожидался риск {expected_score}, получено {score}"
    )


@allure.feature("Расчёт риска")
@allure.story("Формула из описания функции")
@allure.title("Риск при инфаркте учитывает повышенную ЧСС 120 уд/мин")
def test_risk_score_includes_high_heart_rate_in_infarction_risk(make_reading) -> None:
    reading = make_reading(heart_rate=120, st_segment=STSegment.ELEVATION, q_wave=True)
    expected_score = (80 + 5) * 2.0

    score = risk_score(reading)

    assert score == pytest.approx(expected_score), (
        f"При инфаркте и ЧСС 120 по формуле (80 + 5) × 2 "
        f"ожидался риск {expected_score}, получено {score}"
    )


@allure.feature("Расчёт риска")
@allure.story("Проверка входных данных")
@allure.title("Расчёт риска без данных ЭКГ вызывает ValueError")
def test_risk_score_rejects_missing_reading() -> None:
    with pytest.raises(ValueError, match="Данные ЭКГ не могут быть пустыми"):
        risk_score(None)


@allure.feature("Расчёт риска")
@allure.story("Проверка входных данных")
@allure.title("При признаках инфаркта некорректная ЧСС {heart_rate} вызывает ValueError")
@pytest.mark.parametrize(
    ("heart_rate", "message"),
    [
        pytest.param(None, "Значение ЧСС не может быть пустыми", id="missing"),
        pytest.param(-0.1, "не может быть отрицательным", id="below-minimum"),
        pytest.param(300.1, "физиологически невозможно", id="above-maximum"),
        pytest.param(float("nan"), "должно быть конечным числом", id="nan"),
        pytest.param(float("inf"), "физиологически невозможно", id="positive-infinity"),
        pytest.param(float("-inf"), "не может быть отрицательным", id="negative-infinity"),
    ],
)
def test_risk_score_validates_heart_rate_even_with_infarction_signs(
    make_reading, heart_rate: float | None, message: str
) -> None:
    reading = make_reading(
        heart_rate=heart_rate, st_segment=STSegment.ELEVATION, q_wave=True
    )

    with pytest.raises(ValueError, match=message):
        risk_score(reading)
