import allure
import pytest

from ecg_interpreter.ecg.heart_rate_analyser import (
    analyze_heart_rate,
    average_heart_rate,
    heart_rate_range,
)
from ecg_interpreter.models.ecg_data import ECGData
from ecg_interpreter.models.interpretation import Diagnosis


@allure.feature("Анализ ЧСС")
@allure.story("Классификация ЧСС")
@allure.title("ЧСС {heart_rate} уд/мин: ожидается {expected_diagnosis.name}")
@pytest.mark.parametrize(
    ("heart_rate", "expected_diagnosis"),
    [
        pytest.param(0, Diagnosis.BRADYCARDIA, id="minimum"),
        pytest.param(0.1, Diagnosis.BRADYCARDIA, id="just-above-minimum"),
        pytest.param(45, Diagnosis.BRADYCARDIA, id="bradycardia"),
        pytest.param(59.9, Diagnosis.BRADYCARDIA, id="just-below-normal"),
        pytest.param(60, Diagnosis.NORMAL, id="lower-normal-bound"),
        pytest.param(60.1, Diagnosis.NORMAL, id="just-above-60"),
        pytest.param(75, Diagnosis.NORMAL, id="normal"),
        pytest.param(99.9, Diagnosis.NORMAL, id="just-below-100"),
        pytest.param(100, Diagnosis.NORMAL, id="upper-normal-bound"),
        pytest.param(100.1, Diagnosis.TACHYCARDIA, id="just-above-normal"),
        pytest.param(150, Diagnosis.TACHYCARDIA, id="tachycardia"),
        pytest.param(299.9, Diagnosis.TACHYCARDIA, id="just-below-maximum"),
        pytest.param(300, Diagnosis.TACHYCARDIA, id="maximum"),
    ],
)
def test_analyze_heart_rate_returns_expected_diagnosis(
    heart_rate: float, expected_diagnosis: Diagnosis
) -> None:
    diagnosis = analyze_heart_rate(heart_rate)

    assert diagnosis == expected_diagnosis, (
        f"При ЧСС {heart_rate} ожидался диагноз {expected_diagnosis}, "
        f"получен {diagnosis}"
    )


@allure.feature("Анализ ЧСС")
@allure.story("Классификация ЧСС")
@allure.title("Некорректная ЧСС {heart_rate} вызывает ValueError")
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
def test_analyze_heart_rate_rejects_invalid_values(
    heart_rate: float | None, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        analyze_heart_rate(heart_rate)


@allure.feature("Анализ ЧСС")
@allure.story("Средняя ЧСС")
@allure.title("Средняя ЧСС для {heart_rates} равна {expected_average} уд/мин")
@pytest.mark.parametrize(
    ("heart_rates", "expected_average"),
    [
        pytest.param([75], 75, id="single-reading"),
        pytest.param([80, 80, 80], 80, id="identical-readings"),
        pytest.param([90, 60, 60], 70, id="duplicates-count-separately"),
        pytest.param([72.1, 73.2], 72.65, id="fractional-average"),
        pytest.param([0, 300], 150, id="minimum-and-maximum"),
    ],
)
def test_average_heart_rate_returns_arithmetic_mean(
    make_dataset, heart_rates: list[float], expected_average: float
) -> None:
    dataset = make_dataset(heart_rates)

    average = average_heart_rate(dataset)

    assert average == pytest.approx(expected_average), (
        f"Для измерений {heart_rates} ожидалась средняя ЧСС {expected_average}, "
        f"получено {average}"
    )


@allure.feature("Анализ ЧСС")
@allure.story("Средняя ЧСС")
@allure.title("Расчёт средней ЧСС для {dataset} вызывает ValueError")
@pytest.mark.parametrize("dataset", [[], None], ids=["empty", "missing"])
def test_average_heart_rate_rejects_empty_or_missing_dataset(
    dataset: list[ECGData] | None,
) -> None:
    with pytest.raises(ValueError, match="Список измерений не может быть пустым"):
        average_heart_rate(dataset)


@allure.feature("Анализ ЧСС")
@allure.story("Диапазон ЧСС")
@allure.title("Минимум и максимум ЧСС для {heart_rates}: {expected_range}")
@pytest.mark.parametrize(
    ("heart_rates", "expected_range"),
    [
        pytest.param([75], (75, 75), id="single-reading"),
        pytest.param([80, 80, 80], (80, 80), id="identical-readings"),
        pytest.param([75, 120, 55, 90], (55, 120), id="unsorted-readings"),
        pytest.param([100.1, 59.9, 100.1], (59.9, 100.1), id="fractional-readings"),
        pytest.param([300, 0], (0, 300), id="minimum-and-maximum"),
    ],
)
def test_heart_rate_range_returns_minimum_and_maximum(
    make_dataset, heart_rates: list[float], expected_range: tuple[float, float]
) -> None:
    dataset = make_dataset(heart_rates)

    result = heart_rate_range(dataset)

    assert result == pytest.approx(expected_range), (
        f"Для измерений {heart_rates} ожидался диапазон ЧСС {expected_range}, "
        f"получено {result}"
    )


@allure.feature("Анализ ЧСС")
@allure.story("Диапазон ЧСС")
@allure.title("Расчёт диапазона ЧСС для {dataset} вызывает {error.__name__}")
@pytest.mark.parametrize(
    ("dataset", "error", "message"),
    [
        pytest.param([], ValueError, "empty", id="empty"),
        pytest.param(None, TypeError, "not iterable", id="missing"),
    ],
)
def test_heart_rate_range_rejects_empty_or_missing_dataset(
    dataset: list[ECGData] | None, error: type[Exception], message: str
) -> None:
    with pytest.raises(error, match=message):
        heart_rate_range(dataset)
