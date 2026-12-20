import pytest

from ecg_interpreter.ecg.heart_rate_analyser import analyze_heart_rate
from ecg_interpreter.models.interpretation import Diagnosis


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
