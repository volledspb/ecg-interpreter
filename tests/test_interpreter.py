import allure
import pytest

from ecg_interpreter.ecg.interpreter import interpret_ecg
from ecg_interpreter.models.ecg_data import Rhythm, STSegment
from ecg_interpreter.models.interpretation import Diagnosis, Interpretation, Urgency


@allure.feature("Интерпретация ЭКГ")
@allure.story("Диагноз и срочность")
@allure.title("Диагноз {diagnosis.name}: ожидаемая срочность {urgency.name}")
@pytest.mark.parametrize(
    ("reading_fixture", "diagnosis", "urgency"),
    [
        ("normal_reading", Diagnosis.NORMAL, Urgency.NONE),
        ("bradycardia_reading", Diagnosis.BRADYCARDIA, Urgency.PLANNED),
        ("tachycardia_reading", Diagnosis.TACHYCARDIA, Urgency.PLANNED),
        ("arrhythmia_reading", Diagnosis.ARRHYTHMIA, Urgency.PLANNED),
        ("ischemia_reading", Diagnosis.ISCHEMIA, Urgency.PLANNED),
        ("infarction_reading", Diagnosis.INFARCTION, Urgency.URGENT),
        (
            "suspected_infarction_reading",
            Diagnosis.SUSPECTED_INFARCTION,
            Urgency.URGENT,
        ),
        (
            "previous_infarction_reading",
            Diagnosis.PREVIOUS_INFARCTION,
            Urgency.PLANNED,
        ),
    ],
)
def test_interpret_ecg_returns_diagnosis_and_urgency(
    request: pytest.FixtureRequest,
    reading_fixture: str,
    diagnosis: Diagnosis,
    urgency: Urgency,
) -> None:
    reading = request.getfixturevalue(reading_fixture)
    expected = Interpretation(diagnosis, urgency)

    result = interpret_ecg(reading)

    assert result == expected, (
        f"Для {reading_fixture} ожидалось {expected}, получено {result}"
    )


@allure.feature("Интерпретация ЭКГ")
@allure.story("Граничные значения ЧСС")
@allure.title("ЧСС {heart_rate} уд/мин: диагноз {diagnosis.name}, срочность {urgency.name}")
@pytest.mark.parametrize(
    ("heart_rate", "diagnosis", "urgency"),
    [
        (0, Diagnosis.BRADYCARDIA, Urgency.PLANNED),
        (59.9, Diagnosis.BRADYCARDIA, Urgency.PLANNED),
        (60, Diagnosis.NORMAL, Urgency.NONE),
        (100, Diagnosis.NORMAL, Urgency.NONE),
        (100.1, Diagnosis.TACHYCARDIA, Urgency.PLANNED),
        (300, Diagnosis.TACHYCARDIA, Urgency.PLANNED),
    ],
)
def test_interpret_ecg_at_heart_rate_boundaries(
    make_reading, heart_rate: float, diagnosis: Diagnosis, urgency: Urgency
) -> None:
    reading = make_reading(heart_rate=heart_rate)
    expected = Interpretation(diagnosis, urgency)

    result = interpret_ecg(reading)

    assert result == expected, (
        f"При ЧСС {heart_rate} ожидалось {expected}, получено {result}"
    )


@allure.feature("Интерпретация ЭКГ")
@allure.story("Приоритет диагностических правил")
@allure.title("При сочетании признаков приоритет имеет {expected.diagnosis.name}")
@pytest.mark.parametrize(
    ("signs", "expected"),
    [
        pytest.param(
            dict(st_segment=STSegment.ELEVATION, q_wave=True, rhythm=Rhythm.IRREGULAR),
            Interpretation(Diagnosis.INFARCTION, Urgency.URGENT),
            id="infarction-over-arrhythmia",
        ),
        pytest.param(
            dict(st_segment=STSegment.ELEVATION, rhythm=Rhythm.IRREGULAR),
            Interpretation(Diagnosis.SUSPECTED_INFARCTION, Urgency.URGENT),
            id="suspected-infarction-over-arrhythmia",
        ),
        pytest.param(
            dict(st_segment=STSegment.DEPRESSION, rhythm=Rhythm.IRREGULAR, q_wave=True),
            Interpretation(Diagnosis.ISCHEMIA, Urgency.PLANNED),
            id="ischemia-over-arrhythmia-and-q-wave",
        ),
        pytest.param(
            dict(rhythm=Rhythm.IRREGULAR, q_wave=True),
            Interpretation(Diagnosis.ARRHYTHMIA, Urgency.PLANNED),
            id="arrhythmia-over-q-wave",
        ),
        pytest.param(
            dict(q_wave=True, heart_rate=120),
            Interpretation(Diagnosis.PREVIOUS_INFARCTION, Urgency.PLANNED),
            id="previous-infarction-over-tachycardia",
        ),
    ],
)
def test_interpret_ecg_applies_highest_priority_rule(
    make_reading, signs: dict, expected: Interpretation
) -> None:
    reading = make_reading(**signs)

    result = interpret_ecg(reading)

    assert result == expected, (
        f"Нарушен приоритет правил для {signs}: ожидалось {expected}, получено {result}"
    )


@allure.feature("Интерпретация ЭКГ")
@allure.story("Проверка входных данных")
@allure.title("Интерпретация без данных ЭКГ вызывает ValueError")
def test_interpret_ecg_rejects_missing_reading() -> None:
    with pytest.raises(ValueError, match="Данные ЭКГ не могут быть пустыми"):
        interpret_ecg(None)


@allure.feature("Интерпретация ЭКГ")
@allure.story("Проверка входных данных")
@allure.title("Интерпретация ЭКГ с ЧСС {heart_rate} уд/мин вызывает ValueError")
@pytest.mark.parametrize(
    ("heart_rate", "message"),
    [
        pytest.param(-0.1, "не может быть отрицательным", id="below-minimum"),
        pytest.param(300.1, "физиологически невозможно", id="above-maximum"),
    ],
)
def test_interpret_ecg_rejects_out_of_range_heart_rate(
    make_reading, heart_rate: float, message: str
) -> None:
    reading = make_reading(heart_rate=heart_rate)

    with pytest.raises(ValueError, match=message):
        interpret_ecg(reading)
