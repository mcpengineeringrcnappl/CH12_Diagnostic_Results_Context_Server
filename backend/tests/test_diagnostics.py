from copy import deepcopy

import pytest

from companion.config import PROFILE, domain
from companion.policy import DomainError


def record():
    return {**deepcopy(PROFILE["records"][0]), "version": 1,
            "source": "sandbox://diagnostics/source", "observed_at": "2026-11-10T00:00:00Z"}


def test_capabilities_have_distinct_typed_contracts():
    outputs = [handler(record()) for handler in domain.CAPABILITIES.values()]
    assert len({type(output) for output in outputs}) == 4
    assert "specimen" not in domain.reference_range(record()).model_dump()
    assert "reference_range" not in domain.specimen_status(record()).model_dump()


def test_longitudinal_sort_and_delta():
    fixture = record()
    fixture["data"]["results"].reverse()
    output = domain.patient_results(fixture)
    assert output.measurements[0].collected_at < output.measurements[-1].collected_at
    assert output.delta == 7


def test_every_observation_unit_is_checked():
    fixture = record()
    fixture["data"]["results"].insert(1, {"value": 5.2, "unit": "mmol/L", "collected_at": "2026-09-20"})
    output = domain.patient_results(fixture)
    assert not output.units_compatible
    assert output.delta is None
    assert not domain.evaluate(fixture, {})["allowed"]


def test_one_observation_has_no_invented_delta():
    fixture = record()
    fixture["data"]["results"] = fixture["data"]["results"][:1]
    assert domain.patient_results(fixture).delta is None


@pytest.mark.parametrize("invalid", ["empty", "date", "nonfinite", "range"])
def test_invalid_source_data_is_a_safe_provider_error(invalid):
    fixture = record()
    if invalid == "empty":
        fixture["data"]["results"] = []
    elif invalid == "date":
        fixture["data"]["results"][0]["collected_at"] = "2026-99-99"
    elif invalid == "nonfinite":
        fixture["data"]["results"][0]["value"] = float("inf")
    else:
        fixture["data"]["reference_range"].update(low=120, high=70)
    with pytest.raises(DomainError) as caught:
        domain.patient_results(fixture)
    assert caught.value.status == 502


def test_retrieval_never_changes_source_data():
    fixture = record()
    before = deepcopy(fixture)
    for handler in domain.CAPABILITIES.values():
        handler(fixture)
    assert fixture == before


def test_report_preserves_source_and_reviewed_template():
    report = domain.report_template(record())
    assert report.version == "1.0"
    assert report.source == "sandbox://diagnostics/source"
    assert "no clinical interpretation" in report.limitation