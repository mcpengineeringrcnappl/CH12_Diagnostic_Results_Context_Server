"""Typed, read-only diagnostic capabilities; never diagnose or recommend treatment."""

from datetime import date

from pydantic import BaseModel, ConfigDict, Field, model_validator

from companion.policy import DomainError


class DiagnosticContract(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class Measurement(DiagnosticContract):
    value: float
    unit: str = Field(min_length=1, max_length=32)
    collected_at: date


class ReferenceRange(DiagnosticContract):
    low: float
    high: float
    unit: str = Field(min_length=1, max_length=32)

    @model_validator(mode="after")
    def ordered(self):
        if self.low > self.high:
            raise ValueError("Reference range endpoints are reversed")
        return self


class Specimen(DiagnosticContract):
    id: str
    state: str
    collected_at: date


class DiagnosticData(DiagnosticContract):
    test: str
    reference_range: ReferenceRange
    results: list[Measurement] = Field(min_length=1, max_length=1000)
    specimen: Specimen


class PatientResults(DiagnosticContract):
    patient_token: str
    encounter: str
    test: str
    measurements: list[Measurement]
    units_compatible: bool
    delta: float | None
    source: str
    observed_at: str
    limitation: str = "Synthetic descriptive observations only; not a diagnosis or treatment recommendation."


class DiagnosticReport(DiagnosticContract):
    template: str = "longitudinal-result"
    version: str = "1.0"
    patient_token: str
    encounter: str
    title: str
    rows: list[Measurement]
    source: str
    limitation: str = "Reviewed synthetic report format; no clinical interpretation is generated."


class RangeResult(DiagnosticContract):
    test: str
    reference_range: ReferenceRange
    source: str
    limitation: str = "Synthetic reference interval, not a population-specific clinical reference."


class SpecimenResult(DiagnosticContract):
    patient_token: str
    encounter: str
    specimen: Specimen
    source: str
    observed_at: str


def validated_data(record):
    try:
        return DiagnosticData.model_validate(record["data"])
    except ValueError as error:
        raise DomainError("invalid_diagnostic_data", "Diagnostic source data failed its typed contract.", 502) from error


def patient_results(record):
    data = validated_data(record)
    measurements = sorted(data.results, key=lambda item: item.collected_at)
    compatible = all(item.unit == data.reference_range.unit for item in measurements)
    delta = round(measurements[-1].value - measurements[0].value, 4) if compatible and len(measurements) > 1 else None
    return PatientResults(patient_token=record["subject"], encounter=record["encounter"], test=data.test,
                          measurements=measurements, units_compatible=compatible, delta=delta,
                          source=record["source"], observed_at=record["observed_at"])


def report_template(record):
    data = validated_data(record)
    return DiagnosticReport(patient_token=record["subject"], encounter=record["encounter"],
                            title=data.test + " / synthetic longitudinal report",
                            rows=sorted(data.results, key=lambda item: item.collected_at), source=record["source"])


def reference_range(record):
    data = validated_data(record)
    return RangeResult(test=data.test, reference_range=data.reference_range, source=record["source"])


def specimen_status(record):
    data = validated_data(record)
    return SpecimenResult(patient_token=record["subject"], encounter=record["encounter"],
                          specimen=data.specimen, source=record["source"], observed_at=record["observed_at"])


CAPABILITIES = {
    "patient_scoped_result_resources": patient_results,
    "report_templates": report_template,
    "reference_range_lookup": reference_range,
    "specimen_status": specimen_status,
}


def evaluate_capability(record, capability, parameters):
    if parameters:
        raise DomainError("validation", "Diagnostic retrieval accepts no undeclared parameters.", 422)
    if capability not in CAPABILITIES:
        raise DomainError("unknown_capability", "Unknown diagnostic capability.", 404)
    output = CAPABILITIES[capability](record)
    allowed = not isinstance(output, PatientResults) or output.units_compatible
    return {"allowed": allowed, "summary": f"{capability}: authorized typed diagnostic context retrieved.",
            "facts": output.model_dump(mode="json"), "proposed_patch": {}}


def evaluate(record, parameters):
    return evaluate_capability(record, "patient_scoped_result_resources", parameters)
