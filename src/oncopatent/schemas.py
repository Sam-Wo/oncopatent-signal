"""Pydantic schemas shared across stages."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator

from oncopatent.vocab import normalize_target

Modality = Literal[
    "small_molecule", "mab", "adc", "bispecific", "car_t", "cell_therapy", "vaccine", "rna", "radioligand", "other"
]
ClaimType = Literal["composition_of_matter", "method_of_use", "formulation", "combination", "process"]


class PatentExtraction(BaseModel):
    """Structured facts extracted from abstract + independent claims (spec 4.2)."""

    targets: list[str] = Field(default_factory=list, description="HGNC gene symbols")
    modality: Modality = "other"
    payload: str | None = Field(None, description="ADC payload, ADC only")
    linker: str | None = Field(None, description="ADC linker, ADC only")
    indications: list[str] = Field(default_factory=list, description="cancer types")
    claim_type: ClaimType = "composition_of_matter"
    drug_codes: list[str] = Field(default_factory=list, description='development codes, e.g. "DS-8201"')

    @field_validator("targets", mode="before")
    @classmethod
    def _norm_targets(cls, v):
        out: list[str] = []
        for t in v or []:
            sym = normalize_target(str(t)) or (str(t).upper() if str(t).isupper() else None)
            if sym and sym not in out:
                out.append(sym)
        return out

    @field_validator("payload", "linker", mode="after")
    @classmethod
    def _blank_none(cls, v):
        return v or None

    def model_post_init(self, __context) -> None:
        if self.modality != "adc":
            self.payload = None
            self.linker = None
