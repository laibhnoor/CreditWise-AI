from typing import Literal

from pydantic import BaseModel, Field


class Applicant(BaseModel):
    """Raw applicant fields, same meaning as the UCI dataset."""
    LIMIT_BAL: float = Field(gt=0, description="Credit limit")
    SEX: Literal[1, 2]
    EDUCATION: int = Field(ge=0, le=6)
    MARRIAGE: int = Field(ge=0, le=3)
    AGE: int = Field(ge=18, le=100)
    PAY_1: int = Field(ge=-2, le=9)
    PAY_2: int = Field(ge=-2, le=9)
    PAY_3: int = Field(ge=-2, le=9)
    PAY_4: int = Field(ge=-2, le=9)
    PAY_5: int = Field(ge=-2, le=9)
    PAY_6: int = Field(ge=-2, le=9)
    BILL_AMT1: float
    BILL_AMT2: float
    BILL_AMT3: float
    BILL_AMT4: float
    BILL_AMT5: float
    BILL_AMT6: float
    PAY_AMT1: float = Field(ge=0)
    PAY_AMT2: float = Field(ge=0)
    PAY_AMT3: float = Field(ge=0)
    PAY_AMT4: float = Field(ge=0)
    PAY_AMT5: float = Field(ge=0)
    PAY_AMT6: float = Field(ge=0)


class Factor(BaseModel):
    feature: str
    label: str
    value: float | int | str | None
    contribution: float
    direction: str


class Prediction(BaseModel):
    id: int | None = None
    probability_of_default: float
    risk_band: Literal["Low", "Medium", "High"]
    decision_threshold: float
    flagged: bool
    top_factors: list[Factor] = []
    model_name: str
    model_created_at: str


class BatchRequest(BaseModel):
    applicants: list[Applicant] = Field(min_length=1, max_length=1000)
