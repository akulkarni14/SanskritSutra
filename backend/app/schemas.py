from typing import Literal
from pydantic import BaseModel, Field, field_validator, model_validator


class QueryRequest(BaseModel):
    query: str = Field(min_length=1, max_length=4000)
    limit: int = Field(default=10, ge=1, le=30)

    @field_validator("query")
    @classmethod
    def valid_query(cls, value: str) -> str:
        if not value.strip() or "\x00" in value:
            raise ValueError("Enter a nonempty query without NUL characters")
        return value.strip()


class AssignmentSearchRequest(QueryRequest):
    input_script: Literal["auto", "iast"] = "auto"
    passage_mode: Literal["original", "chunked", "bilingual"] = "original"

    @model_validator(mode="after")
    def script_consistency(self):
        if self.passage_mode == 'bilingual' and (self.input_script != 'auto' or any('\u0900' <= c <= '\u097f' for c in self.query)):
            raise ValueError('Translation-assisted search expects English input; use window search for Sanskrit')
        if self.input_script == 'iast' and any('\u0900' <= c <= '\u097f' for c in self.query):
            raise ValueError('Select English / Devanagari for Devanagari or mixed-script input')
        return self


class ResearchSearchRequest(QueryRequest):
    method: Literal["bm25", "dense", "hybrid"] = "hybrid"
    collection: Literal["itihasa", "yogasutra"] = "itihasa"


class DocumentAnalysisRequest(BaseModel):
    document_id: str = Field(min_length=8, max_length=64)
    text: str = Field(min_length=1, max_length=100_000)
    method: Literal["bm25", "dense", "hybrid"] = "hybrid"


class ChallengeAttempt(BaseModel):
    option_id: str = Field(min_length=1, max_length=100)
