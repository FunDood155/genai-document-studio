"""API contracts for retrieval and generated answers."""
from typing import Annotated, Literal

from pydantic import AfterValidator, BaseModel, ConfigDict, Field


def question_text(value):
    value.encode("utf-8")
    if not value.strip():
        raise ValueError("Enter a question.")
    return value.strip()


Question = Annotated[str, Field(min_length=1, max_length=2000), AfterValidator(question_text)]
DocumentId = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]


class Contract(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class SearchRequest(Contract):
    question: Question
    top_k: int = Field(default=4, ge=1, le=8)
    document_ids: list[DocumentId] = Field(default_factory=list, max_length=20)


class AskRequest(SearchRequest):
    mode: Literal["rag", "normal"] = "rag"


class Answer(Contract):
    answer: Annotated[str, Field(min_length=1, max_length=10_000), AfterValidator(question_text)]
    insufficient_evidence: bool
    citations: list[str] = Field(max_length=8)
