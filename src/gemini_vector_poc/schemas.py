from typing import Literal
from pydantic import BaseModel, Field

Department = Literal["hr", "finance", "engineering"]
AccessLevel = Literal["public", "confidential"]

class DocumentMetadata(BaseModel):
    department: Department
    year: int = Field(ge=2020, le=2030)
    access_level: AccessLevel = "public"

class DocumentChunk(BaseModel):
    doc_id: str
    text: str
    metadata: DocumentMetadata
    embedding: list[float] = Field(default_factory=list)

class SearchFilter(BaseModel):
    """Jo field None hogi, us par filter nahi lagega."""
    department: Department | None = None
    year: int | None = None
    access_level: AccessLevel | None = None


class SearchResult(BaseModel):
    doc_id: str
    score: float
    text: str
    metadata: DocumentMetadata



