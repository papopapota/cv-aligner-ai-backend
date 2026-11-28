from dataclasses import dataclass
from typing import Literal

DocType = Literal["cv", "job_description"]


@dataclass(frozen=True, slots=True)
class VectorDocument:
    text: str
    doc_type: DocType
    owner_id: str
    section: str = ""
    category: str = ""
    chunk_index: int = 0

    def as_metadata(self) -> dict[str, str | int]:
        metadata: dict[str, str | int] = {
            "doc_type": self.doc_type,
            "owner_id": self.owner_id,
            "section": self.section,
            "category": self.category,
            "chunk_index": self.chunk_index,
        }
        if self.doc_type == "cv":
            metadata["cv_id"] = self.owner_id
        else:
            metadata["job_id"] = self.owner_id
        return metadata


@dataclass(frozen=True, slots=True)
class VectorFilters:
    doc_type: DocType | None = None
    owner_id: str | None = None
    section: str | None = None
    category: str | None = None
