"""Data models for DocuMind."""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Union
from datetime import datetime
from enum import Enum
import json


class DocumentType(Enum):
    """Supported document types."""
    PDF = "pdf"
    WORD = "word"
    TEXT = "text"
    MARKDOWN = "markdown"
    HTML = "html"
    UNKNOWN = "unknown"


class EntityType(Enum):
    """Types of entities that can be extracted."""
    PERSON = "person"
    ORGANIZATION = "organization"
    LOCATION = "location"
    DATE = "date"
    MONEY = "money"
    PERCENT = "percent"
    PRODUCT = "product"
    EVENT = "event"
    CONCEPT = "concept"
    KEYWORD = "keyword"
    OTHER = "other"


@dataclass
class DocumentChunk:
    """A chunk of text from a document."""
    text: str
    start_pos: int
    end_pos: int
    page_number: Optional[int] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "text": self.text,
            "start_pos": self.start_pos,
            "end_pos": self.end_pos,
            "page_number": self.page_number,
            "metadata": self.metadata,
        }


@dataclass
class Entity:
    """An entity extracted from the document."""
    name: str
    type: EntityType
    occurrences: List[int] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def __post_init__(self):
        if isinstance(self.type, str):
            self.type = EntityType(self.type.lower())
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "name": self.name,
            "type": self.type.value,
            "occurrences": self.occurrences,
            "metadata": self.metadata,
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Entity":
        """Create from dictionary."""
        return cls(
            name=data["name"],
            type=EntityType(data.get("type", "other")),
            occurrences=data.get("occurrences", []),
            metadata=data.get("metadata", {}),
        )


@dataclass
class Relationship:
    """A relationship between two entities."""
    source: str
    target: str
    relation_type: str
    confidence: float = 1.0
    evidence: List[str] = field(default_factory=list)
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "source": self.source,
            "target": self.target,
            "relation_type": self.relation_type,
            "confidence": self.confidence,
            "evidence": self.evidence,
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Relationship":
        """Create from dictionary."""
        return cls(
            source=data["source"],
            target=data["target"],
            relation_type=data["relation_type"],
            confidence=data.get("confidence", 1.0),
            evidence=data.get("evidence", []),
        )


@dataclass
class KeyPoint:
    """A key point extracted from the document."""
    content: str
    importance: float = 1.0
    category: str = "general"
    evidence: str = ""
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "content": self.content,
            "importance": self.importance,
            "category": self.category,
            "evidence": self.evidence,
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "KeyPoint":
        """Create from dictionary."""
        return cls(
            content=data["content"],
            importance=data.get("importance", 1.0),
            category=data.get("category", "general"),
            evidence=data.get("evidence", ""),
        )


@dataclass
class AnalysisResult:
    """Complete analysis result for a document."""
    # Basic info
    filename: str
    document_type: DocumentType
    file_size: int
    
    # Content
    full_text: str
    chunks: List[DocumentChunk] = field(default_factory=list)
    
    # Analysis results
    summary: str = ""
    key_points: List[KeyPoint] = field(default_factory=list)
    entities: List[Entity] = field(default_factory=list)
    relationships: List[Relationship] = field(default_factory=list)
    keywords: List[str] = field(default_factory=list)
    
    # Metadata
    processing_time: float = 0.0
    timestamp: datetime = field(default_factory=datetime.now)
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    # Statistics
    word_count: int = 0
    sentence_count: int = 0
    paragraph_count: int = 0
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "filename": self.filename,
            "document_type": self.document_type.value,
            "file_size": self.file_size,
            "full_text": self.full_text,
            "chunks": [chunk.to_dict() for chunk in self.chunks],
            "summary": self.summary,
            "key_points": [kp.to_dict() for kp in self.key_points],
            "entities": [entity.to_dict() for entity in self.entities],
            "relationships": [rel.to_dict() for rel in self.relationships],
            "keywords": self.keywords,
            "processing_time": self.processing_time,
            "timestamp": self.timestamp.isoformat(),
            "metadata": self.metadata,
            "word_count": self.word_count,
            "sentence_count": self.sentence_count,
            "paragraph_count": self.paragraph_count,
        }
    
    def to_json(self, indent: int = 2) -> str:
        """Convert to JSON string."""
        return json.dumps(self.to_dict(), indent=indent, ensure_ascii=False)
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "AnalysisResult":
        """Create from dictionary."""
        return cls(
            filename=data["filename"],
            document_type=DocumentType(data.get("document_type", "unknown")),
            file_size=data["file_size"],
            full_text=data.get("full_text", ""),
            chunks=[DocumentChunk(**chunk) for chunk in data.get("chunks", [])],
            summary=data.get("summary", ""),
            key_points=[KeyPoint.from_dict(kp) for kp in data.get("key_points", [])],
            entities=[Entity.from_dict(e) for e in data.get("entities", [])],
            relationships=[Relationship.from_dict(r) for r in data.get("relationships", [])],
            keywords=data.get("keywords", []),
            processing_time=data.get("processing_time", 0.0),
            timestamp=datetime.fromisoformat(data["timestamp"]) if "timestamp" in data else datetime.now(),
            metadata=data.get("metadata", {}),
            word_count=data.get("word_count", 0),
            sentence_count=data.get("sentence_count", 0),
            paragraph_count=data.get("paragraph_count", 0),
        )
    
    @classmethod
    def from_json(cls, json_str: str) -> "AnalysisResult":
        """Create from JSON string."""
        return cls.from_dict(json.loads(json_str))


@dataclass
class Config:
    """Configuration for DocuMind."""
    # Chunking settings
    chunk_size: int = 1000
    chunk_overlap: int = 200
    
    # LLM settings
    llm_provider: str = "ollama"  # ollama, openai, anthropic
    llm_model: str = "llama3.2"
    llm_api_key: Optional[str] = None
    llm_base_url: Optional[str] = None
    llm_temperature: float = 0.3
    
    # Analysis settings
    max_entities: int = 100
    max_relationships: int = 200
    min_confidence: float = 0.5
    
    # Output settings
    output_format: str = "json"  # json, markdown, html
    include_full_text: bool = False
    
    # Performance settings
    max_workers: int = 4
    timeout: int = 300
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "chunk_size": self.chunk_size,
            "chunk_overlap": self.chunk_overlap,
            "llm_provider": self.llm_provider,
            "llm_model": self.llm_model,
            "llm_temperature": self.llm_temperature,
            "max_entities": self.max_entities,
            "max_relationships": self.max_relationships,
            "min_confidence": self.min_confidence,
            "output_format": self.output_format,
            "include_full_text": self.include_full_text,
            "max_workers": self.max_workers,
            "timeout": self.timeout,
        }
