"""Document analyzer for extracting insights and knowledge."""

import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

from documind.extractors import extract_document, get_document_type
from documind.knowledge_graph import KnowledgeGraphBuilder
from documind.llm_client import BaseLLMClient, create_llm_client
from documind.models import (
    AnalysisResult,
    Config,
    DocumentChunk,
    DocumentType,
    Entity,
    EntityType,
    KeyPoint,
    Relationship,
)
from documind.prompts import (
    ENTITY_EXTRACTION_PROMPT,
    KEY_POINTS_PROMPT,
    RELATIONSHIP_EXTRACTION_PROMPT,
    SUMMARY_PROMPT,
)


class DocumentAnalyzer:
    """Main document analyzer class."""

    def __init__(self, config: Optional[Config] = None):
        """Initialize the analyzer.

        Args:
            config: Configuration object. Uses default if not provided.
        """
        self.config = config or Config()
        self.llm_client: Optional[BaseLLMClient] = None
        self.kg_builder = KnowledgeGraphBuilder()

    def _get_llm_client(self) -> BaseLLMClient:
        """Get or create LLM client."""
        if self.llm_client is None:
            self.llm_client = create_llm_client(
                provider=self.config.llm_provider,
                model=self.config.llm_model,
                api_key=self.config.llm_api_key,
                base_url=self.config.llm_base_url,
                temperature=self.config.llm_temperature,
                timeout=self.config.timeout,
            )
        return self.llm_client

    def _extract_keywords(self, text: str, top_n: int = 20) -> List[str]:
        """Extract keywords from text using simple frequency analysis."""
        # Simple keyword extraction based on word frequency
        # Remove common stop words
        stop_words = {
            "the", "a", "an", "is", "are", "was", "were", "be", "been",
            "being", "have", "has", "had", "do", "does", "did", "will",
            "would", "could", "should", "may", "might", "must", "shall",
            "can", "need", "dare", "ought", "used", "to", "of", "in",
            "for", "on", "with", "at", "by", "from", "as", "into",
            "through", "during", "before", "after", "above", "below",
            "between", "under", "and", "but", "or", "yet", "so", "if",
            "because", "although", "though", "while", "where", "when",
            "that", "which", "who", "whom", "whose", "what", "this",
            "these", "those", "i", "you", "he", "she", "it", "we",
            "they", "me", "him", "her", "us", "them", "my", "your",
            "his", "its", "our", "their", "mine", "yours", "hers",
            "ours", "theirs", "myself", "yourself", "himself", "herself",
            "itself", "ourselves", "yourselves", "themselves",
        }

        # Extract words
        words = re.findall(r"\b[a-zA-Z]{3,}\b", text.lower())
        word_freq = {}

        for word in words:
            if word not in stop_words:
                word_freq[word] = word_freq.get(word, 0) + 1

        # Get top keywords
        sorted_words = sorted(word_freq.items(), key=lambda x: x[1], reverse=True)
        return [word for word, freq in sorted_words[:top_n]]

    def _generate_summary(self, text: str, max_length: int = 500) -> str:
        """Generate document summary using LLM."""
        client = self._get_llm_client()

        # Truncate text if too long
        max_chars = 8000
        truncated_text = text[:max_chars] if len(text) > max_chars else text

        prompt = SUMMARY_PROMPT.format(text=truncated_text, max_length=max_length)

        try:
            summary = client.generate(prompt)
            return summary.strip()
        except Exception as e:
            # Fallback: return first few sentences
            sentences = re.split(r"(?<=[.!?])\s+", text)
            fallback = " ".join(sentences[:3])
            return fallback[:max_length] if len(fallback) > max_length else fallback

    def _extract_key_points(self, text: str) -> List[KeyPoint]:
        """Extract key points from document."""
        client = self._get_llm_client()

        # Process in chunks if text is long
        chunk_size = 6000
        if len(text) > chunk_size:
            chunks = [text[i:i+chunk_size] for i in range(0, len(text), chunk_size)]
            all_points = []
            for chunk in chunks[:3]:  # Limit to first 3 chunks
                prompt = KEY_POINTS_PROMPT.format(text=chunk)
                try:
                    response = client.generate_json(prompt)
                    if "key_points" in response:
                        for point_data in response["key_points"]:
                            all_points.append(KeyPoint(
                                content=point_data.get("content", ""),
                                importance=point_data.get("importance", 1.0),
                                category=point_data.get("category", "general"),
                                evidence=point_data.get("evidence", ""),
                            ))
                except Exception:
                    continue
            return all_points[:10]  # Limit to top 10 points
        else:
            prompt = KEY_POINTS_PROMPT.format(text=text)
            try:
                response = client.generate_json(prompt)
                key_points = []
                if "key_points" in response:
                    for point_data in response["key_points"]:
                        key_points.append(KeyPoint(
                            content=point_data.get("content", ""),
                            importance=point_data.get("importance", 1.0),
                            category=point_data.get("category", "general"),
                            evidence=point_data.get("evidence", ""),
                        ))
                return key_points
            except Exception:
                return []

    def _extract_entities(self, text: str) -> List[Entity]:
        """Extract entities from text."""
        client = self._get_llm_client()

        # Process in chunks
        chunk_size = 6000
        all_entities = []

        if len(text) > chunk_size:
            chunks = [text[i:i+chunk_size] for i in range(0, len(text), chunk_size)]
            for i, chunk in enumerate(chunks[:3]):
                prompt = ENTITY_EXTRACTION_PROMPT.format(text=chunk)
                try:
                    response = client.generate_json(prompt)
                    if "entities" in response:
                        for entity_data in response["entities"]:
                            entity = Entity(
                                name=entity_data.get("name", ""),
                                type=EntityType(entity_data.get("type", "other")),
                                occurrences=[i],
                                metadata=entity_data.get("metadata", {}),
                            )
                            # Merge with existing entity if found
                            existing = next((e for e in all_entities if e.name.lower() == entity.name.lower()), None)
                            if existing:
                                existing.occurrences.extend(entity.occurrences)
                            else:
                                all_entities.append(entity)
                except Exception:
                    continue
        else:
            prompt = ENTITY_EXTRACTION_PROMPT.format(text=text)
            try:
                response = client.generate_json(prompt)
                if "entities" in response:
                    for entity_data in response["entities"]:
                        all_entities.append(Entity(
                            name=entity_data.get("name", ""),
                            type=EntityType(entity_data.get("type", "other")),
                            occurrences=[0],
                            metadata=entity_data.get("metadata", {}),
                        ))
            except Exception:
                pass

        return all_entities[:self.config.max_entities]

    def _extract_relationships(self, text: str, entities: List[Entity]) -> List[Relationship]:
        """Extract relationships between entities."""
        if len(entities) < 2:
            return []

        client = self._get_llm_client()

        # Get entity names
        entity_names = [e.name for e in entities[:20]]  # Limit to top 20

        # Process in chunks
        chunk_size = 6000
        all_relationships = []

        if len(text) > chunk_size:
            chunks = [text[i:i+chunk_size] for i in range(0, len(text), chunk_size)]
            for chunk in chunks[:2]:
                prompt = RELATIONSHIP_EXTRACTION_PROMPT.format(
                    text=chunk,
                    entities=", ".join(entity_names)
                )
                try:
                    response = client.generate_json(prompt)
                    if "relationships" in response:
                        for rel_data in response["relationships"]:
                            all_relationships.append(Relationship(
                                source=rel_data.get("source", ""),
                                target=rel_data.get("target", ""),
                                relation_type=rel_data.get("relation_type", "related_to"),
                                confidence=rel_data.get("confidence", 1.0),
                                evidence=rel_data.get("evidence", []),
                            ))
                except Exception:
                    continue
        else:
            prompt = RELATIONSHIP_EXTRACTION_PROMPT.format(
                text=text,
                entities=", ".join(entity_names)
            )
            try:
                response = client.generate_json(prompt)
                if "relationships" in response:
                    for rel_data in response["relationships"]:
                        all_relationships.append(Relationship(
                            source=rel_data.get("source", ""),
                            target=rel_data.get("target", ""),
                            relation_type=rel_data.get("relation_type", "related_to"),
                            confidence=rel_data.get("confidence", 1.0),
                            evidence=rel_data.get("evidence", []),
                        ))
            except Exception:
                pass

        # Filter by confidence
        return [r for r in all_relationships if r.confidence >= self.config.min_confidence][:self.config.max_relationships]

    def _count_stats(self, text: str) -> Dict[str, int]:
        """Count document statistics."""
        # Word count
        words = len(text.split())

        # Sentence count
        sentences = len(re.findall(r"[.!?]+", text))

        # Paragraph count
        paragraphs = len([p for p in text.split("\n\n") if p.strip()])

        return {
            "word_count": words,
            "sentence_count": max(1, sentences),
            "paragraph_count": max(1, paragraphs),
        }

    def analyze(self, file_path: Union[str, Path]) -> AnalysisResult:
        """Analyze a document.

        Args:
            file_path: Path to the document file.

        Returns:
            AnalysisResult containing all analysis data.
        """
        start_time = time.time()
        file_path = Path(file_path)

        if not file_path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")

        # Extract text
        full_text, chunks = extract_document(file_path)

        # Get document type
        doc_type = get_document_type(file_path)

        # Generate summary
        summary = self._generate_summary(full_text)

        # Extract key points
        key_points = self._extract_key_points(full_text)

        # Extract entities
        entities = self._extract_entities(full_text)

        # Extract relationships
        relationships = self._extract_relationships(full_text, entities)

        # Extract keywords
        keywords = self._extract_keywords(full_text)

        # Count statistics
        stats = self._count_stats(full_text)

        # Build knowledge graph
        self.kg_builder.build(entities, relationships)

        # Calculate processing time
        processing_time = time.time() - start_time

        return AnalysisResult(
            filename=file_path.name,
            document_type=doc_type,
            file_size=file_path.stat().st_size,
            full_text=full_text if self.config.include_full_text else "",
            chunks=chunks,
            summary=summary,
            key_points=key_points,
            entities=entities,
            relationships=relationships,
            keywords=keywords,
            processing_time=processing_time,
            word_count=stats["word_count"],
            sentence_count=stats["sentence_count"],
            paragraph_count=stats["paragraph_count"],
        )

    def analyze_text(self, text: str, filename: str = "input.txt") -> AnalysisResult:
        """Analyze raw text.

        Args:
            text: The text to analyze.
            filename: Optional filename for the result.

        Returns:
            AnalysisResult containing all analysis data.
        """
        start_time = time.time()

        # Create chunks
        from documind.extractors import TextExtractor
        extractor = TextExtractor(
            chunk_size=self.config.chunk_size,
            chunk_overlap=self.config.chunk_overlap
        )
        chunks = extractor.create_chunks(text)

        # Generate summary
        summary = self._generate_summary(text)

        # Extract key points
        key_points = self._extract_key_points(text)

        # Extract entities
        entities = self._extract_entities(text)

        # Extract relationships
        relationships = self._extract_relationships(text, entities)

        # Extract keywords
        keywords = self._extract_keywords(text)

        # Count statistics
        stats = self._count_stats(text)

        # Build knowledge graph
        self.kg_builder.build(entities, relationships)

        # Calculate processing time
        processing_time = time.time() - start_time

        return AnalysisResult(
            filename=filename,
            document_type=DocumentType.TEXT,
            file_size=len(text.encode("utf-8")),
            full_text=text if self.config.include_full_text else "",
            chunks=chunks,
            summary=summary,
            key_points=key_points,
            entities=entities,
            relationships=relationships,
            keywords=keywords,
            processing_time=processing_time,
            word_count=stats["word_count"],
            sentence_count=stats["sentence_count"],
            paragraph_count=stats["paragraph_count"],
        )
