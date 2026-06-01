"""DocuMind - Intelligent Document Analyzer with Knowledge Graph Generation.

🧠 DocuMind is a lightweight, powerful tool for analyzing documents,
extracting key information, and generating knowledge graphs.

Example:
    >>> from documind import DocumentAnalyzer
    >>> analyzer = DocumentAnalyzer()
    >>> result = analyzer.analyze("document.pdf")
    >>> print(result.summary)
"""

__version__ = "1.0.0"
__author__ = "DocuMind Team"
__license__ = "MIT"

from documind.analyzer import DocumentAnalyzer
from documind.extractors import TextExtractor, PDFExtractor, WordExtractor
from documind.knowledge_graph import KnowledgeGraphBuilder
from documind.models import AnalysisResult, DocumentChunk, Entity, Relationship

__all__ = [
    "DocumentAnalyzer",
    "TextExtractor",
    "PDFExtractor",
    "WordExtractor",
    "KnowledgeGraphBuilder",
    "AnalysisResult",
    "DocumentChunk",
    "Entity",
    "Relationship",
]
