"""Document extractors for various file formats."""

import re
from abc import ABC, abstractmethod
from pathlib import Path
from typing import List, Optional, Union
import io

from documind.models import DocumentChunk, DocumentType


class BaseExtractor(ABC):
    """Base class for document extractors."""
    
    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 200):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
    
    @abstractmethod
    def extract(self, file_path: Union[str, Path]) -> tuple[str, List[DocumentChunk]]:
        """Extract text and chunks from a document.
        
        Args:
            file_path: Path to the document file.
            
        Returns:
            Tuple of (full_text, chunks).
        """
        pass
    
    @abstractmethod
    def can_handle(self, file_path: Union[str, Path]) -> bool:
        """Check if this extractor can handle the given file.
        
        Args:
            file_path: Path to the document file.
            
        Returns:
            True if this extractor can handle the file.
        """
        pass
    
    def create_chunks(self, text: str, page_number: Optional[int] = None) -> List[DocumentChunk]:
        """Create chunks from text.
        
        Args:
            text: The full text to chunk.
            page_number: Optional page number for the text.
            
        Returns:
            List of document chunks.
        """
        chunks = []
        start = 0
        
        # Split by paragraphs first
        paragraphs = re.split(r'\n\s*\n', text)
        current_text = ""
        current_start = 0
        
        for paragraph in paragraphs:
            paragraph = paragraph.strip()
            if not paragraph:
                continue
            
            # If adding this paragraph exceeds chunk size, save current chunk
            if len(current_text) + len(paragraph) > self.chunk_size and current_text:
                chunks.append(DocumentChunk(
                    text=current_text.strip(),
                    start_pos=current_start,
                    end_pos=current_start + len(current_text),
                    page_number=page_number,
                ))
                # Keep overlap
                words = current_text.split()
                overlap_text = " ".join(words[-self.chunk_overlap//10:]) if len(words) > self.chunk_overlap//10 else current_text[-self.chunk_overlap:]
                current_text = overlap_text + "\n\n" + paragraph
                current_start = max(0, start - len(overlap_text))
            else:
                if current_text:
                    current_text += "\n\n"
                current_text += paragraph
            
            start += len(paragraph) + 2
        
        # Add remaining text
        if current_text.strip():
            chunks.append(DocumentChunk(
                text=current_text.strip(),
                start_pos=current_start,
                end_pos=current_start + len(current_text),
                page_number=page_number,
            ))
        
        return chunks


class PDFExtractor(BaseExtractor):
    """Extractor for PDF files."""
    
    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 200):
        super().__init__(chunk_size, chunk_overlap)
        self._pypdf_available = None
    
    def _check_pypdf(self) -> bool:
        """Check if pypdf is available."""
        if self._pypdf_available is None:
            try:
                import pypdf
                self._pypdf_available = True
            except ImportError:
                self._pypdf_available = False
        return self._pypdf_available
    
    def can_handle(self, file_path: Union[str, Path]) -> bool:
        """Check if file is a PDF."""
        return str(file_path).lower().endswith('.pdf')
    
    def extract(self, file_path: Union[str, Path]) -> tuple[str, List[DocumentChunk]]:
        """Extract text from PDF."""
        if not self._check_pypdf():
            raise ImportError("pypdf is required for PDF extraction. Install with: pip install pypdf")
        
        from pypdf import PdfReader
        
        reader = PdfReader(str(file_path))
        full_text = ""
        all_chunks = []
        
        for page_num, page in enumerate(reader.pages, 1):
            text = page.extract_text()
            if text:
                full_text += f"\n\n--- Page {page_num} ---\n\n{text}"
                chunks = self.create_chunks(text, page_num)
                all_chunks.extend(chunks)
        
        return full_text.strip(), all_chunks


class WordExtractor(BaseExtractor):
    """Extractor for Word documents."""
    
    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 200):
        super().__init__(chunk_size, chunk_overlap)
        self._docx_available = None
    
    def _check_docx(self) -> bool:
        """Check if python-docx is available."""
        if self._docx_available is None:
            try:
                import docx
                self._docx_available = True
            except ImportError:
                self._docx_available = False
        return self._docx_available
    
    def can_handle(self, file_path: Union[str, Path]) -> bool:
        """Check if file is a Word document."""
        path = str(file_path).lower()
        return path.endswith('.docx') or path.endswith('.doc')
    
    def extract(self, file_path: Union[str, Path]) -> tuple[str, List[DocumentChunk]]:
        """Extract text from Word document."""
        if not self._check_docx():
            raise ImportError("python-docx is required for Word extraction. Install with: pip install python-docx")
        
        from docx import Document
        
        doc = Document(str(file_path))
        full_text = []
        
        # Extract from paragraphs
        for para in doc.paragraphs:
            if para.text.strip():
                full_text.append(para.text)
        
        # Extract from tables
        for table in doc.tables:
            for row in table.rows:
                row_text = []
                for cell in row.cells:
                    if cell.text.strip():
                        row_text.append(cell.text.strip())
                if row_text:
                    full_text.append(" | ".join(row_text))
        
        text = "\n\n".join(full_text)
        chunks = self.create_chunks(text)
        
        return text, chunks


class TextExtractor(BaseExtractor):
    """Extractor for plain text files."""
    
    def can_handle(self, file_path: Union[str, Path]) -> bool:
        """Check if file is a text file."""
        path = str(file_path).lower()
        text_extensions = ['.txt', '.md', '.markdown', '.rst', '.py', '.js', '.html', '.css', '.json', '.xml', '.yaml', '.yml']
        return any(path.endswith(ext) for ext in text_extensions)
    
    def extract(self, file_path: Union[str, Path]) -> tuple[str, List[DocumentChunk]]:
        """Extract text from text file."""
        encodings = ['utf-8', 'latin-1', 'cp1252', 'gbk', 'gb2312']
        
        for encoding in encodings:
            try:
                with open(file_path, 'r', encoding=encoding) as f:
                    text = f.read()
                break
            except UnicodeDecodeError:
                continue
        else:
            raise ValueError(f"Could not decode file {file_path} with any known encoding")
        
        chunks = self.create_chunks(text)
        return text, chunks


class HTMLExtractor(BaseExtractor):
    """Extractor for HTML files."""
    
    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 200):
        super().__init__(chunk_size, chunk_overlap)
        self._bs4_available = None
    
    def _check_bs4(self) -> bool:
        """Check if beautifulsoup4 is available."""
        if self._bs4_available is None:
            try:
                from bs4 import BeautifulSoup
                self._bs4_available = True
            except ImportError:
                self._bs4_available = False
        return self._bs4_available
    
    def can_handle(self, file_path: Union[str, Path]) -> bool:
        """Check if file is an HTML file."""
        path = str(file_path).lower()
        return path.endswith('.html') or path.endswith('.htm')
    
    def extract(self, file_path: Union[str, Path]) -> tuple[str, List[DocumentChunk]]:
        """Extract text from HTML."""
        if not self._check_bs4():
            raise ImportError("beautifulsoup4 is required for HTML extraction. Install with: pip install beautifulsoup4")
        
        from bs4 import BeautifulSoup
        
        encodings = ['utf-8', 'latin-1', 'cp1252']
        
        for encoding in encodings:
            try:
                with open(file_path, 'r', encoding=encoding) as f:
                    html = f.read()
                break
            except UnicodeDecodeError:
                continue
        else:
            raise ValueError(f"Could not decode file {file_path}")
        
        soup = BeautifulSoup(html, 'html.parser')
        
        # Remove script and style elements
        for script in soup(["script", "style"]):
            script.decompose()
        
        # Get text
        text = soup.get_text()
        
        # Clean up whitespace
        lines = (line.strip() for line in text.splitlines())
        chunks = (phrase.strip() for line in lines for phrase in line.split("  "))
        text = '\n'.join(chunk for chunk in chunks if chunk)
        
        doc_chunks = self.create_chunks(text)
        return text, doc_chunks


class ExtractorRegistry:
    """Registry of document extractors."""
    
    def __init__(self):
        self.extractors: List[BaseExtractor] = []
        self._register_default_extractors()
    
    def _register_default_extractors(self):
        """Register default extractors."""
        self.register(PDFExtractor())
        self.register(WordExtractor())
        self.register(HTMLExtractor())
        self.register(TextExtractor())
    
    def register(self, extractor: BaseExtractor):
        """Register an extractor."""
        self.extractors.append(extractor)
    
    def get_extractor(self, file_path: Union[str, Path]) -> BaseExtractor:
        """Get an extractor for a file.
        
        Args:
            file_path: Path to the document file.
            
        Returns:
            An extractor that can handle the file.
            
        Raises:
            ValueError: If no extractor can handle the file.
        """
        for extractor in self.extractors:
            if extractor.can_handle(file_path):
                return extractor
        
        raise ValueError(f"No extractor available for file: {file_path}")
    
    def extract(self, file_path: Union[str, Path]) -> tuple[str, List[DocumentChunk]]:
        """Extract text from a file using the appropriate extractor.
        
        Args:
            file_path: Path to the document file.
            
        Returns:
            Tuple of (full_text, chunks).
        """
        extractor = self.get_extractor(file_path)
        return extractor.extract(file_path)


# Global registry instance
_registry = ExtractorRegistry()


def extract_document(file_path: Union[str, Path]) -> tuple[str, List[DocumentChunk]]:
    """Extract text and chunks from a document.
    
    Args:
        file_path: Path to the document file.
        
    Returns:
        Tuple of (full_text, chunks).
    """
    return _registry.extract(file_path)


def get_document_type(file_path: Union[str, Path]) -> DocumentType:
    """Get the document type from a file path.
    
    Args:
        file_path: Path to the document file.
        
    Returns:
        Document type.
    """
    path = str(file_path).lower()
    
    if path.endswith('.pdf'):
        return DocumentType.PDF
    elif path.endswith('.docx') or path.endswith('.doc'):
        return DocumentType.WORD
    elif path.endswith('.md') or path.endswith('.markdown'):
        return DocumentType.MARKDOWN
    elif path.endswith('.html') or path.endswith('.htm'):
        return DocumentType.HTML
    elif path.endswith('.txt'):
        return DocumentType.TEXT
    else:
        return DocumentType.UNKNOWN
