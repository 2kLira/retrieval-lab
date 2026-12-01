"""retrieval-lab: a measured RAG retrieval stack.

>>> from retrieval_lab import RAGIndex
>>> index = RAGIndex.build()
>>> hits = index.retrieve("¿Aceptan cheques?", k=3)
"""

from .chunking import Chunk, load_corpus
from .config import DEFAULT, Config
from .evaluate import Question, load_questions
from .pipeline import RAGIndex
from .retrievers import Hit

__all__ = ["DEFAULT", "Chunk", "Config", "Hit", "Question", "RAGIndex", "load_corpus", "load_questions"]
__version__ = "1.2.0"
