"""PDF source — a single .pdf file or a directory tree of them."""

from pathlib import Path
from typing import Iterator

from .base import Document, Source


class PDFSource(Source):
    def __init__(self, path: str, **kwargs):
        self.path = Path(path)
        self._files = (
            [self.path]
            if self.path.is_file() and self.path.suffix.lower() == ".pdf"
            else sorted(
                p
                for p in self.path.rglob("*")
                if p.suffix.lower() == ".pdf" and p.is_file()
            )
        )

    def __iter__(self) -> Iterator[Document]:
        for pdf in self._files:
            yield Document(id=pdf.stem, path=str(pdf), metadata={"type": "pdf"})

    def __len__(self) -> int:
        return len(self._files)
