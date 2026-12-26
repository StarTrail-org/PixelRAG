"""Local source — a single file or a directory tree; auto-detect file types."""

from pathlib import Path
from typing import Iterator

from .base import Document, Source

EXTENSIONS = {
    ".pdf": "pdf",
    ".html": "web",
    ".htm": "web",
    ".png": "image",
    ".jpg": "image",
    ".jpeg": "image",
    ".md": "text",
    ".txt": "text",
}


class LocalSource(Source):
    def __init__(self, path: str, *, tiles_dir: Path | None = None, **kwargs):
        self.path = Path(path)
        if self.path.is_file():
            self._files = [self.path] if self.path.suffix.lower() in EXTENSIONS else []
            return

        # With --source . the default index lives inside the source. Prune its
        # generated images before sorting and applying the document limit.
        tiles = tiles_dir.resolve() if tiles_dir is not None else None
        self._files = []
        for root, dirs, files in self.path.walk():
            if tiles and tiles.name in dirs and root.resolve() == tiles.parent:
                dirs.remove(tiles.name)
            for name in files:
                file = root / name
                if file.suffix.lower() in EXTENSIONS and file.is_file():
                    self._files.append(file)
        self._files.sort()

    def __iter__(self) -> Iterator[Document]:
        for f in self._files:
            ftype = EXTENSIONS.get(f.suffix.lower(), "unknown")
            if ftype == "web":
                yield Document(
                    id=f.stem,
                    url=f.resolve().as_uri(),
                    metadata={"type": ftype},
                )
            elif ftype == "text":
                yield Document(
                    id=f.stem,
                    path=str(f),
                    metadata={"type": "text", "extension": f.suffix.lower()},
                )
            else:
                yield Document(
                    id=f.stem,
                    path=str(f),
                    metadata={"type": ftype},
                )

    def __len__(self) -> int:
        return len(self._files)
