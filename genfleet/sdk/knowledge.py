"""Reading a workspace's company knowledge: ``list``, ``read_text``, ``read_bytes``, ``exists``.

A workspace keeps one tree of company files (price lists, policies,
catalogues) and chooses which agents read which folders. On the platform the
files an agent may read are in a read-only folder, ``$KNOWLEDGE_DIR``
(``/knowledge``). An agent the workspace gave no access has no such folder,
and then the knowledge is simply empty: ``list()`` returns ``[]``,
``exists()`` is false and a read raises ``KnowledgeNotFound``. An agent
therefore runs the same with or without access::

    from genfleet.sdk import knowledge

    for path in knowledge.list("prices"):
        text = knowledge.read_text(path)

For a local run, point ``KNOWLEDGE_DIR`` at a folder of your own. When
``KNOWLEDGE_DIR`` is set to something that is not a folder, every call raises
``KnowledgeError``.

A path is relative to the knowledge root, with ``/`` between folders
(``prices/2026.csv``). Paths are compared NFC-normalised and, on the
platform, case-sensitive: ``Prices/2026.csv`` is another file. A local folder
on a filesystem that ignores case (the default on macOS and Windows) finds it
all the same, so write paths exactly as ``list()`` returns them.
A path that is absolute, is longer than 1,024 bytes, has a backslash, a control character, an empty,
``.`` or ``..`` segment or a hidden name (a leading ``.``), or that leads
through a symlink or outside the knowledge folder, is refused with
``KnowledgeError``. Errors name the path and the problem, never a file's
text, so a path a model chose can be passed in as it is.

These are plain file reads: to search by topic, use :mod:`genfleet.sdk.retrieval`.
"""

from __future__ import annotations

import builtins
import errno
import os
import re
import unicodedata
from pathlib import Path, PurePosixPath

#: ``list`` is public but is left out on purpose: a star import would replace
#: the importer's builtin ``list``. Use ``knowledge.list(...)``.
__all__ = [
    "DEFAULT_KNOWLEDGE_DIR",
    "KNOWLEDGE_DIR_ENV",
    "MAX_PATH_BYTES",
    "MAX_READ_BYTES",
    "KnowledgeError",
    "KnowledgeNotFound",
    "exists",
    "read_bytes",
    "read_text",
]

KNOWLEDGE_DIR_ENV = "KNOWLEDGE_DIR"
DEFAULT_KNOWLEDGE_DIR = "/knowledge"

#: The most one read returns. Above the largest file the platform stores
#: (25 MB), so every stored file can be read; it bounds a local folder.
MAX_READ_BYTES = 32 * 1024 * 1024

#: The longest path, in UTF-8 bytes: the platform's own limit for a stored file.
MAX_PATH_BYTES = 1024

_CONTROL = re.compile(r"[\x00-\x1f\x7f-\x9f]")


class KnowledgeError(ValueError):
    """A knowledge path is refused, or a file can't be read.

    The message names the path and the problem, never the file's text.
    """


class KnowledgeNotFound(KnowledgeError):
    """There is no file at that path: it does not exist, or this agent may not read it."""


def _nfc(value: str) -> str:
    return unicodedata.normalize("NFC", value)


def _shown(path: object) -> str:
    """A path as an error shows it: quoted, at most 200 characters."""
    return repr(path[:200]) if isinstance(path, str) else f"a {type(path).__name__}"


def _segments(path: object, *, folder: bool = False) -> builtins.list[str]:
    """The NFC segments of a knowledge path, checked. A folder may be ``""`` and may end in ``/``."""
    if not isinstance(path, str):
        raise KnowledgeError(f"a knowledge path must be a string, not {_shown(path)}")
    if folder:
        if path == "":
            return []
        if not path.startswith("/"):
            path = path.removesuffix("/")
    shown = _shown(path)
    if not path:
        raise KnowledgeError("a knowledge path must not be empty")
    if len(path.encode("utf-8", "surrogatepass")) > MAX_PATH_BYTES:
        raise KnowledgeError(f"{shown} is longer than {MAX_PATH_BYTES} bytes")
    if _CONTROL.search(path) or "\\" in path or path.startswith("/"):
        raise KnowledgeError(f"{shown} is not a plain relative path")
    segments = _nfc(path).split("/")
    if any(
        segment in ("", ".", "..") or segment.startswith(".") for segment in segments
    ):
        raise KnowledgeError(f"{shown} is not a plain relative path")
    return segments


def _root() -> Path | None:
    """The knowledge folder, or None when nothing is mounted (no access, or a local run without one)."""
    named = os.environ.get(KNOWLEDGE_DIR_ENV)
    base = Path(named or DEFAULT_KNOWLEDGE_DIR)
    if base.is_dir():
        return base
    if named:
        raise KnowledgeError(f"the knowledge folder {named[:200]!r} is not a directory")
    return None


#: A name the filesystem cannot hold, or a path through a file: there is no such entry.
_MISSING = (errno.ENOENT, errno.ENOTDIR, errno.ENAMETOOLONG, errno.EINVAL, errno.EILSEQ)


def _child(parent: Path, name: str) -> Path | None:
    """The entry of ``parent`` called ``name``, comparing names NFC-normalised.

    None when there is none. An entry that can't be looked at (no permission)
    raises ``OSError``: unreadable is not the same as missing.
    """
    direct = parent / name
    try:
        os.lstat(direct)
        return direct
    except (UnicodeError, ValueError):
        return None
    except OSError as exc:
        if exc.errno not in _MISSING:
            raise
    with os.scandir(parent) as entries:
        for entry in entries:
            if _nfc(entry.name) == name:
                return Path(entry.path)
    return None


def _locate(segments: builtins.list[str], path: str) -> Path | None:
    """The file or folder at ``segments``, or None when there is none. Refuses symlinks and escapes."""
    root = _root()
    if root is None:
        return None
    try:
        resolved_root = root.resolve()
        current = root
        for segment in segments:
            if not current.is_dir():
                return None
            found = _child(current, segment)
            if found is None:
                return None
            if found.is_symlink():
                raise KnowledgeError(f"{_shown(path)} leads through a symlink")
            current = found
        if not current.resolve().is_relative_to(resolved_root):
            raise KnowledgeError(f"{_shown(path)} is outside the knowledge folder")
        return current
    except KnowledgeError:
        raise
    except (OSError, RuntimeError) as exc:
        raise KnowledgeError(
            f"{_shown(path)} can't be read: {type(exc).__name__}"
        ) from None


def _file(path: str) -> Path:
    found = _locate(_segments(path), path)
    if found is None:
        raise KnowledgeNotFound(f"there is no knowledge file {_shown(path)}")
    if found.is_dir():
        raise KnowledgeError(f"{_shown(path)} is a folder, not a file")
    if not found.is_file():
        raise KnowledgeError(f"{_shown(path)} is not a regular file")
    return found


def _raise(error: OSError) -> None:
    raise error


def _list(folder: str = "") -> builtins.list[str]:
    """The files under ``folder``, as sorted paths relative to the knowledge root.

    It goes through every folder below ``folder``. ``""`` (the default) is the
    whole tree. Each path can be passed to ``read_text`` or ``read_bytes`` as
    it is. A folder that is not there, or that this agent may not read, is
    empty (``[]``); so is everything when the agent has no knowledge. A folder
    may be written with or without a trailing ``/``. Hidden names and symlinks
    are skipped.

    Raises ``KnowledgeError`` for a malformed path, when ``folder`` is a file
    or leads through a symlink, or when a folder under it can't be read.
    """
    segments = _segments(folder, folder=True)
    start = _locate(segments, folder)
    if start is None:
        return []
    if not start.is_dir():
        raise KnowledgeError(f"{_shown(folder)} is a file, not a folder")
    prefix = PurePosixPath(*segments)
    paths = []
    try:
        for current, dirs, files in os.walk(start, followlinks=False, onerror=_raise):
            dirs[:] = [
                d
                for d in dirs
                if not d.startswith(".") and not (Path(current) / d).is_symlink()
            ]
            for name in files:
                full = Path(current) / name
                if name.startswith(".") or full.is_symlink() or not full.is_file():
                    continue
                paths.append(_nfc((prefix / full.relative_to(start)).as_posix()))
    except (OSError, RuntimeError) as exc:
        raise KnowledgeError(
            f"{_shown(folder)} can't be read: {type(exc).__name__}"
        ) from None
    return sorted(paths)


def exists(path: str) -> bool:
    """Whether there is a knowledge file at ``path`` that this agent may read.

    True for a file only: a folder is not a file, so it is false. False when
    the agent has no knowledge. Raises ``KnowledgeError`` for a malformed
    path, one that leads through a symlink, or one that can't be looked at.
    """
    found = _locate(_segments(path), path)
    return found is not None and found.is_file()


def read_bytes(path: str) -> bytes:
    """The bytes of the knowledge file at ``path``.

    Raises ``KnowledgeNotFound`` when there is no such file (or the agent has
    no knowledge), and ``KnowledgeError`` for a malformed path, one that
    leads through a symlink, a folder, a file over ``MAX_READ_BYTES`` or one
    that can't be read.
    """
    full = _file(path)
    try:
        with open(full, "rb") as handle:
            data = handle.read(MAX_READ_BYTES + 1)
    except OSError as exc:
        raise KnowledgeError(
            f"{_shown(path)} can't be read: {type(exc).__name__}"
        ) from None
    if len(data) > MAX_READ_BYTES:
        raise KnowledgeError(f"{_shown(path)} is over {MAX_READ_BYTES} bytes")
    return data


def read_text(path: str) -> str:
    """The text of the knowledge file at ``path``, read as UTF-8 (a leading BOM is dropped).

    Raises as ``read_bytes`` does, and ``KnowledgeError`` when the file is not
    UTF-8 text; read such a file with ``read_bytes``.
    """
    data = read_bytes(path)
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        text = None
    if text is None:
        # Raised outside the handler: a decode error keeps the file's bytes on it.
        raise KnowledgeError(f"{_shown(path)} is not UTF-8 text; use read_bytes")
    return text.removeprefix("\ufeff")


# The reader's public name is ``list``, which hides the builtin for this whole
# module: every function here runs after this line. So nothing in this module
# may call or test against a bare ``list``; use ``builtins.list``, ``sorted``
# or a comprehension.
_list.__name__ = _list.__qualname__ = "list"
list = _list
