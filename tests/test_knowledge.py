"""``genfleet.sdk.knowledge``: reading a workspace's company knowledge by path."""

from __future__ import annotations

import os
import typing
import unicodedata
from pathlib import Path

import pytest

from genfleet.sdk import knowledge
from genfleet.sdk.knowledge import (
    KNOWLEDGE_DIR_ENV,
    MAX_READ_BYTES,
    KnowledgeError,
    KnowledgeNotFound,
)


def _tree(root: Path, files: dict[str, bytes | str]) -> Path:
    for rel, body in files.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(body, str):
            path.write_text(body, encoding="utf-8")
        else:
            path.write_bytes(body)
    return root


@pytest.fixture
def mounted(tmp_path, monkeypatch) -> Path:
    root = _tree(
        tmp_path / "knowledge",
        {
            "about.md": "We sell air conditioners.",
            "prices/2026.csv": "model,price\nA1,100\n",
            "prices/old/2025.csv": "model,price\nA1,90\n",
            "policies/returns.md": "Thirty days.",
            "catalogue.pdf": b"%PDF-1.7\x00\xff\xfe",
        },
    )
    monkeypatch.setenv(KNOWLEDGE_DIR_ENV, str(root))
    return root


@pytest.fixture
def not_mounted(tmp_path, monkeypatch) -> None:
    """No access: the variable is unset and the default folder is absent."""
    monkeypatch.delenv(KNOWLEDGE_DIR_ENV, raising=False)
    monkeypatch.setattr(knowledge, "DEFAULT_KNOWLEDGE_DIR", str(tmp_path / "absent"))


# -- list -----------------------------------------------------------------


def test_list_returns_every_file_sorted_and_relative_to_the_root(mounted):
    assert knowledge.list() == [
        "about.md",
        "catalogue.pdf",
        "policies/returns.md",
        "prices/2026.csv",
        "prices/old/2025.csv",
    ]


@pytest.mark.parametrize("folder", ["prices", "prices/"])
def test_list_of_a_folder_goes_through_its_subfolders(mounted, folder):
    assert knowledge.list(folder) == ["prices/2026.csv", "prices/old/2025.csv"]


def test_listed_paths_can_be_read_as_they_are(mounted):
    for path in knowledge.list():
        assert knowledge.exists(path)
        assert isinstance(knowledge.read_bytes(path), bytes)


def test_a_missing_folder_is_empty(mounted):
    assert knowledge.list("contracts") == []
    assert knowledge.list("prices/2027") == []


def test_list_of_a_file_is_refused(mounted):
    with pytest.raises(KnowledgeError, match="is a file, not a folder"):
        knowledge.list("about.md")


def test_list_skips_hidden_names_and_symlinks(mounted, tmp_path):
    _tree(mounted, {".hidden.md": "x", ".git/config": "x"})
    outside = _tree(tmp_path / "outside", {"secret.md": "secret"})
    os.symlink(outside / "secret.md", mounted / "link.md")
    os.symlink(outside, mounted / "linked")
    assert "link.md" not in knowledge.list()
    assert not any(p.startswith((".", "linked")) for p in knowledge.list())


# -- no knowledge ---------------------------------------------------------


def test_an_agent_without_knowledge_reads_an_empty_tree(not_mounted):
    assert knowledge.list() == []
    assert knowledge.list("prices") == []
    assert knowledge.exists("about.md") is False
    with pytest.raises(KnowledgeNotFound):
        knowledge.read_text("about.md")
    with pytest.raises(KnowledgeNotFound):
        knowledge.read_bytes("about.md")


def test_the_default_folder_present_but_empty_is_an_empty_tree(tmp_path, monkeypatch):
    # On the platform the default folder is always there; without access it is empty.
    monkeypatch.delenv(KNOWLEDGE_DIR_ENV, raising=False)
    monkeypatch.setattr(knowledge, "DEFAULT_KNOWLEDGE_DIR", str(tmp_path))
    assert knowledge.list() == []
    assert knowledge.list("prices") == []
    assert knowledge.exists("about.md") is False
    with pytest.raises(KnowledgeNotFound):
        knowledge.read_text("about.md")


def test_the_default_folder_is_read_when_the_variable_is_unset(tmp_path, monkeypatch):
    monkeypatch.delenv(KNOWLEDGE_DIR_ENV, raising=False)
    monkeypatch.setattr(
        knowledge, "DEFAULT_KNOWLEDGE_DIR", str(_tree(tmp_path, {"prices/a.csv": "x"}))
    )
    assert knowledge.list() == ["prices/a.csv"]
    assert knowledge.read_text("prices/a.csv") == "x"


def test_an_empty_variable_means_the_default_folder(tmp_path, monkeypatch):
    monkeypatch.setenv(KNOWLEDGE_DIR_ENV, "")
    monkeypatch.setattr(knowledge, "DEFAULT_KNOWLEDGE_DIR", str(tmp_path / "absent"))
    assert knowledge.list() == []


def test_a_named_folder_that_is_missing_raises(tmp_path, monkeypatch):
    monkeypatch.setenv(KNOWLEDGE_DIR_ENV, str(tmp_path / "nope"))
    with pytest.raises(KnowledgeError, match="is not a directory"):
        knowledge.list()


def test_an_empty_mounted_folder_is_an_empty_tree(tmp_path, monkeypatch):
    monkeypatch.setenv(KNOWLEDGE_DIR_ENV, str(tmp_path))
    assert knowledge.list() == []
    assert knowledge.exists("a.md") is False


# -- reading --------------------------------------------------------------


def test_read_text_and_read_bytes(mounted):
    assert knowledge.read_text("prices/2026.csv") == "model,price\nA1,100\n"
    assert knowledge.read_bytes("catalogue.pdf") == b"%PDF-1.7\x00\xff\xfe"


def test_read_text_drops_a_bom(mounted):
    _tree(mounted, {"bom.txt": b"\xef\xbb\xbfhello"})
    assert knowledge.read_text("bom.txt") == "hello"
    assert knowledge.read_bytes("bom.txt") == b"\xef\xbb\xbfhello"


def test_read_text_of_a_binary_file_says_to_use_read_bytes(mounted):
    with pytest.raises(KnowledgeError, match="not UTF-8 text; use read_bytes") as err:
        knowledge.read_text("catalogue.pdf")
    assert not isinstance(err.value, KnowledgeNotFound)


def test_a_missing_file_is_not_found(mounted):
    assert knowledge.exists("prices/2027.csv") is False
    with pytest.raises(KnowledgeNotFound, match="'prices/2027.csv'"):
        knowledge.read_text("prices/2027.csv")
    # A file used as a folder is a miss too, not an error.
    assert knowledge.exists("about.md/x") is False


def test_not_found_is_a_knowledge_error():
    assert issubclass(KnowledgeNotFound, KnowledgeError)
    assert issubclass(KnowledgeError, ValueError)


def test_a_folder_is_not_a_file(mounted):
    assert knowledge.exists("prices") is False
    with pytest.raises(KnowledgeError, match="is a folder, not a file") as err:
        knowledge.read_bytes("prices")
    assert not isinstance(err.value, KnowledgeNotFound)


def test_a_file_over_the_read_cap_is_refused(mounted, monkeypatch):
    monkeypatch.setattr(knowledge, "MAX_READ_BYTES", 4)
    with pytest.raises(KnowledgeError, match="is over 4 bytes"):
        knowledge.read_bytes("about.md")


def test_the_read_cap_is_above_the_largest_stored_file():
    assert MAX_READ_BYTES >= 25 * 1024 * 1024


# -- paths ----------------------------------------------------------------


@pytest.mark.parametrize(
    "path",
    [
        "",
        "/etc/passwd",
        "../outside.md",
        "prices/../../outside.md",
        "prices/./2026.csv",
        "prices//2026.csv",
        "prices\\2026.csv",
        "prices/2026.csv/",
        ".env",
        "prices/.hidden",
        "a\x00b",
        "a\nb",
    ],
)
def test_a_malformed_path_is_refused_by_every_call(mounted, path):
    for call in (knowledge.exists, knowledge.read_text, knowledge.read_bytes):
        with pytest.raises(KnowledgeError) as err:
            call(path)
        assert not isinstance(err.value, KnowledgeNotFound)


@pytest.mark.parametrize(
    "folder", ["/", "../", "/etc", "a/../b", ".git", "a//b", "a\\b"]
)
def test_a_malformed_folder_is_refused(mounted, folder):
    with pytest.raises(KnowledgeError):
        knowledge.list(folder)


@pytest.mark.parametrize("path", [None, 3, b"about.md", Path("about.md")])
def test_a_path_that_is_not_a_string_is_refused(mounted, path):
    with pytest.raises(KnowledgeError, match="must be a string"):
        knowledge.exists(path)


def test_a_malformed_path_is_refused_without_knowledge_too(not_mounted):
    with pytest.raises(KnowledgeError):
        knowledge.exists("../x")


def test_a_symlinked_file_is_refused(mounted, tmp_path):
    outside = _tree(tmp_path / "outside", {"secret.md": "secret"})
    os.symlink(outside / "secret.md", mounted / "link.md")
    for call in (knowledge.exists, knowledge.read_text, knowledge.read_bytes):
        with pytest.raises(KnowledgeError, match="leads through a symlink"):
            call("link.md")


def test_a_symlinked_folder_is_refused(mounted, tmp_path):
    outside = _tree(tmp_path / "outside", {"secret.md": "secret"})
    os.symlink(outside, mounted / "linked")
    with pytest.raises(KnowledgeError, match="leads through a symlink"):
        knowledge.read_text("linked/secret.md")
    with pytest.raises(KnowledgeError, match="leads through a symlink"):
        knowledge.list("linked")


def test_a_symlink_inside_the_folder_is_refused_too(mounted):
    os.symlink(mounted / "about.md", mounted / "alias.md")
    with pytest.raises(KnowledgeError, match="leads through a symlink"):
        knowledge.read_text("alias.md")


def test_an_error_never_carries_the_file_text(mounted):
    _tree(mounted, {"secret.bin": b"\xff\xfeTOP-SECRET"})
    with pytest.raises(KnowledgeError) as err:
        knowledge.read_text("secret.bin")
    assert "TOP-SECRET" not in str(err.value)


def test_a_path_over_the_limit_is_refused_and_cut_in_the_error(mounted):
    with pytest.raises(KnowledgeError, match="is longer than 1024 bytes") as err:
        knowledge.read_text("a" * 5000)
    assert not isinstance(err.value, KnowledgeNotFound)
    assert len(str(err.value)) < 400
    # Counted in UTF-8 bytes, not characters.
    with pytest.raises(KnowledgeError, match="is longer than"):
        knowledge.exists("é" * 600)


def test_a_name_the_filesystem_cannot_hold_is_not_found(mounted):
    name = "a" * 300 + ".md"
    assert knowledge.exists(name) is False
    assert knowledge.list("a" * 300) == []
    with pytest.raises(KnowledgeNotFound):
        knowledge.read_text(name)


def test_paths_are_compared_nfc_normalised(mounted):
    nfc = unicodedata.normalize("NFC", "café.md")
    nfd = unicodedata.normalize("NFD", "café.md")
    assert nfc != nfd
    _tree(mounted, {f"menu/{nfc}": "coffee"})
    assert knowledge.read_text(f"menu/{nfd}") == "coffee"
    assert knowledge.exists(f"menu/{nfd}")
    assert knowledge.list("menu") == [f"menu/{nfc}"]


def test_a_name_stored_decomposed_is_listed_and_read_as_nfc(mounted):
    nfc = unicodedata.normalize("NFC", "café.md")
    nfd = unicodedata.normalize("NFD", "café.md")
    _tree(mounted, {f"menu/{nfd}": "coffee"})
    assert knowledge.list("menu") == [f"menu/{nfc}"]
    assert knowledge.read_text(f"menu/{nfc}") == "coffee"


def test_nothing_in_the_module_uses_the_hidden_builtin():
    # ``list`` is the reader inside the module, so a bare builtin use would call it.
    import ast
    import inspect

    tree = ast.parse(inspect.getsource(knowledge))
    loads = [
        n.lineno
        for n in ast.walk(tree)
        if isinstance(n, ast.Name) and n.id == "list" and isinstance(n.ctx, ast.Load)
    ]
    assert loads == []


def test_paths_are_case_sensitive_in_what_they_return(mounted):
    assert "about.md" in knowledge.list()
    assert "About.md" not in knowledge.list()


# -- the name ``list`` ----------------------------------------------------


def test_list_is_a_documented_function_with_readable_hints():
    assert knowledge.list.__name__ == "list"
    # Left out of ``__all__`` so a star import keeps the importer's builtin.
    assert "list" not in knowledge.__all__
    assert {"exists", "read_text", "read_bytes"} <= set(knowledge.__all__)
    assert all(hasattr(knowledge, name) for name in knowledge.__all__)
    hints = typing.get_type_hints(knowledge.list)
    assert hints["return"] == list[str]
    for name in ("exists", "read_text", "read_bytes"):
        typing.get_type_hints(getattr(knowledge, name))


# -- unreadable, odd files, and what an error carries ----------------------


@pytest.mark.skipif(
    os.name == "nt" or os.geteuid() == 0,
    reason="needs POSIX permissions and a non-root user",
)
def test_an_unreadable_folder_is_an_error_not_a_miss(mounted):
    locked = mounted / "prices"
    locked.chmod(0o000)
    try:
        for call in (knowledge.exists, knowledge.read_text, knowledge.read_bytes):
            with pytest.raises(KnowledgeError, match="can't be read") as err:
                call("prices/2026.csv")
            assert not isinstance(err.value, KnowledgeNotFound)
        with pytest.raises(KnowledgeError, match="can't be read"):
            knowledge.list()
        with pytest.raises(KnowledgeError, match="can't be read"):
            knowledge.list("prices")
    finally:
        locked.chmod(0o755)


@pytest.mark.skipif(
    os.name == "nt" or os.geteuid() == 0,
    reason="needs POSIX permissions and a non-root user",
)
def test_an_unreadable_file_is_an_error_not_a_miss(mounted):
    locked = mounted / "about.md"
    locked.chmod(0o000)
    try:
        assert knowledge.exists("about.md") is True
        with pytest.raises(KnowledgeError, match="can't be read") as err:
            knowledge.read_text("about.md")
        assert not isinstance(err.value, KnowledgeNotFound)
    finally:
        locked.chmod(0o644)


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="needs a FIFO")
def test_a_file_that_is_not_regular_is_refused_as_such(mounted):
    os.mkfifo(mounted / "pipe")
    assert knowledge.exists("pipe") is False
    assert "pipe" not in knowledge.list()
    with pytest.raises(KnowledgeError, match="is not a regular file"):
        knowledge.read_bytes("pipe")


def test_a_decode_error_does_not_keep_the_file_bytes(mounted):
    _tree(mounted, {"secret.bin": b"\xff\xfeTOP-SECRET"})
    with pytest.raises(KnowledgeError) as err:
        knowledge.read_text("secret.bin")
    assert err.value.__context__ is None and err.value.__cause__ is None


def test_the_cap_holds_for_what_is_read_not_what_stat_says(mounted, monkeypatch):
    monkeypatch.setattr(knowledge, "MAX_READ_BYTES", 5)
    _tree(mounted, {"five.txt": "12345", "six.txt": "123456"})
    assert knowledge.read_text("five.txt") == "12345"
    with pytest.raises(KnowledgeError, match="is over 5 bytes"):
        knowledge.read_bytes("six.txt")


def test_a_bare_slash_is_not_a_relative_folder(mounted):
    with pytest.raises(KnowledgeError, match="is not a plain relative path"):
        knowledge.list("/")
