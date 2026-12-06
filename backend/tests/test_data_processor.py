"""
Tests for the corpus cleaning utilities in scraper/data_processor.py.
"""

import pytest

from scraper.data_processor import clean_corpus, load_corpus, prepare_training_data


LONG = "This paragraph is long enough to survive the minimum length filter."


class TestCleanCorpus:
    def test_removes_markdown_headers(self):
        text = f"# Article Title\n\n{LONG}"
        assert clean_corpus(text) == LONG

    def test_keeps_lines_that_are_not_level_one_headers(self):
        text = f"{LONG} #hashtag stays here"
        assert "#hashtag" in clean_corpus(text)

    def test_removes_separator_lines(self):
        text = f"{LONG}\n\n---\n\n{LONG}"
        assert "---" not in clean_corpus(text)

    def test_removes_urls(self):
        text = f"{LONG} See https://example.com/page?x=1 and http://foo.org for details."
        cleaned = clean_corpus(text)
        assert "http" not in cleaned
        assert "example.com" not in cleaned
        assert "foo.org" not in cleaned

    def test_collapses_spaces_and_tabs(self):
        text = "This   paragraph\t\thas   irregular \t spacing but is long enough to keep."
        assert clean_corpus(text) == (
            "This paragraph has irregular spacing but is long enough to keep."
        )

    def test_collapses_excess_blank_lines(self):
        text = f"{LONG}\n\n\n\n\n{LONG}"
        assert clean_corpus(text) == f"{LONG}\n\n{LONG}"

    def test_drops_short_paragraphs(self):
        text = f"Too short.\n\n{LONG}\n\nAlso short."
        assert clean_corpus(text) == LONG

    def test_paragraph_length_threshold(self):
        exactly_50 = "x" * 50
        over_50 = "y" * 51
        cleaned = clean_corpus(f"{exactly_50}\n\n{over_50}")
        assert cleaned == over_50

    def test_empty_input(self):
        assert clean_corpus("") == ""

    def test_full_scraped_document(self):
        raw = (
            "# Machine learning\n\n"
            f"{LONG}  Source: https://en.wikipedia.org/wiki/ML\n\n"
            "---\n\n\n\n"
            "# Deep learning\n\n"
            "Short.\n\n"
            "Deep learning is a subset of machine learning based on neural networks.\n"
        )
        assert clean_corpus(raw) == (
            f"{LONG} Source:\n\n"
            "Deep learning is a subset of machine learning based on neural networks."
        )


class TestLoadAndPrepare:
    def test_load_corpus_reads_utf8(self, tmp_path):
        path = tmp_path / "corpus.txt"
        path.write_text("Ünïcödé text ✓", encoding="utf-8")
        assert load_corpus(str(path)) == "Ünïcödé text ✓"

    def test_prepare_without_output_returns_cleaned_text(self, tmp_path):
        src = tmp_path / "corpus.txt"
        src.write_text(f"# Title\n\n{LONG}", encoding="utf-8")
        assert prepare_training_data(str(src)) == LONG

    def test_prepare_writes_output_and_creates_directories(self, tmp_path):
        src = tmp_path / "corpus.txt"
        src.write_text(f"# Title\n\n{LONG}", encoding="utf-8")
        out = tmp_path / "nested" / "dir" / "cleaned.txt"
        result = prepare_training_data(str(src), str(out))
        assert out.read_text(encoding="utf-8") == result == LONG

    @pytest.mark.xfail(
        strict=True,
        raises=FileNotFoundError,
        reason="Known bug: os.makedirs('') fails when output_path has no directory component",
    )
    def test_prepare_with_bare_filename_output(self, tmp_path, monkeypatch):
        src = tmp_path / "corpus.txt"
        src.write_text(LONG, encoding="utf-8")
        monkeypatch.chdir(tmp_path)
        prepare_training_data(str(src), "cleaned.txt")
        assert (tmp_path / "cleaned.txt").read_text(encoding="utf-8") == LONG
