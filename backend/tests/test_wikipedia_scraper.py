"""
Tests for scraper/wikipedia_scraper.py.

No network access: ``urllib.request.urlopen`` and the module-level fetch
helpers are replaced with fakes, and ``time.sleep`` is a no-op.
"""

import io
import json
import urllib.parse

import pytest

from scraper import wikipedia_scraper as ws
from scraper.data_processor import clean_corpus

LONG = " ".join(["This sentence is comfortably longer than twenty characters."] * 3)


class FakeResponse(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


@pytest.fixture
def fake_urlopen(monkeypatch):
    """Patch urlopen; set ``.payload`` (dict) or ``.exc`` before calling."""

    class Fake:
        payload = {}
        exc = None
        requests = []

        def __call__(self, req, timeout=None):
            self.requests.append((req, timeout))
            if self.exc:
                raise self.exc
            return FakeResponse(json.dumps(self.payload).encode("utf-8"))

    fake = Fake()
    fake.requests = []
    monkeypatch.setattr(ws.urllib.request, "urlopen", fake)
    return fake


@pytest.fixture(autouse=True)
def no_sleep(monkeypatch):
    monkeypatch.setattr(ws.time, "sleep", lambda s: None)


# --------------------------------------------------------------------------- #
# fetch_wikipedia_article / fetch_linked_titles
# --------------------------------------------------------------------------- #

class TestFetchArticle:
    def test_returns_extract(self, fake_urlopen):
        fake_urlopen.payload = {"query": {"pages": {"123": {"extract": "Body text"}}}}
        assert ws.fetch_wikipedia_article("Linux") == "Body text"

    def test_missing_page_returns_none(self, fake_urlopen):
        fake_urlopen.payload = {"query": {"pages": {"-1": {"missing": ""}}}}
        assert ws.fetch_wikipedia_article("Nope") is None

    def test_page_without_extract_returns_empty_string(self, fake_urlopen):
        fake_urlopen.payload = {"query": {"pages": {"5": {"title": "X"}}}}
        assert ws.fetch_wikipedia_article("X") == ""

    def test_network_error_returns_none(self, fake_urlopen, capsys):
        fake_urlopen.exc = OSError("connection reset")
        assert ws.fetch_wikipedia_article("Linux") is None
        assert "connection reset" in capsys.readouterr().out

    def test_builds_encoded_query_url_with_user_agent(self, fake_urlopen):
        fake_urlopen.payload = {"query": {"pages": {}}}
        ws.fetch_wikipedia_article("Python (programming language)")
        req, timeout = fake_urlopen.requests[0]
        query = urllib.parse.parse_qs(urllib.parse.urlparse(req.full_url).query)
        assert req.full_url.startswith("https://en.wikipedia.org/w/api.php?")
        assert query["titles"] == ["Python (programming language)"]
        assert query["prop"] == ["extracts"]
        assert query["explaintext"] == ["1"]
        assert "LLM-Scratch-Scraper" in req.get_header("User-agent")
        assert timeout == 15


class TestFetchLinkedTitles:
    def test_returns_link_titles(self, fake_urlopen):
        fake_urlopen.payload = {
            "query": {"pages": {"1": {"links": [{"title": "A"}, {"title": "B"}]}}}
        }
        assert ws.fetch_linked_titles("X") == ["A", "B"]

    def test_truncates_to_max_links(self, fake_urlopen):
        links = [{"title": f"T{i}"} for i in range(10)]
        fake_urlopen.payload = {"query": {"pages": {"1": {"links": links}}}}
        assert ws.fetch_linked_titles("X", max_links=3) == ["T0", "T1", "T2"]

    def test_passes_limit_and_namespace(self, fake_urlopen):
        fake_urlopen.payload = {}
        ws.fetch_linked_titles("X", max_links=7)
        req, _ = fake_urlopen.requests[0]
        query = urllib.parse.parse_qs(urllib.parse.urlparse(req.full_url).query)
        assert query["pllimit"] == ["7"]
        assert query["plnamespace"] == ["0"]

    def test_no_links_returns_empty_list(self, fake_urlopen):
        fake_urlopen.payload = {"query": {"pages": {"1": {}}}}
        assert ws.fetch_linked_titles("X") == []

    def test_network_error_returns_empty_list(self, fake_urlopen):
        fake_urlopen.exc = TimeoutError("timed out")
        assert ws.fetch_linked_titles("X") == []


# --------------------------------------------------------------------------- #
# clean_text
# --------------------------------------------------------------------------- #

class TestCleanText:
    @pytest.mark.parametrize("value", [None, ""])
    def test_empty_input(self, value):
        assert ws.clean_text(value) == ""

    def test_removes_numeric_references(self):
        text = "Linux is a family of open-source operating systems.[1][23]"
        assert ws.clean_text(text) == "Linux is a family of open-source operating systems."

    def test_keeps_non_numeric_brackets(self):
        text = "Values in the range [a, b] are kept as they are in the text."
        assert ws.clean_text(text) == text

    def test_drops_short_lines(self):
        text = f"== History ==\n{LONG}\nSee also\n{LONG}"
        assert ws.clean_text(text) == f"{LONG}\n{LONG}"

    def test_line_length_threshold(self):
        exactly_20 = "x" * 20
        over_20 = "y" * 21
        assert ws.clean_text(f"{exactly_20}\n{over_20}") == over_20

    def test_collapses_excess_blank_lines_and_strips(self):
        text = f"\n\n{LONG}\n\n\n\n\n{LONG}\n\n"
        assert ws.clean_text(text) == f"{LONG}\n\n{LONG}"


# --------------------------------------------------------------------------- #
# WikipediaScraper.scrape
# --------------------------------------------------------------------------- #

@pytest.fixture
def fake_wiki(monkeypatch):
    """In-memory Wikipedia: ``articles`` maps title -> text, ``links`` title -> [titles]."""

    class Wiki:
        articles = {}
        links = {}
        fetched = []

        def article(self, title):
            self.fetched.append(title)
            return self.articles.get(title)

        def linked(self, title, max_links=10):
            return self.links.get(title, [])[:max_links]

    wiki = Wiki()
    wiki.articles, wiki.links, wiki.fetched = {}, {}, []
    monkeypatch.setattr(ws, "fetch_wikipedia_article", wiki.article)
    monkeypatch.setattr(ws, "fetch_linked_titles", wiki.linked)
    return wiki


def read_corpus(path):
    with open(path, encoding="utf-8") as f:
        return f.read()


class TestScraper:
    def test_creates_output_dir(self, tmp_path):
        out = tmp_path / "nested" / "out"
        ws.WikipediaScraper(output_dir=str(out))
        assert out.is_dir()

    def test_writes_corpus_with_headers_and_separators(self, tmp_path, fake_wiki):
        fake_wiki.articles = {"A": f"{LONG}A", "B": f"{LONG}B"}
        path = ws.WikipediaScraper(str(tmp_path)).scrape(
            topics=["A", "B"], links_per_topic=0, delay=0
        )
        assert path == str(tmp_path / "technology_corpus.txt")
        assert read_corpus(path) == f"# A\n\n{LONG}A\n\n---\n\n# B\n\n{LONG}B"

    def test_follows_links(self, tmp_path, fake_wiki):
        fake_wiki.articles = {"A": LONG, "A1": LONG, "A2": LONG}
        fake_wiki.links = {"A": ["A1", "A2"]}
        path = ws.WikipediaScraper(str(tmp_path)).scrape(topics=["A"], delay=0)
        corpus = read_corpus(path)
        assert [line for line in corpus.splitlines() if line.startswith("# ")] == [
            "# A", "# A1", "# A2",
        ]

    def test_respects_max_articles(self, tmp_path, fake_wiki):
        fake_wiki.articles = {t: LONG for t in ["A", "A1", "A2", "B"]}
        fake_wiki.links = {"A": ["A1", "A2"]}
        path = ws.WikipediaScraper(str(tmp_path)).scrape(
            topics=["A", "B"], max_articles=2, delay=0
        )
        assert read_corpus(path).count("# ") == 2
        assert "B" not in fake_wiki.fetched

    def test_does_not_scrape_duplicates(self, tmp_path, fake_wiki):
        fake_wiki.articles = {"A": LONG, "B": LONG}
        fake_wiki.links = {"A": ["B", "A"]}
        path = ws.WikipediaScraper(str(tmp_path)).scrape(topics=["A", "B", "A"], delay=0)
        assert read_corpus(path).count("# ") == 2
        assert fake_wiki.fetched == ["A", "B"]

    def test_skips_missing_and_too_short_articles(self, tmp_path, fake_wiki):
        fake_wiki.articles = {"Short": "Tiny article text that is short.", "Good": LONG}
        path = ws.WikipediaScraper(str(tmp_path)).scrape(
            topics=["Missing", "Short", "Good"], delay=0
        )
        assert read_corpus(path) == f"# Good\n\n{LONG}"

    def test_no_articles_writes_empty_corpus(self, tmp_path, fake_wiki):
        path = ws.WikipediaScraper(str(tmp_path)).scrape(topics=["Missing"], delay=0)
        assert read_corpus(path) == ""

    def test_defaults_to_technology_topics(self, tmp_path, fake_wiki):
        ws.WikipediaScraper(str(tmp_path)).scrape(max_articles=1, delay=0)
        assert fake_wiki.fetched == ws.TECHNOLOGY_TOPICS

    def test_sleeps_between_requests(self, tmp_path, fake_wiki, monkeypatch):
        sleeps = []
        monkeypatch.setattr(ws.time, "sleep", sleeps.append)
        fake_wiki.articles = {"A": LONG, "A1": LONG}
        fake_wiki.links = {"A": ["A1"]}
        ws.WikipediaScraper(str(tmp_path)).scrape(topics=["A"], delay=0.25)
        # article A, link lookup for A, linked article A1
        assert sleeps == [0.25, 0.25, 0.25]

    def test_output_is_cleaned_by_data_processor(self, tmp_path, fake_wiki):
        """The scraper's headers and separators are stripped by clean_corpus."""
        fake_wiki.articles = {"A": LONG, "B": LONG}
        path = ws.WikipediaScraper(str(tmp_path)).scrape(topics=["A", "B"], delay=0)
        cleaned = clean_corpus(read_corpus(path))
        assert "# " not in cleaned
        assert "---" not in cleaned
        assert cleaned == f"{LONG}\n\n{LONG}"
