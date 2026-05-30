"""
Web scraper tool for fetching and extracting content from web pages.
Used by word_problem and function solvers that need external data.
"""

import re
import urllib.request
import urllib.error
import urllib.parse
from html.parser import HTMLParser
from dataclasses import dataclass, field
from typing import Optional


class _HTMLToText(HTMLParser):
    """Minimal HTML to plain-text converter."""

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self._lines: list[str] = []
        self._skip = False
        self._tag_stack: list[str] = []

    def handle_starttag(self, tag, attrs):
        self._tag_stack.append(tag)
        if tag in ("script", "style", "noscript"):
            self._skip = True

    def handle_endtag(self, tag):
        if self._tag_stack and self._tag_stack[-1] == tag:
            self._tag_stack.pop()
        if tag in ("script", "style", "noscript"):
            self._skip = False
        if tag in ("p", "br", "tr", "li", "h1", "h2", "h3", "h4", "h5", "h6"):
            self._lines.append("\n")

    def handle_data(self, data):
        if not self._skip:
            self._lines.append(data.strip())

    def get_text(self) -> str:
        text = " ".join(self._lines)
        # Collapse multiple spaces/newlines
        text = re.sub(r"\s+", " ", text).strip()
        return text


@dataclass
class WebPage:
    """Structured representation of a fetched web page."""
    url: str
    title: str = ""
    text: str = ""
    html: str = ""
    status_code: int = 0
    error: Optional[str] = None
    headers: dict = field(default_factory=dict)


class WebScraper:
    """Fetch and extract content from web pages.

    Handles basic HTML extraction, error handling, and rate limiting.
    Does NOT execute JavaScript — only fetches static HTML.
    """

    DEFAULT_TIMEOUT = 15
    DEFAULT_USER_AGENT = (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/125.0.0.0 Safari/537.36"
    )

    def __init__(
        self,
        timeout: int = DEFAULT_TIMEOUT,
        user_agent: str = DEFAULT_USER_AGENT,
        max_text_length: int = 50000,
        verify_ssl: bool = True,
    ):
        self.timeout = timeout
        self.user_agent = user_agent
        self.max_text_length = max_text_length
        self.verify_ssl = verify_ssl

    def fetch(self, url: str) -> WebPage:
        """Fetch a URL and extract its text content.

        Args:
            url: The URL to fetch (HTTP or HTTPS).

        Returns:
            WebPage with extracted text, title, and metadata.
        """
        result = WebPage(url=url)

        try:
            req = urllib.request.Request(
                url,
                headers={"User-Agent": self.user_agent},
            )
            import ssl
            context = ssl.create_default_context() if self.verify_ssl else ssl._create_unverified_context()
            with urllib.request.urlopen(req, context=context, timeout=self.timeout) as resp:
                result.status_code = resp.status
                result.headers = dict(resp.headers)

                raw = resp.read()
                content_type = resp.headers.get("Content-Type", "")

                # Detect encoding
                encoding = "utf-8"
                charset_match = re.search(r"charset=([\w-]+)", content_type, re.I)
                if charset_match:
                    encoding = charset_match.group(1)

                try:
                    result.html = raw.decode(encoding)
                except (UnicodeDecodeError, LookupError):
                    result.html = raw.decode("utf-8", errors="replace")

            # Parse title
            title_match = re.search(
                r"<title[^>]*>(.*?)</title>",
                result.html,
                re.I | re.S,
            )
            if title_match:
                result.title = title_match.group(1).strip()

            # Convert HTML to text
            parser = _HTMLToText()
            parser.feed(result.html)
            result.text = parser.get_text()

            # Truncate if too long
            if len(result.text) > self.max_text_length:
                result.text = result.text[:self.max_text_length] + "\n...[truncated]"

        except urllib.error.HTTPError as e:
            result.error = f"HTTP {e.code}: {e.reason}"
            result.status_code = e.code
        except urllib.error.URLError as e:
            result.error = f"URL error: {e.reason}"
        except TimeoutError:
            result.error = f"Timeout after {self.timeout}s"
        except Exception as e:
            result.error = f"Fetch error: {e}"

        return result

    def fetch_as_markdown(self, url: str) -> str:
        """Convenience: fetch a URL and return as approximate markdown text.

        Args:
            url: The URL to fetch.

        Returns:
            Markdown-formatted text or an error message.
        """
        page = self.fetch(url)
        if page.error:
            return f"Error fetching {url}: {page.error}"

        lines = [f"# {page.title}", "", page.text]
        return "\n".join(lines).strip()
