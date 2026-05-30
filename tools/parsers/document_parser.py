"""
Document parsers for extracting math content from various file formats.
"""

from typing import Optional, Dict, Any


class TextParser:
    """Parse plain text math problems."""

    def parse(self, text: str) -> Dict[str, Any]:
        """Parse plain text and return structured content."""
        return {
            "format": "text",
            "content": text.strip(),
            "problems": [line.strip() for line in text.strip().split("\n") if line.strip()],
        }


class MarkdownParser:
    """Extract math content from markdown."""

    def parse(self, text: str) -> Dict[str, Any]:
        """Parse markdown and extract math blocks."""
        import re
        lines = text.split("\n")
        problems = []
        current_math_block = []

        for line in lines:
            # Inline math: $...$
            inline_math = re.findall(r"\$(.+?)\$", line)
            if inline_math:
                problems.extend(inline_math)

            # Block math: $$...$$
            if line.strip().startswith("$$"):
                if current_math_block:
                    problems.append("\n".join(current_math_block))
                    current_math_block = []
                else:
                    current_math_block.append(line.strip("$").strip())
            elif current_math_block:
                if line.strip().endswith("$$"):
                    current_math_block.append(line.strip("$").strip())
                    problems.append("\n".join(current_math_block))
                    current_math_block = []
                else:
                    current_math_block.append(line.strip())

        return {
            "format": "markdown",
            "content": text,
            "problems": problems,
        }
