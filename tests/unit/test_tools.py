"""
Integration tests for tool modules (web scraper, math API).
"""

import unittest
from tools.web.web_scraper import WebScraper
from tools.external.math_api import NumericalCompute, SymPyCompute, WolframAlpha


class TestWebScraper(unittest.TestCase):
    """Tests for the WebScraper tool."""

    def test_init(self):
        scraper = WebScraper()
        self.assertEqual(scraper.timeout, 15)
        self.assertEqual(scraper.max_text_length, 50000)

    def test_fetch_html(self):
        """Test fetching and extracting HTML using a simple test page."""
        # Use a page with minimal SSL complexity
        scraper = WebScraper(timeout=10, verify_ssl=False)
        page = scraper.fetch("https://httpbin.org/html")
        self.assertEqual(
            page.status_code, 200,
            f"Fetch failed: {page.error}"
        )
        self.assertIn("Herman Melville", page.text)


class TestNumericalCompute(unittest.TestCase):
    """Tests for NumericalCompute."""

    def setUp(self):
        self.calc = NumericalCompute()

    def test_basic_arithmetic(self):
        result = self.calc.evaluate("2 + 3 * 4")
        self.assertEqual(result, "14")

    def test_exponentiation(self):
        result = self.calc.evaluate("2^10")
        self.assertEqual(result, "1024")

    def test_trig(self):
        result = self.calc.evaluate("sin(pi/4)")
        self.assertAlmostEqual(float(result), 0.70710678, places=6)

    def test_sqrt(self):
        result = self.calc.evaluate("sqrt(16)")
        self.assertEqual(result, "4.0")

    def test_compound(self):
        result = self.calc.evaluate("sqrt(2^3 + 1)")
        self.assertEqual(result, "3.0")

    def test_abs(self):
        result = self.calc.evaluate("abs(-10)")
        self.assertEqual(result, "10")

    def test_log(self):
        result = self.calc.evaluate("log(100)")
        self.assertAlmostEqual(float(result), 4.605170, places=5)

    def test_division_by_zero(self):
        result = self.calc.evaluate("1/0")
        self.assertTrue("error" in result.lower() or "Error" in result)


class TestSymPyCompute(unittest.TestCase):
    """Tests for SymPyCompute (if available)."""

    def setUp(self):
        self.sympy = SymPyCompute()

    def test_availability(self):
        # SymPy should be installed
        self.assertTrue(self.sympy.available)

    def test_simplify(self):
        result = self.sympy.simplify("x**2 + 2*x + 1")
        self.assertIn("x**2", result)

    def test_solve_basic(self):
        result = self.sympy.solve("x**2 - 4 = 0", "x")
        self.assertIn("2", result)


class TestWolframAlpha(unittest.TestCase):
    """Tests for WolframAlpha connector."""

    def test_no_api_key(self):
        """Without API key, should return an error."""
        wa = WolframAlpha()
        result = wa.query("solve x^2 = 4")
        self.assertFalse(result.success)
        self.assertIn("API key", result.error)


if __name__ == "__main__":
    unittest.main()
