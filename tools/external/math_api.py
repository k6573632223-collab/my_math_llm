"""
Math API tool — connectors to external mathematical computation services.

Currently implements:
- WolframAlpha connector (requires API key)
- SymPy-based local computation fallback (no API key needed)
- Numerical methods via Python's built-in math + cmath
"""

import math
import cmath
import re
from dataclasses import dataclass, field
from typing import Optional
from urllib import request, error as urlerror, parse as urlparse


# ============================
# Wolfram Alpha API
# ============================

WOLFRAM_QUERY_URL = "https://api.wolframalpha.com/v2/query"


@dataclass
class WolframResult:
    """Response from WolframAlpha API."""
    success: bool = False
    pods: list[dict] = field(default_factory=list)
    plaintext: str = ""
    error: Optional[str] = None


class WolframAlpha:
    """Client for the Wolfram|Alpha API (v2 query)."""

    def __init__(self, app_id: str = ""):
        self.app_id = app_id

    def query(self, input_text: str) -> WolframResult:
        """Send a query to WolframAlpha.

        Args:
            input_text: Natural language or mathematical query.

        Returns:
            WolframResult with parsed response.
        """
        if not self.app_id:
            return WolframResult(success=False, error="No WolframAlpha API key configured")

        params = urlparse.urlencode({
            "input": input_text,
            "appid": self.app_id,
            "format": "plaintext",
            "output": "json",
        })
        url = f"{WOLFRAM_QUERY_URL}?{params}"

        try:
            with request.urlopen(url, timeout=15) as resp:
                import json
                data = json.loads(resp.read().decode("utf-8"))
        except (urlerror.URLError, TimeoutError, json.JSONDecodeError) as e:
            return WolframResult(success=False, error=str(e))

        query_result = data.get("queryresult", {})
        result = WolframResult(
            success=query_result.get("success", False),
        )

        pods = query_result.get("pods", [])
        for pod in pods:
            pod_data = {
                "title": pod.get("title", ""),
                "scanner": pod.get("scanner", ""),
                "subpods": [],
            }
            for sub in pod.get("subpods", []):
                plaintext = sub.get("plaintext", "")
                if plaintext:
                    pod_data["subpods"].append({"plaintext": plaintext})
                    result.plaintext += plaintext + "\n"
            result.pods.append(pod_data)

        return result


# ============================
# SymPy-based local computation
# ============================

class SymPyCompute:
    """Local mathematical computation using SymPy (if available).

    Falls back gracefully if SymPy is not installed.
    """

    def __init__(self):
        self._sympy = None
        self._available = False
        self._init_sympy()

    def _init_sympy(self):
        try:
            import sympy
            self._sympy = sympy
            self._available = True
        except ImportError:
            self._available = False

    @property
    def available(self) -> bool:
        return self._available

    def simplify(self, expression: str) -> str:
        """Simplify a mathematical expression string."""
        if not self._available:
            return "SymPy not available (pip install sympy)"
        try:
            expr = self._sympy.sympify(expression)
            simplified = self._sympy.simplify(expr)
            return str(simplified)
        except Exception as e:
            return f"SymPy error: {e}"

    def solve(self, equation: str, variable: str = "x") -> str:
        """Solve an equation for a variable."""
        if not self._available:
            return "SymPy not available (pip install sympy)"
        try:
            # Parse "2*x + 3 = 0" or "x**2 - 4 = 0"
            parts = equation.split("=")
            if len(parts) == 2:
                lhs = self._sympy.sympify(parts[0].strip())
                rhs = self._sympy.sympify(parts[1].strip())
                eq = self._sympy.Eq(lhs, rhs)
            else:
                eq = self._sympy.sympify(equation)

            var = self._sympy.Symbol(variable)
            solutions = self._sympy.solve(eq, var)
            return str(solutions)
        except Exception as e:
            return f"SymPy error: {e}"

    def differentiate(self, expression: str, variable: str = "x") -> str:
        """Compute derivative."""
        if not self._available:
            return "SymPy not available (pip install sympy)"
        try:
            expr = self._sympy.sympify(expression)
            var = self._sympy.Symbol(variable)
            return str(self._sympy.diff(expr, var))
        except Exception as e:
            return f"SymPy error: {e}"

    def integrate(self, expression: str, variable: str = "x") -> str:
        """Compute indefinite integral."""
        if not self._available:
            return "SymPy not available (pip install sympy)"
        try:
            expr = self._sympy.sympify(expression)
            var = self._sympy.Symbol(variable)
            return str(self._sympy.integrate(expr, var))
        except Exception as e:
            return f"SymPy error: {e}"


# ============================
# Basic numerical compute
# ============================

class NumericalCompute:
    """Simple numerical computations using math/cmath.

    Supports: sin, cos, tan, log, sqrt, pow, abs, factorial, etc.
    Does NOT support symbolic manipulation.
    """

    @staticmethod
    def evaluate(expression: str) -> str:
        """Evaluate a numerical expression safely.

        Unlike SafeCalculator (which works on AST parsing of Python expressions),
        this accepts standard math notation and converts it to SafeCalculator
        compatible syntax (e.g., 2^3 -> 2**3, |x| -> abs(x)).

        Args:
            expression: Math expression (e.g., "sin(pi/4)", "sqrt(2^3 + 1)")

        Returns:
            Result string or error message.
        """
        from tools.calculators.safe_calculator import SafeCalculator

        # Normalize math notation
        normalized = expression.strip()
        # Replace ^ with ** for exponentiation
        normalized = re.sub(r"(?<!\*)\^(?!\*)", "**", normalized)
        # Replace common math constants with numerical values.
        # Functions are left as bare names (sin, cos, etc.) because
        # SafeCalculator's _eval_node only accepts ast.Name for calls.
        replacements = {
            "pi": str(math.pi),
            "e": str(math.e),
        }
        for old, new in replacements.items():
            normalized = normalized.replace(old, new)

        calc = SafeCalculator()
        result = calc.evaluate(normalized)

        if isinstance(result, str) and result.startswith(("Calculation error:", "Security error:", "Unknown error:")):
            return f"Error: {result}"

        return str(result)
