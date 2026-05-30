"""
Python sandbox executor for safe code execution.
"""

import ast
import sys
import io
import textwrap
from typing import Dict, Any, Optional, Tuple


class PythonExecutor:
    """A sandboxed Python executor using AST validation.

    Only allows pure computation — no imports, no filesystem, no subprocesses.
    """

    # Disallowed AST node types that indicate unsafe operations
    FORBIDDEN_NODES = {
        ast.Import, ast.ImportFrom,
        ast.Global, ast.Nonlocal,
        ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef,
        ast.Lambda,  # Allow lambdas? They're safe but keep strict for now
        ast.Try, ast.TryStar,
        ast.Raise,
        ast.With, ast.AsyncWith,
        ast.Delete,
        ast.Yield, ast.YieldFrom, ast.Await, ast.AsyncFor, ast.AsyncWith,
    }

    ALLOWED_MODULES = {"math", "cmath", "random", "statistics", "itertools", "functools", "operator"}

    def __init__(self, timeout: int = 5):
        self.timeout = timeout

    def execute(self, code: str, context: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """Execute Python code in sandbox and return result.

        Args:
            code: Python code string (expression or small script)
            context: Optional dict of variables to inject

        Returns:
            Dict with keys: stdout, stderr, result, error
        """
        if context is None:
            context = {}

        # Validate AST
        try:
            tree = ast.parse(code)
        except SyntaxError as e:
            return {"stdout": "", "stderr": "", "result": None, "error": f"Syntax error: {e}"}

        for node in ast.walk(tree):
            if type(node) in self.FORBIDDEN_NODES:
                return {
                    "stdout": "", "stderr": "", "result": None,
                    "error": f"Unsafe operation forbidden: {type(node).__name__}",
                }
            # Also check for attribute accesses that could be dangerous
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                if node.func.attr in ("__import__", "open", "exec", "eval", "compile"):
                    return {
                        "stdout": "", "stderr": "", "result": None,
                        "error": f"Unsafe call forbidden: {node.func.attr}",
                    }

        # Prepare sandbox globals
        safe_globals = {
            "__builtins__": {
                "abs": abs, "all": all, "any": any, "bin": bin,
                "bool": bool, "chr": chr, "complex": complex,
                "dict": dict, "divmod": divmod, "enumerate": enumerate,
                "filter": filter, "float": float, "format": format,
                "frozenset": frozenset, "hash": hash, "hex": hex,
                "id": id, "int": int, "isinstance": isinstance,
                "issubclass": issubclass, "iter": iter, "len": len,
                "list": list, "map": map, "max": max, "min": min,
                "next": next, "object": object, "oct": oct,
                "ord": ord, "pow": pow, "print": print,
                "range": range, "repr": repr, "reversed": reversed,
                "round": round, "set": set, "slice": slice,
                "sorted": sorted, "str": str, "sum": sum,
                "tuple": tuple, "type": type, "zip": zip,
                "True": True, "False": False, "None": None,
            },
            "math": __import__("math"),
            "cmath": __import__("cmath"),
            "random": __import__("random"),
            "statistics": __import__("statistics"),
            "itertools": __import__("itertools"),
            "functools": __import__("functools"),
            "operator": __import__("operator"),
        }

        safe_locals = context.copy()

        stdout_capture = io.StringIO()
        stderr_capture = io.StringIO()

        old_stdout = sys.stdout
        old_stderr = sys.stderr
        sys.stdout = stdout_capture
        sys.stderr = stderr_capture

        try:
            # If it's a single expression, evaluate it
            if len(tree.body) == 1 and isinstance(tree.body[0], ast.Expr):
                result = eval(  # nosec — AST is validated above
                    compile(tree, "<sandbox>", "eval"),
                    safe_globals, safe_locals
                )
            else:
                # Execute as statements, return last expression value if any
                exec(  # nosec — AST is validated above
                    compile(tree, "<sandbox>", "exec"),
                    safe_globals, safe_locals
                )
                result = safe_locals.get("_", None)
        except Exception as e:
            return {
                "stdout": stdout_capture.getvalue(),
                "stderr": stderr_capture.getvalue(),
                "result": None,
                "error": str(e),
            }
        finally:
            sys.stdout = old_stdout
            sys.stderr = old_stderr

        return {
            "stdout": stdout_capture.getvalue(),
            "stderr": stderr_capture.getvalue(),
            "result": result,
            "error": None,
        }

    def evaluate_expression(self, expression: str) -> Tuple[Optional[Any], Optional[str]]:
        """Convenience method to evaluate a single expression.

        Uses eval mode to handle single-line expressions like "2 ** 10".
        Falls back to execute() for multi-statement scripts.
        """
        try:
            tree = ast.parse(expression, mode="eval")
            # Validate AST
            for node in ast.walk(tree):
                if type(node) in self.FORBIDDEN_NODES:
                    return None, f"Unsafe operation forbidden: {type(node).__name__}"

            safe_globals = self._make_safe_globals()
            val = eval(compile(tree, "<sandbox>", "eval"), safe_globals, {})
            return val, None
        except SyntaxError:
            # Fall back to execute() for multi-statement code
            result = self.execute(expression)
            return result["result"], result["error"]
        except Exception as e:
            return None, str(e)

    def _make_safe_globals(self) -> dict:
        """Build safe globals dict."""
        return {
            "__builtins__": {
                "abs": abs, "all": all, "any": any, "bin": bin,
                "bool": bool, "chr": chr, "complex": complex,
                "dict": dict, "divmod": divmod, "enumerate": enumerate,
                "filter": filter, "float": float, "format": format,
                "frozenset": frozenset, "hash": hash, "hex": hex,
                "id": id, "int": int, "isinstance": isinstance,
                "issubclass": issubclass, "iter": iter, "len": len,
                "list": list, "map": map, "max": max, "min": min,
                "next": next, "object": object, "oct": oct,
                "ord": ord, "pow": pow, "print": print,
                "range": range, "repr": repr, "reversed": reversed,
                "round": round, "set": set, "slice": slice,
                "sorted": sorted, "str": str, "sum": sum,
                "tuple": tuple, "type": type, "zip": zip,
                "True": True, "False": False, "None": None,
            },
            "math": __import__("math"),
            "cmath": __import__("cmath"),
            "random": __import__("random"),
            "statistics": __import__("statistics"),
            "itertools": __import__("itertools"),
            "functools": __import__("functools"),
            "operator": __import__("operator"),
        }
