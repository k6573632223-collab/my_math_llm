"""
Safe Calculator
Provides safe mathematical expression evaluation, avoiding the security risks of eval

Adapted for Python 3.9+: ast.Num/ast.Str/ast.NameConstant -> ast.Constant
"""

import ast
import operator
import math
from typing import Any, Dict, Union
from numbers import Number


class SafeCalculator:
    """Safe Calculator"""

    # Allowed operators
    ALLOWED_OPERATORS = {
        ast.Add: operator.add,
        ast.Sub: operator.sub,
        ast.Mult: operator.mul,
        ast.Div: operator.truediv,
        ast.Pow: operator.pow,
        ast.BitXor: operator.pow,  # Map ^ to power for math notation
        ast.USub: operator.neg,
        ast.UAdd: operator.pos,
        ast.Mod: operator.mod,
        ast.FloorDiv: operator.floordiv,
    }

    # Allowed functions
    ALLOWED_FUNCTIONS = {
        'abs': abs,
        'pow': pow,
        'round': round,
        'min': min,
        'max': max,
        'sum': sum,
        'len': len,
        'sqrt': math.sqrt,
        'sin': math.sin,
        'cos': math.cos,
        'tan': math.tan,
        'asin': math.asin,
        'acos': math.acos,
        'atan': math.atan,
        'log': math.log,
        'log10': math.log10,
        'exp': math.exp,
        'pi': math.pi,
        'e': math.e,
    }

    def __init__(self, additional_functions: Dict[str, Any] = None):
        """Initialize the safe calculator"""
        self.functions = self.ALLOWED_FUNCTIONS.copy()
        if additional_functions:
            self.functions.update(additional_functions)

    def evaluate(self, expression: str, variables: Dict[str, Number] = None) -> Union[Number, str]:
        """
        Safely evaluate a mathematical expression

        Args:
            expression: The mathematical expression string
            variables: Variable dictionary

        Returns:
            Evaluation result or error message
        """
        try:
            # Parse the expression
            tree = ast.parse(expression, mode='eval')

            # Security check
            self._check_node(tree.body)

            # Evaluate
            result = self._eval_node(tree.body, variables or {})

            # Handle infinity and NaN
            if isinstance(result, float):
                if math.isinf(result):
                    return "Error: result is infinity"
                if math.isnan(result):
                    return "Error: result is not a number"

            return result

        except (SyntaxError, ValueError, TypeError, ZeroDivisionError) as e:
            return f"Calculation error: {str(e)}"
        except SecurityError as e:
            return f"Security error: {str(e)}"
        except Exception as e:
            return f"Unknown error: {str(e)}"

    def _check_node(self, node: ast.AST):
        """Check AST node safety"""
        if isinstance(node, ast.Constant):
            return  # Constants are safe (Python 3.9+ uses ast.Constant uniformly)

        elif isinstance(node, ast.Name):
            # Only allow predefined function names and variables
            if node.id not in self.functions:
                # Variable name check (allow identifiers starting with letters)
                if not node.id.isidentifier():
                    raise SecurityError(f"Illegal identifier: {node.id}")
            return

        elif isinstance(node, ast.Call):
            # Function call check
            if not isinstance(node.func, ast.Name):
                raise SecurityError("Function calls must use a name")

            func_name = node.func.id
            if func_name not in self.functions:
                raise SecurityError(f"Disallowed function: {func_name}")

            # Check arguments
            for arg in node.args:
                self._check_node(arg)
            for kwarg in node.keywords:
                self._check_node(kwarg.value)
            return

        elif isinstance(node, ast.BinOp):
            # Binary operation check
            if type(node.op) not in self.ALLOWED_OPERATORS:
                raise SecurityError(f"Disallowed operator: {type(node.op).__name__}")

            self._check_node(node.left)
            self._check_node(node.right)
            return

        elif isinstance(node, ast.UnaryOp):
            # Unary operation check
            if type(node.op) not in self.ALLOWED_OPERATORS:
                raise SecurityError(f"Disallowed unary operator: {type(node.op).__name__}")

            self._check_node(node.operand)
            return

        elif isinstance(node, ast.Compare):
            # Comparison operation check
            self._check_node(node.left)
            for comparator in node.comparators:
                self._check_node(comparator)
            return

        elif isinstance(node, ast.Subscript):
            # Subscript access check (basic handling)
            self._check_node(node.value)
            self._check_node(node.slice)
            return

        else:
            raise SecurityError(f"Disallowed AST node type: {type(node).__name__}")

    def _eval_node(self, node: ast.AST, variables: Dict[str, Number]) -> Any:
        """Evaluate an AST node"""
        if isinstance(node, ast.Constant):
            return node.value

        elif isinstance(node, ast.Name):
            # Variable or function name
            name = node.id
            if name in variables:
                return variables[name]
            elif name in self.functions:
                return self.functions[name]
            else:
                raise NameError(f"Undefined variable or function: {name}")

        elif isinstance(node, ast.Call):
            # Function call
            func_name = node.func.id
            func = self.functions[func_name]

            args = [self._eval_node(arg, variables) for arg in node.args]
            kwargs = {kw.arg: self._eval_node(kw.value, variables)
                     for kw in node.keywords if kw.arg}

            return func(*args, **kwargs)

        elif isinstance(node, ast.BinOp):
            # Binary operation
            left = self._eval_node(node.left, variables)
            right = self._eval_node(node.right, variables)
            op_type = type(node.op)

            if op_type not in self.ALLOWED_OPERATORS:
                raise SecurityError(f"Disallowed operator: {op_type.__name__}")

            op_func = self.ALLOWED_OPERATORS[op_type]

            # Special handling for division by zero
            if op_type in (ast.Div, ast.FloorDiv, ast.Mod, ast.Pow) and right == 0:
                if op_type is ast.Div:
                    raise ZeroDivisionError("Division by zero")
                elif op_type is ast.FloorDiv:
                    raise ZeroDivisionError("Floor division by zero")
                elif op_type is ast.Mod:
                    raise ZeroDivisionError("Modulo by zero")
                elif op_type is ast.Pow:
                    # x^0 = 1 is fine, but 0^negative raises
                    if left == 0 and right == 0:
                        raise ZeroDivisionError("Zero to power of zero")

            return op_func(left, right)

        elif isinstance(node, ast.UnaryOp):
            # Unary operation
            operand = self._eval_node(node.operand, variables)
            op_type = type(node.op)

            if op_type not in self.ALLOWED_OPERATORS:
                raise SecurityError(f"Disallowed unary operator: {op_type.__name__}")

            op_func = self.ALLOWED_OPERATORS[op_type]
            return op_func(operand)

        elif isinstance(node, ast.Compare):
            # Comparison operation
            left = self._eval_node(node.left, variables)
            results = []

            for op, comparator in zip(node.ops, node.comparators):
                right = self._eval_node(comparator, variables)

                if isinstance(op, ast.Eq):
                    results.append(left == right)
                elif isinstance(op, ast.NotEq):
                    results.append(left != right)
                elif isinstance(op, ast.Lt):
                    results.append(left < right)
                elif isinstance(op, ast.LtE):
                    results.append(left <= right)
                elif isinstance(op, ast.Gt):
                    results.append(left > right)
                elif isinstance(op, ast.GtE):
                    results.append(left >= right)
                else:
                    raise SecurityError(f"Disallowed comparison operator: {type(op).__name__}")

                left = right  # For chained comparisons

            return all(results)

        elif isinstance(node, ast.Subscript):
            # Subscript access (basic handling, supports lists and dicts)
            value = self._eval_node(node.value, variables)
            index = self._eval_node(node.slice, variables)

            if isinstance(value, (list, tuple, dict)):
                return value[index]
            else:
                raise TypeError(f"Type {type(value)} does not support subscript access")

        else:
            raise TypeError(f"Unsupported AST node: {type(node).__name__}")


class SecurityError(Exception):
    """Security error"""
    pass


# Usage example
if __name__ == "__main__":
    calculator = SafeCalculator()

    # Test safe calculations
    tests = [
        ("2 + 3 * 4", {}),
        ("sqrt(16)", {}),
        ("sin(pi/2)", {}),
        ("x + y", {"x": 5, "y": 3}),
        ("min(1, 2, 3)", {}),
    ]

    for expr, vars in tests:
        result = calculator.evaluate(expr, vars)
        print(f"{expr} = {result}")
