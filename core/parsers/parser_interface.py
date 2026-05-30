import re
import yaml
import textwrap
from core.schema.ir_schema import IR


PARSE_BLOCK_PATTERN = re.compile(
    r"<parse>\s*(.*?)\s*</parse>",
    re.DOTALL
)


def extract_parse_block(text: str) -> str:
    """
    Extract the <parse> ... </parse> block from model A's output.
    Raises an exception if not found (since this is a hard requirement for model A).

    Attempts textwrap.dedent first (handles uniformly-indented content).
    Falls back to stripping each line individually (handles output where
    the first line has no indentation because the leading \\s* pattern ate it).

    The fallback destroys YAML nesting but preserves top-level key:value
    parse results, which is sufficient for Model A's expected output format.
    """
    match = PARSE_BLOCK_PATTERN.search(text)
    if not match:
        raise ValueError("No <parse>...</parse> block found in model output.")

    raw = match.group(1)

    # Try textwrap.dedent first
    dedented = textwrap.dedent(raw).strip()

    # Re-indent the first line to match if the first line lost its indent
    # due to the leading \\s* in our regex
    lines = dedented.splitlines()
    if len(lines) > 1:
        # Find min indent of lines after the first
        subsequent_indents = []
        for line in lines[1:]:
            if line.strip():
                subsequent_indents.append(len(line) - len(line.lstrip()))
        if subsequent_indents:
            expected = min(subsequent_indents)
            first_indent = len(lines[0]) - len(lines[0].lstrip())
            if first_indent < expected:
                # Pad first line to match expected indent
                lines[0] = ' ' * (expected - first_indent) + lines[0].lstrip()
                lines = [line[min(expected, len(line)):] for line in lines]
                dedented = '\n'.join(lines)

    # Validate: try to parse as YAML. If it fails, fall back to per-line strip.
    try:
        yaml.safe_load(dedented)
        return dedented
    except yaml.YAMLError:
        # Fallback: strip every line (loses nesting but works for flat YAML)
        stripped = '\n'.join(line.strip() for line in raw.splitlines())
        return stripped


def _normalize_yaml_indent(text: str) -> str:
    """
    Normalize YAML text indentation by dedenting to the minimum common indent.

    The raw <parse> block may have inconsistent indentation from model output
    (e.g., 2 spaces, 4 spaces, or tabs mixed). This strips the common leading
    whitespace so YAML still parses nested structures correctly.

    Note: most dedenting is already done by extract_parse_block; this is a
    secondary safety net for cases where the parse block body has different
    indentation levels due to multi-line strings.
    """
    lines = text.splitlines()
    if not lines:
        return ""

    # Only consider non-empty lines for indent detection
    non_empty = [line for line in lines if line.strip()]
    if not non_empty:
        return text

    # Find the minimum common indentation (number of leading spaces)
    indent_sizes = []
    for line in non_empty:
        stripped = line.lstrip()
        if stripped:
            indent = len(line) - len(stripped)
            indent_sizes.append(indent)

    min_indent = min(indent_sizes) if indent_sizes else 0

    # Dedent each line by min_indent (preserving relative indentation)
    result = []
    for line in lines:
        if line.strip():
            # Dedent but keep structure
            result.append(line[min_indent:] if len(line) >= min_indent else line.lstrip())
        else:
            result.append(line)

    return '\n'.join(result)


def _normalize_yaml_indent(text: str) -> str:
    """
    Normalize YAML text indentation by dedenting to the minimum common indent.

    The raw <parse> block may have inconsistent indentation from model output
    (e.g., 2 spaces, 4 spaces, or tabs mixed). This strips the common leading
    whitespace so YAML still parses nested structures correctly.

    Unlike the old implementation (which stripped each line entirely, destroying
    nesting), this preserves relative indentation levels.
    """
    lines = text.splitlines()
    if not lines:
        return ""

    # Only consider non-empty lines for indent detection
    non_empty = [line for line in lines if line.strip()]
    if not non_empty:
        return text

    # Find the minimum common indentation (number of leading spaces)
    # Ignore lines with only whitespace
    indent_sizes = []
    for line in non_empty:
        stripped = line.lstrip()
        if stripped:
            indent = len(line) - len(stripped)
            indent_sizes.append(indent)

    min_indent = min(indent_sizes) if indent_sizes else 0

    # Dedent each line by min_indent (preserving relative indentation)
    result = []
    for line in lines:
        if line.strip():
            # Dedent but keep structure
            result.append(line[min_indent:])
        else:
            result.append(line)

    return '\n'.join(result)


def yaml_to_ir(parse_body: str) -> IR:
    """
    Parse the YAML text inside <parse> into an IR object.
    This is a critical step in the entire system.
    """
    try:
        normalized = _normalize_yaml_indent(parse_body)
        data = yaml.safe_load(normalized)
    except Exception as e:
        raise ValueError(f"Failed to parse YAML inside <parse>: {e}")

    if not isinstance(data, dict):
        raise ValueError("Parsed YAML is not a dict.")

    # Map YAML dict to IR dataclass
    return IR(
        type=data.get("type"),
        subtype=data.get("subtype"),
        variables=data.get("variables"),
        equations=data.get("equations"),
        known=data.get("known"),
        unknown=data.get("unknown"),
        degree=data.get("degree"),
        target=data.get("target", "solve_for_unknowns"),
        expression=data.get("expression"),
        meta=data.get("meta", {})
    )


def parse_text_to_ir(parse_text: str) -> IR:
    """
    Main entry point:
    Input: Full text output from model A (containing <parse> ... </parse>)
    Output: IR object
    """
    parse_body = extract_parse_block(parse_text)
    ir = yaml_to_ir(parse_body)
    return ir
