import re
import yaml
from core.schema.ir_schema import IR


PARSE_BLOCK_PATTERN = re.compile(
    r"<parse>\s*(.*?)\s*</parse>",
    re.DOTALL
)


def extract_parse_block(text: str) -> str:
    """
    Extract the <parse> ... </parse> block from model A's output.
    Raises an exception if not found (since this is a hard requirement for model A).
    """
    match = PARSE_BLOCK_PATTERN.search(text)
    if not match:
        raise ValueError("No <parse>...</parse> block found in model output.")
    return match.group(1).strip()


def _normalize_yaml_indent(text: str) -> str:
    """
    Normalize YAML text indentation: strip leading/trailing whitespace from each line.
    When the <parse> block has inconsistent nested indentation (e.g. multi-line strings in mock tests),
    YAML parsing will fail due to inconsistent indentation.
    Note: YAML list item indentation is lost, but simple key: value scenarios are unaffected.
    """
    lines = text.splitlines()
    stripped = [line.strip() for line in lines]
    return '\n'.join(stripped)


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
