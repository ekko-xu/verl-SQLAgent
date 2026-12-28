"""Lexical fingerprints are for deduplication only. Always execute the original SQL."""

import re

# Match quoted text before interpreting comments or semicolons. Quoted names,
# string contents, and case-sensitive non-ASCII identifiers must survive intact.
_TOKENS = re.compile(
    r"""(?P<skip>\s+|--[^\n]*|/\*.*?(?:\*/|\Z))"""
    r"""|(?P<quoted>[xX]?'(?:''|[^'])*'|"(?:""|[^"])*"|`(?:``|[^`])*`|\[[^\]]*\])"""
    r"""|[\w$]+|->>|->|<>|!=|==|>=|<=|\|\||<<|>>|.""",
    re.DOTALL,
)
_UPPER = str.maketrans("abcdefghijklmnopqrstuvwxyz", "ABCDEFGHIJKLMNOPQRSTUVWXYZ")


def _tokens(sql: str) -> list[str]:
    return [
        match[0] if match.lastgroup == "quoted" else match[0].translate(_UPPER)
        for match in _TOKENS.finditer(sql)
        if match.lastgroup != "skip"
    ]


def normalize_sql(sql: str) -> str:
    """Canonicalize spacing and ASCII case without conflating different literals."""
    tokens = _tokens(sql)
    while tokens and tokens[-1] == ";":
        tokens.pop()
    return " ".join(tokens) + ";" if tokens else ""


def extract_solution(text: str) -> str | None:
    """Accept one closed answer in the last assistant turn, with optional reasoning."""
    if not isinstance(text, str):
        return None
    # Reward managers may decode an entire trajectory, including SQL result
    # cells. Inspect only the text following its last complete tool message.
    for tag in ("observation", "tool_response"):
        text = text.rsplit(f"</{tag}>", 1)[-1]
    if "<observation>" in text or "<tool_response>" in text:
        return None
    if re.search(r"<\s*/?\s*(?:tool_call|function_call|execute_sql|function)(?:\b|$)", text, re.I):
        return None
    if text.count("<solution>") != 1 or text.count("</solution>") != 1:
        return None
    match = re.search(r"<solution>(.*?)</solution>", text, re.DOTALL)
    if not match:
        return None
    sql = match[1].strip()
    tokens = _tokens(sql)
    if not tokens or tokens[0] not in {"SELECT", "WITH"} or ";" in tokens[:-1]:
        return None
    return sql
