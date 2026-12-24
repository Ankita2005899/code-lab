"""Live output diffing and AST/token similarity checker for student submissions."""

from __future__ import annotations

import ast
import builtins
import difflib
import io
import keyword
import tokenize
from typing import Literal

from pydantic import BaseModel, Field

BUILTIN_NAMES = frozenset(dir(builtins))
DEFAULT_SIMILARITY_THRESHOLD = 0.85
FACULTY_REVIEW_NOTE = (
    "Similarity flags require faculty review and are NOT proof of cheating. "
    "Short solutions, shared starter code, and standard textbook algorithms "
    "commonly yield high structural similarity."
)


class LineDiffEntry(BaseModel):
    """Single aligned line comparison entry for live diff rendering."""

    kind: Literal["equal", "replace", "delete", "insert"]
    line_no_expected: int | None = None
    line_no_actual: int | None = None
    expected_line: str | None = None
    actual_line: str | None = None


class DiffResult(BaseModel):
    """Structured diff comparison between expected and actual outputs."""

    is_exact_match: bool
    is_normalized_match: bool = False
    unified_diff: list[str] = Field(default_factory=list)
    line_diffs: list[LineDiffEntry] = Field(default_factory=list)


class DiffBlock(BaseModel):
    """Summary of a contiguous equal or modified line block between two files."""

    tag: Literal["equal", "replace", "delete", "insert"]
    a_start: int
    a_end: int
    b_start: int
    b_end: int


class SubmissionDiffReport(BaseModel):
    """AST/token similarity score and line/block diff summary between two submissions."""

    similarity_score: float
    similarity_percent: float
    flagged: bool
    threshold: float = DEFAULT_SIMILARITY_THRESHOLD
    analysis_mode: Literal["ast", "token_fallback"]
    review_note: str = FACULTY_REVIEW_NOTE
    normalized_a: str = ""
    normalized_b: str = ""
    unified_diff: list[str] = Field(default_factory=list)
    block_summary: list[DiffBlock] = Field(default_factory=list)


def normalize_stdout(text: str) -> str:
    """Normalize CRLF line endings, per-line trailing spaces, and trailing blank lines."""
    normalized_lines = [line.rstrip() for line in text.replace("\r\n", "\n").splitlines()]
    while normalized_lines and normalized_lines[-1] == "":
        normalized_lines.pop()
    return "\n".join(normalized_lines)


def _build_line_diffs(expected_lines: list[str], actual_lines: list[str]) -> list[LineDiffEntry]:
    """Build line-by-line aligned diff entries using SequenceMatcher opcodes."""
    entries: list[LineDiffEntry] = []
    matcher = difflib.SequenceMatcher(None, expected_lines, actual_lines)
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            for offset in range(i2 - i1):
                entries.append(
                    LineDiffEntry(
                        kind="equal",
                        line_no_expected=i1 + offset + 1,
                        line_no_actual=j1 + offset + 1,
                        expected_line=expected_lines[i1 + offset],
                        actual_line=actual_lines[j1 + offset],
                    )
                )
        elif tag == "replace":
            span = max(i2 - i1, j2 - j1)
            for offset in range(span):
                has_exp = (i1 + offset) < i2
                has_act = (j1 + offset) < j2
                entries.append(
                    LineDiffEntry(
                        kind="replace" if (has_exp and has_act) else ("delete" if has_exp else "insert"),
                        line_no_expected=(i1 + offset + 1) if has_exp else None,
                        line_no_actual=(j1 + offset + 1) if has_act else None,
                        expected_line=expected_lines[i1 + offset] if has_exp else None,
                        actual_line=actual_lines[j1 + offset] if has_act else None,
                    )
                )
        elif tag == "delete":
            for offset in range(i2 - i1):
                entries.append(
                    LineDiffEntry(
                        kind="delete",
                        line_no_expected=i1 + offset + 1,
                        line_no_actual=None,
                        expected_line=expected_lines[i1 + offset],
                        actual_line=None,
                    )
                )
        elif tag == "insert":
            for offset in range(j2 - j1):
                entries.append(
                    LineDiffEntry(
                        kind="insert",
                        line_no_expected=None,
                        line_no_actual=j1 + offset + 1,
                        expected_line=None,
                        actual_line=actual_lines[j1 + offset],
                    )
                )
    return entries


def compute_diff(
    expected: str,
    actual: str,
    label_expected: str = "expected",
    label_actual: str = "actual",
    normalize: bool = False,
) -> DiffResult:
    """Compute exact/normalized status plus unified and line-by-line diffs."""
    is_exact = expected == actual
    norm_expected = normalize_stdout(expected)
    norm_actual = normalize_stdout(actual)
    is_normalized = norm_expected == norm_actual

    src_expected = norm_expected if normalize else expected
    src_actual = norm_actual if normalize else actual

    expected_keep = src_expected.splitlines(keepends=True)
    actual_keep = src_actual.splitlines(keepends=True)
    diff_lines = list(
        difflib.unified_diff(
            expected_keep,
            actual_keep,
            fromfile=label_expected,
            tofile=label_actual,
        )
    )

    plain_expected = src_expected.splitlines()
    plain_actual = src_actual.splitlines()
    line_diffs = _build_line_diffs(plain_expected, plain_actual)

    return DiffResult(
        is_exact_match=is_exact,
        is_normalized_match=is_normalized,
        unified_diff=diff_lines,
        line_diffs=line_diffs,
    )


def _strip_leading_docstring(body: list[ast.stmt]) -> list[ast.stmt]:
    """Remove a leading string-literal docstring statement from an AST block."""
    if (
        body
        and isinstance(body[0], ast.Expr)
        and isinstance(body[0].value, ast.Constant)
        and isinstance(body[0].value.value, str)
    ):
        return body[1:]
    return body


class _AstNormalizer(ast.NodeTransformer):
    """Normalize user identifiers and strip docstrings for structural comparison."""

    def __init__(self) -> None:
        self._var_map: dict[str, str] = {}
        self._fn_map: dict[str, str] = {}
        self._cls_map: dict[str, str] = {}

    def _map_name(self, name: str, table: dict[str, str], prefix: str) -> str:
        if name in BUILTIN_NAMES or keyword.iskeyword(name):
            return name
        if name not in table:
            table[name] = f"{prefix}_{len(table) + 1}"
        return table[name]

    def visit_Module(self, node: ast.Module) -> ast.Module:
        node.body = _strip_leading_docstring(node.body)
        self.generic_visit(node)
        return node

    def visit_FunctionDef(self, node: ast.FunctionDef) -> ast.FunctionDef:
        node.name = self._map_name(node.name, self._fn_map, "fn")
        node.body = _strip_leading_docstring(node.body)
        self.generic_visit(node)
        return node

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> ast.AsyncFunctionDef:
        node.name = self._map_name(node.name, self._fn_map, "fn")
        node.body = _strip_leading_docstring(node.body)
        self.generic_visit(node)
        return node

    def visit_ClassDef(self, node: ast.ClassDef) -> ast.ClassDef:
        node.name = self._map_name(node.name, self._cls_map, "cls")
        node.body = _strip_leading_docstring(node.body)
        self.generic_visit(node)
        return node

    def visit_arg(self, node: ast.arg) -> ast.arg:
        node.arg = self._map_name(node.arg, self._var_map, "var")
        return node

    def visit_Name(self, node: ast.Name) -> ast.Name:
        if node.id in self._fn_map:
            node.id = self._fn_map[node.id]
        elif node.id in self._cls_map:
            node.id = self._cls_map[node.id]
        else:
            node.id = self._map_name(node.id, self._var_map, "var")
        return node

    def visit_ExceptHandler(self, node: ast.ExceptHandler) -> ast.ExceptHandler:
        if node.name:
            node.name = self._map_name(node.name, self._var_map, "var")
        self.generic_visit(node)
        return node


def _ast_tokens(tree: ast.AST) -> list[str]:
    """Flatten a normalized AST into a deterministic sequence of structural tokens."""
    tokens: list[str] = []
    for node in ast.walk(tree):
        tokens.append(type(node).__name__)
        if isinstance(node, ast.Name):
            tokens.append(f"Name:{node.id}")
        elif isinstance(node, ast.arg):
            tokens.append(f"Arg:{node.arg}")
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            tokens.append(f"Fn:{node.name}")
        elif isinstance(node, ast.ClassDef):
            tokens.append(f"Cls:{node.name}")
        elif isinstance(node, ast.Constant):
            tokens.append(f"Const:{type(node.value).__name__}")
    return tokens


def _tokenize_fallback(source_code: str) -> tuple[list[str], str]:
    """Normalize source using Python's tokenizer when AST parsing fails."""
    name_map: dict[str, str] = {}
    tokens: list[str] = []
    try:
        gen = tokenize.generate_tokens(io.StringIO(source_code).readline)
        for tok_type, tok_str, _, _, _ in gen:
            if tok_type in (
                tokenize.COMMENT,
                tokenize.NL,
                tokenize.NEWLINE,
                tokenize.INDENT,
                tokenize.DEDENT,
                tokenize.ENCODING,
                tokenize.ENDMARKER,
            ):
                continue
            if tok_type == tokenize.NAME:
                if keyword.iskeyword(tok_str) or tok_str in BUILTIN_NAMES:
                    tokens.append(tok_str)
                else:
                    if tok_str not in name_map:
                        name_map[tok_str] = f"var_{len(name_map) + 1}"
                    tokens.append(name_map[tok_str])
            else:
                tokens.append(f"{tok_type}:{tok_str}")
    except tokenize.TokenError:
        tokens = source_code.split()
    return tokens, " ".join(tokens)


def normalize_submission(source_code: str) -> tuple[Literal["ast", "token_fallback"], list[str], str]:
    """Normalize Python code via AST (or token fallback on syntax error)."""
    try:
        tree = ast.parse(source_code)
    except SyntaxError:
        tokens, normalized_text = _tokenize_fallback(source_code)
        return "token_fallback", tokens, normalized_text

    normalized_tree = ast.fix_missing_locations(_AstNormalizer().visit(tree))
    return "ast", _ast_tokens(normalized_tree), ast.unparse(normalized_tree)


def compare_submissions(
    code_a: str,
    code_b: str,
    label_a: str = "submission_a.py",
    label_b: str = "submission_b.py",
    threshold: float = DEFAULT_SIMILARITY_THRESHOLD,
) -> SubmissionDiffReport:
    """Compare two student Python submissions using AST/token normalization and line/block diffs."""
    mode_a, tokens_a, norm_a = normalize_submission(code_a)
    mode_b, tokens_b, norm_b = normalize_submission(code_b)
    analysis_mode: Literal["ast", "token_fallback"] = (
        "ast" if mode_a == "ast" and mode_b == "ast" else "token_fallback"
    )

    if not tokens_a and not tokens_b:
        similarity = 1.0
    elif not tokens_a or not tokens_b:
        similarity = 0.0
    else:
        similarity = difflib.SequenceMatcher(None, tokens_a, tokens_b).ratio()

    similarity_score = round(similarity, 4)
    similarity_percent = round(similarity * 100.0, 2)

    lines_a = code_a.splitlines(keepends=True)
    lines_b = code_b.splitlines(keepends=True)
    unified_diff = list(
        difflib.unified_diff(lines_a, lines_b, fromfile=label_a, tofile=label_b)
    )

    plain_a = code_a.splitlines()
    plain_b = code_b.splitlines()
    opcodes = difflib.SequenceMatcher(None, plain_a, plain_b).get_opcodes()
    block_summary = [
        DiffBlock(tag=tag, a_start=i1 + 1, a_end=i2, b_start=j1 + 1, b_end=j2)
        for tag, i1, i2, j1, j2 in opcodes
    ]

    return SubmissionDiffReport(
        similarity_score=similarity_score,
        similarity_percent=similarity_percent,
        flagged=similarity_score >= threshold,
        threshold=threshold,
        analysis_mode=analysis_mode,
        review_note=FACULTY_REVIEW_NOTE,
        normalized_a=norm_a,
        normalized_b=norm_b,
        unified_diff=unified_diff,
        block_summary=block_summary,
    )
