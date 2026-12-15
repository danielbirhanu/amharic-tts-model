"""Orthographic normalization derivation and punctuation-preserving transforms."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from collections.abc import Set as AbstractSet

APPROVED_PUNCTUATION: tuple[str, ...] = ("።", "፣", "፤", "፦", "?")
APPROVED_PUNCTUATION_SET: frozenset[str] = frozenset(APPROVED_PUNCTUATION)
SENTENCE_END_PUNCTUATION_SET: frozenset[str] = frozenset({"።", "?"})


def derive_substitution_map(
    rows: Sequence[Mapping[str, str]],
    *,
    raw_col: str = "text",
    norm_col: str = "text_normalized",
) -> dict[str, str]:
    """Derive a deterministic 1-to-1 character substitution map from raw/normalized pairs.

    Validates that every row has equal character length between `raw_col` and `norm_col`,
    no conflicting mappings exist, and applying the map reproduces every `norm_col` value.
    """
    sub_map: dict[str, str] = {}
    for row in rows:
        raw = row[raw_col]
        norm = row[norm_col]
        file_name = row.get("file_name", "<unknown>")
        if len(raw) != len(norm):
            raise ValueError(
                f"Length mismatch for {file_name}: len({raw_col})={len(raw)} != "
                f"len({norm_col})={len(norm)}"
            )
        for src_ch, dst_ch in zip(raw, norm, strict=True):
            if src_ch == dst_ch:
                continue
            existing = sub_map.get(src_ch)
            if existing is not None and existing != dst_ch:
                raise ValueError(
                    f"Conflicting substitution for {src_ch!r} in {file_name}: "
                    f"{existing!r} vs {dst_ch!r}"
                )
            sub_map[src_ch] = dst_ch

    # Validate round-trip reproduction on every row.
    for row in rows:
        reproduced = apply_normalization(row[raw_col], sub_map, preserve_punctuation=False)
        if reproduced != row[norm_col]:
            raise ValueError(
                f"Derived substitution map failed to reproduce {norm_col} for "
                f"{row.get('file_name', '<unknown>')}: {reproduced!r} != {row[norm_col]!r}"
            )
    return dict(sorted(sub_map.items()))


def apply_normalization(
    text: str,
    sub_map: Mapping[str, str],
    *,
    preserve_punctuation: bool = True,
    punctuation: AbstractSet[str] = APPROVED_PUNCTUATION_SET,
) -> str:
    """Apply the derived character substitution map, optionally preserving punctuation."""
    chars: list[str] = []
    for ch in text:
        if not preserve_punctuation and ch in punctuation:
            continue
        chars.append(sub_map.get(ch, ch))
    return "".join(chars)


def strip_punctuation(
    text: str,
    punctuation: AbstractSet[str] = APPROVED_PUNCTUATION_SET,
) -> str:
    """Remove approved punctuation characters from `text`."""
    return "".join(ch for ch in text if ch not in punctuation)


def has_terminal_punctuation(
    text: str,
    punctuation: AbstractSet[str] = APPROVED_PUNCTUATION_SET,
) -> bool:
    """Return True if the stripped text ends with an approved punctuation mark."""
    stripped = text.strip()
    return bool(stripped) and stripped[-1] in punctuation


def has_internal_sentence_punctuation(
    text: str,
    sentence_end_punct: AbstractSet[str] = SENTENCE_END_PUNCTUATION_SET,
) -> bool:
    """Return True if sentence-ending punctuation appears before the final character."""
    stripped = text.strip()
    if len(stripped) <= 1:
        return False
    return any(ch in sentence_end_punct for ch in stripped[:-1])
