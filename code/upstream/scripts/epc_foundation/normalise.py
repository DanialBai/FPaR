"""Pure, deterministic normalisation helpers for EPC certificate records."""

from __future__ import annotations

import hashlib
import re
import unicodedata

import pandas as pd


def _text_or_none(value: object) -> str | None:
    if value is None or pd.isna(value):
        return None
    text = str(value).strip()
    if not text or text.upper() in {"NAN", "<NA>", "NONE"}:
        return None
    return text


def normalize_postcode(value: object) -> str | None:
    """Return an uppercase postcode without whitespace or punctuation."""

    text = _text_or_none(value)
    if text is None:
        return None
    normalized = re.sub(r"[^A-Z0-9]", "", text.upper())
    return normalized or None


def normalize_uprn(value: object) -> str | None:
    """Return an integer-like UPRN string, or ``None`` if it is invalid."""

    text = _text_or_none(value)
    if text is None:
        return None
    text = re.sub(r"\.0$", "", text)
    return text if text.isdigit() else None


def normalize_address_component(value: object) -> str | None:
    """Conservatively standardise one address component.

    Only high-confidence flat synonyms are harmonised. Alphanumeric unit tokens
    are retained so different flats cannot collapse merely because they share a
    building or UPRN.
    """

    text = _text_or_none(value)
    if text is None:
        return None
    text = unicodedata.normalize("NFKC", text).upper()
    text = re.sub(r"\b(APARTMENT|APT)\b", "FLAT", text)
    text = re.sub(r"[^A-Z0-9]+", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text or None


def build_address_key(row: pd.Series) -> str | None:
    """Build the unit-preserving address-plus-postcode identity key."""

    postcode = normalize_postcode(row.get("postcode"))
    components = [
        normalize_address_component(row.get("address1")),
        normalize_address_component(row.get("address2")),
        normalize_address_component(row.get("address3")),
    ]
    components = [value for value in components if value]
    if not components:
        fallback = normalize_address_component(row.get("address"))
        components = [fallback] if fallback else []
    if postcode is None or not components:
        return None
    return "|".join([postcode, *components])


def property_id_from_address_key(lad_code: str, address_key: str) -> str:
    """Create a stable privacy-safe property identifier."""

    digest = hashlib.sha256(f"{lad_code}|{address_key}".encode("utf-8")).hexdigest()
    return f"EPCP_{digest[:24].upper()}"


def coalesce_certificate_datetime(frame: pd.DataFrame) -> pd.Series:
    """Return the best certificate event date using the locked precedence."""

    result = pd.Series(pd.NaT, index=frame.index, dtype="datetime64[ns]")
    for field in ("lodgement_datetime", "lodgement_date", "inspection_date"):
        if field not in frame.columns:
            continue
        parsed = pd.to_datetime(frame[field], errors="coerce", utc=True)
        parsed = parsed.dt.tz_localize(None).dt.normalize()
        result = result.combine_first(parsed)
    return result
