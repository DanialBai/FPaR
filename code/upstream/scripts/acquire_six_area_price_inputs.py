"""Explicit CLI for auditable acquisition of six-area price-spine inputs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_DIR = REPO_ROOT / "scripts"
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from six_area_price_spine.config import DEFAULT_FOUNDATION_MASTER, SOURCE_CATALOG_PATH, SOURCE_SPECS
from six_area_price_spine.sources import (
    SourceReceipt,
    acquire_sources,
    validate_source_receipt,
)


RECEIPT_FIELDS = (
    "source_id",
    "source_url",
    "retrieved_at_utc",
    "byte_size",
    "sha256",
    "destination",
)


def _source_ids(prices: bool, geography: bool, all_sources: bool, explicit: list[str]) -> list[str]:
    if not any((prices, geography, all_sources, explicit)):
        raise ValueError("choose --source-id, --prices, --geography, or --all")
    selected = list(explicit)
    if prices or all_sources:
        selected.extend(spec.source_id for spec in SOURCE_SPECS if spec.source_family in {"ofgem_cap", "govuk_epg", "desnz_oil"})
    if geography or all_sources:
        selected.extend(spec.source_id for spec in SOURCE_SPECS if spec.source_family in {"onspd", "neso_dno", "neso_gsp", "ons_boundary"})
    return list(dict.fromkeys(selected))


def _expected_receipt_ids(source_ids: list[str]) -> list[str]:
    specs = {spec.source_id: spec for spec in SOURCE_SPECS}
    expected = []
    for source_id in source_ids:
        expected.append(source_id)
        spec = specs.get(source_id)
        if spec is not None and spec.source_family == "onspd":
            expected.append(f"{source_id}_filtered")
    return expected


def _read_prior_receipts(
    receipt_path: Path,
    expected_ids: list[str],
) -> dict[str, SourceReceipt] | None:
    if not receipt_path.exists():
        return None
    try:
        payload = json.loads(receipt_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError("existing receipt is not valid UTF-8 JSON") from exc
    if not isinstance(payload, list):
        raise ValueError("existing receipt must be a JSON list")
    receipts: dict[str, SourceReceipt] = {}
    for row in payload:
        if not isinstance(row, dict) or tuple(row) != RECEIPT_FIELDS:
            raise ValueError("existing receipt fields do not match the locked contract")
        try:
            receipt = SourceReceipt(**row)
        except TypeError as exc:
            raise ValueError("existing receipt fields are invalid") from exc
        validate_source_receipt(receipt)
        if receipt.source_id in receipts:
            raise ValueError("existing receipt contains duplicate source IDs")
        receipts[receipt.source_id] = receipt
    if set(receipts) != set(expected_ids):
        raise ValueError("existing receipt IDs do not match selected sources")
    return receipts


def _write_receipts_atomic(receipt_path: Path, payload: list[dict[str, object]]) -> None:
    receipt_path.parent.mkdir(parents=True, exist_ok=True)
    partial = receipt_path.with_name(receipt_path.name + ".part")
    if partial.exists():
        partial.unlink()
    try:
        partial.write_text(
            json.dumps(payload, indent=2) + "\n",
            encoding="utf-8",
        )
        partial.replace(receipt_path)
    except Exception:
        if partial.exists():
            partial.unlink()
        raise


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog", type=Path, default=SOURCE_CATALOG_PATH)
    parser.add_argument("--source-id", action="append", default=[])
    parser.add_argument("--prices", action="store_true")
    parser.add_argument("--geography", action="store_true")
    parser.add_argument("--all", action="store_true", dest="all_sources")
    parser.add_argument("--refresh", action="store_true")
    parser.add_argument("--foundation-master", type=Path, default=DEFAULT_FOUNDATION_MASTER)
    parser.add_argument("--receipt-path", type=Path)
    arguments = parser.parse_args(argv)
    try:
        source_ids = _source_ids(arguments.prices, arguments.geography, arguments.all_sources, arguments.source_id)
    except ValueError as exc:
        parser.error(str(exc))
    expected_receipt_ids = _expected_receipt_ids(source_ids)
    prior_receipts = (
        _read_prior_receipts(arguments.receipt_path, expected_receipt_ids)
        if arguments.receipt_path
        else None
    )
    acquire_arguments = (
        arguments.catalog,
        source_ids,
        arguments.refresh,
        arguments.foundation_master,
    )
    receipts = (
        acquire_sources(
            *acquire_arguments,
            prior_receipts=prior_receipts,
        )
        if prior_receipts is not None
        else acquire_sources(*acquire_arguments)
    )
    payload = [receipt.to_dict() for receipt in receipts]
    if [receipt.source_id for receipt in receipts] != expected_receipt_ids:
        raise ValueError("acquisition receipt IDs do not match selected sources")
    if arguments.receipt_path:
        _write_receipts_atomic(arguments.receipt_path, payload)
    else:
        print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
