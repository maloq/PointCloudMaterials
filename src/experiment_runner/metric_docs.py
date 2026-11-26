"""Bind new numerical row tables to their registered definitions and implementation hashes."""

import hashlib
import json
from pathlib import Path

from src.runtime.config import save_csv, save_json
from src.runtime.paths import REPO


def write_metric_rows(rows, root, *, family, name, columns=None):
    """Export a nonempty table, preserving frozen definitions for prior releases."""
    root = Path(root)
    doc = REPO / "docs/metrics" / f"{family}.md"
    contract = json.loads((doc.parent / "contracts.json").read_text())[family]
    actual = {
        file: hashlib.sha256((REPO / file).read_bytes()).hexdigest()
        for file in contract["files"]
    }
    if actual != contract["files"] or contract.get("status") == "retired":
        raise ValueError(f"Review the registered metric definition for {family}")
    receipt = root / "technical/metric-contract.json"
    definition = root / "tables/METRICS.md"
    identity = dict(family=family, files=actual)
    if receipt.exists() and json.loads(receipt.read_text()) != identity:
        raise ValueError(f"{receipt} already names a different calculation")
    if definition.exists() and definition.read_bytes() != doc.read_bytes():
        raise ValueError(
            f"Export to a fresh analysis directory to preserve {definition}"
        )
    table = root / "tables" / f"{name}.csv"
    if not rows:
        raise ValueError(f"Empty numerical export {table}")
    save_csv(table, rows, columns=columns)
    definition.write_bytes(doc.read_bytes())
    save_json(receipt, identity)
    save_json(
        root / "technical/table-contracts" / f"{name}.json",
        dict(
            table=table.name,
            family=family,
            sha256=hashlib.sha256(table.read_bytes()).hexdigest(),
        ),
    )
    return table
