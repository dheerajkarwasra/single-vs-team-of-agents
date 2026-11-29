"""Summary tables and Excel exports. Raw evidence remains in JSONL."""

import pandas as pd
from openpyxl.cell.cell import ILLEGAL_CHARACTERS_RE


def summarize(results):
    """Quick per-setup table: pass/fail and token use."""
    return results.groupby("setup", sort=False).agg(
        tasks=("passed", "size"),
        passed=("passed", "sum"),
        pass_pct=("passed", lambda s: 100.0 * s.mean()),
        mean_tokens=("tokens", "mean"),
        mean_planner_tokens=("planner_tokens", "mean"),
        mean_coder_tokens=("coder_tokens", "mean"),
    ).reset_index().round(2)


def save_excel(path, tables):
    """Write each table to its own sheet, stripping characters Excel cannot store."""
    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        for name, table in tables.items():
            clean = table.copy()
            for column in clean.select_dtypes(include=["object", "string"]):
                clean[column] = clean[column].str.replace(ILLEGAL_CHARACTERS_RE, "", regex=True)
            clean.to_excel(writer, sheet_name=name, index=False)
        for sheet in writer.sheets.values():
            for row in sheet:
                for cell in row:
                    if cell.data_type == "f":
                        cell.data_type = "s"
