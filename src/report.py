"""Markdown helpers: render tables and refresh script-owned sections of a report."""
import re

import pandas as pd


def md_table(df: pd.DataFrame, digits: int = 4) -> str:
    fmt = lambda v: (f"{v:,.{digits}f}".rstrip("0").rstrip(".") if isinstance(v, float) else f"{v:,}" if isinstance(v, int)
                     else " ".join(str(v).split()).replace("|", "\\|"))      # one line per row; a pipe would split the cell
    rows = [[fmt(v.item() if hasattr(v, "item") else v) for v in r] for r in df.itertuples(index=False)]
    lines = ["| " + " | ".join(map(str, df.columns)) + " |", "|" + "---|" * len(df.columns)]
    return "\n".join(lines + ["| " + " | ".join(r) + " |" for r in rows])


def write_section(path: str, key: str, text: str) -> None:
    """Replace the content between <!-- AUTO:key --> and <!-- /AUTO:key --> in a report."""
    with open(path, encoding="utf-8") as f:
        doc = f.read()
    pattern = re.compile(rf"(<!-- AUTO:{key} -->).*?(<!-- /AUTO:{key} -->)", re.S)
    assert pattern.search(doc), f"marker AUTO:{key} not found in {path}"
    with open(path, "w", encoding="utf-8") as f:
        f.write(pattern.sub(lambda m: f"{m.group(1)}\n{text.strip()}\n{m.group(2)}", doc))
