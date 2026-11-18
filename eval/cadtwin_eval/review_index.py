"""One list page for a batch run: model, contract state, key counts and a link to each review page."""

from __future__ import annotations

import html
from pathlib import Path


def _cell(value) -> str:
    if value is None:
        return '<span class="pending">null</span>'
    if isinstance(value, float):
        return f"{value:.4g}"
    if isinstance(value, (list, tuple)):
        return ", ".join(_cell(v) for v in value)
    return html.escape(str(value))


def _table(headers, rows) -> str:
    head = "".join(f"<th>{html.escape(h)}</th>" for h in headers)
    body = "".join("<tr>" + "".join(f"<td>{cell}</td>" for cell in row) + "</tr>" for row in rows)
    return f"<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"


STYLE = """
body{font:14px/1.45 system-ui,-apple-system,"Segoe UI","Malgun Gothic",sans-serif;margin:24px;color:#1d2330;
background:#fff;max-width:1200px}h1{font-size:20px}table{border-collapse:collapse;width:100%;margin:8px 0}
th,td{border:1px solid #d8dde6;padding:4px 8px;text-align:left;vertical-align:top}th{background:#f3f5f9}
.pending{color:#a0522d;font-weight:600}.fail{color:#c0392b;font-weight:600}.ok{color:#1e824c;font-weight:600}
"""


def render_index(rows: list[dict], path: Path) -> str:
    path = Path(path)
    lines = []
    for row in rows:
        link = row.get("review_path")
        href = html.escape(Path(link).relative_to(path.parent).as_posix()) if link else None
        state = ("confirmed" if row.get("contract_confirmed") else "draft" if row.get("contract_versions")
                 else "no contract")
        status = row.get("status")
        lines.append([html.escape(str(row["model"])), html.escape(str(row.get("kind") or "")), state,
                      *(_cell(row.get(k)) for k in ("bodies", "moving_joints", "leaf_occurrences",
                                                    "pending")),
                      f'<span class="{"ok" if status == "ok" else "fail"}">{html.escape(str(status))}</span>',
                      f'<a href="{href}">open</a>' if link else "-"])
    headers = ["model", "kind", "contract", "bodies", "moving joints", "CAD leaves", "pending", "build",
               "review"]
    page = f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><title>Review index</title>
<style>{STYLE}</style></head><body><h1>Contract review index</h1>
{_table(headers, lines)}
</body></html>"""
    path.write_text(page, encoding="utf-8")
    return str(path)
