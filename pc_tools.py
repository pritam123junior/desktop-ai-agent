"""Small, allowlisted Windows/business toolset for the JARVIS agent."""
from __future__ import annotations
import os
import re
import webbrowser
from pathlib import Path
from urllib.parse import urlparse

WORKSPACE = Path.home() / "Documents" / "JARVIS_Workspace"
OUTPUTS = WORKSPACE / "JARVIS_Output"
OUTPUTS.mkdir(parents=True, exist_ok=True)
WORKSPACE.mkdir(parents=True, exist_ok=True)

TOOL_SCHEMAS = [
  {"type":"function","function":{"name":"open_app","description":"Open one of the explicitly allowlisted Windows apps.","parameters":{"type":"object","properties":{"app":{"type":"string","enum":["notepad","calculator","paint","file explorer"]}},"required":["app"]}}},
  {"type":"function","function":{"name":"open_website","description":"Open a public HTTP or HTTPS website in the default browser. Do not use for submitting forms or handling credentials.","parameters":{"type":"object","properties":{"url":{"type":"string"}},"required":["url"]}}},
  {"type":"function","function":{"name":"list_workspace_files","description":"List files in the user's JARVIS workspace, optionally in a relative subfolder.","parameters":{"type":"object","properties":{"subfolder":{"type":"string"}}}}},
  {"type":"function","function":{"name":"read_workspace_text_file","description":"Read a UTF-8 text, CSV, Markdown, or log file from the JARVIS workspace. Never read credentials or key files.","parameters":{"type":"object","properties":{"relative_path":{"type":"string"}},"required":["relative_path"]}}},
  {"type":"function","function":{"name":"create_word_document","description":"Create a new Word DOCX report in JARVIS_Output. Does not overwrite existing files.","parameters":{"type":"object","properties":{"title":{"type":"string"},"body":{"type":"string"},"filename":{"type":"string"}},"required":["title","body"]}}},
  {"type":"function","function":{"name":"create_excel_workbook","description":"Create a new Excel XLSX workbook in JARVIS_Output. Provide column headers and rows of cell values. Does not overwrite existing files.","parameters":{"type":"object","properties":{"title":{"type":"string"},"headers":{"type":"array","items":{"type":"string"}},"rows":{"type":"array","items":{"type":"array","items":{}}},"filename":{"type":"string"}},"required":["title","headers","rows"]}}}
]

def _safe_name(value, default):
    value = re.sub(r"[^A-Za-z0-9._ -]", "", str(value or "")).strip()
    value = value[:80].strip(" .")
    return value or default

def _workspace_path(relative):
    candidate = (WORKSPACE / str(relative or "")).resolve()
    if candidate != WORKSPACE and WORKSPACE not in candidate.parents:
        raise ValueError("Path must stay inside the JARVIS workspace.")
    if any(part.startswith(".") for part in candidate.relative_to(WORKSPACE).parts):
        raise ValueError("Hidden folders/files are not accessible.")
    if candidate.suffix.lower() in {".env", ".pem", ".key", ".p12", ".pfx", ".sqlite", ".db"}:
        raise ValueError("This file type is blocked.")
    return candidate

def _unique_output(filename, extension):
    stem = _safe_name(Path(filename or "JARVIS_Report").stem, "JARVIS_Report")
    target = OUTPUTS / f"{stem}{extension}"
    index = 2
    while target.exists():
        target = OUTPUTS / f"{stem}_{index}{extension}"
        index += 1
    return target

def execute_tool(name, args):
    if name == "open_app":
        app = str(args.get("app", "")).lower()
        commands = {
            "notepad": "notepad.exe",
            "calculator": "calc.exe",
            "paint": "mspaint.exe",
            "file explorer": "explorer.exe",
        }
        if app not in commands:
            raise ValueError("App is not allowlisted.")
        if os.name != "nt":
            raise RuntimeError("This app launcher is Windows-only.")
        os.startfile(commands[app])
        return {"ok": True, "message": f"Opened {app}."}

    if name == "open_website":
        url = str(args.get("url", "")).strip()
        if not re.match(r"^https?://", url, re.I):
            url = "https://" + url
        parsed = urlparse(url)
        if parsed.scheme not in {"http", "https"} or not parsed.hostname or parsed.username or parsed.password:
            raise ValueError("Only public HTTP/HTTPS URLs without embedded credentials are allowed.")
        webbrowser.open(url)
        return {"ok": True, "message": f"Asked the default browser to open {url}."}

    if name == "list_workspace_files":
        folder = _workspace_path(args.get("subfolder", ""))
        if not folder.exists():
            return {"ok": True, "files": [], "workspace": str(WORKSPACE)}
        if not folder.is_dir():
            raise ValueError("The requested workspace path is not a folder.")
        files = []
        for item in sorted(folder.rglob("*")):
            if item.is_file() and len(files) < 100:
                try:
                    _workspace_path(str(item.relative_to(WORKSPACE)))
                    files.append(str(item.relative_to(WORKSPACE)))
                except ValueError:
                    continue
        return {"ok": True, "workspace": str(WORKSPACE), "files": files}

    if name == "read_workspace_text_file":
        path = _workspace_path(args.get("relative_path", ""))
        if not path.is_file():
            raise FileNotFoundError("File not found in JARVIS workspace.")
        if path.suffix.lower() not in {".txt", ".md", ".csv", ".tsv", ".log"}:
            raise ValueError("Only TXT, MD, CSV, TSV and LOG files can be read by this tool.")
        if path.stat().st_size > 1_000_000:
            raise ValueError("Files larger than 1 MB are blocked.")
        return {"ok": True, "path": str(path), "content": path.read_text(encoding="utf-8", errors="replace")[:20000]}

    if name == "create_word_document":
        from docx import Document
        title = str(args.get("title", "Business Report"))[:180]
        body = str(args.get("body", ""))
        if len(body) > 50000:
            raise ValueError("Document content is limited to 50,000 characters.")
        target = _unique_output(args.get("filename", title), ".docx")
        doc = Document()
        doc.add_heading(title, 0)
        for paragraph in body.splitlines():
            doc.add_paragraph(paragraph)
        doc.save(target)
        return {"ok": True, "created": str(target)}

    if name == "create_excel_workbook":
        from openpyxl import Workbook
        from openpyxl.styles import Font, PatternFill
        title = str(args.get("title", "Business Data"))[:180]
        headers = args.get("headers", [])
        rows = args.get("rows", [])
        if not isinstance(headers, list) or not headers or len(headers) > 40:
            raise ValueError("Provide 1–40 column headers.")
        if not isinstance(rows, list) or len(rows) > 5000:
            raise ValueError("Provide no more than 5,000 rows.")
        if any(not isinstance(row, list) or len(row) != len(headers) for row in rows):
            raise ValueError("Every data row must have the same number of cells as the headers.")
        target = _unique_output(args.get("filename", title), ".xlsx")
        wb = Workbook()
        ws = wb.active
        ws.title = re.sub(r"[\[\]:*?/\\]", "", title)[:31] or "Report"
        ws.append(headers)
        for row in rows:
            ws.append(row)
        for cell in ws[1]:
            cell.font = Font(bold=True, color="FFFFFF")
            cell.fill = PatternFill("solid", fgColor="26364F")
        ws.freeze_panes = "A2"
        ws.auto_filter.ref = ws.dimensions
        for column in ws.columns:
            letter = column[0].column_letter
            max_len = max((len(str(c.value or "")) for c in column), default=10)
            ws.column_dimensions[letter].width = min(max(max_len + 2, 12), 42)
        wb.save(target)
        return {"ok": True, "created": str(target), "rows": len(rows)}

    raise ValueError(f"Unknown tool: {name}")
