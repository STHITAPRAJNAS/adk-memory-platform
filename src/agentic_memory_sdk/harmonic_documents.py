
import csv
from html.parser import HTMLParser
import io
import json
import re
from typing import Any
import xml.etree.ElementTree as ET
import zipfile
import zlib


from .models import (
    DocumentSectionEntry,
)

from .harmonic_distiller import HarmonicDistiller


class _SimpleHTMLSectionParser(HTMLParser):
    """Stdlib HTML parser that preserves `<h1>`–`<h4>` section breadcrumbs."""

    def __init__(self, doc_title: str):
        super().__init__()
        self.doc_title = doc_title
        self._headings: dict[int, str] = {}
        self._active_heading_level: int | None = None
        self._heading_buf: list[str] = []
        self._para_buf: list[str] = []
        self.sections: list[tuple[str, str]] = []
        self._in_ignored = False

    def _current_path(self) -> str:
        parts = [self.doc_title] if self.doc_title else []
        for lvl in sorted(self._headings.keys()):
            if self._headings[lvl]:
                parts.append(self._headings[lvl])
        return " > ".join(parts) or "Document"

    def _flush_para(self) -> None:
        txt = "\n".join(line.strip() for line in "".join(self._para_buf).splitlines() if line.strip())
        self._para_buf.clear()
        if txt:
            self.sections.append((self._current_path(), txt))

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        t = tag.lower()
        if t in ("script", "style"):
            self._in_ignored = True
            return
        if t in ("h1", "h2", "h3", "h4"):
            self._flush_para()
            self._active_heading_level = int(t[1])
            self._heading_buf.clear()
        elif t in ("li",):
            self._para_buf.append("\n- ")
        elif t in ("p", "div", "tr", "br", "section", "article"):
            self._para_buf.append("\n")

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t in ("script", "style"):
            self._in_ignored = False
            return
        if t in ("h1", "h2", "h3", "h4") and self._active_heading_level is not None:
            lvl = self._active_heading_level
            title = " ".join("".join(self._heading_buf).split())
            self._headings[lvl] = title
            for deeper in [k for k in self._headings if k > lvl]:
                del self._headings[deeper]
            self._active_heading_level = None
            self._heading_buf.clear()
        elif t in ("section", "article"):
            self._flush_para()

    def handle_data(self, data: str) -> None:
        if self._in_ignored:
            return
        if self._active_heading_level is not None:
            self._heading_buf.append(data)
        else:
            self._para_buf.append(data)

    def finalize(self) -> list[tuple[str, str]]:
        self._flush_para()
        return self.sections


class HarmonicDocumentProcessor:
    """
    Hierarchical Multi-Format Document & Runbook Builder (`DocumentMemoryBuilder` + `processors/*` upgrade).

    Supported formats (zero mandatory external binary dependencies):
      - Markdown (`.md`), Plain/Structured Text (`.txt`), HTML (`.html`), CSV/TSV (`.csv`, `.tsv`),
        JSON (`.json`), YAML (`.yaml`/`.yml`)
      - Microsoft Word (`.docx`), PowerPoint (`.pptx`), Excel (`.xlsx`) via stdlib OOXML `zipfile` + `ElementTree`
      - PDF (`.pdf`) via `pypdf` if installed, or stdlib FlateDecode PDF `BT...ET` text-stream reader

    Automatically classifies each hierarchical section into:
      - `memory_type="factual"` -> Harmonic Episodic + Tier-2 Ontology Graph fact
      - `memory_type="procedural"` -> Harmonic Episodic + Tier-3 `PlaybookRecord` (`workflow_steps` + `summary`)
    """

    _MD_HEADING_RE = re.compile(r"^(#{1,4})\s+(.+?)\s*$")
    _NUMBERED_STEP_RE = re.compile(
        r"^\s*(?:(?:step\s*)?(\d+)[\.\)\:]|[-*]\s+step\s+\d+[\.\)\:])\s+(.+)$",
        re.I,
    )
    _PROCEDURAL_CUE_RE = re.compile(
        r"\b(?:procedure|runbook|playbook|sop|workflow|escalation|checklist|"
        r"failover\s+steps|remediation|recovery\s+steps|how\s+to|troubleshooting\s+steps)\b",
        re.I,
    )

    @classmethod
    def detect_format(cls, filename: str = "", mime_type: str = "") -> str:
        ext = filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
        mt = mime_type.lower()
        if ext in ("md", "markdown") or "markdown" in mt:
            return "markdown"
        if ext in ("html", "htm") or "html" in mt:
            return "html"
        if ext == "csv" or "csv" in mt:
            return "csv"
        if ext == "tsv" or "tab-separated" in mt:
            return "tsv"
        if ext == "json" or "application/json" in mt:
            return "json"
        if ext in ("yaml", "yml") or "yaml" in mt:
            return "yaml"
        if ext == "docx" or "wordprocessingml" in mt:
            return "docx"
        if ext == "pptx" or "presentationml" in mt:
            return "pptx"
        if ext == "xlsx" or "spreadsheetml" in mt:
            return "xlsx"
        if ext == "pdf" or "application/pdf" in mt:
            return "pdf"
        return "markdown"

    @classmethod
    def parse_sections(
        cls,
        content: str | bytes,
        *,
        document_title: str = "Document",
        filename: str = "",
        mime_type: str = "",
    ) -> tuple[str, list[tuple[str, str]]]:
        fmt = cls.detect_format(filename=filename, mime_type=mime_type)
        if fmt == "docx":
            raw_bytes = content if isinstance(content, bytes) else content.encode("utf-8")
            return fmt, cls._parse_docx(raw_bytes, document_title)
        if fmt == "pptx":
            raw_bytes = content if isinstance(content, bytes) else content.encode("utf-8")
            return fmt, cls._parse_pptx(raw_bytes, document_title)
        if fmt == "xlsx":
            raw_bytes = content if isinstance(content, bytes) else content.encode("utf-8")
            return fmt, cls._parse_xlsx(raw_bytes, document_title)
        if fmt == "pdf":
            raw_bytes = content if isinstance(content, bytes) else content.encode("latin-1")
            return fmt, cls._parse_pdf(raw_bytes, document_title)

        text = content.decode("utf-8", errors="replace") if isinstance(content, bytes) else content
        if fmt == "html":
            parser = _SimpleHTMLSectionParser(document_title)
            parser.feed(text)
            return fmt, parser.finalize()
        if fmt in ("csv", "tsv"):
            delim = "\t" if fmt == "tsv" else ","
            return fmt, cls._parse_delimited(text, document_title, delimiter=delim)
        if fmt == "json":
            data = json.loads(text)
            return fmt, cls._flatten_structured(data, document_title)
        if fmt == "yaml":
            import yaml

            data = yaml.safe_load(text)
            return fmt, cls._flatten_structured(data, document_title)
        return fmt, cls._parse_markdown_or_text(text, document_title)

    @classmethod
    def _parse_markdown_or_text(
        cls, text: str, doc_title: str, max_section_chars: int = 1800
    ) -> list[tuple[str, str]]:
        headings: dict[int, str] = {}
        buf: list[str] = []
        sections: list[tuple[str, str]] = []
        in_fence = False

        def _path() -> str:
            parts = [doc_title] if doc_title else []
            for lvl in sorted(headings.keys()):
                if headings[lvl] and headings[lvl] != doc_title:
                    parts.append(headings[lvl])
            return " > ".join(parts) or "Document"

        def _flush() -> None:
            body = "\n".join(buf).strip()
            buf.clear()
            if not body:
                return
            path = _path()
            if len(body) <= max_section_chars:
                sections.append((path, body))
                return
            # Split long unheaded text cleanly on double-newline paragraph boundaries
            chunk: list[str] = []
            chunk_len = 0
            for para in re.split(r"\n\s*\n", body):
                p = para.strip()
                if not p:
                    continue
                if chunk and chunk_len + len(p) > max_section_chars:
                    sections.append((path, "\n\n".join(chunk)))
                    chunk = [p]
                    chunk_len = len(p)
                else:
                    chunk.append(p)
                    chunk_len += len(p)
            if chunk:
                sections.append((path, "\n\n".join(chunk)))

        for line in text.splitlines():
            if line.strip().startswith("```"):
                in_fence = not in_fence
                buf.append(line)
                continue
            if not in_fence:
                m = cls._MD_HEADING_RE.match(line)
                if m:
                    _flush()
                    lvl = len(m.group(1))
                    headings[lvl] = m.group(2).strip()
                    for deeper in [k for k in headings if k > lvl]:
                        del headings[deeper]
                    continue
            buf.append(line)
        _flush()
        return sections

    @classmethod
    def _parse_delimited(
        cls, text: str, doc_title: str, delimiter: str = ",", rows_per_section: int = 10
    ) -> list[tuple[str, str]]:
        reader = csv.reader(io.StringIO(text), delimiter=delimiter)
        all_rows = [r for r in reader if any(cell.strip() for cell in r)]
        if not all_rows:
            return []
        headers = [h.strip() or f"col_{i}" for i, h in enumerate(all_rows[0])]
        data_rows = all_rows[1:] if len(all_rows) > 1 else all_rows
        sections: list[tuple[str, str]] = []
        for start in range(0, len(data_rows), rows_per_section):
            batch = data_rows[start : start + rows_per_section]
            lines = []
            for r in batch:
                kv = ", ".join(
                    f"{headers[i] if i < len(headers) else f'col_{i}'}: {val.strip()}"
                    for i, val in enumerate(r)
                    if val.strip()
                )
                if kv:
                    lines.append(kv)
            if lines:
                path = f"{doc_title} > Rows {start + 1}-{start + len(batch)}"
                sections.append((path, "\n".join(lines)))
        return sections

    @classmethod
    def _flatten_structured(
        cls, data: Any, prefix: str
    ) -> list[tuple[str, str]]:
        sections: list[tuple[str, str]] = []
        if isinstance(data, dict):
            scalars = []
            for k, v in data.items():
                if isinstance(v, (dict, list)):
                    sections.extend(cls._flatten_structured(v, f"{prefix} > {k}"))
                else:
                    scalars.append(f"{k}: {v}")
            if scalars:
                sections.insert(0, (prefix, "\n".join(scalars)))
        elif isinstance(data, list):
            if all(not isinstance(x, (dict, list)) for x in data):
                sections.append((prefix, "\n".join(f"- {x}" for x in data)))
            else:
                for idx, item in enumerate(data, start=1):
                    sections.extend(cls._flatten_structured(item, f"{prefix} > Item {idx}"))
        else:
            sections.append((prefix, str(data)))
        return sections

    @classmethod
    def _parse_docx(cls, raw_bytes: bytes, doc_title: str) -> list[tuple[str, str]]:
        ns = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
        headings: dict[int, str] = {}
        buf: list[str] = []
        sections: list[tuple[str, str]] = []

        def _path() -> str:
            parts = [doc_title] if doc_title else []
            for lvl in sorted(headings.keys()):
                if headings[lvl] and headings[lvl] != doc_title:
                    parts.append(headings[lvl])
            return " > ".join(parts) or "Document"

        def _flush() -> None:
            txt = "\n".join(buf).strip()
            buf.clear()
            if txt:
                sections.append((_path(), txt))

        with zipfile.ZipFile(io.BytesIO(raw_bytes)) as zf:
            xml_bytes = zf.read("word/document.xml")
        root = ET.fromstring(xml_bytes)
        for p in root.findall(".//w:body/w:p", ns):
            texts = [t.text for t in p.findall(".//w:t", ns) if t.text]
            line = "".join(texts).strip()
            if not line:
                continue
            style_el = p.find("./w:pPr/w:pStyle", ns)
            style_val = (
                style_el.attrib.get(f"{{{ns['w']}}}val", "") if style_el is not None else ""
            )
            hm = re.match(r"heading\s*([1-4])", style_val, re.I)
            if hm:
                _flush()
                lvl = int(hm.group(1))
                headings[lvl] = line
                for deeper in [k for k in headings if k > lvl]:
                    del headings[deeper]
            else:
                num_pr = p.find("./w:pPr/w:numPr", ns)
                if num_pr is not None and not cls._NUMBERED_STEP_RE.match(line):
                    buf.append(f"{len(buf) + 1}. {line}")
                else:
                    buf.append(line)
        _flush()
        return sections

    @classmethod
    def _parse_pptx(cls, raw_bytes: bytes, doc_title: str) -> list[tuple[str, str]]:
        ns = {"a": "http://schemas.openxmlformats.org/drawingml/2006/main"}
        sections: list[tuple[str, str]] = []
        with zipfile.ZipFile(io.BytesIO(raw_bytes)) as zf:
            slide_names = sorted(
                [
                    name
                    for name in zf.namelist()
                    if re.match(r"^ppt/slides/slide\d+\.xml$", name)
                ],
                key=lambda s: int(re.findall(r"\d+", s)[0]),
            )
            for idx, sname in enumerate(slide_names, start=1):
                root = ET.fromstring(zf.read(sname))
                paras: list[str] = []
                for p in root.findall(".//a:p", ns):
                    runs = [t.text for t in p.findall(".//a:t", ns) if t.text]
                    line = "".join(runs).strip()
                    if line:
                        paras.append(line)
                if paras:
                    slide_heading = paras[0][:60]
                    body = "\n".join(paras[1:]) if len(paras) > 1 else paras[0]
                    sections.append((f"{doc_title} > Slide {idx}: {slide_heading}", body))
        return sections

    @classmethod
    def _parse_xlsx(cls, raw_bytes: bytes, doc_title: str) -> list[tuple[str, str]]:
        ns = {"s": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
        shared_strings: list[str] = []
        sections: list[tuple[str, str]] = []
        with zipfile.ZipFile(io.BytesIO(raw_bytes)) as zf:
            if "xl/sharedStrings.xml" in zf.namelist():
                ss_root = ET.fromstring(zf.read("xl/sharedStrings.xml"))
                for si in ss_root.findall(".//s:si", ns):
                    txt = "".join(t.text for t in si.findall(".//s:t", ns) if t.text)
                    shared_strings.append(txt)
            sheet_names = sorted(
                name
                for name in zf.namelist()
                if re.match(r"^xl/worksheets/sheet\d+\.xml$", name)
            )
            for s_idx, sname in enumerate(sheet_names, start=1):
                s_root = ET.fromstring(zf.read(sname))
                rows_parsed: list[list[str]] = []
                for row_el in s_root.findall(".//s:sheetData/s:row", ns):
                    vals: list[str] = []
                    for c_el in row_el.findall("./s:c", ns):
                        c_type = c_el.attrib.get("t", "")
                        v_el = c_el.find("./s:v", ns)
                        is_el = c_el.find("./s:is", ns)
                        if c_type == "s" and v_el is not None and v_el.text is not None:
                            si_idx = int(v_el.text)
                            vals.append(
                                shared_strings[si_idx]
                                if 0 <= si_idx < len(shared_strings)
                                else ""
                            )
                        elif c_type == "inlineStr" and is_el is not None:
                            vals.append(
                                "".join(t.text for t in is_el.findall(".//s:t", ns) if t.text)
                            )
                        elif v_el is not None and v_el.text is not None:
                            vals.append(v_el.text)
                        else:
                            vals.append("")
                    if any(v.strip() for v in vals):
                        rows_parsed.append(vals)
                if rows_parsed:
                    csv_buf = io.StringIO()
                    writer = csv.writer(csv_buf)
                    writer.writerows(rows_parsed)
                    sections.extend(
                        cls._parse_delimited(
                            csv_buf.getvalue(), f"{doc_title} > Sheet {s_idx}"
                        )
                    )
        return sections

    @classmethod
    def _parse_pdf(cls, raw_bytes: bytes, doc_title: str) -> list[tuple[str, str]]:
        # Prefer pypdf if installed in the environment
        try:
            from pypdf import PdfReader  # type: ignore[import-not-found]

            reader = PdfReader(io.BytesIO(raw_bytes))
            sections: list[tuple[str, str]] = []
            for p_idx, page in enumerate(reader.pages, start=1):
                txt = (page.extract_text() or "").strip()
                if txt:
                    sections.append((f"{doc_title} > Page {p_idx}", txt))
            if sections:
                return sections
        except ImportError:
            pass

        # Stdlib PDF text-object reader (supports uncompressed & FlateDecode text streams)
        extracted_chunks: list[str] = []
        for m in re.finditer(rb"stream\r?\n(.*?)\r?\nendstream", raw_bytes, re.S):
            stream_data = m.group(1)
            decoded: bytes
            try:
                decoded = zlib.decompress(stream_data)
            except zlib.error:
                decoded = stream_data
            text_ops = re.findall(rb"\(([^()\\]*(?:\\.[^()\\]*)*)\)\s*Tj", decoded)
            for arr in re.findall(rb"\[(.*?)\]\s*TJ", decoded, re.S):
                text_ops.extend(re.findall(rb"\(([^()\\]*(?:\\.[^()\\]*)*)\)", arr))
            if text_ops:
                chunk = " ".join(
                    op.replace(rb"\(", b"(")
                    .replace(rb"\)", b")")
                    .replace(rb"\\", b"\\")
                    .decode("latin-1", errors="ignore")
                    for op in text_ops
                ).strip()
                if chunk:
                    extracted_chunks.append(chunk)
        if not extracted_chunks:
            raise ValueError(
                "Could not extract text from PDF stream (install `pypdf` for complex/compressed font maps or OCR scanned PDFs first)."
            )
        return [
            (f"{doc_title} > Section {idx}", ch)
            for idx, ch in enumerate(extracted_chunks, start=1)
        ]

    @classmethod
    def build_section_entries(
        cls,
        content: str | bytes,
        *,
        document_title: str = "Document",
        filename: str = "",
        mime_type: str = "",
    ) -> tuple[str, list[DocumentSectionEntry]]:
        fmt, raw_sections = cls.parse_sections(
            content,
            document_title=document_title,
            filename=filename,
            mime_type=mime_type,
        )
        entries: list[DocumentSectionEntry] = []
        for hierarchy_path, sec_text in raw_sections:
            leaf_title = hierarchy_path.split(" > ")[-1].strip()
            steps: list[str] = []
            non_step_lines: list[str] = []
            for line in sec_text.splitlines():
                sm = cls._NUMBERED_STEP_RE.match(line)
                if sm:
                    steps.append(sm.group(2).strip())
                elif line.strip():
                    non_step_lines.append(line.strip())

            # Also recognize bulleted steps when heading/body explicitly declares a procedure/runbook
            if len(steps) < 2 and cls._PROCEDURAL_CUE_RE.search(f"{hierarchy_path}\n{sec_text}"):
                bullet_steps = [
                    re.sub(r"^\s*[-*•]\s+", "", ln).strip()
                    for ln in sec_text.splitlines()
                    if re.match(r"^\s*[-*•]\s+\S+", ln)
                ]
                if len(bullet_steps) >= 2:
                    steps = bullet_steps

            is_procedural = len(steps) >= 2
            distilled_leaf = HarmonicDistiller.distill_primary_abstraction(
                f"{leaf_title}: {' '.join(non_step_lines[:2]) or sec_text[:160]}",
                max_words=8,
            )
            if " > " in hierarchy_path:
                ancestors = " > ".join(hierarchy_path.split(" > ")[:-1])
                primary_abs = f"{ancestors} > {distilled_leaf}"[:140]
            else:
                primary_abs = distilled_leaf

            cues = HarmonicDistiller.distill_cue_anchors(
                f"{hierarchy_path}. {sec_text}",
                primary_abstraction=primary_abs,
                max_cues=4,
            )
            summary = (
                " ".join(non_step_lines[:2])[:240]
                if non_step_lines
                else f"{len(steps)}-step procedure for {hierarchy_path}"
            )
            entries.append(
                DocumentSectionEntry(
                    section_title=leaf_title,
                    hierarchy_path=hierarchy_path,
                    memory_type="procedural" if is_procedural else "factual",
                    primary_abstraction=primary_abs,
                    cue_anchors=cues,
                    content_text=f"[{hierarchy_path}]\n{sec_text}",
                    workflow_steps=[
                        f"{idx}. {st}" for idx, st in enumerate(steps, start=1)
                    ]
                    if is_procedural
                    else [],
                    summary=summary,
                )
            )
        return fmt, entries
