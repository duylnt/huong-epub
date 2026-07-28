import os
import sys
import re
import json
import time
import argparse
import shutil
import subprocess
import threading
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from urllib.parse import unquote
from xml.etree import ElementTree as ET

from google import genai
from google.genai import types
import ebooklib
from ebooklib import epub
from bs4 import BeautifulSoup
from tenacity import retry, stop_after_attempt, wait_exponential

# Kiểm tra và khởi tạo Gemini Client từ biến môi trường GEMINI_API_KEY
try:
    client = genai.Client()
except Exception as e:
    print("❌ Lỗi: Chưa cấu hình biến môi trường GEMINI_API_KEY hoặc key không hợp lệ.")
    print("Vui lòng chạy lệnh: export GEMINI_API_KEY='mã_key_của_bạn' trước khi chạy script.")
    sys.exit(1)

PROMPT_DICH = (
    "Bạn là một dịch giả sách chuyên nghiệp. Hãy dịch văn bản HTML sau đây từ tiếng Anh sang tiếng Việt. "
    "Yêu cầu: Chỉ dịch phần chữ hiển thị, GIỮ NGUYÊN toàn bộ các thẻ HTML (như <p>, <h1>, <h2>, <h3>, "
    "<span>, <i>, <b>, <li>, <div>, <img>, <svg>, <figure>...). "
    "TUYỆT ĐỐI KHÔNG xóa hoặc thay đổi các placeholder dạng ⟦MEDIA0⟧, ⟦MEDIA1⟧... — giữ nguyên vị trí và nội dung. "
    "KHÔNG trả về tài liệu HTML đầy đủ (không thêm <html>, <head>, <body>). "
    "Chỉ trả về cùng các thẻ HTML đã nhận, với phần chữ đã dịch. "
    "Văn phong dịch mượt mà, tự nhiên, phù hợp với văn hóa Việt Nam. "
    "Không giải thích gì thêm, chỉ trả về đoạn code HTML sau khi dịch."
)

MEDIA_TAGS = ("img", "svg", "figure", "object", "picture", "video", "audio", "embed", "iframe", "canvas", "image")
PLACEHOLDER_PREFIX = "⟦MEDIA"
MAX_CHUNK_CHARS = 30_000
# Bản dịch quá ngắn so với gốc → coi như lỗi (tránh trang trắng)
MIN_TEXT_RATIO = 0.35
progress_lock = threading.Lock()


def format_duration(seconds: float) -> str:
    seconds = max(0, int(seconds))
    m, s = divmod(seconds, 60)
    h, m = divmod(m, 60)
    if h:
        return f"{h}h{m:02d}m"
    if m:
        return f"{m}m{s:02d}s"
    return f"{s}s"


def print_progress(done: int, total: int, label: str = "", start_time: float | None = None):
    if total == 0:
        return
    pct = done / total * 100
    bar_len = 30
    filled = int(bar_len * done / total)
    bar = "█" * filled + "░" * (bar_len - filled)
    eta = ""
    if start_time and done > 0:
        elapsed = time.time() - start_time
        remaining = (total - done) * elapsed / done
        eta = f" | ETA: {format_duration(remaining)}"
    line = f"\r[{bar}] {pct:5.1f}% ({done}/{total}) {label}{eta}   "
    sys.stdout.write(line)
    sys.stdout.flush()


def sanitize_filename(name: str) -> str:
    return "".join(c if c.isalnum() or c in "._-" else "_" for c in name)


def get_cover_document_names(book) -> set[str]:
    """Tên file HTML được đánh dấu là trang cover — không dịch."""
    names: set[str] = set()
    for item in book.get_items():
        if isinstance(item, epub.EpubCoverHtml):
            names.add(item.get_name())
        elif item.get_type() == ebooklib.ITEM_DOCUMENT:
            props = getattr(item, "properties", None) or []
            if "cover" in props:
                names.add(item.get_name())
    for guide_item in book.guide:
        if guide_item.get("type") == "cover":
            href = guide_item.get("href", "")
            if href:
                names.add(href.split("#")[0])
    return names


def is_cover_document(item, cover_names: set[str]) -> bool:
    if isinstance(item, (epub.EpubCoverHtml, epub.EpubNav)):
        return True
    name = item.get_name()
    if name in cover_names:
        return True
    basename = os.path.basename(name).lower()
    return basename.startswith("cover") and basename.endswith((".xhtml", ".html", ".htm"))


def find_cover_image_item(book):
    for item in book.get_items():
        if isinstance(item, epub.EpubCover):
            return item

    for item in book.get_items_of_type(ebooklib.ITEM_IMAGE):
        props = getattr(item, "properties", None) or []
        if "cover-image" in props:
            return item

    for _ns, ns_data in book.metadata.items():
        for _value, attrs in ns_data.get("meta", []):
            if attrs and attrs.get("name") == "cover":
                cover_id = attrs.get("content")
                if cover_id:
                    try:
                        return book.get_item_with_id(cover_id)
                    except KeyError:
                        pass

    cover_names = get_cover_document_names(book)
    for doc_name in cover_names:
        try:
            doc_item = book.get_item_with_href(doc_name)
        except KeyError:
            continue
        soup = BeautifulSoup(doc_item.get_content().decode("utf-8", errors="replace"), "html.parser")
        img = soup.find("img")
        if img and img.get("src"):
            src = img["src"].split("#")[0]
            try:
                return book.get_item_with_href(src)
            except KeyError:
                doc_dir = os.path.dirname(doc_name)
                try:
                    return book.get_item_with_href(os.path.normpath(os.path.join(doc_dir, src)))
                except KeyError:
                    pass
    return None


def snapshot_cover_items(book, cover_names: set[str]) -> dict[str, bytes]:
    """Lưu nội dung gốc của cover để khôi phục trước khi ghi EPUB."""
    snapshot: dict[str, bytes] = {}
    for item in book.get_items():
        if isinstance(item, epub.EpubCover):
            snapshot[item.get_id()] = item.get_content()
        elif is_cover_document(item, cover_names):
            snapshot[item.get_id()] = item.get_content()
    return snapshot


def restore_cover_snapshot(book, snapshot: dict[str, bytes]):
    for item_id, content in snapshot.items():
        try:
            item = book.get_item_with_id(item_id)
        except KeyError:
            continue
        item.content = content


def save_cover_image(book, work_path: Path, cover_names: set[str]) -> Path | None:
    cover_item = find_cover_image_item(book)
    if cover_item is None:
        return None

    ext = Path(cover_item.get_name()).suffix.lower()
    if ext not in {".jpg", ".jpeg", ".png", ".gif", ".webp", ".svg"}:
        media = getattr(cover_item, "media_type", "") or ""
        ext = {
            "image/jpeg": ".jpg",
            "image/png": ".png",
            "image/gif": ".gif",
            "image/webp": ".webp",
            "image/svg+xml": ".svg",
        }.get(media, ".jpg")

    cover_path = work_path / f"cover{ext}"
    cover_path.write_bytes(cover_item.get_content())
    return cover_path


def clean_llm_html(text: str) -> str:
    """Loại bỏ markdown code fence mà LLM có thể bọc quanh HTML."""
    if not text:
        return ""
    text = text.strip()
    if text.startswith("```"):
        lines = text.split("\n")
        lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        text = "\n".join(lines).strip()
    return text


def visible_text_len(html_content: str) -> int:
    soup = BeautifulSoup(html_content, "html.parser")
    return len(soup.get_text(" ", strip=True))


def count_media_tags(html_content: str) -> dict[str, int]:
    soup = BeautifulSoup(html_content, "html.parser")
    return {tag: len(soup.find_all(tag)) for tag in MEDIA_TAGS}


def extract_media_placeholders(soup: BeautifulSoup) -> dict[str, str]:
    """Thay thế ảnh/SVG/biểu đồ bằng placeholder để Gemini không làm mất."""
    placeholders: dict[str, str] = {}
    for i, tag in enumerate(soup.find_all(MEDIA_TAGS)):
        key = f"{PLACEHOLDER_PREFIX}{i}⟧"
        placeholders[key] = str(tag)
        tag.replace_with(soup.new_string(key))
    return placeholders


def restore_media_placeholders(html_content: str, placeholders: dict[str, str]) -> str:
    result = html_content
    for key, original in placeholders.items():
        result = result.replace(key, original)
    return result


def get_body_inner_html(soup: BeautifulSoup) -> str:
    body = soup.body
    if body is None:
        return str(soup)
    return "".join(str(child) for child in body.children)


def normalize_llm_fragment(translated: str) -> str:
    """Chuẩn hóa output LLM về fragment HTML (không phải full document)."""
    translated = clean_llm_html(translated)
    if not translated:
        return ""

    soup = BeautifulSoup(translated, "html.parser")
    if soup.body is not None and (
        "<html" in translated.lower() or "<body" in translated.lower() or soup.head is not None
    ):
        return get_body_inner_html(soup)
    return translated


def set_body_inner_html(original_html: str, inner_html: str) -> str:
    """Gắn nội dung đã dịch vào body, giữ nguyên head/CSS/DOCTYPE gốc."""
    soup = BeautifulSoup(original_html, "html.parser")
    body = soup.body
    if body is None:
        return inner_html

    wrapper = BeautifulSoup(f"<div id='__wrap__'>{inner_html}</div>", "html.parser")
    wrap = wrapper.find(id="__wrap__")
    body.clear()
    if wrap is not None:
        for child in list(wrap.children):
            body.append(child)
    return str(soup)


def enable_raw_epub_content(item):
    """
    EbookLib khi ghi EPUB rebuild HTML từ template và chỉ copy element con của body.
    Hệ quả: mất CSS trong <head>, mất text node, parse lỗi → trang trắng.
    Ghi thẳng bytes gốc/đã dịch để tránh lỗi này.
    """
    if getattr(item, "_raw_content_enabled", False):
        return

    def get_content(default=None):
        content = item.content
        if content is None:
            return default or b""
        if isinstance(content, bytes):
            return content
        return content.encode("utf-8")

    item.get_content = get_content
    item._raw_content_enabled = True


@retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=2, max=30))
def translate_html_with_gemini(html_content: str, model: str) -> str:
    if not html_content.strip():
        return html_content

    response = client.models.generate_content(
        model=model,
        contents=html_content,
        config=types.GenerateContentConfig(
            system_instruction=PROMPT_DICH,
            temperature=0.3,
        ),
    )
    text = getattr(response, "text", None)
    if not text:
        raise ValueError("Gemini trả về nội dung rỗng")
    return normalize_llm_fragment(text)


def split_html_into_chunks(html_fragment: str, max_chars: int = MAX_CHUNK_CHARS) -> list[str]:
    """Chia fragment HTML (đã là nội dung body) thành các khối theo thẻ top-level."""
    if len(html_fragment) <= max_chars:
        return [html_fragment]

    # Bọc tạm để BeautifulSoup parse fragment ổn định
    soup = BeautifulSoup(f"<div id='__chunk_root__'>{html_fragment}</div>", "html.parser")
    root = soup.find(id="__chunk_root__")
    blocks = [child for child in root.children if str(child).strip()] if root else []
    if not blocks:
        return [html_fragment[i : i + max_chars] for i in range(0, len(html_fragment), max_chars)]

    chunks: list[str] = []
    current: list[str] = []
    current_len = 0

    for block in blocks:
        block_str = str(block)
        block_len = len(block_str)
        if block_len > max_chars:
            if current:
                chunks.append("".join(current))
                current, current_len = [], 0
            chunks.append(block_str)
            continue
        if current_len + block_len > max_chars and current:
            chunks.append("".join(current))
            current, current_len = [], 0
        current.append(block_str)
        current_len += block_len

    if current:
        chunks.append("".join(current))
    return chunks


def translate_inner_html(inner_html: str, model: str) -> str:
    chunks = split_html_into_chunks(inner_html)
    if len(chunks) == 1:
        return translate_html_with_gemini(chunks[0], model)

    translated_parts = []
    for chunk in chunks:
        translated_parts.append(translate_html_with_gemini(chunk, model))
    return "".join(translated_parts)


def translation_quality_ok(original_html: str, translated_html: str) -> tuple[bool, str]:
    """Từ chối bản dịch rỗng / quá ngắn để tránh trang trắng."""
    if not translated_html or not translated_html.strip():
        return False, "bản dịch rỗng"

    orig_len = visible_text_len(original_html)
    new_len = visible_text_len(translated_html)

    # Chương chỉ có ảnh/SVG, không có chữ → OK nếu vẫn còn media
    if orig_len == 0:
        before = sum(count_media_tags(original_html).values())
        after = sum(count_media_tags(translated_html).values())
        if before > 0 and after < before:
            return False, "mất media trên chương không có chữ"
        return True, ""

    if new_len == 0:
        return False, "mất toàn bộ chữ → trang trắng"

    if new_len < orig_len * MIN_TEXT_RATIO:
        return False, f"chữ còn {new_len}/{orig_len} (< {int(MIN_TEXT_RATIO * 100)}%)"

    return True, ""


def translate_chapter(html_content: str, model: str) -> tuple[str, list[str]]:
    """Dịch chương, giữ nguyên cấu trúc HTML và mọi ảnh/SVG/biểu đồ."""
    soup = BeautifulSoup(html_content, "html.parser")
    placeholders = extract_media_placeholders(soup)
    inner_html = get_body_inner_html(soup)

    if not inner_html.strip():
        return html_content, []

    translated_inner = translate_inner_html(inner_html, model)

    missing_placeholders = [k for k in placeholders if k not in translated_inner]
    if missing_placeholders:
        return html_content, [f"mất {len(missing_placeholders)} ảnh/SVG — giữ nguyên chương gốc"]

    translated_inner = restore_media_placeholders(translated_inner, placeholders)
    result = set_body_inner_html(html_content, translated_inner)

    ok, reason = translation_quality_ok(html_content, result)
    if not ok:
        return html_content, [f"{reason} — giữ nguyên chương gốc"]

    before = count_media_tags(html_content)
    after = count_media_tags(result)
    for tag in MEDIA_TAGS:
        if after[tag] < before[tag]:
            return html_content, [f"mất {before[tag] - after[tag]} thẻ <{tag}> — giữ nguyên chương gốc"]

    return result, []


def load_progress(progress_path: Path) -> dict:
    if progress_path.exists():
        with open(progress_path, encoding="utf-8") as f:
            return json.load(f)
    return {"completed": {}, "model": None}


def save_progress(progress_path: Path, progress: dict):
    with open(progress_path, "w", encoding="utf-8") as f:
        json.dump(progress, f, ensure_ascii=False, indent=2)


def apply_saved_stages(book, spine_items, stages_dir: Path, progress: dict):
    for item in spine_items:
        name = item.get_name()
        if name not in progress["completed"]:
            continue
        stage_file = stages_dir / progress["completed"][name]
        if stage_file.exists():
            item.set_content(stage_file.read_text(encoding="utf-8").encode("utf-8"))


def translate_one_item(idx: int, item, model: str) -> tuple[int, str, str, list[str], str | None]:
    """Dịch một chương, trả về (idx, tên, html đã dịch, cảnh báo media, lỗi)."""
    name = item.get_name()
    try:
        old_content = item.get_content().decode("utf-8")
        translated, warnings = translate_chapter(old_content, model)
        return idx, name, translated, warnings, None
    except Exception as e:
        return idx, name, "", [], str(e)


def find_weasyprint() -> str | None:
    for candidate in ("weasyprint", "/opt/homebrew/bin/weasyprint", "/usr/local/bin/weasyprint"):
        path = shutil.which(candidate) if os.path.sep not in candidate else candidate
        if path and os.path.isfile(path) and os.access(path, os.X_OK):
            return path
    return None


def _local(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def extract_epub_to_dir(epub_path: str, extract_dir: Path) -> Path:
    if extract_dir.exists():
        shutil.rmtree(extract_dir)
    extract_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(epub_path, "r") as zf:
        zf.extractall(extract_dir)

    container = extract_dir / "META-INF" / "container.xml"
    tree = ET.parse(container)
    rootfile = tree.find(
        ".//{urn:oasis:names:tc:opendocument:xmlns:container}rootfile"
    )
    if rootfile is None:
        raise RuntimeError("Không tìm thấy content.opf trong EPUB")
    opf_path = extract_dir / unquote(rootfile.get("full-path"))
    return opf_path


def resolve_href(base_dir: Path, href: str) -> Path:
    href = unquote(href.split("#")[0].split("?")[0])
    return (base_dir / href).resolve()


def rewrite_resource_urls(soup: BeautifulSoup, html_path: Path):
    """Đổi src/href tương đối thành đường dẫn file tuyệt đối để WeasyPrint đọc được."""
    html_dir = html_path.parent

    for tag in soup.find_all(["img", "source", "image"]):
        for attr in ("src", "xlink:href", "href"):
            val = tag.get(attr)
            if not val or val.startswith(("http://", "https://", "data:", "file:")):
                continue
            abs_path = resolve_href(html_dir, val)
            if abs_path.exists():
                tag[attr] = abs_path.as_uri()

    for tag in soup.find_all("svg"):
        # Cover SVG 3x3 + width/height 100% làm vỡ layout cả sách
        for attr in ("width", "height", "viewbox", "viewBox", "preserveaspectratio", "preserveAspectRatio"):
            if tag.has_attr(attr):
                del tag[attr]
        tag["style"] = "max-width:100%;height:auto;display:block;margin:0 auto;"


def sanitize_css_for_print(css_text: str) -> str:
    """Loại rule @page / body text-align center — tránh CSS bìa phá cả PDF."""
    # Bỏ toàn bộ @page { ... }
    css_text = re.sub(r"@page\s*\{[^{}]*\}", "", css_text, flags=re.IGNORECASE | re.DOTALL)
    # Bỏ text-align:center trên body
    css_text = re.sub(
        r"body\s*\{([^{}]*)\}",
        lambda m: "body {" + re.sub(r"text-align\s*:\s*center\s*;?", "", m.group(1), flags=re.I) + "}",
        css_text,
        flags=re.IGNORECASE | re.DOTALL,
    )
    # Ảnh cố định width/height px → cho co theo trang
    css_text = re.sub(r"(?m)^\s*(width|height)\s*:\s*\d+px\s*;?\s*$", "", css_text, flags=re.I)
    return css_text


def collect_print_stylesheets(opf_dir: Path, spine_hrefs: list[str]) -> list[str]:
    """Gom CSS từ các chương, sanitize, trả về nội dung để nhúng 1 lần vào <head>."""
    seen: set[Path] = set()
    chunks: list[str] = []
    for href in spine_hrefs:
        html_path = resolve_href(opf_dir, href)
        if not html_path.exists():
            continue
        soup = BeautifulSoup(html_path.read_text(encoding="utf-8", errors="replace"), "html.parser")
        if not soup.head:
            continue
        for link in soup.head.find_all("link", rel=lambda v: v and "stylesheet" in v):
            css_href = link.get("href")
            if not css_href:
                continue
            css_path = resolve_href(html_path.parent, css_href)
            if css_path in seen or not css_path.exists():
                continue
            seen.add(css_path)
            chunks.append(f"/* from {css_path.name} */\n{sanitize_css_for_print(css_path.read_text(encoding='utf-8', errors='replace'))}")
        for style_tag in soup.head.find_all("style"):
            chunks.append(sanitize_css_for_print(style_tag.get_text()))
    return chunks


PDF_BASE_CSS = """
@page {
  size: A4;
  margin: 18mm 16mm;
}
html, body {
  width: auto !important;
  max-width: none !important;
  margin: 0 !important;
  padding: 0 !important;
  text-align: left !important;
  color: #111;
  font-family: "Times New Roman", "Georgia", "Noto Serif", serif !important;
  font-size: 11.5pt !important;
  line-height: 1.55 !important;
}
p, div, li, td, th, span {
  max-width: 100% !important;
}
p {
  text-align: justify !important;
  text-indent: 0 !important;
  orphans: 3;
  widows: 3;
}
img, svg, image {
  max-width: 100% !important;
  width: auto !important;
  height: auto !important;
  display: block;
  margin: 12pt auto !important;
}
h1, h2, h3, h4 {
  page-break-after: avoid;
  text-align: left !important;
  line-height: 1.3 !important;
}
.chapter {
  page-break-before: always;
}
.chapter:first-child {
  page-break-before: auto;
}
.cover-page {
  page-break-after: always;
  text-align: center;
}
.cover-page img {
  max-width: 100% !important;
  max-height: 250mm !important;
  width: auto !important;
  height: auto !important;
  margin: 0 auto !important;
}
.mbp_pagebreak, .calibre1 {
  display: none !important;
  height: 0 !important;
  margin: 0 !important;
  border: 0 !important;
}
a { color: #1a4a8a; text-decoration: none; }
"""


def is_cover_or_nav_href(href: str) -> bool:
    name = os.path.basename(href).lower()
    return name.startswith("titlepage") or name.startswith("cover") or name in {"nav.xhtml", "toc.xhtml"}


def build_cover_section(html_path: Path) -> str:
    """Trang bìa: chỉ lấy ảnh, không mang CSS body{text-align:center} vào cả sách."""
    raw = html_path.read_text(encoding="utf-8", errors="replace")
    soup = BeautifulSoup(raw, "html.parser")
    rewrite_resource_urls(soup, html_path)

    img = soup.find("img")
    if img and img.get("src"):
        return f'<section class="cover-page"><img src="{img["src"]}" alt="Cover"/></section>'

    image = soup.find("image")
    if image is not None:
        href = image.get("xlink:href") or image.get("href")
        if href:
            return f'<section class="cover-page"><img src="{href}" alt="Cover"/></section>'

    # Fallback: cover.jpeg cạnh file HTML
    for candidate in (html_path.parent / "cover.jpeg", html_path.parent / "cover.jpg", html_path.parent / "cover.png"):
        if candidate.exists():
            return f'<section class="cover-page"><img src="{candidate.as_uri()}" alt="Cover"/></section>'
    return ""


def build_pdf_html_from_epub(epub_path: str, extract_dir: Path) -> Path:
    opf_path = extract_epub_to_dir(epub_path, extract_dir)
    opf_dir = opf_path.parent
    tree = ET.parse(opf_path)
    root = tree.getroot()

    manifest = {}
    for item in root.iter():
        if _local(item.tag) != "item":
            continue
        item_id = item.get("id")
        href = item.get("href")
        if item_id and href:
            manifest[item_id] = href

    spine_hrefs = []
    for itemref in root.iter():
        if _local(itemref.tag) != "itemref":
            continue
        idref = itemref.get("idref")
        if idref and idref in manifest:
            spine_hrefs.append(manifest[idref])

    if not spine_hrefs:
        raise RuntimeError("EPUB không có spine HTML để xuất PDF")

    book_css = "\n\n".join(collect_print_stylesheets(opf_dir, spine_hrefs))

    parts = [
        "<!DOCTYPE html>",
        '<html lang="vi"><head><meta charset="utf-8"/>',
        "<title>Translated EPUB</title>",
        "<style>",
        book_css,
        PDF_BASE_CSS,  # override cuối cùng — ưu tiên layout in ấn
        "</style>",
        "</head><body>",
    ]

    first_content = True
    for i, href in enumerate(spine_hrefs):
        html_path = resolve_href(opf_dir, href)
        if not html_path.exists():
            continue

        if is_cover_or_nav_href(href):
            cover_html = build_cover_section(html_path)
            if cover_html:
                parts.append(cover_html)
            continue

        raw = html_path.read_text(encoding="utf-8", errors="replace")
        soup = BeautifulSoup(raw, "html.parser")
        rewrite_resource_urls(soup, html_path)

        # Không nhúng <style>/<link> từng chương — đã gom vào head
        body = soup.body
        if body is None:
            continue
        inner = "".join(str(c) for c in body.children).strip()
        if not inner:
            continue

        cls = "chapter" if not first_content else "chapter first"
        first_content = False
        parts.append(f'<section class="{cls}" id="chapter-{i}">')
        parts.append(inner)
        parts.append("</section>")

    parts.append("</body></html>")
    out_html = extract_dir / "combined_for_pdf.html"
    out_html.write_text("\n".join(parts), encoding="utf-8")
    return out_html


def export_epub_to_pdf(epub_path: str, pdf_path: str, work_path: Path | None = None) -> str:
    """Xuất EPUB sang PDF bằng WeasyPrint."""
    weasy = find_weasyprint()
    if not weasy:
        raise RuntimeError(
            "Không tìm thấy WeasyPrint. Cài bằng: brew install weasyprint"
        )

    if work_path is None:
        work_path = Path(os.path.splitext(pdf_path)[0] + "_pdf_work")
    extract_dir = work_path / "pdf_extract"
    work_path.mkdir(parents=True, exist_ok=True)

    print("📄 Đang chuẩn bị HTML từ EPUB để xuất PDF...")
    html_path = build_pdf_html_from_epub(epub_path, extract_dir)

    print("🖨️  Đang render PDF bằng WeasyPrint...")
    result = subprocess.run(
        [weasy, str(html_path), str(pdf_path)],
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        err = (result.stderr or result.stdout or "").strip()
        raise RuntimeError(f"WeasyPrint lỗi: {err[:800]}")

    if not os.path.exists(pdf_path):
        raise RuntimeError("Xuất PDF thất bại: không tạo được file")

    size_mb = os.path.getsize(pdf_path) / (1024 * 1024)
    print(f"✅ Đã xuất PDF: {pdf_path} ({size_mb:.1f} MB)")
    return pdf_path


def process_epub(
    input_path: str,
    output_path: str,
    work_dir: str | None,
    model: str,
    workers: int,
    resume: bool,
    export_pdf: bool = False,
    pdf_path: str | None = None,
):
    if not os.path.exists(input_path):
        print(f"❌ Lỗi: Không tìm thấy file nguồn tại '{input_path}'")
        sys.exit(1)

    base_work = work_dir or f"{os.path.splitext(output_path)[0]}_work"
    work_path = Path(base_work)
    stages_dir = work_path / "stages"
    checkpoints_dir = work_path / "checkpoints"
    stages_dir.mkdir(parents=True, exist_ok=True)
    checkpoints_dir.mkdir(parents=True, exist_ok=True)
    progress_path = work_path / "progress.json"

    print(f"📖 Đang đọc file: {input_path}")
    book = epub.read_epub(input_path)

    # Quan trọng: ghi raw HTML, không để EbookLib rebuild (gây trang trắng)
    for item in book.get_items():
        if item.get_type() == ebooklib.ITEM_DOCUMENT:
            enable_raw_epub_content(item)

    cover_names = get_cover_document_names(book)
    cover_snapshot = snapshot_cover_items(book, cover_names)
    cover_image_path = save_cover_image(book, work_path, cover_names)

    spine_items = [
        item
        for item in book.get_items()
        if item.get_type() == ebooklib.ITEM_DOCUMENT and not is_cover_document(item, cover_names)
    ]
    image_items = list(book.get_items_of_type(ebooklib.ITEM_IMAGE))
    total_items = len(spine_items)
    print(f"🖼️  File ảnh trong EPUB: {len(image_items)} | Tài liệu cần dịch: {total_items}")
    if cover_names or cover_image_path:
        cover_pages = ", ".join(sorted(cover_names)) if cover_names else "(không có trang HTML cover)"
        print(f"📕 Cover: giữ nguyên, không dịch — {cover_pages}")
        if cover_image_path:
            print(f"   Ảnh cover đã lưu: {cover_image_path}")
    else:
        print("📕 Cover: không tìm thấy ảnh cover trong EPUB")

    progress = load_progress(progress_path) if resume else {"completed": {}, "model": model}
    if not resume:
        progress = {"completed": {}, "model": model}

    apply_saved_stages(book, spine_items, stages_dir, progress)
    done_count = sum(1 for item in spine_items if item.get_name() in progress["completed"])
    pending = [(i, item) for i, item in enumerate(spine_items) if item.get_name() not in progress["completed"]]

    print(f"📂 Thư mục làm việc: {work_path}")
    print(f"🔄 Tổng {total_items} chương | Đã xong: {done_count} | Còn lại: {len(pending)}")
    print(f"⚡ Model: {model} | Song song: {workers} luồng")
    print()

    if not pending:
        print("✅ Tất cả chương đã được dịch trước đó. Đang ghi file kết quả...")
    else:
        start_time = time.time()
        completed_in_run = 0

        def on_chapter_done(idx: int, name: str, translated: str, media_warnings: list[str], error: str | None):
            nonlocal done_count, completed_in_run
            stage_file = stages_dir / f"{idx:03d}_{sanitize_filename(name)}.html"

            if error:
                print(f"\n❌ [{idx + 1}/{total_items}] Lỗi '{name}': {error}")
                return

            if not translated or not translated.strip():
                print(f"\n⚠️  [{idx + 1}/{total_items}] '{name}': bản dịch rỗng — bỏ qua, giữ gốc")
                return

            if media_warnings:
                print(f"\n⚠️  [{idx + 1}/{total_items}] '{name}': {', '.join(media_warnings)}")

            stage_file.write_text(translated, encoding="utf-8")
            spine_items[idx].set_content(translated.encode("utf-8"))
            enable_raw_epub_content(spine_items[idx])

            with progress_lock:
                progress["completed"][name] = stage_file.name
                progress["model"] = model
                save_progress(progress_path, progress)
                done_count += 1
                completed_in_run += 1

                checkpoint_path = checkpoints_dir / f"checkpoint_{idx:03d}_{sanitize_filename(name)}.epub"
                epub.write_epub(str(checkpoint_path), book)

                print_progress(done_count, total_items, name[:40], start_time)
                print(f"\n💾 [{done_count}/{total_items}] {name}")
                print(f"   → Stage:  {stage_file}")
                print(f"   → Checkpoint: {checkpoint_path}")

        if workers <= 1:
            for idx, item in pending:
                _, name, translated, media_warnings, error = translate_one_item(idx, item, model)
                on_chapter_done(idx, name, translated, media_warnings, error)
        else:
            with ThreadPoolExecutor(max_workers=workers) as executor:
                futures = {
                    executor.submit(translate_one_item, idx, item, model): (idx, item.get_name())
                    for idx, item in pending
                }
                for future in as_completed(futures):
                    idx, name, translated, media_warnings, error = future.result()
                    on_chapter_done(idx, name, translated, media_warnings, error)

        elapsed = time.time() - start_time
        print()
        print(f"⏱️  Dịch {completed_in_run} chương mới trong {format_duration(elapsed)}")

    restore_cover_snapshot(book, cover_snapshot)

    print(f"\n💾 Đang lưu file kết quả: {output_path}")
    epub.write_epub(output_path, book)
    print("🎉 Hoàn thành dịch EPUB!")
    print(f"   Kết quả:     {output_path}")
    print(f"   Stage HTML:  {stages_dir}/")
    print(f"   Checkpoint:  {checkpoints_dir}/")

    if export_pdf:
        out_pdf = pdf_path or f"{os.path.splitext(output_path)[0]}.pdf"
        try:
            export_epub_to_pdf(output_path, out_pdf, work_path)
            print(f"   PDF:         {out_pdf}")
        except Exception as e:
            print(f"❌ Xuất PDF thất bại: {e}")
            sys.exit(1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Dịch file sách EPUB từ tiếng Anh sang tiếng Việt bằng Gemini API."
    )
    parser.add_argument(
        "input_file",
        nargs="?",
        help="Đường dẫn đến file EPUB tiếng Anh cần dịch (Ví dụ: book.epub)",
    )
    parser.add_argument("-o", "--output", help="Đường dẫn file EPUB kết quả (Tùy chọn)")
    parser.add_argument(
        "-w", "--work-dir",
        help="Thư mục lưu stage HTML, checkpoint EPUB và progress (mặc định: <output>_work)",
    )
    parser.add_argument(
        "-m", "--model",
        default="gemini-2.5-flash",
        help="Model Gemini (mặc định: gemini-2.5-flash — nhanh hơn gemini-2.5-pro)",
    )
    parser.add_argument(
        "-j", "--workers",
        type=int,
        default=4,
        help="Số luồng dịch song song (mặc định: 4)",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Tiếp tục từ checkpoint trước đó (bỏ qua chương đã dịch)",
    )
    parser.add_argument(
        "--pdf",
        action="store_true",
        help="Xuất thêm file PDF sau khi dịch xong",
    )
    parser.add_argument(
        "--pdf-output",
        help="Đường dẫn file PDF (mặc định: cùng tên EPUB, đuôi .pdf)",
    )
    parser.add_argument(
        "--pdf-only",
        metavar="EPUB",
        help="Chỉ xuất PDF từ file EPUB có sẵn (không dịch lại)",
    )

    args = parser.parse_args()

    if args.pdf_only:
        epub_src = args.pdf_only
        if not os.path.exists(epub_src):
            print(f"❌ Không tìm thấy EPUB: {epub_src}")
            sys.exit(1)
        out_pdf = args.pdf_output or f"{os.path.splitext(epub_src)[0]}.pdf"
        work = args.work_dir or f"{os.path.splitext(out_pdf)[0]}_pdf_work"
        try:
            export_epub_to_pdf(epub_src, out_pdf, Path(work))
        except Exception as e:
            print(f"❌ Xuất PDF thất bại: {e}")
            sys.exit(1)
        sys.exit(0)

    if not args.input_file:
        parser.error("Cần truyền input_file hoặc dùng --pdf-only")

    input_file = args.input_file
    if args.output:
        output_file = args.output
    else:
        name, ext = os.path.splitext(input_file)
        output_file = f"{name}_vi{ext}"

    process_epub(
        input_file,
        output_file,
        args.work_dir,
        args.model,
        max(1, args.workers),
        args.resume,
        export_pdf=args.pdf or bool(args.pdf_output),
        pdf_path=args.pdf_output,
    )
