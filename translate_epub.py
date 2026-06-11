import os
import sys
import json
import time
import argparse
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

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
    "Văn phong dịch mượt mà, tự nhiên, phù hợp với văn hóa Việt Nam. "
    "Không giải thích gì thêm, chỉ trả về đoạn code HTML sau khi dịch."
)

MEDIA_TAGS = ("img", "svg", "figure", "object", "picture", "video", "audio", "embed", "iframe", "canvas", "image")
PLACEHOLDER_PREFIX = "⟦MEDIA"
MAX_CHUNK_CHARS = 30_000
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
    text = text.strip()
    if text.startswith("```"):
        lines = text.split("\n")
        lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        text = "\n".join(lines).strip()
    return text


def count_media_tags(html_content: str) -> dict[str, int]:
    soup = BeautifulSoup(html_content, "html.parser")
    return {tag: len(soup.find_all(tag)) for tag in MEDIA_TAGS}


def extract_media_placeholders(soup: BeautifulSoup) -> dict[str, str]:
    """Thay thế ảnh/SVG/biểu đồ bằng placeholder để Gemini không làm mất."""
    placeholders: dict[str, str] = {}
    for i, tag in enumerate(soup.find_all(MEDIA_TAGS)):
        key = f"{PLACEHOLDER_PREFIX}{i}⟧"
        placeholders[key] = str(tag)
        tag.replace_with(key)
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


def set_body_inner_html(soup: BeautifulSoup, inner_html: str):
    body = soup.body
    if body is None:
        return inner_html
    wrapper = BeautifulSoup(f"<body>{inner_html}</body>", "html.parser")
    body.clear()
    for child in list(wrapper.body.children):
        body.append(child)
    return str(soup)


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
    return clean_llm_html(response.text)


def split_html_into_chunks(html_content: str, max_chars: int = MAX_CHUNK_CHARS) -> list[str]:
    """Chia HTML lớn thành các khối theo thẻ block để giảm số lần gọi API."""
    soup = BeautifulSoup(html_content, "html.parser")
    body = soup.body
    if body is None:
        if len(html_content) <= max_chars:
            return [html_content]
        return [html_content[i : i + max_chars] for i in range(0, len(html_content), max_chars)]

    blocks = [child for child in body.children if str(child).strip()]
    if not blocks:
        return [html_content]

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
    result = set_body_inner_html(soup, translated_inner)

    warnings = []
    before = count_media_tags(html_content)
    after = count_media_tags(result)
    for tag in MEDIA_TAGS:
        if after[tag] < before[tag]:
            warnings.append(f"mất {before[tag] - after[tag]} thẻ <{tag}> — giữ nguyên chương gốc")
            return html_content, warnings

    return result, warnings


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


def process_epub(
    input_path: str,
    output_path: str,
    work_dir: str | None,
    model: str,
    workers: int,
    resume: bool,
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

            if media_warnings:
                print(f"\n⚠️  [{idx + 1}/{total_items}] '{name}': {', '.join(media_warnings)}")

            stage_file.write_text(translated, encoding="utf-8")
            spine_items[idx].set_content(translated.encode("utf-8"))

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
    print("🎉 Hoàn thành!")
    print(f"   Kết quả:     {output_path}")
    print(f"   Stage HTML:  {stages_dir}/")
    print(f"   Checkpoint:  {checkpoints_dir}/")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Dịch file sách EPUB từ tiếng Anh sang tiếng Việt bằng Gemini API."
    )
    parser.add_argument("input_file", help="Đường dẫn đến file EPUB tiếng Anh cần dịch (Ví dụ: book.epub)")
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

    args = parser.parse_args()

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
    )
