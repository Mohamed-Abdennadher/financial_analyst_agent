import fitz  # PyMuPDF
import numpy as np
from PIL import Image, ImageEnhance
from rapidocr_onnxruntime import RapidOCR
import time
import os
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor, as_completed

# --- Config -----------------------------------------------------------
# Resolve project root (directory containing this script) for output paths.
_PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
_OUTPUT_DIR = os.path.join(_PROJECT_ROOT, "data", "artifacts", "raw")

# RapidOCR/onnxruntime multi-threads internally by default. If you run
# several worker PROCESSES that each also spin up several internal threads,
# you oversubscribe the CPU and can end up SLOWER than the serial version.
# These env vars cap the internal thread pools used by common math backends.
# Tune THREADS_PER_WORKER and MAX_WORKERS together so their product is
# roughly your physical core count.
THREADS_PER_WORKER = 1
MAX_WORKERS = max(1, min(4, mp.cpu_count() // THREADS_PER_WORKER))

os.environ["OMP_NUM_THREADS"] = str(THREADS_PER_WORKER)
os.environ["OPENBLAS_NUM_THREADS"] = str(THREADS_PER_WORKER)
os.environ["MKL_NUM_THREADS"] = str(THREADS_PER_WORKER)

# --- Per-worker globals -------------------------------------------------
# Each worker process gets its OWN fitz document handle and its OWN OCR
# engine, created once via the initializer below (not once per page).
_worker_doc = None
_worker_engine = None


def _init_worker(pdf_path):
    global _worker_doc, _worker_engine
    _worker_doc = fitz.open(pdf_path)
    _worker_engine = RapidOCR()


def get_rotation_from_text_layer(page, min_chars=20):
    """
    Zero-OCR fast path for born-digital pages. Returns the ABSOLUTE rotation
    (0/90/180/270) to SET on the page so embedded text displays upright, or
    None if there isn't enough extractable text (page is likely a scanned
    image -> caller should fall back to OCR).

    Verified empirically: PyMuPDF's line['dir'] reflects the raw content
    direction and is NOT affected by the page's current /Rotate value, so
    this is safe to use as-is regardless of whatever rotation is already set.
    Mapping (also verified empirically via OCR round-trip):
        dir (1,0)  -> 0    dir (-1,0) -> 180
        dir (0,-1) -> 90   dir (0,1)  -> 270
    """
    d = page.get_text("dict")
    votes = {}
    total_chars = 0
    for block in d.get("blocks", []):
        for line in block.get("lines", []):
            text_len = sum(len(s["text"]) for s in line.get("spans", []))
            if text_len < 3:
                continue
            dx, dy = line["dir"]
            if abs(dx) >= abs(dy):
                angle = 0 if dx >= 0 else 180
            else:
                angle = 90 if dy < 0 else 270
            votes[angle] = votes.get(angle, 0) + text_len
            total_chars += text_len

    if total_chars < min_chars:
        return None  # not enough embedded text -> treat as scanned page

    return max(votes, key=votes.get)


def _check_page_rotation_via_ocr(page, engine):
    """OCR fallback for scanned/image pages only (no usable text layer)."""
    pix = page.get_pixmap(dpi=70)
    img_pil = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)

    w, h = img_pil.size
    crop = img_pil.crop((int(w * 0.1), int(h * 0.25), int(w * 0.9), int(h * 0.6)))
    img_np = np.array(crop)

    # Detection-only: this step only needs box SHAPES, not recognized text,
    # so skip recognition (the most expensive part) entirely here.
    boxes, _ = engine(img_np, use_det=True, use_cls=False, use_rec=False)

    if not boxes:
        return 0

    wide_count = sum(1 for b in boxes if abs(b[1][0] - b[0][0]) > abs(b[3][1] - b[0][1]))

    if (wide_count / len(boxes)) >= 0.5:
        return 0

    # Ambiguous/sideways case (rare branch) - only now pay for recognition,
    # and only on two small crops. use_cls=False is important here: with the
    # default (True), RapidOCR's internal angle classifier silently corrects
    # 180-degree flips before recognition, which makes BOTH rotated crops
    # come back with near-identical high confidence and breaks this
    # comparison. Disabling it made 90 vs 270 disambiguation actually correct
    # (confirmed by testing: the wrong orientation then fails to recognize).
    s90 = crop.rotate(90, expand=True)
    r90, _ = engine(np.array(s90), use_cls=False)
    c90 = sum(float(l[2]) for l in r90) / len(r90) if r90 else 0

    s270 = crop.rotate(270, expand=True)
    r270, _ = engine(np.array(s270), use_cls=False)
    c270 = sum(float(l[2]) for l in r270) / len(r270) if r270 else 0

    return 270 if c90 > c270 else 90


def _process_page(page_index):
    """
    Runs in a worker process. Only computes what correction is needed - no
    writes. Returns (page_index, mode, value):
      mode="set" -> value is the ABSOLUTE rotation to set (text-layer path)
      mode="add" -> value is the relative correction, added to page.rotation
                    (OCR fallback path, same convention as your original code)
    """
    global _worker_doc, _worker_engine
    page = _worker_doc[page_index]

    text_angle = get_rotation_from_text_layer(page)
    if text_angle is not None:
        return page_index, "set", text_angle

    angle = _check_page_rotation_via_ocr(page, _worker_engine)
    return page_index, "add", angle


def _build_output_path(pdf_path):
    """Build the output path: data/artifacts/raw/<stem>_oriented.pdf"""
    stem = os.path.splitext(os.path.basename(pdf_path))[0]
    return os.path.join(_OUTPUT_DIR, f"{stem}_oriented.pdf")


def _process_single_pdf(pdf_path):
    """
    Process one PDF file: detect and fix page rotations, save the result
    to data/artifacts/raw/<original_name>_oriented.pdf.
    Returns the output file path.
    """
    output_path = _build_output_path(pdf_path)
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    start = time.time()

    doc = fitz.open(pdf_path)
    num_pages = len(doc)
    doc.close()

    print(f"\n📄 {os.path.basename(pdf_path)} — {num_pages} pages, {MAX_WORKERS} worker(s)")

    results = {}
    text_layer_hits = 0
    with ProcessPoolExecutor(
        max_workers=MAX_WORKERS,
        initializer=_init_worker,
        initargs=(pdf_path,),
    ) as executor:
        futures = {executor.submit(_process_page, i): i for i in range(num_pages)}
        for future in as_completed(futures):
            page_index, mode, value = future.result()
            results[page_index] = (mode, value)
            if mode == "set":
                text_layer_hits += 1
            if value != 0:
                print(f"  Page {page_index + 1:02d}: [{mode}] -> {value}°")

    # Apply all rotations sequentially in the main process, then save once.
    # (set_rotation + save must happen on one document instance.)
    doc = fitz.open(pdf_path)
    fixed_count = 0
    for i in range(num_pages):
        mode, value = results.get(i, ("add", 0))
        page = doc[i]
        if mode == "set":
            if page.rotation != value:
                page.set_rotation(value)
                fixed_count += 1
        else:
            if value != 0:
                page.set_rotation((page.rotation + value) % 360)
                fixed_count += 1
    doc.save(output_path)
    doc.close()

    duration = time.time() - start
    print(f"  ({text_layer_hits}/{num_pages} via text layer) "
          f"Fixed {fixed_count} pages in {duration:.2f}s -> {output_path}")

    return output_path


def orient_doc(*, file_path=None, folder_path=None):
    """
    Detect and fix page rotations for PDF files.

    Parameters
    ----------
    file_path : str, optional
        Path to a single PDF file to process.
    folder_path : str, optional
        Path to a folder containing PDF files (non-recursive).

    Exactly one of the two must be provided.

    Returns
    -------
    list[str]
        Paths to the corrected PDFs saved in data/artifacts/raw/.
    """
    if file_path and folder_path:
        raise ValueError("Provide either file_path or folder_path, not both.")
    if not file_path and not folder_path:
        raise ValueError("Provide either file_path or folder_path.")

    # Collect PDF paths to process
    if file_path:
        if not os.path.isfile(file_path):
            print(f"❌ File not found: {file_path}")
            return []
        pdf_paths = [os.path.abspath(file_path)]
    else:
        if not os.path.isdir(folder_path):
            print(f"❌ Folder not found: {folder_path}")
            return []
        pdf_paths = sorted(
            os.path.join(folder_path, f)
            for f in os.listdir(folder_path)
            if f.lower().endswith(".pdf")
        )
        if not pdf_paths:
            print(f"⚠️  No PDF files found in: {folder_path}")
            return []

    total_start = time.time()
    print(f"🚀 {len(pdf_paths)} PDF(s) to process. Output dir: {_OUTPUT_DIR}")

    output_paths = []
    for pdf in pdf_paths:
        out = _process_single_pdf(pdf)
        output_paths.append(out)

    total_duration = time.time() - total_start
    print(f"\n✅ All done in {total_duration:.2f}s — {len(output_paths)} file(s) saved.")
    return output_paths


def convert_to_grayscale(img: Image.Image) -> Image.Image:
    """
    Convert a PIL Image to grayscale, replacing transparent backgrounds with white.
    """
    if img.mode in ('RGBA', 'LA') or (img.mode == 'P' and 'transparency' in img.info):
        alpha = img.convert('RGBA').split()[-1]
        bg = Image.new("RGBA", img.size, (255, 255, 255, 255))
        bg.paste(img, mask=alpha)
        return bg.convert("L")
    return img.convert("L")


def enhance_image(img: Image.Image, sharpen_factor: float = 2.0, contrast_factor: float = 1.5) -> Image.Image:
    """
    Sharpen the image and increase its contrast.
    
    Parameters:
    ----------
    img : PIL.Image.Image
        The input image.
    sharpen_factor : float
        Factor to adjust sharpness (1.0 is original, >1.0 sharpens).
    contrast_factor : float
        Factor to adjust contrast (1.0 is original, >1.0 increases contrast).
    """
    # Apply sharpening
    sharpness_enhancer = ImageEnhance.Sharpness(img)
    img_sharpened = sharpness_enhancer.enhance(sharpen_factor)
    
    # Apply contrast
    contrast_enhancer = ImageEnhance.Contrast(img_sharpened)
    img_enhanced = contrast_enhancer.enhance(contrast_factor)
    
    return img_enhanced
