from pathlib import Path
ROOT = Path(__file__).resolve().parent
VIDEO = ROOT / "videos" / "videoBun.MOV"
OUTPUT = ROOT / "output"
TESSERACT = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
LANG = "eng"
SAMPLE_FPS = 3
PREVIEW_WIDTH = 720
PAGE_WIDTH = 1500
PAGE_HEIGHT = 2320
MOTION_THRESHOLD = 12.0
STABLE_SECONDS = 1.2 #still
HOLD_SECONDS = 0.3
TEXT_SIMILARITY = 0.62
SHOW_PREVIEW = True

EXPECTED_PAGES = 4
REQUIRE_PRINTED_NUMBER = False  # Page numbers in phone video are often too small for OCR.
