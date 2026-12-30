import subprocess
from pathlib import Path

from src.data_pipeline import REPORTS_DIR

HTML_PATH = REPORTS_DIR / "research_paper.html"
PDF_PATH = REPORTS_DIR / "Employee_Attrition_Research_Paper.pdf"
CHROME_BIN = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"


def main():
    if not HTML_PATH.exists():
        raise FileNotFoundError(f"Missing HTML input: {HTML_PATH}")
    cmd = [
        CHROME_BIN,
        "--headless=new",
        "--disable-gpu",
        "--no-pdf-header-footer",
        f"--print-to-pdf={PDF_PATH}",
        HTML_PATH.resolve().as_uri(),
    ]
    subprocess.run(cmd, check=True)
    print(f"Exported {PDF_PATH} ({PDF_PATH.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
