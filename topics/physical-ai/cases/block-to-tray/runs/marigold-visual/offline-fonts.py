"""Remove the renderer's optional hosted fonts from the local figure."""
import re
from pathlib import Path

figure = Path(__file__).with_name("architecture.html")
html = figure.read_text()
external_font = r'<link\b[^>]*href="https://fonts\.(?:googleapis|gstatic)\.com[^"]*"[^>]*>\s*'
figure.write_text(re.sub(external_font, "", html))
