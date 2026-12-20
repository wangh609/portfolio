"""Rebuild both offline releases from the editable project. Python standard library only."""
import base64
from pathlib import Path
import re
from zipfile import ZipFile, ZIP_DEFLATED

ROOT = Path(__file__).resolve().parents[1]
DIST = ROOT / "dist"

def embed_script(match):
    path = ROOT / match.group(1)
    script = path.read_text(encoding="utf-8")
    if path.name == "main.js":
        def media_url(media_match):
            source = ROOT / media_match.group(1)
            mime = {".mp3": "audio/mpeg", ".mp4": "video/mp4"}[source.suffix]
            encoded = base64.b64encode(source.read_bytes()).decode("ascii")
            return f'"data:{mime};base64,{encoded}"'
        script = re.sub(r'"(assets/(?:audio|video)/[^"]+\.(?:mp3|mp4))"', media_url, script)
    return "<script>" + script + "</script>"

def build():
    DIST.mkdir(exist_ok=True)
    html = (ROOT / "index.html").read_text(encoding="utf-8")
    css = (ROOT / "styles/style.css").read_text(encoding="utf-8")
    font = ROOT / "assets/fonts/GoAHeadBlock.ttf"
    css = css.replace("../assets/fonts/GoAHeadBlock.ttf",
                      "data:font/ttf;base64," + base64.b64encode(font.read_bytes()).decode("ascii"))
    for name in ("night-shift.png", "cover.png"):
        poster = ROOT / "assets/textures" / name
        embedded_poster = "data:image/png;base64," + base64.b64encode(poster.read_bytes()).decode("ascii")
        css = css.replace("../assets/textures/" + name, embedded_poster)
    html = html.replace('<link rel="stylesheet" href="styles/style.css">', "<style>" + css + "</style>")
    html = re.sub(r'<script src="([^"]+)"></script>', embed_script, html)
    (DIST / "GoAHead.html").write_text(html, encoding="utf-8")

    files = [ROOT / "index.html", ROOT / "README.md", Path(__file__).resolve(), ROOT / "tools/test-duo.cjs",
             ROOT / "tools/build_type.py"]
    for folder in ["src", "styles", "assets", "docs"]:
        files.extend(p for p in (ROOT / folder).rglob("*") if p.is_file() and not p.name.startswith("~$"))
    with ZipFile(DIST / "GoAHead-Demo.zip", "w", ZIP_DEFLATED) as archive:
        for path in sorted(files):
            archive.write(path, "GoAHead-Demo/" + path.relative_to(ROOT).as_posix())

if __name__ == "__main__":
    build()

