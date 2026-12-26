"""Every ```text block in a lesson must be real output from that lesson's script."""

import json
import re
import subprocess
import sys
from xml.etree import ElementTree

import pytest

from bench import report
from common import MODEL_DIR, ROOT
from diagrams import draw

LESSONS = sorted((ROOT / "lessons").glob("[0-9]*.md"))
TUNE = sorted((ROOT / "tune").glob("*.md"))
BUILD = sorted((ROOT / "build").glob("*.md"))
OPERATE = sorted((ROOT / "operate").glob("*.md"))


@pytest.mark.skipif(not (MODEL_DIR / "model.safetensors").is_file(), reason="needs the real weights")
@pytest.mark.parametrize("page", LESSONS, ids=lambda p: p.stem)
def test_page_matches_script(page):
    script = f"lessons.lesson{page.stem.split('-')[0]}"
    output = subprocess.check_output([sys.executable, "-m", script], text=True, cwd=ROOT)
    blocks = re.findall(r"^```text\n(.*?)^```", page.read_text(), re.S | re.M)
    assert blocks
    for block in blocks:
        assert block in output


@pytest.mark.parametrize("page", [*TUNE, *BUILD, ROOT / "layers" / "README.md"], ids=lambda p: p.stem)
def test_pages_quote_saved_runs(page):
    read = lambda name: map(json.loads, (ROOT / "results" / name).read_text().splitlines())
    shown = [report(run) + "\n" for run in read("runs.jsonl")] + [run["output"] + "\n" for run in read("checks.jsonl")]
    blocks = re.findall(r"^```text\n(.*?)^```", page.read_text(), re.S | re.M)
    assert blocks
    for block in blocks:
        assert any(block in output for output in shown), block


@pytest.mark.parametrize("page", [*LESSONS, *TUNE, *BUILD, *OPERATE, ROOT / "solutions" / "README.md", ROOT / "README.md", ROOT / "layers" / "README.md"],
                         ids=lambda p: p.stem)
def test_links_point_to_real_files(page):
    for link in re.findall(r"\]\(([^)#]+)[^)]*\)", page.read_text()):
        assert link.startswith("http") or (page.parent / link).exists(), link


def test_pictures_are_up_to_date():
    for name, contents in draw.files().items():
        ElementTree.fromstring(contents)
        assert (ROOT / "diagrams" / name).read_text() == contents, "run: uv run -m diagrams.draw"


def test_every_picture_is_used_and_described():
    pages = [p for p in ROOT.glob("**/*.md") if not {".venv", "models"} & set(p.parts)]
    shown = [match for p in pages for match in re.findall(r"^!\[(.+)\]\(.*diagrams/(\w+)\.svg\)$", p.read_text(), re.M)]
    assert sorted(shown) == sorted((picture.__doc__, picture.__name__) for picture in draw.PICTURES)
