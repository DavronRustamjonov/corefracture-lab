#!/usr/bin/env python3
"""Check the generated PDF's completeness and record its actual input hashes."""
from pathlib import Path
import hashlib
import json
import sys

import fitz

ROOT = Path(__file__).resolve().parents[1]
PDF = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "report/Kern_yoriqlari_11_variant_hisobot.pdf"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


with fitz.open(PDF) as doc:
    texts = [page.get_text() for page in doc]
    full = "\n".join(texts)
    assert 15 <= len(doc) <= 22, f"Unexpected page count: {len(doc)}"
    assert "DRAFT" not in full and "Hisoblanmagan" not in full, "Unfinished values in final PDF"
    assert "\x00" not in full, "Unsupported glyph rendered as NUL in final PDF"
    assert len(doc.get_toc()) == 20, "Expected twenty linked report sections"
    sources = [f"S{i:02d}" for i in range(1, 17)] + [f"M{i:02d}" for i in range(1, 5)]
    assert all(f"[{source}]" in full for source in sources), "Missing source audit entry"
    assert "Rustamjonov Davronbek Rustamjon o‘g‘li" in full
    assert "Jurayev Dilshod" in full and "261-23" in full
    assert "001" in texts[-2] and "123" in texts[-1], "Incomplete models.py appendix"
    assert all(len(text.strip()) > 200 for text in texts), "Unexpected nearly empty page"
    page_count = len(doc)
    link_count = sum(len(page.get_links()) for page in doc)

inputs = [
    "docs/project_info.json", "data/manifest.csv", "data/dataset_metadata.json",
    "configs/experiment.json", "artifacts/metrics/experiment_summary.json",
    "artifacts/metrics/new_predictions.csv", "artifacts/metrics/figure_selection.json",
    "artifacts/metrics/model_selection.json", "artifacts/metrics/onnx_parity.json",
    "research/sources.json", "research/literature_review_uz.md", "src/corefracture/models.py",
    "report/build_report.py", "report/error_analysis_notes.json", "report/demo_screenshot.png", "report/demo_screenshot.jpg",
    "report/assets/newlogotype.webp", "report/assets/tatu_logo_source.json",
    "report/assets/formal/learning_curves.png", "report/assets/formal/model_a_architecture.png",
    "report/assets/formal/model_b_architecture.png",
]
manifest = {
    "pdf": str(PDF.relative_to(ROOT)), "pdf_sha256": digest(PDF),
    "pages": page_count, "hyperlinks": link_count,
    "source_audit_entries": len(sources), "complete_model_code_lines": 123,
    "unfinished_markers_found": False,
    "input_sha256": {name: digest(ROOT / name) for name in inputs if (ROOT / name).is_file()},
    "visual_review": "Key pages must additionally be rendered and visually checked; text checks alone do not prove layout quality.",
}
(ROOT / "report/build_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
print(json.dumps(manifest, ensure_ascii=False, indent=2))
