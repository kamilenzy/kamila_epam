"""Generate static SVG figures from the saved experimental JSON files."""

import json
import statistics
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "experiments" / "results"
FIGURES = ROOT / "docs" / "figures"
COLORS = ("#2563eb", "#0f766e", "#b45309")


def load(name):
    """Read an existing result without modifying it."""
    return json.loads((RESULTS / name).read_text(encoding="utf-8"))


def element(parent, name, **attributes):
    """Add an SVG element with XML-escaped attributes."""
    return ET.SubElement(parent, name, {key.replace("_", "-"): str(value) for key, value in attributes.items()})


def text(parent, x, y, value, **attributes):
    """Add a text label."""
    item = element(parent, "text", x=x, y=y, **attributes)
    item.text = str(value)
    return item


def canvas(title, description, height=260):
    """Create a self-contained accessible SVG with a light background."""
    root = ET.Element("svg", {
        "xmlns": "http://www.w3.org/2000/svg", "width": "820",
        "height": str(height), "viewBox": f"0 0 820 {height}",
        "role": "img", "aria-labelledby": "title desc",
    })
    element(root, "title", id="title").text = title
    element(root, "desc", id="desc").text = description
    element(root, "rect", x=0, y=0, width=820, height=height, fill="#ffffff")
    text(root, 24, 33, title, fill="#111827", font_size=20, font_family="sans-serif", font_weight="bold")
    return root


def bars(filename, title, rows, unit, note):
    """Plot labeled horizontal bars on a zero-based common scale."""
    root = canvas(title, note, height=155 + len(rows) * 55)
    maximum = max(value for _, value in rows)
    if maximum <= 0:
        raise ValueError(f"{filename} requires at least one positive value")
    text(root, 24, 60, note, fill="#374151", font_size=13, font_family="sans-serif")
    left, width = 185, 450
    for index, (label, value) in enumerate(rows):
        y = 88 + index * 55
        text(root, 24, y + 20, label, fill="#111827", font_size=15, font_family="sans-serif")
        element(root, "rect", x=left, y=y, width=width * value / maximum, height=28, fill=COLORS[index % len(COLORS)])
        text(root, left + width + 15, y + 20, f"{value:.4f} {unit}", fill="#111827", font_size=14, font_family="sans-serif")
    text(root, left, 120 + len(rows) * 55, f"Scale: zero to {maximum:.4f} {unit}", fill="#374151", font_size=12, font_family="sans-serif")
    ET.ElementTree(root).write(FIGURES / filename, encoding="utf-8", xml_declaration=True)


def strategy_figure(mode):
    rows = load(f"parallel_{mode}.json")
    groups = {
        strategy: [row["wall_seconds"] for row in rows if row["strategy"] == strategy]
        for strategy in ("parallel", "sequential")
    }
    if not groups["parallel"] or len(groups["parallel"]) != len(groups["sequential"]):
        raise ValueError(f"Incomplete paired observations for {mode}")
    pairs = len(groups["parallel"])
    note = (
        f"{pairs} paired trials; {'mock tool calls' if mode == 'offline' else 'live MCP and providers'}; mean wall time."
    )
    bars(
        f"parallel_{mode}.svg", f"{mode.title()} combined requests",
        [(name.title(), statistics.mean(values)) for name, values in groups.items()],
        "seconds", note,
    )


def confusion_figure():
    metrics = load("intent_metrics.json")
    matrix = metrics["confusion_matrix"]
    labels = list(matrix)
    cell, x0, y0 = 85, 180, 118
    root = canvas(
        "Intent recognition confusion matrix",
        "Rows are expected labels; columns are predicted labels. Counts from 70 labeled queries.",
        height=800,
    )
    text(root, 24, 60, f"Rows: expected; columns: predicted. N = {metrics['sample_count']}.", fill="#374151", font_size=13, font_family="sans-serif")
    for index, label in enumerate(labels):
        text(root, x0 + index * cell + cell / 2, 102, label[:6], fill="#111827", font_size=11, font_family="sans-serif", text_anchor="middle")
        text(root, 24, y0 + index * cell + 35, label, fill="#111827", font_size=13, font_family="sans-serif")
        for column, predicted in enumerate(labels):
            value = matrix[label][predicted]
            color = "#dbeafe" if label == predicted else ("#ffedd5" if value else "#f3f4f6")
            element(root, "rect", x=x0 + column * cell, y=y0 + index * cell, width=cell - 2, height=cell - 2, fill=color, stroke="#d1d5db")
            text(root, x0 + column * cell + cell / 2, y0 + index * cell + 46, value, fill="#111827", font_size=17, font_family="sans-serif", text_anchor="middle")
    text(root, 24, 752, "Column abbreviations follow the same order as the full row labels.", fill="#374151", font_size=12, font_family="sans-serif")
    ET.ElementTree(root).write(FIGURES / "intent_confusion.svg", encoding="utf-8", xml_declaration=True)


def main():
    """Write figures only; never alter experimental observations."""
    FIGURES.mkdir(parents=True, exist_ok=True)
    strategy_figure("offline")
    strategy_figure("live")
    before = next(row for row in load("cache_profile_before.json") if row["condition"] == "hit")
    after = next(row for row in load("cache_profile_after.json") if row["condition"] == "hit")
    bars(
        "news_cache_profile.svg", "Live news cache-hit profile",
        [("Before", before["wall_seconds"]), ("After", after["wall_seconds"])],
        "seconds", "Single observations; both recorded zero MCP tool calls.",
    )
    dedup = load("deduplication_offline.json")
    bars(
        "deduplication_fulfillment.svg", "Offline news continuation",
        [(f"Pool {row['candidate_pool']}", row["fulfillment_rate"] * 100) for row in dedup],
        "percent", "Five requested per scenario; identifier overlap was zero.",
    )
    confusion_figure()
    print(f"Generated five SVG figures in {FIGURES}")


if __name__ == "__main__":
    main()
