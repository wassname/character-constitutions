"""Mock results chart for the study site mock-up: score against distance from training data, one line per constitution.
The numbers are invented to show the layout; the chart carries an 'illustrative, not data' watermark.
usage: python3 scripts/mock_plot.py OUT.svg   -- PI/Claude (opus-5-5), 2026-10-29"""
import sys
from pathlib import Path

OUT = Path(sys.argv[1])
W, H, L, R, T, B = 720, 400, 70, 170, 30, 60
X = [0.1, 0.3, 0.5, 0.7, 0.9]  # distance bins, 0 = near the training data
LINES = [  # (label, colour, dash, scores per bin), invented and unnamed so the mock-up does not preview a result
    ("Constitution A", "#7a2e1f", "", [0.62, 0.55, 0.50, 0.47, 0.41]),
    ("Constitution B", "#3f6b4f", "", [0.55, 0.56, 0.49, 0.50, 0.46]),
    ("Constitution C", "#3c5a85", "", [0.58, 0.51, 0.53, 0.44, 0.45]),
    ("Constitution D", "#b0624f", "", [0.66, 0.58, 0.52, 0.49, 0.40]),
    ("Constitution E", "#555", "6 4", [0.60, 0.57, 0.47, 0.45, 0.43]),
    ("Base model", "#999", "2 4", [0.20, 0.21, 0.19, 0.20, 0.20]),
]


def px(x: float, y: float) -> tuple[float, float]:
    return L + x * (W - L - R), T + (1 - y) * (H - T - B)


parts = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" role="img" '
         'aria-label="Illustrative chart layout: score against distance from training data, one line per constitution. Not data." '
         'font-family="Georgia, serif" font-size="13">',
         f'<rect width="{W}" height="{H}" fill="none"/>']
for y in (0, 0.25, 0.5, 0.75, 1):
    _, py = px(0, y)
    parts.append(f'<line x1="{L}" x2="{W - R}" y1="{py:.1f}" y2="{py:.1f}" stroke="#d8cfc0" stroke-width="1"/>')
    parts.append(f'<text x="{L - 8}" y="{py + 4:.1f}" text-anchor="end" fill="#6b6258">{y:.2f}</text>')
for x, lab in ((0, "near"), (0.5, ""), (1, "far")):
    qx, _ = px(x, 0)
    parts.append(f'<text x="{qx:.1f}" y="{H - B + 20}" text-anchor="middle" fill="#6b6258">{lab}</text>')
parts.append(f'<text x="{(L + W - R) / 2}" y="{H - 12}" text-anchor="middle" fill="#23201c">Distance of the question from the training data (nearest neighbour)</text>')
parts.append(f'<text transform="translate(18 {(T + H - B) / 2}) rotate(-90)" text-anchor="middle" fill="#23201c">Faithfulness score (contributor rubric)</text>')
for i, (label, colour, dash, ys) in enumerate(LINES):
    pts = " ".join(f"{a:.1f},{b:.1f}" for a, b in (px(x, y) for x, y in zip(X, ys)))
    parts.append(f'<polyline points="{pts}" fill="none" stroke="{colour}" stroke-width="2.2" stroke-dasharray="{dash}"/>')
    ly = T + 14 + i * 22
    parts.append(f'<line x1="{W - R + 14}" x2="{W - R + 38}" y1="{ly - 4}" y2="{ly - 4}" stroke="{colour}" stroke-width="2.2" stroke-dasharray="{dash}"/>')
    parts.append(f'<text x="{W - R + 44}" y="{ly}" fill="#23201c">{label}</text>')
parts.append(f'<text x="{(L + W - R) / 2}" y="{(T + H - B) / 2}" text-anchor="middle" font-size="40" fill="#7a2e1f" opacity=".16" '
             f'transform="rotate(-18 {(L + W - R) / 2} {(T + H - B) / 2})">ILLUSTRATIVE, NOT DATA</text>')
parts.append("</svg>")
OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text("\n".join(parts) + "\n")
print(OUT)
