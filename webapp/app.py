"""Oculus demo: diabetic retinopathy screening and grading.

Run:  python app.py   then open http://127.0.0.1:7860
"""

from __future__ import annotations

import base64
import io
import math
import re
from pathlib import Path

import gradio as gr
from PIL import Image

from models import (GRADE_NAMES, load_stage1, load_stage2, predict_dr,
                    predict_grade)
from preprocessing import preprocess
from quality import check_quality

ROOT = Path(__file__).parent
UI_CSS = (ROOT / "ui.css").read_text(encoding="utf-8")

DISCLAIMER = (
    "Research prototype — not a medical device. "
    "Results must be reviewed by a qualified eye care professional."
)
EMPTY_GRADES = None

# Browser clipboard → data URL
PASTE_JS = """
async () => {
  const toDataUrl = (blob) => new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(reader.result);
    reader.onerror = reject;
    reader.readAsDataURL(blob);
  });
  try {
    if (navigator.clipboard && navigator.clipboard.read) {
      const items = await navigator.clipboard.read();
      for (const item of items) {
        const type = item.types.find((t) => t.startsWith("image/"));
        if (!type) continue;
        return await toDataUrl(await item.getType(type));
      }
    }
  } catch (err) {}
  alert(
    "No image found on the clipboard.\\n\\n" +
    "Copy an image first (right-click → Copy image, or Win+Shift+S), " +
    "then click Paste again."
  );
  return "";
}
"""

FULLSCREEN_JS = """
() => {
  const root = document.documentElement;
  if (!document.fullscreenElement) {
    (root.requestFullscreen || root.webkitRequestFullscreen).call(root);
  } else {
    (document.exitFullscreen || document.webkitExitFullscreen).call(document);
  }
}
"""

# Aurora gradient stops for each meter family
PALETTES = {
    "cyan": ("#4de8ff", "#5dffb0"),
    "violet": ("#b388ff", "#ff6ad5"),
    "green": ("#5dffb0", "#4de8ff"),
    "muted": ("#5a6b7d", "#3d4b5a"),
}


def data_url_to_image(data_url):
    if not data_url or not isinstance(data_url, str):
        return None
    match = re.match(r"^data:image/[^;]+;base64,(.+)$", data_url, flags=re.S)
    if not match:
        return None
    raw = base64.b64decode(match.group(1))
    return Image.open(io.BytesIO(raw)).convert("RGB")


def model_status():
    _, info1, threshold, source = load_stage1()
    _, info2 = load_stage2()
    return (
        f"<div class='status-line'>"
        f"<span>Stage 1 · {info1}</span>"
        f"<span class='dot'>·</span>"
        f"<span>Threshold · {threshold:.3f} ({source})</span>"
        f"<span class='dot'>·</span>"
        f"<span>Stage 2 · {info2}</span>"
        f"</div>"
    )


def _arc_path(cx, cy, r, start_deg, sweep_deg):
    """SVG arc path for a circular progress stroke."""
    start = math.radians(start_deg)
    end = math.radians(start_deg + sweep_deg)
    x1 = cx + r * math.cos(start)
    y1 = cy + r * math.sin(start)
    x2 = cx + r * math.cos(end)
    y2 = cy + r * math.sin(end)
    large = 1 if abs(sweep_deg) > 180 else 0
    sweep = 1 if sweep_deg >= 0 else 0
    return f"M {x1:.3f} {y1:.3f} A {r} {r} 0 {large} {sweep} {x2:.3f} {y2:.3f}"


def _ticks(cx, cy, r_inner, r_outer, count=48):
    parts = []
    for i in range(count):
        ang = math.radians(-90 + i * (360 / count))
        x1 = cx + r_inner * math.cos(ang)
        y1 = cy + r_inner * math.sin(ang)
        x2 = cx + r_outer * math.cos(ang)
        y2 = cy + r_outer * math.sin(ang)
        opacity = 0.18 if i % 4 else 0.35
        parts.append(
            f'<line x1="{x1:.2f}" y1="{y1:.2f}" x2="{x2:.2f}" y2="{y2:.2f}" '
            f'stroke="rgba(200,230,255,{opacity})" stroke-width="1"/>'
        )
    return "\n".join(parts)


def circular_meter(
    title: str,
    subtitle: str,
    value_text: str,
    fraction: float | None,
    palette: str = "cyan",
    icon: str = "◇",
    threshold: float | None = None,
) -> str:
    """Equal-size circular gauge (SVG). fraction in [0,1] or None for empty."""
    size = 168
    cx = cy = size / 2
    stroke = 10
    r = 64
    track = 2 * math.pi * r
    frac = 0.0 if fraction is None else max(0.0, min(1.0, float(fraction)))
    c1, c2 = PALETTES.get(palette, PALETTES["cyan"])
    gid = f"g-{abs(hash((title, value_text, round(frac, 4)))) % 10_000_000}"

    # Progress as stroke-dashoffset on full circle, starting at top
    dash_offset = track * (1 - frac)

    thr_marker = ""
    if threshold is not None and fraction is not None:
        thr = max(0.0, min(1.0, float(threshold)))
        ang = math.radians(-90 + thr * 360)
        tx = cx + (r + 2) * math.cos(ang)
        ty = cy + (r + 2) * math.sin(ang)
        thr_marker = (
            f'<circle cx="{tx:.2f}" cy="{ty:.2f}" r="3.5" fill="#fff" '
            f'stroke="{c1}" stroke-width="1.5">'
            f'<title>Threshold {thr:.0%}</title></circle>'
        )

    display = value_text if fraction is not None else "—"
    empty_hint = "Awaiting analysis" if fraction is None else subtitle

    return f"""
<div class="meter">
  <div class="meter-ring">
    <svg viewBox="0 0 {size} {size}" width="{size}" height="{size}" aria-hidden="true">
      <defs>
        <linearGradient id="{gid}" x1="0%" y1="0%" x2="100%" y2="100%">
          <stop offset="0%" stop-color="{c1}"/>
          <stop offset="100%" stop-color="{c2}"/>
        </linearGradient>
        <filter id="glow-{gid}" x="-40%" y="-40%" width="180%" height="180%">
          <feGaussianBlur stdDeviation="3.5" result="b"/>
          <feMerge><feMergeNode in="b"/><feMergeNode in="SourceGraphic"/></feMerge>
        </filter>
      </defs>
      <circle cx="{cx}" cy="{cy}" r="{r}" fill="none"
              stroke="rgba(160,200,230,0.12)" stroke-width="{stroke}"/>
      {_ticks(cx, cy, r - 18, r - 12)}
      <circle cx="{cx}" cy="{cy}" r="{r}" fill="none"
              stroke="url(#{gid})" stroke-width="{stroke}"
              stroke-linecap="round"
              stroke-dasharray="{track:.3f}"
              stroke-dashoffset="{dash_offset:.3f}"
              transform="rotate(-90 {cx} {cy})"
              filter="url(#glow-{gid})"
              style="transition: stroke-dashoffset 0.85s cubic-bezier(.2,.8,.2,1);"/>
      {thr_marker}
    </svg>
    <div class="meter-center">
      <div class="meter-value">{display}</div>
    </div>
  </div>
  <div class="meter-meta">
    <div class="meter-icon" style="color:{c1}">{icon}</div>
    <div class="meter-title">{title}</div>
    <div class="meter-sub">{empty_hint}</div>
  </div>
</div>
"""


METER_CSS = """
<style>
.status-line {
  display: flex; flex-wrap: wrap; gap: 0.35rem 0.55rem;
  font-size: 0.78rem; color: #9bb4c9; letter-spacing: 0.02em;
  margin: 0.15rem 0 0.35rem;
}
.status-line .dot { opacity: 0.45; }
.disclaimer {
  color: #9bb4c9; font-size: 0.88rem; line-height: 1.45; max-width: 52rem;
}
.meter-row {
  display: grid;
  grid-template-columns: repeat(3, minmax(0, 1fr));
  gap: 1.1rem;
  align-items: start;
  margin: 0.4rem 0 0.2rem;
}
@media (max-width: 820px) {
  .meter-row { grid-template-columns: 1fr; justify-items: center; }
}
.meter {
  display: flex; flex-direction: column; align-items: center;
  text-align: center;
  padding: 0.65rem 0.4rem 0.85rem;
  border-radius: 20px;
  background: rgba(8, 16, 28, 0.45);
  border: 1px solid rgba(140, 220, 255, 0.12);
  backdrop-filter: blur(10px);
  width: 100%;
  max-width: 220px;
  margin: 0 auto;
  box-shadow: 0 0 24px rgba(77, 232, 255, 0.06);
}
.meter-ring {
  position: relative;
  width: 168px; height: 168px;
  flex: 0 0 auto;
}
.meter-center {
  position: absolute; inset: 0;
  display: grid; place-items: center;
  pointer-events: none;
}
.meter-value {
  font-family: "Sora", "Outfit", system-ui, sans-serif;
  font-weight: 700;
  font-size: 1.45rem;
  letter-spacing: -0.03em;
  color: #eaf6ff;
  text-shadow: 0 0 18px rgba(77, 232, 255, 0.35);
}
.meter-meta { margin-top: 0.55rem; }
.meter-icon {
  font-size: 0.95rem; margin-bottom: 0.2rem;
  filter: drop-shadow(0 0 8px currentColor);
}
.meter-title {
  font-family: "Sora", sans-serif;
  font-weight: 600;
  font-size: 0.82rem;
  letter-spacing: 0.14em;
  text-transform: uppercase;
  color: #eaf6ff;
}
.meter-sub {
  margin-top: 0.25rem;
  font-size: 0.78rem;
  color: #9bb4c9;
  line-height: 1.35;
  max-width: 11.5rem;
}
.section-label {
  font-family: "Sora", sans-serif;
  font-size: 0.72rem;
  letter-spacing: 0.16em;
  text-transform: uppercase;
  color: #9bb4c9;
  margin: 1.1rem 0 0.55rem;
}
.result-card {
  margin-top: 0.4rem;
  padding: 1rem 1.15rem;
  border-radius: 16px;
  background: rgba(8, 16, 28, 0.5);
  border: 1px solid rgba(140, 220, 255, 0.12);
  color: #eaf6ff;
  font-size: 0.95rem;
  line-height: 1.55;
}
.result-card h2, .result-card h3 { margin: 0.55rem 0 0.3rem; }
.result-card ul { margin: 0.25rem 0 0.5rem 1.1rem; }
</style>
"""


def meters_html(
    quality: float | None = None,
    quality_note: str = "Image readiness",
    p_dr: float | None = None,
    threshold: float | None = None,
    has_dr: bool | None = None,
    grade_frac: float | None = None,
    grade_note: str = "Severity when DR is present",
    grade_value: str | None = None,
) -> str:
    """Three equal aurora gauges: Quality · DR risk · Grade."""
    if p_dr is None:
        dr_value = None
        dr_sub = "Probability of referable DR"
        dr_pal = "muted"
    else:
        dr_value = f"{p_dr * 100:.1f}%"
        if has_dr:
            dr_sub = f"Above threshold ({threshold:.0%})"
            dr_pal = "violet"
        else:
            dr_sub = f"Below threshold ({threshold:.0%})"
            dr_pal = "green"

    if grade_frac is None:
        g_val = "—"
        g_frac = None
        g_pal = "muted"
    else:
        g_val = grade_value or f"{grade_frac * 100:.0f}%"
        g_frac = grade_frac
        g_pal = "cyan"

    q_val = None if quality is None else f"{quality * 100:.0f}%"
    q_pal = "muted" if quality is None else ("green" if quality >= 0.7 else "violet")

    return (
        METER_CSS
        + '<div class="section-label">Screening meters</div>'
        + '<div class="meter-row">'
        + circular_meter("Quality", quality_note, q_val or "—", quality, q_pal, "◎")
        + circular_meter("DR risk", "Probability of referable DR",
                         dr_value or "—", p_dr, dr_pal, "◉", threshold)
        + circular_meter("Grade", grade_note, g_val, g_frac, g_pal, "◈")
        + "</div>"
    )


EMPTY_METERS = meters_html()


def quality_score(warnings: list[str]) -> tuple[float, str]:
    """Map quality warnings to a 0–1 readiness score."""
    if not warnings:
        return 1.0, "Looks usable for screening"
    # Soft penalty per warning; floor at 0.25
    score = max(0.25, 1.0 - 0.22 * len(warnings))
    return score, f"{len(warnings)} check warning{'s' if len(warnings) != 1 else ''}"


def format_result(lines: list[str]) -> str:
    body = "\n".join(lines)
    # Light markdown → HTML for the result card
    html_lines = []
    for line in lines:
        if line.startswith("## "):
            html_lines.append(f"<h2>{line[3:]}</h2>")
        elif line.startswith("### "):
            html_lines.append(f"<h3>{line[4:]}</h3>")
        elif line.startswith("- "):
            html_lines.append(f"<li>{line[2:]}</li>")
        elif line.startswith("*") and line.endswith("*"):
            html_lines.append(f"<p><em>{line.strip('*')}</em></p>")
        elif line.strip() == "":
            continue
        else:
            # bold **x**
            safe = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", line)
            html_lines.append(f"<p>{safe}</p>")
    # wrap consecutive lis
    joined = "\n".join(html_lines)
    joined = re.sub(
        r"(?:<li>.*?</li>\n?)+",
        lambda m: "<ul>" + re.sub(r"</?p>", "", m.group(0)) + "</ul>",
        joined,
        flags=re.S,
    )
    return f'<div class="result-card">{joined}</div>'


def analyse(image):
    if image is None:
        return (
            None,
            format_result(["Upload or paste a retinal fundus image, then press Analyse."]),
            EMPTY_GRADES,
            EMPTY_METERS,
        )

    warnings = check_quality(image)
    processed = preprocess(image)
    q_score, q_note = quality_score(warnings)

    lines: list[str] = []
    if warnings:
        lines.append("### Image check")
        lines += [f"- ⚠️ {w}" for w in warnings]
    else:
        lines.append("### Image check")
        lines.append("No quality warnings.")

    stage1, info1, threshold, _ = load_stage1()
    lines.append("### Stage 1 · DR screening")

    if stage1 is None:
        lines.append(f"**{info1}.** Add `stage1_binary.pt` to `webapp/models/`.")
        return (
            processed,
            format_result(lines + ["", f"*{DISCLAIMER}*"]),
            EMPTY_GRADES,
            meters_html(quality=q_score, quality_note=q_note),
        )

    p_dr = predict_dr(stage1, processed)
    has_dr = p_dr >= threshold

    if has_dr:
        lines.append("## DR detected")
        lines.append(
            f"Probability of DR: **{p_dr:.1%}** (threshold {threshold:.1%})"
        )
    else:
        lines.append("## No DR detected")
        lines.append(
            f"Probability of no DR: **{1 - p_dr:.1%}** "
            f"(DR probability {p_dr:.1%}, threshold {threshold:.1%})"
        )

    lines.append("### Stage 2 · DR grade")
    grade_frac = None
    grade_note = "Not run — no DR detected"
    grade_value = None
    label = EMPTY_GRADES

    if not has_dr:
        lines.append("Skipped because no DR was detected.")
        # Show "clear" confidence on grade meter as inverse risk
        grade_frac = 1.0 - p_dr
        grade_note = "Confidence eye is clear"
        grade_value = f"{grade_frac * 100:.0f}%"
        return (
            processed,
            format_result(lines + ["", f"*{DISCLAIMER}*"]),
            label,
            meters_html(
                quality=q_score, quality_note=q_note,
                p_dr=p_dr, threshold=threshold, has_dr=has_dr,
                grade_frac=grade_frac, grade_note=grade_note, grade_value=grade_value,
            ),
        )

    stage2, info2 = load_stage2()
    if stage2 is None:
        lines.append(f"**{info2}.** Add `stage2_grading.pt` to `webapp/models/`.")
        return (
            processed,
            format_result(lines + ["", f"*{DISCLAIMER}*"]),
            EMPTY_GRADES,
            meters_html(
                quality=q_score, quality_note=q_note,
                p_dr=p_dr, threshold=threshold, has_dr=has_dr,
            ),
        )

    probs = predict_grade(stage2, processed)
    best = max(probs, key=probs.get)
    lines.append(f"## {GRADE_NAMES[best]}")
    lines.append(f"Confidence: **{probs[best]:.1%}**")
    label = {GRADE_NAMES[g]: p for g, p in probs.items()}
    grade_frac = probs[best]
    grade_note = GRADE_NAMES[best]
    grade_value = f"{probs[best] * 100:.0f}%"

    return (
        processed,
        format_result(lines + ["", f"*{DISCLAIMER}*"]),
        label,
        meters_html(
            quality=q_score, quality_note=q_note,
            p_dr=p_dr, threshold=threshold, has_dr=has_dr,
            grade_frac=grade_frac, grade_note=grade_note, grade_value=grade_value,
        ),
    )


def reset():
    return (
        None,
        None,
        format_result(["Ready. Upload or paste a fundus image to begin."]),
        EMPTY_GRADES,
        EMPTY_METERS,
        "",
        model_status(),
    )


theme = gr.themes.Base(
    primary_hue="emerald",
    secondary_hue="cyan",
    neutral_hue="slate",
    font=gr.themes.GoogleFont("Outfit"),
    font_mono=gr.themes.GoogleFont("Sora"),
).set(
    body_background_fill="#05080f",
    body_background_fill_dark="#05080f",
    block_background_fill="rgba(12, 20, 36, 0.35)",
    block_background_fill_dark="rgba(12, 20, 36, 0.35)",
    block_border_color="rgba(140, 220, 255, 0.12)",
    block_border_color_dark="rgba(140, 220, 255, 0.12)",
    block_label_text_color="#9bb4c9",
    block_label_text_color_dark="#9bb4c9",
    body_text_color="#eaf6ff",
    body_text_color_dark="#eaf6ff",
    button_primary_background_fill="#0a1828",
    button_primary_background_fill_dark="#0a1828",
    button_primary_text_color="#eaf6ff",
    button_primary_text_color_dark="#eaf6ff",
    border_color_primary="rgba(140, 220, 255, 0.2)",
    border_color_primary_dark="rgba(140, 220, 255, 0.2)",
)

with gr.Blocks(
    title="Oculus · DR Screening",
    theme=theme,
    css=UI_CSS,
    fill_height=False,
) as demo:
    with gr.Row(equal_height=True):
        with gr.Column(scale=5):
            gr.Markdown("# Oculus")
            gr.HTML(f"<p class='disclaimer'>{DISCLAIMER}</p>")
        with gr.Column(scale=1, min_width=140):
            fullscreen = gr.Button("Fullscreen", variant="secondary")

    gr.HTML("<div class='oculus-header-rule'></div>")
    status = gr.HTML(model_status())

    paste_data = gr.Textbox(visible=False)

    with gr.Row(equal_height=True):
        with gr.Column(elem_id="upload_col"):
            image_in = gr.Image(
                type="pil",
                label="Fundus image",
                sources=["upload", "clipboard"],
                height=280,
                placeholder="Drop, browse, or Paste",
            )
        with gr.Column(elem_id="preview_col"):
            image_out = gr.Image(
                type="pil",
                label="Preprocessed view",
                interactive=False,
                height=280,
            )

    with gr.Row():
        paste = gr.Button("Paste", scale=1)
        run = gr.Button("Analyse", variant="primary", scale=2)
        clear = gr.Button("Reset", variant="secondary", scale=1)

    meters = gr.HTML(EMPTY_METERS)
    result = gr.HTML(
        format_result(["Ready. Upload or paste a fundus image to begin."])
    )
    grades = gr.Label(num_top_classes=4, label="Grade breakdown (Stage 2)")

    fullscreen.click(fn=None, js=FULLSCREEN_JS)

    paste.click(fn=None, outputs=paste_data, js=PASTE_JS).then(
        data_url_to_image, inputs=paste_data, outputs=image_in
    )

    run.click(
        analyse,
        inputs=image_in,
        outputs=[image_out, result, grades, meters],
    ).then(model_status, outputs=status)

    clear.click(
        reset,
        outputs=[image_in, image_out, result, grades, meters, paste_data, status],
    )

if __name__ == "__main__":
    demo.launch()
