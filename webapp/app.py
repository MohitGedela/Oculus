"""Oculus demo: diabetic retinopathy screening and grading.

Run:  python app.py   then open http://127.0.0.1:7860
"""

import gradio as gr

from models import (GRADE_NAMES, load_stage1, load_stage2, predict_dr,
                    predict_grade)
from preprocessing import preprocess
from quality import check_quality

DISCLAIMER = ("Research prototype, not a medical device. Results must be reviewed "
              "by a qualified eye care professional.")


def model_status():
    _, info1, threshold, source = load_stage1()
    _, info2 = load_stage2()
    return (f"**Stage 1 (DR vs no DR):** {info1}  \n"
            f"**Decision threshold:** {threshold:.4f} ({source})  \n"
            f"**Stage 2 (grade 1-4):** {info2}")


def analyse(image):
    if image is None:
        return None, "Upload a retinal image first.", None

    warnings = check_quality(image)
    processed = preprocess(image)
    lines = []
    if warnings:
        lines.append("### Image check")
        lines += [f"- ⚠️ {w}" for w in warnings]

    # Stage 1: DR vs no DR
    stage1, info1, threshold, _ = load_stage1()
    lines.append("### Stage 1: DR screening")
    if stage1 is None:
        lines.append(f"**{info1}.** Check the published `stage1_binary.pt` "
                     "in `webapp/models/`.")
        return processed, "\n".join(lines), None

    p_dr = predict_dr(stage1, processed)
    has_dr = p_dr >= threshold
    if has_dr:
        lines.append(f"## 🔴 DR detected")
        lines.append(f"Probability of DR: **{p_dr:.1%}** (threshold {threshold:.1%})")
    else:
        lines.append(f"## 🟢 No DR detected")
        lines.append(f"Probability of no DR: **{1 - p_dr:.1%}** "
                     f"(DR probability {p_dr:.1%}, threshold {threshold:.1%})")

    # Stage 2: grade, only if DR was detected
    lines.append("### Stage 2: DR grade")
    if not has_dr:
        lines.append("Not run, because no DR was detected.")
        return processed, "\n".join(lines + ["", f"*{DISCLAIMER}*"]), None

    stage2, info2 = load_stage2()
    if stage2 is None:
        lines.append(f"**{info2}.** Check the published Stage 2 backbone and ensemble "
                     "head checkpoints. See `webapp/models/README.md` for the "
                     "required filenames and the optional `stage2_grading.pt` fallback.")
        return processed, "\n".join(lines + ["", f"*{DISCLAIMER}*"]), None

    probs = predict_grade(stage2, processed)
    best = max(probs, key=probs.get)
    lines.append(f"## {GRADE_NAMES[best]}")
    lines.append(f"Confidence: **{probs[best]:.1%}**")
    label = {GRADE_NAMES[g]: p for g, p in probs.items()}
    return processed, "\n".join(lines + ["", f"*{DISCLAIMER}*"]), label


with gr.Blocks(title="Oculus DR Screening Demo") as demo:
    gr.Markdown("# 👁️ Oculus: diabetic retinopathy screening demo")
    gr.Markdown(DISCLAIMER)
    status = gr.Markdown(model_status())

    with gr.Row():
        with gr.Column():
            image_in = gr.Image(type="pil", label="Retinal fundus image")
            run = gr.Button("Analyse", variant="primary")
        with gr.Column():
            image_out = gr.Image(type="pil", label="Preprocessed image (what the model sees)")

    result = gr.Markdown()
    grades = gr.Label(num_top_classes=4, label="Grade confidence (Stage 2)")

    run.click(analyse, inputs=image_in, outputs=[image_out, result, grades])
    run.click(model_status, outputs=status)

if __name__ == "__main__":
    demo.launch()
