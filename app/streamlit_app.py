"""Simple demo: upload a construction site photo, get the fine-tuned
model's inspection for the four safety rules.

Start it with run_app.bat (Windows), or:
    streamlit run app/streamlit_app.py

Needs the Run 3 adapter in models/run3 (adapter_config.json,
adapter_model.safetensors and the *thresholds.json file from Kaggle).
"""

import time
from pathlib import Path

import streamlit as st
from PIL import Image

from inspector import ROOT, Inspector, find_thresholds, gpu_heat, use_4bit

ADAPTER_DIR = ROOT / "models" / "run3"
SEVERITY_COLOR = {"High": "red", "Medium": "orange", "Low": "blue"}

st.set_page_config(page_title="Site Safety Inspector", layout="wide")
st.title("Construction Site Safety Inspector")
st.caption("Qwen2-VL-2B fine-tuned with QLoRA on ConstructionSite 10k (Run 3). "
           "Checks PPE, harness at height, edge protection and excavator blind spot.")


@st.cache_resource(show_spinner="Loading the model (first time takes a minute)...")
def get_inspector(adapter_dir, four_bit):
    return Inspector(adapter_dir, four_bit)


# ---------- check the adapter is there ----------
if not (ADAPTER_DIR / "adapter_model.safetensors").exists():
    st.error(f"Model adapter not found. Put the Run 3 adapter files in:\n\n`{ADAPTER_DIR}`")
    st.stop()

FOUR_BIT = use_4bit()
thresholds, thresholds_file, thresholds_match = find_thresholds(ADAPTER_DIR, FOUR_BIT)
if thresholds is None:
    st.warning("No thresholds file found in the adapter folder, so 0.5 is used for every rule. "
               "Run 3 needs its tuned thresholds to work well.")
    thresholds = {1: 0.5, 2: 0.5, 3: 0.5, 4: 0.5}
elif not thresholds_match:
    tuned_on, running = ("4-bit", "16-bit") if "4bit" in thresholds_file else ("16-bit", "4-bit")
    st.warning(f"The thresholds in `{thresholds_file}` were tuned on scores from {tuned_on} base "
               f"weights, but this computer runs the model with {running} base weights, which gives "
               "slightly different scores. Verdicts close to a threshold may differ from the "
               f"evaluation. To fix this, add thresholds tuned with {running} weights"
               + (": close this app and run `tune_4bit_thresholds.bat` once." if running == "4-bit"
                  else " (see the instructions at the top of app/inspector.py)."))

# ---------- upload (left) and results (right) ----------
left, right = st.columns([1, 1], gap="large")

with left:
    file = st.file_uploader("Upload a site photo", type=["jpg", "jpeg", "png"])
    if file is not None:
        image = Image.open(file)
        st.image(image)
        clicked = st.button("Inspect", type="primary")

with right:
    if file is None:
        st.info("Upload a photo on the left, then press Inspect.")
        st.stop()
    if not clicked:
        st.stop()

    inspector = get_inspector(str(ADAPTER_DIR), FOUR_BIT)
    if not inspector.gpu:
        st.info("No GPU found, running on the CPU. This can take several minutes.")

    heat = gpu_heat() if inspector.gpu else None
    if heat and heat["throttled"]:
        st.warning(f"The GPU is overheating ({heat['temp']:.0f} °C) and has slowed itself down to "
                   f"{heat['clock']} of {heat['max_clock']} MHz, so this will take much longer than usual. "
                   "Let the laptop cool down, keep its vents free and plug it in.")

    progress = st.progress(0.0, text="Starting...")
    started = time.time()
    results = inspector.inspect(
        image, thresholds,
        on_step=lambda fraction, message: progress.progress(fraction, text=message),
    )
    elapsed = time.time() - started
    progress.empty()

    found = [r for r in results if r["violated"]]
    if found:
        st.subheader(f":red[{len(found)} violation{'s' if len(found) > 1 else ''} found]")
    else:
        st.subheader(":green[No violations found]")

    for r in results:
        with st.container(border=True):
            name_col, verdict_col = st.columns([3, 1])
            name_col.markdown(f"**Rule {r['rule']}: {r['name']}**")
            verdict_col.markdown(":red[**Violation**]" if r["violated"] else ":green[No violation]")

            if r["violated"]:
                sev = r.get("severity")
                if sev:
                    st.markdown(f"**Severity:** :{SEVERITY_COLOR[sev]}[**{sev}**]")
                st.markdown(f"**Reason:** {r.get('reason') or 'not given'}")
                st.markdown(f"**Corrective action:** {r.get('action') or 'not given'}")

            st.caption(f"Model score {r['score']:.3f} (flagged at {r['threshold']:.3f} or above)")
            with st.expander("Details"):
                st.write(r["text"])
                if r.get("raw"):
                    st.code(r["raw"], language=None)

    weights = "4-bit" if inspector.four_bit else ("16-bit" if inspector.gpu else "32-bit (CPU)")
    st.caption(f"Inspection took {elapsed:.0f} s. Base weights: {weights}. "
               f"Thresholds: {thresholds_file or 'default 0.5'}.")
    with st.expander("Timing per step"):
        st.write({name: f"{sec:.1f} s" for name, sec in inspector.timings})
    st.caption("Research prototype for an M.Tech project. It does not replace a site safety officer.")
