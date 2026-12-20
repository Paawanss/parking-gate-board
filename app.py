import json
import time
import cv2
import numpy as np
import pandas as pd
import altair as alt
import streamlit as st

st.set_page_config(page_title="Parking gate board", layout="wide")

@st.cache_data
def load():
    with open("replay.json") as f:
        return json.load(f)

frames = load()
n = len(frames)
times = [fr["time"][11:16] for fr in frames]

chart_df = pd.DataFrame({
    "time": pd.to_datetime([fr["time"] for fr in frames]),
    "Board says (predicted free)": [fr["pred_free_lab"] for fr in frames],
    "Actually free (dataset labels)": [fr["true_free_lab"] for fr in frames],
}).melt("time", var_name="series", value_name="free slots")

st.title("Parking gate board")
st.caption("REPLAY of recorded photos from 29 Oct 2012 (PKLot dataset, PUCPR lot, Curitiba, Brazil). "
           "This is not a live camera. Slot blocks and numbers are assigned by this project.")

st.sidebar.header("Controls")
idx = st.sidebar.select_slider("Time of day", options=list(range(n)),
                               format_func=lambda i: times[i], value=0)
speed = st.sidebar.select_slider("Replay speed", options=["slow", "normal", "fast"], value="normal")
delay = {"slow": 0.6, "normal": 0.25, "fast": 0.08}[speed]
play = st.sidebar.button("Play from here")
st.sidebar.subheader("Gate position in the photo")
gx = st.sidebar.number_input("x", 0, 1280, 1240)
gy = st.sidebar.number_input("y", 0, 720, 700)
st.sidebar.caption("A guess: the dataset does not say where the gate is. "
                   "'Nearest' uses distance in the photo, not driving distance.")

left, right = st.columns([3, 2])
img_ph = left.empty()
board_ph = right.empty()
chart_ph = st.empty()

def render(k):
    fr = frames[k]
    img = cv2.imread(fr["image"])
    if img is None:
        st.error("Image not found: " + fr["image"] + ". Run the app from the parking folder.")
        return
    slots = fr["slots"]

    overlay = img.copy()
    for sl in slots:
        pts = np.array(sl["pts"], dtype=np.int32)
        cv2.fillPoly(overlay, [pts], (0, 200, 0) if sl["free"] else (0, 0, 230))
    out = cv2.addWeighted(overlay, 0.45, img, 0.55, 0)
    for sl in slots:
        pos = (int(sl["cx"]) - 8, int(sl["cy"]) + 5)
        cv2.putText(out, str(sl["num"]), pos, cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 3)
        cv2.putText(out, str(sl["num"]), pos, cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)

    free_slots = [sl for sl in slots if sl["free"]]
    best = None
    if free_slots:
        best = min(free_slots, key=lambda t: (t["cx"] - gx) ** 2 + (t["cy"] - gy) ** 2)
        cv2.circle(out, (int(best["cx"]), int(best["cy"])), 16, (0, 255, 255), 3)
    cv2.circle(out, (int(gx), int(gy)), 10, (255, 0, 0), -1)
    cv2.putText(out, "GATE", (int(gx) - 70, int(gy) - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 0, 0), 2)
    img_ph.image(cv2.cvtColor(out, cv2.COLOR_BGR2RGB), use_container_width=True)

    blocks = {}
    for sl in slots:
        blocks.setdefault(sl["block"], []).append(sl)
    with board_ph.container():
        st.subheader("Gate board  " + times[k])
        if best:
            st.success("GO TO: Block " + best["block"] + ", slot " + str(best["num"]))
        else:
            st.error("LOT FULL")
        for b in sorted(blocks):
            nums = sorted(t["num"] for t in blocks[b] if t["free"])
            shown = ", ".join(map(str, nums[:12])) + (" +" + str(len(nums) - 12) if len(nums) > 12 else "")
            st.markdown("**Block " + b + "**: " + (str(len(nums)) + " free  " + shown if nums else "FULL"))
        st.metric("Board says free (labelled slots)", fr["pred_free_lab"],
                  delta=str(fr["pred_free_lab"] - fr["true_free_lab"]) + " vs dataset labels",
                  delta_color="off")
        st.caption("Counts are the model's estimate and can be wrong by a few slots.")

    base = alt.Chart(chart_df).mark_line().encode(x="time:T", y="free slots:Q", color="series:N")
    rule = alt.Chart(pd.DataFrame({"time": [pd.to_datetime(fr["time"])]})).mark_rule(color="gray").encode(x="time:T")
    chart_ph.altair_chart((base + rule).properties(height=260), use_container_width=True)

if play:
    for k in range(idx, n):
        render(k)
        time.sleep(delay)
else:
    render(idx)