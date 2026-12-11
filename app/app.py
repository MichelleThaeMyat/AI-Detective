"""Interactive AI Detective using the saved policy selected in the sidebar."""
from base64 import b64encode
from html import escape
import json
from pathlib import Path
import sys
from urllib.parse import quote
from urllib.request import Request, urlopen

import numpy as np
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "app"))
from inference import Game
from naive_bayes import entropy, load_data
from questions import QUESTIONS

st.set_page_config(page_title="AI Detective", page_icon="🔎", initial_sidebar_state="collapsed")
st.markdown("<style>" + Path(__file__).with_name("style.css").read_text() + "</style>", unsafe_allow_html=True)
labels = ("No", "Yes", "Not sure")


@st.cache_data(ttl=3600, show_spinner=False)
def portrait(animal):
    """Look up a species-specific thumbnail, with a short timeout for offline play."""
    # Four local illustrations keep the demonstration available without Wi-Fi.
    local = Path(__file__).with_name("portraits") / (animal + ".jpg")
    if local.exists():
        return "data:image/jpeg;base64," + b64encode(local.read_bytes()).decode("ascii"), ""
    # Resolve ambiguous names to the actual animal or breed.
    titles = {"bat":"Bat","seal":"Pinniped","mouse":"Mouse","buffalo":"American bison",
              "chihuahua":"Chihuahua (dog)","collie":"Collie","elephant":"Elephant",
              "dalmatian":"Dalmatian (dog)","ox":"Ox","fox":"Fox","mole":"Mole (animal)"}
    page = quote(titles.get(animal, animal.capitalize()).replace(" ", "_"), safe="")
    url = "https://en.wikipedia.org/api/rest_v1/page/summary/" + page
    try:
        request = Request(url, headers={"User-Agent":"AI-Detective-CPE643/1.0 (educational guessing game)"})
        with urlopen(request, timeout=2) as response:
            data = json.load(response)
        image = data.get("thumbnail", {}).get("source", "")
        if image.startswith("https://upload.wikimedia.org/"):
            return image, "https://en.wikipedia.org/wiki/" + page
    except (OSError, ValueError):
        pass
    return "", ""


def start_game():
    # Keep each round isolated, including the displayed question and feedback.
    q = np.load(job.parent / f"{method}.npy", allow_pickle=False) if method not in ("M0", "M1") else None
    st.session_state.game = Game(matrix, method, meta["noise"], meta["budget"], q, seed=meta["seed"])
    st.session_state.choice = (str(job), method)
    st.session_state.pending = None
    st.session_state.pop("outcome_feedback", None)


def answer(value):
    # The button applies exactly the question the player was shown before rerunning.
    game = st.session_state.game
    pending = st.session_state.pending
    if pending is not None and pending >= 0 and not game.done:
        game.answer(pending, value)
        st.session_state.pending = None


data_path = ROOT / "datasets" / "animals.json"
jobs = sorted((ROOT / "results").glob("*/metadata.json"))
if not data_path.exists() or not jobs:
    st.error("The game needs datasets/animals.json and a completed training run in results/.")
    st.stop()
animals, attributes, matrix = load_data(data_path)
# The opening configuration matches the moderate-noise example in the report.
default_job = next((i for i,p in enumerate(jobs) if p.parent.name == "n0.10_u0.10_s11"), 0)
job = st.sidebar.selectbox("Trained configuration", jobs, index=default_job, format_func=lambda p:p.parent.name)
meta = json.loads(job.read_text())
method = st.sidebar.selectbox("Algorithm", ["M5","M4","M3","M2","M1","M0"])
if st.session_state.get("choice") != (str(job), method):
    start_game()
st.sidebar.button("New game", on_click=start_game)
game = st.session_state.game
if st.session_state.pending is None and not game.done:
    st.session_state.pending, _, _ = game.action()
    game.done = st.session_state.pending < 0

st.markdown('<div class="hero"><h1>AI Detective</h1><div class="symbol" aria-hidden="true">🧠</div><h2>Think of an animal. Can I guess it?</h2></div>',unsafe_allow_html=True)
if game.history:
    # Reversed layout opens at the latest exchange while keeping old turns scrollable.
    turns = []
    for idx, val in reversed(game.history):
        question = escape(QUESTIONS[attributes[idx]])
        turns.append(f'<div class="turn"><div class="ask">🤖 &nbsp; {question}</div><div class="reply">{labels[val]}</div></div>')
    st.markdown('<div class="talk" aria-label="Question history">' + ''.join(turns) + '</div>', unsafe_allow_html=True)

if not game.done:
    question = QUESTIONS[attributes[st.session_state.pending]]
    st.markdown(f'<div class="prompt"><small>Question {len(game.history)+1} of {game.budget}</small><h2>{escape(question)}</h2></div>', unsafe_allow_html=True)
    for column, val in zip(st.columns(3), (1,0,2)):
        column.button(labels[val], key=f"answer_{val}", on_click=answer, args=(val,), use_container_width=True)
else:
    best = game.guess()
    name = animals[best]
    image, source = portrait(name)
    picture = (f'<img alt="{escape(name)}" src="{escape(image, quote=True)}">' if image else '<div class="portrait" aria-hidden="true">🐾</div>')
    credit = f'<a href="{escape(source, quote=True)}" target="_blank">Photo source</a>' if source else ('<small>Illustrative portrait</small>' if image else '')
    st.markdown(f'<div class="result">{picture}<div><small>AI’s predicted animal</small><h2>{escape(name.title())}</h2><div>{game.p[best]:.1%} model confidence · {len(game.history)} questions</div>{credit}</div></div>',unsafe_allow_html=True)
    alternatives = [animals[i] for i in np.argsort(-game.p,kind="stable") if i != best][:2]
    st.caption("Other possibilities: " + ", ".join(alternatives))
    st.radio("Was the guess correct?", ["Not answered","Yes","No"],key="outcome_feedback",horizontal=True)
    st.button("Play again", on_click=start_game)

with st.expander("Which animals can I choose?"):
    st.write(", ".join(a.title() for a in animals))
with st.expander("What is the detective thinking?"):
    st.write(f"Questions asked: {len(game.history)} / {game.budget} · Highest probability: {game.p.max():.1%}")
    st.caption(f"Normalized entropy: {entropy(game.p):.3f} · Configured answer noise: {meta['noise']:.0%}")
    st.bar_chart({animals[i]:float(game.p[i]) for i in np.argsort(-game.p)[:5]})
    st.caption("An unknown answer uses one question and leaves the animal probabilities unchanged.")
