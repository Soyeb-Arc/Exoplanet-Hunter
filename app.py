import numpy as np
import plotly.graph_objects as go
import streamlit as st

import hunter

STARS = {
    "Demo star (made-up data, works offline)": None,
    "WASP-18": "WASP-18",
    "WASP-121": "WASP-121",
    "WASP-126": "WASP-126",
    "LHS 3844": "LHS 3844",
    "Pi Mensae (hard: very shallow dip)": "Pi Mensae",
    "Search another star": "",
}
AMBER, BLUE = "#FFB454", "#8FB8FF"

st.set_page_config(page_title="Exoplanet Hunter", page_icon="🪐", layout="wide")


@st.cache_resource
def get_model():
    return hunter.train_model()


@st.cache_data(show_spinner="Getting brightness data...")
def load(name):
    return hunter.demo_curve() if name is None else hunter.load_tess(name)


@st.cache_data(show_spinner="Searching for repeating dips...")
def run(name):
    return hunter.analyze(*hunter.clean(*load(name)), get_model())


def dots(x, y, x_title):
    fig = go.Figure(go.Scattergl(x=x, y=y, mode="markers", marker=dict(size=2, color=BLUE)))
    return fig.update_layout(xaxis_title=x_title, yaxis_title="Relative brightness", height=340)


def orbit(au, period):
    angle = np.linspace(0, 2 * np.pi, 90)
    x, y = au * np.cos(angle), au * np.sin(angle)

    def planet(i):
        return go.Scatter(x=[x[i]], y=[y[i]], mode="markers", marker=dict(size=14, color=BLUE))

    fig = go.Figure(
        data=[
            go.Scatter(x=x, y=y, mode="lines", line=dict(color="#56607A", dash="dot")),
            go.Scatter(x=[0], y=[0], mode="markers", marker=dict(size=36, color=AMBER)),
            planet(0),
        ],
        frames=[go.Frame(data=[planet(i)], traces=[2]) for i in range(len(angle))],
    )
    play = dict(label="Play orbit", method="animate",
                args=[None, dict(frame=dict(duration=50, redraw=False), transition=dict(duration=0))])
    limit = au * 1.25
    return fig.update_layout(
        title=f"One orbit takes {period:.3f} days", showlegend=False, height=460,
        updatemenus=[dict(type="buttons", buttons=[play], bgcolor='#FFB454', font=dict(color='black'))],
        xaxis=dict(range=[-limit, limit], title="Distance (AU)"),
        yaxis=dict(range=[-limit, limit], scaleanchor="x"),
    )


st.title("Exoplanet Hunter")
st.write("Look for planets in the light of real stars observed by NASA's TESS telescope.")

choice = st.selectbox("Choose a star", list(STARS))
name = STARS[choice]
if name == "":
    name = st.text_input("Star name or TIC ID", placeholder="TIC 261136679").strip()
    if not name:
        st.stop()

try:
    time, flux = load(name)
except Exception as error:
    st.error(f"Could not load this star. Check the name and your internet. ({error})")
    st.stop()

st.subheader("Brightness over time")
st.plotly_chart(dots(time, flux, "Time (days)"))

if st.button("Analyze with AI", type="primary"):
    st.session_state.analyzed = name
if st.session_state.get("analyzed", "") != name:
    st.stop()

try:
    result = run(name)
except ValueError as error:
    st.warning(str(error))
    st.stop()

st.subheader(result["label"])
a, b, c = st.columns(3)
a.metric("Dip depth", f"{result['depth'] * 100:.3f} %")
b.metric("Signal strength (SNR)", f"{result['snr']:.1f}")
c.metric("Transits seen", result["transits"])
st.bar_chart(result["probs"])
st.plotly_chart(dots(result["phase"], result["flux"], "Orbit phase (dip at 0.25)"))

if result["odd_even"] > 3:
    st.warning("Odd and even dips have different depths. This may be two stars, not a planet.")
if not result["reliable"] or result["label"] == hunter.LABELS[2]:
    st.info("Not enough evidence to report an orbital period for this star.")
    st.stop()

period = result["period"]
st.metric("Estimated orbital period", f"{period:.4f} days")
st.subheader("Estimated orbit")
mass = st.slider("Star mass (Sun = 1)", 0.1, 2.5, 1.0, 0.05)
radius = st.slider("Star radius (Sun = 1)", 0.1, 2.5, 1.0, 0.05)
distance = (mass * (period / 365.25) ** 2) ** (1 / 3)  # Kepler's third law
size = np.sqrt(max(result["depth"], 0)) * radius * 109.1
st.write(f"Distance from star: **{distance:.4f} AU**. Planet radius: **{size:.1f} Earths**.")
st.plotly_chart(orbit(distance, period))
st.caption("A candidate signal is not a confirmed planet. Sizes depend on the star values above.")
