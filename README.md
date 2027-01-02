# 🪐 Exoplanet Hunter

A web app that searches NASA TESS star brightness data for planets.

## Features
- Pick a star, or type any name or TIC ID
- See its brightness graph
- "Analyze with AI" finds repeating dips
- Orbital period, dip depth and planet size estimate
- Animated orbit

## How it works
When a planet passes in front of its star, the star gets slightly dimmer.

1. **Load**: `lightkurve` downloads one TESS sector (about 27 days).
2. **Clean**: a running median removes slow changes and keeps short dips.
3. **Search**: Box Least Squares tries thousands of periods to find the best repeating dip.
4. **Classify**: a Random Forest looks at the folded signal: planet, eclipsing binary, or no transit.
5. **Check**: a period is shown only with SNR of 7 or more and at least 3 transits.
6. **Orbit**: Kepler's third law gives the distance. Dip depth gives the planet size.

## Run it
```bash
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```
Test: `python -m pytest`

## Limitations
- The model is trained on **simulated** signals, not NASA-labelled ones.
- Only one sector is used, so long periods (over about 13 days) are not found.
- Very small planets can be missed.
- Results are candidates, not confirmed discoveries.

## Future work
Train on the NASA TESS Objects of Interest catalogue, join several sectors, and add a React + FastAPI version.

## Data
TESS data from the Mikulski Archive for Space Telescopes (MAST).
