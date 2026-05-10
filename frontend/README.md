# F1 Anomaly Dashboard (React + Vite)

This is the static React frontend for the F1 telemetry anomaly detection pipeline.

It consumes static JSON files exported by the Python backend to provide a fast, offline, and lightweight visualization layer without requiring a live Python server (FastAPI/Streamlit).

## Architecture

- **React 18 + Vite** for fast compilation.
- **TypeScript** for strong typing of telemetry data.
- **Plotly.js** for high-performance synchronized telemetry charts.
- **Pure CSS** with CSS variables for a technical light F1-inspired aesthetic.
- **SVG circuit map** colored by anomaly score intensity, with sample-level hover/click synchronization.

## How it works

1. The Python pipeline trains models and saves artifacts to `data/`.
2. The export script (`src/dashboard/export_react_data.py`) selects the top $N$ anomalous laps and converts them to lightweight JSONs in `public/data/`.
3. This React app loads `public/data/global_state.json` and `public/data/laps_index.json` on boot.
4. When a lap is selected, it fetches `public/data/laps/lap_<LapUID>.json` asynchronously.

## Running locally

Make sure you have exported the data from Python first:
```bash
# In the project root (where pyproject.toml is)
uv run python -m src.dashboard.export_react_data --top-n 100
```

Then run the frontend:
```bash
# Inside the frontend folder
npm install
npm run dev
```

## Aesthetic Guidelines

- **F1 technical light**: white/light-gray background, white panels, thin neutral borders, and restrained shadows.
- **Sobriety**: red is an accent, not a background. Avoid glowing elements, cyberpunk fonts, or decorative gradients.
- **Colors**:
  - F1 red (`#E10600`) for brand accent, High anomalies, and the main target line.
  - Technical blue (`#2563EB`) for reference telemetry.
  - Orange (`#EA580C`) for Warnings and thresholds.
  - Yellow (`#FACC15`) for low circuit score intensity.
  - Green (`#087F5B`) for Normal/Ok.
  - Purple (`#7C3AED`) for predicted/explainability signals.

## Future Work (Phase 3)

- Add optional replay controls for moving through a lap sample by sample.
- Split Plotly into a lazy-loaded chunk if the production bundle size becomes a problem.
