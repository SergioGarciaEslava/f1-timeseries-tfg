# F1 Anomaly Dashboard (React + Vite)

This is the static React frontend for the F1 telemetry anomaly detection pipeline.

It consumes static JSON files exported by the Python backend to provide a fast, offline, and lightweight visualization layer without requiring a live Python server (FastAPI/Streamlit).

## Architecture

- **React 18 + Vite** for fast compilation.
- **TypeScript** for strong typing of telemetry data.
- **Plotly.js** for high-performance synchronized telemetry charts.
- **Pure CSS** with CSS variables for a "warm dark" native aesthetic.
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

- **Warp/Airtable inspired**: Warm dark mode (`#151412` surface, `#FAF9F6` text).
- **Sobriety**: No glowing elements, no cyberpunk fonts, no generic "SaaS" shadows.
- **Colors**:
  - Red (`#B3261E`) exclusively for High anomalies or the main target line.
  - Yellow (`#D9A441`) exclusively for Warnings or thresholds.
  - Mint (`#A8D8C4`) for Normal/Ok.
  - Purple (`#8E7AB5`) for SHAP/Explainability.

## Future Work (Phase 3)

- Add optional replay controls for moving through a lap sample by sample.
- Split Plotly into a lazy-loaded chunk if the production bundle size becomes a problem.
