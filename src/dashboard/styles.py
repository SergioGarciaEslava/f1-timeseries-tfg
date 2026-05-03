"""Estilos y tokens compartidos del dashboard."""

TOKENS = {
    "bg": "#0D0C0B",
    "surface": "#151412",
    "surface_2": "#1C1A17",
    "surface_3": "#24211D",
    "border": "rgba(250, 249, 246, 0.10)",
    "border_strong": "rgba(250, 249, 246, 0.18)",
    "text": "#FAF9F6",
    "text_muted": "#AFAEAC",
    "text_dim": "#868584",
    "danger": "#B3261E",
    "warning": "#D9A441",
    "ok": "#A8D8C4",
    "explain": "#8E7AB5",
    "cyan_muted": "#7FBBC2",
    "accent": "#E10600",
}

SEVERITY_COLORS = {
    "normal": TOKENS["ok"],
    "warning": TOKENS["warning"],
    "high": TOKENS["danger"],
}


def css() -> str:
    """Devuelve CSS expandido para el dashboard polish v2."""
    return f"""
    <style>
    :root {{
      --bg: {TOKENS["bg"]};
      --surface: {TOKENS["surface"]};
      --surface-2: {TOKENS["surface_2"]};
      --surface-3: {TOKENS["surface_3"]};
      --border: {TOKENS["border"]};
      --border-strong: {TOKENS["border_strong"]};
      --text: {TOKENS["text"]};
      --text-muted: {TOKENS["text_muted"]};
      --text-dim: {TOKENS["text_dim"]};
      --danger: {TOKENS["danger"]};
      --warning: {TOKENS["warning"]};
      --ok: {TOKENS["ok"]};
      --explain: {TOKENS["explain"]};
      --cyan-muted: {TOKENS["cyan_muted"]};
      --accent: {TOKENS["accent"]};
    }}
    .stApp {{
      background: var(--bg);
      color: var(--text);
      font-family: Inter, Geist, Manrope, system-ui, sans-serif;
      font-size: 20px;
      font-feature-settings: "tnum" 1;
      font-weight: 400;
    }}
    section[data-testid="stSidebar"] {{
      background: var(--surface);
      border-right: 1px solid var(--border);
      min-width: 260px !important;
      max-width: 280px !important;
    }}
    .block-container {{
      padding-top: 1.4rem;
      padding-bottom: 2rem;
      max-width: 1600px;
    }}
    #MainMenu, footer, header[data-testid="stHeader"] {{
      visibility: hidden;
      height: 0;
    }}
    .f1-header {{
      border-bottom: 1px solid var(--border);
      margin-bottom: 1rem;
      padding-bottom: 0.75rem;
    }}
    .f1-title {{
      color: var(--text);
      font-size: 45px;
      font-weight: 700;
      margin: 0;
      letter-spacing: -0.5px;
    }}
    .f1-caption {{
      color: var(--text-muted);
      font-size: 16px;
      margin-top: 0.2rem;
    }}
    .panel {{
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 1rem;
      margin-bottom: 1rem;
    }}
    .panel-title {{
      color: var(--text-muted);
      font-size: 16px;
      font-weight: 500;
      letter-spacing: 1.2px;
      text-transform: uppercase;
      margin-bottom: 0.75rem;
    }}
    .metric-number {{
      color: var(--text);
      font-size: 38px;
      font-weight: 500;
      line-height: 1.1;
    }}
    .metric-label {{
      color: var(--text-muted);
      font-size: 15px;
      margin-top: 0.25rem;
    }}
    .row-kv {{
      display: flex;
      justify-content: space-between;
      gap: 1rem;
      border-bottom: 1px solid var(--border);
      padding: 0.45rem 0;
      font-size: 18px;
    }}
    .row-kv span:first-child {{
      color: var(--text-muted);
    }}
    .row-kv span:last-child {{
      color: var(--text);
      text-align: right;
    }}
    .badge {{
      border: 1px solid currentColor;
      border-radius: 999px;
      display: inline-block;
      font-size: 15px;
      padding: 0.1rem 0.5rem;
      text-transform: uppercase;
    }}
    .badge-normal {{ color: var(--ok); }}
    .badge-warning {{ color: var(--warning); }}
    .badge-high {{ color: var(--danger); }}
    .empty-state {{
      color: var(--text-muted);
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 1rem;
      text-align: center;
      background: var(--surface);
    }}
    .sidebar-kpi {{
      border-bottom: 1px solid var(--border);
      padding-bottom: 0.6rem;
      margin-bottom: 0.6rem;
    }}
    .sidebar-kpi-value {{
      color: var(--text);
      font-size: 25px;
      font-weight: 500;
      line-height: 1.2;
      font-feature-settings: "tnum" 1;
    }}
    .sidebar-kpi-label {{
      color: var(--text-dim);
      font-size: 14px;
      text-transform: uppercase;
      letter-spacing: 1px;
    }}
    .top-laps-header {{
      color: var(--text-muted);
      font-size: 15px;
      font-weight: 500;
      letter-spacing: 1px;
      text-transform: uppercase;
      margin: 1rem 0 0.4rem 0;
      border-bottom: 1px solid var(--border);
      padding-bottom: 0.3rem;
    }}
    .kpi-hero {{
      color: var(--text);
      font-size: 60px;
      font-weight: 700;
      line-height: 1.0;
      font-feature-settings: "tnum" 1;
    }}
    .kpi-hero-label {{
      color: var(--text-muted);
      font-size: 15px;
      text-transform: uppercase;
      letter-spacing: 1.2px;
      margin-top: 0.35rem;
    }}
    .section-title {{
      color: var(--text);
      font-size: 25px;
      font-weight: 600;
      margin: 0.25rem 0 0.15rem 0;
    }}
    .section-caption {{
      color: var(--text-muted);
      font-size: 16px;
      margin-bottom: 0.9rem;
    }}
    .accent {{
      color: var(--accent);
    }}
    </style>
    """
