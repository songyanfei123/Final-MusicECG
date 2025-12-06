# Heartbeat Orchestra 🎵❤️ (iTunes Version, v3)

Music-driven emotional ECG visualization using the **iTunes Search API** + Streamlit.

This version focuses on **artistic control & visual quality**:
- Wider heartbeat frequency range for more waveform diversity.
- Richer color themes (including dreamy / random palettes).
- Reworked background styles (dreamy / neon / classic / electronic / random-color)
  with proper scaling so the waveform does not suddenly shrink.
- High-contrast neon/electronic modes (no more "line disappears on dark background").
- Line parameters: thickness, opacity, style, glow, and gradient / rainbow color modes.

Main code:
- `streamlit_app.py` — UI
- `music_api.py` — iTunes Search API wrapper
- `emotion_model.py` — heuristic emotion estimation
- `ecg_visualizer.py` — generative art ECG renderer
