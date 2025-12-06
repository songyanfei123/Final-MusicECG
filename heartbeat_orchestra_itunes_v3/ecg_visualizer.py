from typing import Tuple
import io
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from matplotlib.collections import LineCollection


def _generate_base_ecg(num_beats: int, points_per_beat: int = 200) -> np.ndarray:
    """Synthetic ECG-like waveform template (purely visual)."""
    t = np.linspace(0, 1, points_per_beat)
    p = 0.15 * np.exp(-((t - 0.2) ** 2) / 0.002)
    qrs = -0.25 * np.exp(-((t - 0.45) ** 2) / 0.0005) + 1.0 * np.exp(
        -((t - 0.5) ** 2) / 0.0002
    ) - 0.3 * np.exp(-((t - 0.55) ** 2) / 0.0005)
    tw = 0.35 * np.exp(-((t - 0.75) ** 2) / 0.004)
    beat = p + qrs + tw
    signal = np.tile(beat, num_beats)
    return signal


def _build_background(ax, x, y_min, y_max, background_style: str, rng: np.random.Generator) -> None:
    """Draw different background styles under the ECG line.

    We always use the same y-range as the signal so the waveform
    will not suddenly "shrink" when switching styles.
    """
    pad_min = y_min - 0.3 * (y_max - y_min)
    pad_max = y_max + 0.3 * (y_max - y_min)
    if background_style == "clean":
        ax.set_facecolor((1.0, 1.0, 1.0))
        ax.grid(True, which="both", color=(0.92, 0.92, 0.96), linewidth=0.6, alpha=0.8)
    elif background_style == "dreamy":
        ax.set_facecolor((1.0, 1.0, 1.0))
        # soft pastel gradient
        y = np.linspace(0, 1, 256)
        grad = np.outer(np.ones(256), y)
        ax.imshow(
            grad,
            extent=(x[0], x[-1], pad_min, pad_max),
            origin="lower",
            cmap="pink",
            alpha=0.35,
            aspect="auto",
            zorder=0,
        )
        ax.grid(False)
    elif background_style == "neon":
        ax.set_facecolor((0.02, 0.03, 0.08))
        ax.grid(True, which="both", color=(0.08, 0.16, 0.24), linewidth=0.5, alpha=0.7)
    elif background_style == "classic":
        ax.set_facecolor((1.0, 1.0, 1.0))
        ax.grid(True, which="both", color=(0.75, 0.9, 0.8), linewidth=0.7, alpha=0.9)
    elif background_style == "electronic":
        ax.set_facecolor((0.02, 0.02, 0.04))
        for y in np.linspace(pad_min, pad_max, 40):
            ax.axhline(y, color=(0.12, 0.18, 0.25), linewidth=0.4, alpha=0.7)
        ax.grid(False)
    elif background_style == "random-color":
        base = rng.random(3) * 0.3 + 0.7  # light pastel
        ax.set_facecolor(tuple(base.tolist()))
        ax.grid(False)
    else:
        ax.set_facecolor((1.0, 1.0, 1.0))
        ax.grid(True, which="both", color=(0.9, 0.9, 0.95), linewidth=0.6, alpha=0.8)


def _get_line_color(valence: float, valence_influence: float, color_theme: str, rng: np.random.Generator):
    if color_theme == "auto":
        cold = np.array([74 / 255, 144 / 255, 226 / 255])
        warm = np.array([255 / 255, 99 / 255, 132 / 255])
        c = (1 - valence_influence * valence) * cold + (valence_influence * valence) * warm
        return tuple(c.tolist())
    elif color_theme == "warm":
        return (0.98, 0.4, 0.3)
    elif color_theme == "cool":
        return (0.1, 0.5, 0.9)
    elif color_theme == "neon":
        return (0.0, 1.0, 0.8)
    elif color_theme == "dreamy":
        return (0.82, 0.60, 0.92)  # soft lilac
    elif color_theme == "random-soft":
        c = rng.random(3) * 0.4 + 0.4  # pastel range
        return tuple(c.tolist())
    elif color_theme == "random-bold":
        c = rng.random(3) * 0.7 + 0.3  # more saturated
        return tuple(c.tolist())
    else:  # mono
        return (0.1, 0.1, 0.1)


def generate_ecg_art(
    *,
    duration_sec: float,
    bpm: float,
    energy: float,
    valence: float,
    danceability: float,
    peak_height_scale: float = 1.0,
    color_theme: str = "auto",
    color_mode: str = "solid",
    line_width: float = 2.5,
    line_opacity: float = 1.0,
    line_style: str = "solid",
    glow_strength: float = 0.6,
    tempo_influence: float = 1.0,
    energy_influence: float = 1.0,
    valence_influence: float = 1.0,
    seed: int = 42,
    dpi: int = 150,
    background_style: str = "clean",
) -> Tuple[Figure, bytes]:
    """Generate an ECG-like generative artwork as a Matplotlib figure and PNG bytes."""
    rng = np.random.default_rng(seed)

    effective_bpm = max(30.0, bpm * (0.4 + tempo_influence * 0.6))
    beats_per_sec = effective_bpm / 60.0
    num_beats = max(2, int(duration_sec * beats_per_sec))

    base = _generate_base_ecg(num_beats, points_per_beat=220)

    amp_scale = (0.25 + energy_influence * energy * 1.8) * peak_height_scale
    signal = base * amp_scale

    noise_level = 0.02 + 0.1 * energy + 0.15 * danceability
    noise = rng.normal(scale=noise_level, size=signal.shape)
    signal += noise

    x = np.linspace(0, duration_sec, signal.size)
    drift = 0.02 * np.sin(2 * np.pi * x / (duration_sec * 0.7))
    signal += drift

    y_min, y_max = float(signal.min()), float(signal.max())
    if abs(y_max - y_min) < 1e-6:
        y_min, y_max = -1.0, 1.0

    fig = plt.figure(figsize=(10, 3), dpi=dpi)
    ax = fig.add_subplot(111)

    _build_background(ax, x, y_min, y_max, background_style, rng)

    line_color = _get_line_color(valence, valence_influence, color_theme, rng)

    # ensure good contrast on dark backgrounds
    if background_style in ("neon", "electronic"):
        line_color = (0.0, 1.0, 0.85)  # bright cyan

    # main line / gradient
    if color_mode == "solid":
        ax.plot(
            x,
            signal,
            color=line_color,
            linewidth=line_width,
            alpha=line_opacity,
            linestyle=line_style,
            solid_joinstyle="round",
            solid_capstyle="round",
            zorder=2,
        )
    else:
        points = np.array([x, signal]).T.reshape(-1, 1, 2)
        segments = np.concatenate([points[:-1], points[1:]], axis=1)
        if color_mode == "gradient":
            base = np.array(line_color)
            other = np.array([1.0, 1.0, 1.0])
            colors = []
            for i in range(len(segments)):
                t = i / max(1, (len(segments) - 1))
                c = (1 - t) * base + t * other
                colors.append(tuple(c.tolist()))
        else:  # rainbow
            cmap = plt.get_cmap("turbo")
            colors = [cmap(i / max(1, (len(segments) - 1))) for i in range(len(segments))]
        lc = LineCollection(
            segments,
            colors=colors,
            linewidths=line_width,
            linestyles=line_style,
            alpha=line_opacity,
            zorder=2,
        )
        ax.add_collection(lc)

    # glow (under main line)
    if glow_strength > 0:
        for i in range(1, 4):
            alpha = glow_strength * (0.25 / i) * line_opacity
            lw = line_width + 3 * i
            ax.plot(
                x,
                signal,
                color=line_color,
                linewidth=lw,
                alpha=alpha,
                linestyle=line_style,
                zorder=1,
            )

    ax.set_xticks([])
    ax.set_yticks([])

    for spine in ax.spines.values():
        spine.set_visible(False)

    pad_min = y_min - 0.3 * (y_max - y_min)
    pad_max = y_max + 0.3 * (y_max - y_min)
    ax.set_xlim(x[0], x[-1])
    ax.set_ylim(pad_min, pad_max)

    plt.tight_layout(pad=0.3)

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, bbox_inches="tight", pad_inches=0.1)
    buf.seek(0)
    png_bytes = buf.getvalue()
    buf.close()
    return fig, png_bytes
