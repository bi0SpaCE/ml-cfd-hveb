"""
Draw the 40 x 40 HVEB temperature slice as a PNG, in memory.

Nothing is written to disk on the server. The PNG is returned as base64 text
inside the JSON result, so the client can decode it and save it on its own computer.
"""
import base64
import io
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # draw without a window or display, as on a server
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

_F = json.loads((Path(__file__).resolve().parent / "features.json").read_text(encoding="utf-8"))
GRID, GEO = _F["model2"]["grid"], _F["geometry"]


def slice_png_base64(slice_T_C, level_pct, T0_C, t_s, dpi=150):
    """Return the slice as a PNG, base64-encoded text. slice_T_C: 40 x 40 list, None outside the liquid."""
    T = np.array([[np.nan if v is None else v for v in row] for row in slice_T_C], dtype=float)
    r0, r1 = GRID["r_min_m"], GRID["r_min_m"] + GRID["r_span_m"]
    z0, z1 = GRID["z_min_m"], GRID["z_min_m"] + GRID["z_span_m"]
    surface_z = GEO["z_tip_m"] + round(GEO["full_wetted_m"] * level_pct / 100, 2)

    cmap = plt.get_cmap("inferno").copy()
    cmap.set_bad("#dddddd")  # gas space above the liquid
    fig, ax = plt.subplots(figsize=(6.4, 5.6))
    im = ax.imshow(T, origin="lower", extent=(r0, r1, z0, z1), cmap=cmap, aspect="auto")
    ax.axhline(surface_z, color="white", linestyle="--", linewidth=1, label="liquid surface")
    ax.set_xlabel("r [m]  (inner to outer)")
    ax.set_ylabel("z [m]  (bottom to top)")
    ax.set_title(f"HVEB temperature slice: level {level_pct:g} %, T0 {T0_C:g} °C, t {t_s:g} s")
    ax.legend(loc="upper right", fontsize=8)
    fig.colorbar(im, ax=ax, label="T [°C]")
    fig.tight_layout()

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi)
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode("ascii")
