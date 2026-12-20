"""Simulated example patterns for trying the tools without files of one's own."""

from io import BytesIO

import numpy as np
import streamlit as st

from more_funct.ui_style import apply_example_button_style

_CU_KA = ((1.540598, 1.0), (1.544426, 0.5))  # wavelength (Å), relative weight

# Lattice parameter (Å) and {h²+k²+l²: approximate relative intensity}.
_SILICON = (5.4309, {3: 100, 8: 55, 11: 30, 16: 6, 19: 11, 24: 12, 27: 6})
_LAB6 = (4.1569, {1: 60, 2: 100, 3: 46, 4: 24, 5: 47, 6: 26, 8: 8, 9: 22, 10: 14, 11: 10})


def _pattern_file(name, phase, seed=0, factors=None):
    """Simulated Cu Kα powder pattern as a file object like an upload.

    ``factors`` scales the single reflections, as in a coarse-grained sample.
    The noise has a fixed seed, so a file is the same every time.
    """
    lattice, lines = phase
    x = np.round(20.0 + 0.02 * np.arange(4001), 2)  # 20–100° 2θ
    y = 60.0 + 120.0 * np.exp(-(x - 20.0) / 25.0)
    half_width = 0.05
    for i, (n, intensity) in enumerate(lines.items()):
        scale = 50.0 * intensity * (factors[i] if factors else 1.0)
        for wavelength, weight in _CU_KA:
            centre = 2 * np.degrees(np.arcsin(wavelength * np.sqrt(n) / (2 * lattice)))
            y += scale * weight / (1 + ((x - centre) / half_width) ** 2)
    counts = np.random.default_rng(seed).poisson(y)
    file = BytesIO("".join(f"{a:.2f} {b}\n" for a, b in zip(x, counts)).encode("ascii"))
    file.name = name
    return file


def example_silicon():
    """One pattern: silicon."""
    return [_pattern_file("example_silicon_CuKa.xy", _SILICON)]


def example_two_phases():
    """Two patterns to compare: silicon and LaB6."""
    return example_silicon() + [_pattern_file("example_LaB6_CuKa.xy", _LAB6, seed=1)]


def example_chi_tilts():
    """Three χ tilts of a coarse-grained silicon sample, each missing peaks."""
    factors = ((1, .05, .6, 0, 1, .1, .8), (.1, 1, .05, 1, .1, .7, 0), (.5, .1, 1, .2, 0, 1, 1))
    return [_pattern_file(f"example_silicon_Chi={chi:.2f}.xy", _SILICON, seed, f)
            for seed, (chi, f) in enumerate(zip((0, 15, 30), factors))]


def clear_example(tool):
    st.session_state[f"use_example_{tool}"] = False


def uploads_or_example(uploaded, tool, column, make_files):
    """The uploaded files, or the example files once their button was clicked.

    The button is drawn in ``column`` while nothing is loaded. Real uploads
    replace the example.
    """
    flag = f"use_example_{tool}"
    if uploaded:
        st.session_state[flag] = False
        return uploaded
    if st.session_state.get(flag):
        return make_files()
    several = make_files is not example_silicon
    apply_example_button_style()
    column.button(f"🧪 Load example file{'s' if several else ''} (.xy)",
                  key=f"load_example_{tool}", width="stretch",
                  on_click=lambda: st.session_state.update({flag: True}),
                  help="No file at hand? Try the tool with simulated powder "
                       f"pattern{'s' if several else ''}.")
    return []


def show_upload_status(column, n_files, tool, on_clear, key):
    """Number of loaded files and the button removing them, beside the uploader."""
    def _clear():
        clear_example(tool)
        on_clear()

    with column:
        st.success(f"✅ Successfully uploaded **{n_files}** file{'s' if n_files > 1 else ''}"
                   + (" - Batch mode activated" if n_files > 1 and tool in ("axis", "reduce") else ""))
        st.button("🗑️ Remove all files", key=key, on_click=_clear, type="primary", width="stretch")
