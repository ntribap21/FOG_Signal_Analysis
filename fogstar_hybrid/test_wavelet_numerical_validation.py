from __future__ import annotations

import numpy as np
import pywt

import cwt_features as cw
import feature_registry as fr
import fogstar_feature_extractor as fx
from signal_processing import ProcessingEngine


def test_dwt_numerical_values_and_parseval_at_60hz():
    """Verify all 17 DWT features against independent pywt.wavedec and Parseval energy."""
    fs = 60.0
    t = np.arange(120) / fs
    x = 0.8 * np.sin(2 * np.pi * 2.1 * t) + 0.5 * np.cos(2 * np.pi * 5.4 * t) + 0.35

    config, _, _ = fx.feature_schema()
    out = fr.axis_extra(x, fs, config)

    xc = x - np.mean(x)
    wavelet = pywt.Wavelet("db4")
    coeffs = pywt.wavedec(xc, wavelet, mode="symmetric", level=4)
    total_energy = sum(float(c @ c) for c in coeffs)

    # Exact inverse reconstruction under symmetric boundary mode (147 padded coeffs > 120 samples)
    reconstructed = pywt.waverec(coeffs, wavelet, mode="symmetric")[: len(xc)]
    np.testing.assert_allclose(reconstructed, xc, rtol=1e-12, atol=1e-12)
    assert total_energy >= float(xc @ xc)

    # Exact Parseval energy conservation holds under periodization mode
    coeffs_per = pywt.wavedec(xc, wavelet, mode="periodization", level=3)
    np.testing.assert_allclose(sum(float(c @ c) for c in coeffs_per), float(xc @ xc), rtol=1e-12, atol=1e-12)

    detail_energies = {}
    for level in range(1, 5):
        c = coeffs[-level]
        e = float(c @ c)
        detail_energies[level] = e
        rel_e = e / total_energy
        std_c = float(np.std(c))
        prob = (c * c) / e
        prob = prob[prob > 0]
        ent = float(-np.sum(prob * np.log2(prob)))

        np.testing.assert_allclose(out[f"Wavelet_D{level}_Energy"], e, rtol=1e-12)
        np.testing.assert_allclose(out[f"Wavelet_D{level}_Relative_Energy"], rel_e, rtol=1e-12)
        np.testing.assert_allclose(out[f"Wavelet_D{level}_Std"], std_c, rtol=1e-12)
        np.testing.assert_allclose(out[f"Wavelet_D{level}_Entropy"], ent, rtol=1e-12)

    expected_ratio = detail_energies[3] / detail_energies[4]
    np.testing.assert_allclose(out["Wavelet_D3_D4_Energy_Ratio"], expected_ratio, rtol=1e-12)
    assert sum(out[f"Wavelet_D{j}_Relative_Energy"] for j in range(1, 5)) <= 1.0 + 1e-12


def test_dwt_subband_frequency_separation_at_60hz():
    """At Fs=60 Hz, D4 covers 1.875-3.75 Hz (locomotor) and D3 covers 3.75-7.5 Hz (freeze)."""
    fs = 60.0
    t = np.arange(120) / fs
    config, _, _ = fx.feature_schema()

    loco_sig = np.sin(2 * np.pi * 2.2 * t)
    freeze_sig = np.sin(2 * np.pi * 5.5 * t)

    out_loco = fr.axis_extra(loco_sig, fs, config)
    out_freeze = fr.axis_extra(freeze_sig, fs, config)

    assert out_loco["Wavelet_D4_Energy"] > out_loco["Wavelet_D3_Energy"]
    assert out_loco["Wavelet_D3_D4_Energy_Ratio"] < 0.25

    assert out_freeze["Wavelet_D3_Energy"] > out_freeze["Wavelet_D4_Energy"]
    assert out_freeze["Wavelet_D3_D4_Energy_Ratio"] > 4.0


def test_dwt_flat_window_edge_case():
    """Constant signal must yield zero energy/std and NaN normalized/entropy/ratio metrics."""
    config, _, _ = fx.feature_schema()
    out = fr.axis_extra(np.full(120, 1.25), 60.0, config)

    for level in range(1, 5):
        assert out[f"Wavelet_D{level}_Energy"] == 0.0
        assert out[f"Wavelet_D{level}_Std"] == 0.0
        assert np.isnan(out[f"Wavelet_D{level}_Relative_Energy"])
        assert np.isnan(out[f"Wavelet_D{level}_Entropy"])
    assert np.isnan(out["Wavelet_D3_D4_Energy_Ratio"])


def test_cwt_independent_quadrature_and_band_indices_at_60hz():
    """Verify CWT coefficients against high-resolution db4 quadrature at Fs=60 Hz, N=120."""
    fs = 60.0
    rng = np.random.default_rng(2026)
    x = rng.normal(size=120)
    actual = cw.coefficients(x, fs)
    assert actual.shape == (16, 120)

    _, psi, u = pywt.Wavelet("db4").wavefun(level=16)
    center = 0.5 * (u[0] + u[-1])
    fc = pywt.central_frequency("db4", precision=16)
    integrate = np.trapezoid if hasattr(np, "trapezoid") else getattr(np, "trapz")

    for row in (0, 5, 15):  # 0.5 Hz, 3.0 Hz shared boundary, 8.0 Hz
        scale = fc * fs / cw.FREQUENCIES[row]
        for tau in (0, 60, 119):
            sample = np.floor(tau + scale * (u - center) + 0.5).astype(int)
            inside = (sample >= 0) & (sample < len(x))
            amplitude = np.zeros_like(u)
            amplitude[inside] = x[sample[inside]]
            expected = (scale / fs) * integrate(amplitude * psi, u)
            np.testing.assert_allclose(actual[row, tau], expected, atol=3e-4)

    t = np.arange(120) / fs
    loco_cwt = cw.features(np.sin(2 * np.pi * 2.0 * t), fs)
    freeze_cwt = cw.features(np.sin(2 * np.pi * 6.0 * t), fs)
    assert loco_cwt["CWT_FOG_Index_Abs"] > 70.0
    assert freeze_cwt["CWT_FOG_Index_Abs"] < 30.0


def test_unmocked_extractor_dwt_and_cwt_on_12_channels():
    """End-to-end unmocked check of all 204 DWT + 8 CWT columns in extract_one_window."""
    fs = 60.0
    t = np.arange(120) / fs
    x = np.column_stack([
        np.sin(2 * np.pi * (1.8 + 0.35 * i) * t) + 0.1 * np.cos(2 * np.pi * 5.2 * t)
        for i in range(12)
    ])
    config, names, _ = fx.feature_schema()
    exported_names = [fx._output_feature_name(k) for k in names]
    channel_index = {item[2]: idx for idx, item in enumerate(fx.CHANNEL_BINDINGS)}

    engine = ProcessingEngine.__new__(ProcessingEngine)
    engine.feature_config = config

    vec, _ = fx.extract_one_window(
        x_fog=x,
        x_activity=x,
        channel_index=channel_index,
        config=config,
        names=names,
        engine=engine,
        fs=fs,
        history=[],
        start_s=0.0,
    )
    wavelet_indices = [
        i for i, col in enumerate(exported_names)
        if ("_Wavelet_" in col) or ("_CWT_" in col)
    ]
    assert len(wavelet_indices) == 212  # 204 DWT + 8 CWT
    assert np.isfinite(vec[wavelet_indices]).all()