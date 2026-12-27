"""Verified-source WASB contract geometry and color/temporal ordering checks."""

from experiments.wasb_contract_probe import affine_probe, tensor_probe


def test_native_affine_impulse_and_inverse_contract():
    report = affine_probe()
    assert report["max_coefficient_error"] < 1e-7
    assert report["impulse_max_pixel_difference"] == 0
    assert report["impulse_peak_xy"] == [256, 144]
    assert report["inverse_roundtrip_error_px"] < 1e-3


def test_rgb_normalization_and_frame_channel_order():
    report = tensor_probe()
    assert report["shape"] == [1, 9, 2, 3]
    assert report["max_tensor_difference"] < 1e-6
    assert report["frame_channel_order"] == ["previous_RGB", "current_RGB", "next_RGB"]
