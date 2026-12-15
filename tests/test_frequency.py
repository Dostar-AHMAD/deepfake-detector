import numpy as np
from PIL import Image

from src.frequency import average_log_spectrum, band_differences, radial_profile


def outer_third_mean(profile):
    return profile[2 * len(profile) // 3:].mean()


def test_spectrum_has_image_shape():
    images = [Image.new('RGB', (48, 32), (100, 120, 140)) for _ in range(3)]
    assert average_log_spectrum(images).shape == (32, 48)


def test_radial_profile_of_flat_spectrum_is_flat():
    assert np.allclose(radial_profile(np.ones((64, 64))), 1.0)


def test_checkerboard_has_more_high_frequency_energy_than_gradient():
    checkerboard = (np.indices((64, 64)).sum(axis=0) % 2 * 255).astype(np.uint8)
    gradient = np.tile(np.linspace(0, 255, 64), (64, 1)).astype(np.uint8)
    checker_profile = radial_profile(average_log_spectrum([Image.fromarray(checkerboard).convert('RGB')]))
    gradient_profile = radial_profile(average_log_spectrum([Image.fromarray(gradient).convert('RGB')]))
    assert outer_third_mean(checker_profile) > outer_third_mean(gradient_profile)


def test_band_differences_are_fake_minus_real_per_band():
    real = np.linspace(5.0, 1.0, 60)
    assert band_differences(real, real - 1.0, bands=6) == [-1.0] * 6
    assert len(band_differences(real, real, bands=6)) == 6
