import os
import tempfile
import unittest
from unittest.mock import patch

from mnc import settings
from mnc.settings import _effective_fft_shift


class TestEffectiveFftShift(unittest.TestCase):
    def test_unmodified_when_low_bits_match_firmware(self):
        self.assertEqual(_effective_fft_shift(2047), 2047)
        self.assertEqual(_effective_fft_shift(0x7FF), 2047)

    def test_firmware_masks_low_stages(self):
        # 0x1FFC default: lower 5 bits differ from hardcoded mask -> effective 0x1FFF
        self.assertEqual(_effective_fft_shift(0x1FFC), 0x1FFF)

    def test_masks_to_stage_width(self):
        self.assertEqual(_effective_fft_shift(0xFFFF), 0x1FFF)


class TestDefaultSettingsFilename(unittest.TestCase):
    """default_settings_filename must pick the fixed default file for the time of day."""

    DAY = '20251120a-settingsAll-day-FW7p5.mat'
    NIGHT = '20251120a-settingsAll-night-FW7p5.mat'

    def setUp(self):
        self.tmpdir = tempfile.mkdtemp()
        self.files = []
        # Later/other files must not displace the fixed defaults.
        for name in (
            self.DAY,
            '20251120a-settingsAll-day-FW7p6.mat',
            self.NIGHT,
            '20251120f-settingsAll-night-FW7p5.mat',
            '20251120g-settingsAll-night-FW7p5.mat',
        ):
            path = os.path.join(self.tmpdir, name)
            open(path, 'w').close()
            self.files.append((path, name.split('-')[0]))

    def _patched(self):
        return patch.multiple(settings, LIST_SETTINGS=list(self.files), DATAPATH=self.tmpdir)

    def _expected(self, name):
        return os.path.join(self.tmpdir, name)

    def test_forced_night_picks_default_night(self):
        with self._patched():
            self.assertEqual(settings.default_settings_filename('night'), self._expected(self.NIGHT))

    def test_forced_day_picks_default_day(self):
        with self._patched():
            self.assertEqual(settings.default_settings_filename('day'), self._expected(self.DAY))

    def test_forced_selection_does_not_consult_sun_or_fallback(self):
        with self._patched(), patch.object(
            settings, '_sun_alt_deg', side_effect=AssertionError('should not be called')
        ), patch.object(
            settings, '_last_loaded_settings_file', side_effect=AssertionError('should not be called')
        ):
            self.assertEqual(settings.default_settings_filename('night'), self._expected(self.NIGHT))

    def test_auto_night_when_sun_below_threshold(self):
        with self._patched(), patch.object(
            settings, '_sun_alt_deg', return_value=settings.SUN_ALT_THRESHOLD_DEG - 1.0
        ):
            self.assertEqual(settings.default_settings_filename(), self._expected(self.NIGHT))

    def test_auto_day_when_sun_above_threshold(self):
        with self._patched(), patch.object(
            settings, '_sun_alt_deg', return_value=settings.SUN_ALT_THRESHOLD_DEG + 1.0
        ):
            self.assertEqual(settings.default_settings_filename(), self._expected(self.DAY))

    def test_threshold_is_shared_with_observing(self):
        from observing.daynight import SUN_ALT_THRESHOLD_DEG
        self.assertEqual(settings.SUN_ALT_THRESHOLD_DEG, SUN_ALT_THRESHOLD_DEG)
        self.assertEqual(settings.SUN_ALT_THRESHOLD_DEG, 0.0)

    def test_auto_falls_back_to_last_loaded_when_sun_unavailable(self):
        fake = self._expected('20251120f-settingsAll-night-FW7p5.mat')
        with self._patched(), patch.object(settings, '_sun_alt_deg', return_value=None), patch.object(
            settings, '_last_loaded_settings_file', return_value=fake
        ):
            self.assertEqual(settings.default_settings_filename(), fake)

    def test_auto_falls_back_to_last_loaded_when_default_missing(self):
        os.remove(self._expected(self.NIGHT))
        last = self._expected(self.DAY)
        with self._patched(), patch.object(settings, '_sun_alt_deg', return_value=-4.0), patch.object(
            settings, '_last_loaded_settings_file', return_value=last
        ):
            self.assertEqual(settings.default_settings_filename(), last)

    def test_forced_mode_returns_none_when_default_missing(self):
        os.remove(self._expected(self.NIGHT))
        with self._patched():
            self.assertIsNone(settings.default_settings_filename('night'))

    def test_invalid_time_of_day_raises(self):
        with self.assertRaises(ValueError):
            settings.default_settings_filename('dawn')

    def test_settings_init_with_no_files_raises(self):
        with patch.multiple(settings, LIST_SETTINGS=[], DATAPATH=self.tmpdir + '/missing'), patch.object(
            settings, '_sun_alt_deg', return_value=25.0
        ), patch.object(settings, '_last_loaded_settings_file', return_value=None):
            with self.assertRaises(RuntimeError):
                settings.Settings()

    def test_latest_kind_helpers(self):
        with self._patched():
            self.assertEqual(
                settings.latest_night_settings(),
                self._expected('20251120g-settingsAll-night-FW7p5.mat'),
            )


class TestUpdateBothArgsRejected(unittest.TestCase):
    def test_update_with_filename_and_time_of_day_raises(self):
        with self.assertRaises(ValueError):
            settings.update(filename='/x.mat', time_of_day='night')


if __name__ == '__main__':
    unittest.main()
