import os
import sys
import tempfile
import unittest
from unittest.mock import MagicMock, patch

for _mod in (
    "lwa_f",
    "lwa_f.snap2_feng_etcd_client",
    "lwa_f.snap2_fengine",
    "lwa_f.helpers",
    "lwa352_pipeline_control",
    "observing",
    "observing.obsstate",
    "lwa_antpos",
    "lwa_antpos.mapping",
    "lwautils",
    "lwautils.lwa_arx",
    "dsautils",
    "dsautils.dsa_store",
    "matplotlib",
    "matplotlib.pyplot",
):
    sys.modules.setdefault(_mod, MagicMock())

from click.testing import CliRunner

from mnc.cli import _resolve_fpg_file, cli


class TestResolveFpgFile(unittest.TestCase):
    def test_omitted_does_not_load(self):
        self.assertIsNone(_resolve_fpg_file(None))

    def test_default_loads_standard_image(self):
        self.assertEqual(_resolve_fpg_file("default"), "default")

    def test_existing_path_is_absolutized(self):
        with tempfile.NamedTemporaryFile(suffix=".fpg") as fh:
            fpg_file = _resolve_fpg_file(fh.name)
        self.assertTrue(os.path.isabs(fpg_file))
        self.assertTrue(fpg_file.endswith(".fpg"))

    def test_missing_path_raises(self):
        import click

        with self.assertRaises(click.BadParameter):
            _resolve_fpg_file("/no/such/firmware.fpg")


class TestStartFengineCli(unittest.TestCase):
    def setUp(self):
        self.runner = CliRunner()

    def _invoke(self, args):
        with patch("mnc.cli.control.Controller") as mock_controller:
            inst = mock_controller.return_value
            result = self.runner.invoke(cli, args, catch_exceptions=False)
        return result, inst

    def test_no_options_initializes(self):
        result, inst = self._invoke(["start-fengine"])
        self.assertEqual(result.exit_code, 0, result.output)
        inst.start_fengine.assert_called_once_with(
            initialize=True,
            program=False,
            fpg_file=None,
            force=False,
            settings_file=None,
            time_of_day=None,
        )

    def test_initialize_flag_still_accepted(self):
        result, inst = self._invoke(["start-fengine", "--initialize"])
        self.assertEqual(result.exit_code, 0, result.output)
        self.assertTrue(inst.start_fengine.call_args[1]["initialize"])

    def test_no_initialize(self):
        result, inst = self._invoke(["start-fengine", "--no-initialize", "--program"])
        self.assertEqual(result.exit_code, 0, result.output)
        kwargs = inst.start_fengine.call_args[1]
        self.assertFalse(kwargs["initialize"])
        self.assertTrue(kwargs["program"])

    def test_fpg_default(self):
        result, inst = self._invoke(["start-fengine", "--fpg", "default"])
        self.assertEqual(result.exit_code, 0, result.output)
        inst.start_fengine.assert_called_once_with(
            initialize=True,
            program=False,
            fpg_file="default",
            force=False,
            settings_file=None,
            time_of_day=None,
        )

    def test_new_fpg_aliases(self):
        for flag in ("--new-fpg", "--new_fpg"):
            result, inst = self._invoke(["start-fengine", flag, "default"])
            self.assertEqual(result.exit_code, 0, result.output)
            self.assertEqual(inst.start_fengine.call_args[1]["fpg_file"], "default")

    def test_fpg_path(self):
        with tempfile.NamedTemporaryFile(suffix=".fpg") as fh:
            result, inst = self._invoke(["start-fengine", "--program", "--fpg", fh.name])
            self.assertEqual(result.exit_code, 0, result.output)
            kwargs = inst.start_fengine.call_args[1]
            self.assertTrue(kwargs["program"])
            self.assertEqual(kwargs["fpg_file"], os.path.abspath(fh.name))

    def test_program_without_fpg_does_not_load(self):
        result, inst = self._invoke(["start-fengine", "--program"])
        self.assertEqual(result.exit_code, 0, result.output)
        kwargs = inst.start_fengine.call_args[1]
        self.assertTrue(kwargs["program"])
        self.assertIsNone(kwargs["fpg_file"])
        self.assertFalse(kwargs["force"])

    def test_force_with_fpg(self):
        result, inst = self._invoke(["start-fengine", "--fpg", "default", "--force"])
        self.assertEqual(result.exit_code, 0, result.output)
        self.assertTrue(inst.start_fengine.call_args[1]["force"])

    def test_force_without_fpg_is_rejected(self):
        result, inst = self._invoke(["start-fengine", "--force"])
        self.assertNotEqual(result.exit_code, 0)
        inst.start_fengine.assert_not_called()


class TestStartFengineSettingsOptions(unittest.TestCase):
    def setUp(self):
        self.runner = CliRunner()

    def _invoke(self, args):
        with patch("mnc.cli.control.Controller") as mock_controller:
            inst = mock_controller.return_value
            result = self.runner.invoke(cli, args, catch_exceptions=False)
        return result, inst

    def test_settings_file_passed_through(self):
        with tempfile.NamedTemporaryFile(suffix=".mat") as fh:
            result, inst = self._invoke(["start-fengine", "--settings", fh.name])
            self.assertEqual(result.exit_code, 0, result.output)
            kwargs = inst.start_fengine.call_args[1]
            self.assertEqual(kwargs["settings_file"], os.path.abspath(fh.name))
            self.assertIsNone(kwargs["time_of_day"])

    def test_missing_settings_file_rejected(self):
        result, inst = self._invoke(["start-fengine", "--settings", "/no/such/file.mat"])
        self.assertNotEqual(result.exit_code, 0)
        inst.start_fengine.assert_not_called()

    def test_time_of_day_passed_through(self):
        result, inst = self._invoke(["start-fengine", "--time-of-day", "night"])
        self.assertEqual(result.exit_code, 0, result.output)
        kwargs = inst.start_fengine.call_args[1]
        self.assertEqual(kwargs["time_of_day"], "night")
        self.assertIsNone(kwargs["settings_file"])

    def test_settings_with_time_of_day_rejected(self):
        with tempfile.NamedTemporaryFile(suffix=".mat") as fh:
            result, inst = self._invoke(["start-fengine", "--settings", fh.name, "--time-of-day", "night"])
            self.assertNotEqual(result.exit_code, 0)
            inst.start_fengine.assert_not_called()


if __name__ == "__main__":
    unittest.main()
