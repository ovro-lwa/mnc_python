import json
import os
import sys
import tempfile
import time
import unittest
from unittest.mock import MagicMock, patch

# Beamformer imports are optional in this checkout. Install stand-ins before
# importing the tracker so the tip-tilt tests can run without station hardware.
for _mod in (
    "lwa_f",
    "lwa_f.snap2_feng_etcd_client",
    "lwa_f.snap2_fengine",
    "lwa_f.helpers",
    "lwa_antpos",
    "lwa_antpos.station",
    "casacore",
    "casacore.tables",
    "observing",
    "observing.obsstate",
    "lwa352_pipeline_control",
):
    sys.modules.setdefault(_mod, MagicMock())

import numpy
import astropy.units as u
from astropy.coordinates import AltAz, Angle, EarthLocation, SkyCoord
from astropy.time import Time

import mnc.tiptilt as tiptilt
from mnc.tiptilt import (
    TIPTILT_ETCD_KEY,
    TipTiltSample,
    TipTiltStatus,
    apply_fk5_offsets,
    get_tiptilt,
    get_tiptilt_path,
    get_tiptilt_sample,
    get_tiptilt_status,
    set_tiptilt,
)
from mnc.common import CHAN_BW
from mnc.xengine_beamformer_control import (
    POINTING_ETCD_KEY_TEMPLATE,
    SUBBAND_FREQUENCIES_MHZ,
    BeamPointingControl,
    BeamTracker,
    NPOL,
    NSTAND,
    publish_commanded_pointing,
    subband_mhz,
)


class FakeEtcd(object):
    def __init__(self):
        self.store = {}
        self.closed = False

    def put(self, key, value):
        if isinstance(value, str):
            value = value.encode()
        self.store[key] = value

    def get(self, key):
        return self.store.get(key), None

    def close(self):
        self.closed = True


def _location():
    return EarthLocation(lat=37.23335 * u.deg, lon=-118.28167 * u.deg, height=1222 * u.m)


def _write_map(directory, az_deg, el_deg, dra, ddec, obstime_unix, name="tiptilt.npz"):
    path = os.path.join(directory, name)
    arrays = dict(
        az_deg=numpy.asarray(az_deg, dtype="<f8"),
        el_deg=numpy.asarray(el_deg, dtype="<f8"),
        dra_arcsec=numpy.asarray(dra, dtype="<f8"),
        ddec_arcsec=numpy.asarray(ddec, dtype="<f8"),
        obstime_unix=numpy.float64(obstime_unix),
    )
    if name.endswith(".npy"):
        numpy.save(path, arrays)
    else:
        numpy.savez(path, **arrays)
    return path


def _grid_maps():
    az = numpy.array([0.0, 90.0, 180.0, 270.0, 360.0])
    el = numpy.array([10.0, 45.0, 80.0])
    dra = numpy.arange(el.size * az.size, dtype="<f8").reshape(el.size, az.size)
    ddec = -2.0 * dra
    return az, el, dra, ddec


def _coord_at(location, obstime_unix, az_deg, el_deg):
    frame = AltAz(
        obstime=Time(obstime_unix, format="unix", scale="utc"),
        location=location,
    )
    return SkyCoord(az=az_deg * u.deg, alt=el_deg * u.deg, frame=frame)


class _Station(object):
    def __init__(self, location):
        x, y, z = location.to_geocentric()
        self.ecef = (x.to_value(u.m), y.to_value(u.m), z.to_value(u.m))


class RecordingControl(BeamPointingControl):
    def __init__(self, location):
        self.beam = 1
        self.station = _Station(location)
        self.pointings = []
        self.subband_pointings = []
        self.pointing_kwds = []
        self.subband_kwds = []

    def set_beam_pointing(self, az, alt, degrees=True, load_time=None,
                          nominal=None, etcd_client=None, **kwds):
        self.pointings.append((az, alt, degrees, load_time, nominal))
        self.pointing_kwds.append(kwds)

    def set_beam_pointings(self, pointings, degrees=True, load_time=None,
                           nominal=None, etcd_client=None, **kwds):
        self.subband_pointings.append((pointings, degrees, load_time, nominal))
        self.subband_kwds.append(kwds)


class _Ant(object):
    def __init__(self, index):
        self.enz = (float(index), 0.0, 1.0)


class _DelayStation(object):
    def __init__(self):
        self.antennas = [_Ant(i) for i in range(NSTAND)]


class _DelayRecorder(object):
    def __init__(self, calls, pipeline_id):
        self.calls = calls
        self.pipeline_id = pipeline_id
        self.host = "fake"

    def update_delays(self, *args, **kwds):
        self.calls.append((self.pipeline_id, args, kwds))


class _FakePipeline(object):
    def __init__(self, calls, pipeline_id):
        self.host = "fake"
        self.pipeline_id = pipeline_id
        self.beamform = _DelayRecorder(calls, pipeline_id)


def _band(center_mhz):
    return numpy.full(96, center_mhz * 1e6)


def _info_texts(log, level="info"):
    """Format logger mock calls at ``level`` for assertions (Python 3.6-safe)."""
    texts = []
    for call in getattr(log, level).call_args_list:
        args = call[0]
        if not args:
            continue
        if len(args) == 1:
            texts.append(str(args[0]))
        else:
            texts.append(args[0] % args[1:])
    return texts


def _pointing_control(centers_mhz):
    calls = []
    control = BeamPointingControl.__new__(BeamPointingControl)
    control.beam = 1
    control._gain = 1.0
    control._cal_set = [True]
    control._weighting = numpy.ones(NSTAND * NPOL)
    control.station = _DelayStation()
    control.pipelines = [_FakePipeline(calls, i) for i in range(len(centers_mhz))]
    control.freqs = [_band(center) for center in centers_mhz]
    return control, calls


class _Clock(object):
    def __init__(self):
        self.t = 1700000000.0

    def time(self):
        return self.t

    def sleep(self, seconds):
        self.t += seconds


class TestTipTilt(unittest.TestCase):
    def setUp(self):
        tiptilt._cache.clear()
        tiptilt._last_shift.clear()
        tiptilt._last_fallback.clear()

    def test_apply_fk5_offsets_matches_skyoffset_frame(self):
        from astropy.coordinates import SkyOffsetFrame

        sc = SkyCoord(86.75309 * u.deg, -31.5633 * u.deg, frame="fk5")
        dra_as, ddec_as = 1.3 * 60.0, -0.7 * 60.0
        got = apply_fk5_offsets(sc, dra_as, ddec_as)
        expected = SkyCoord(
            SkyOffsetFrame(
                dra_as * u.arcsec, ddec_as * u.arcsec, origin=sc.frame
            ).transform_to(sc)
        )
        self.assertAlmostEqual(got.ra.deg, expected.ra.deg, places=10)
        self.assertAlmostEqual(got.dec.deg, expected.dec.deg, places=10)
        if hasattr(sc, "spherical_offsets_by"):
            modern = sc.spherical_offsets_by(dra_as * u.arcsec, ddec_as * u.arcsec)
            self.assertAlmostEqual(got.ra.deg, modern.ra.deg, places=10)
            self.assertAlmostEqual(got.dec.deg, modern.dec.deg, places=10)

    def test_set_rejects_relative_path_and_nonpositive_ttl(self):
        client = FakeEtcd()
        with self.assertRaises(ValueError):
            set_tiptilt("map.npz", 10, 40, client=client)
        with self.assertRaises(ValueError):
            set_tiptilt("/tmp/tiptilt.npz", 0, 40, client=client)
        with self.assertRaises(ValueError):
            set_tiptilt("/tmp/tiptilt.npz", -1, 40, client=client)
        with self.assertRaises(ValueError):
            set_tiptilt("/tmp/tiptilt.npz", 10, 0, client=client)
        with self.assertRaises(ValueError):
            set_tiptilt("/tmp/tiptilt.npz", 10, 40.0, client=client)
        with self.assertRaises(ValueError):
            set_tiptilt("/tmp/tiptilt.npz", 10, True, client=client)
        self.assertEqual(client.store, {})
        self.assertFalse(client.closed)

    def test_set_stores_path_ttl_and_written_unix(self):
        client = FakeEtcd()
        before = time.time()
        set_tiptilt("/tmp/tiptilt.npz", 12.5, 40, client=client)
        after = time.time()

        raw, _meta = client.get(TIPTILT_ETCD_KEY)
        payload = json.loads(raw.decode())
        entry = payload["40"]
        self.assertEqual(entry["path"], "/tmp/tiptilt.npz")
        self.assertEqual(entry["ttl_sec"], 12.5)
        self.assertEqual(entry["frequency_mhz"], 40)
        self.assertGreaterEqual(entry["written_unix"], before)
        self.assertLessEqual(entry["written_unix"], after)
        self.assertFalse(client.closed)

    def test_set_reads_frequency_from_filename_when_omitted(self):
        client = FakeEtcd()
        set_tiptilt("/tmp/tiptilt_40MHz.npz", 12.5, client=client)
        payload = json.loads(client.get(TIPTILT_ETCD_KEY)[0].decode())
        self.assertEqual(payload["40"]["frequency_mhz"], 40)
        self.assertEqual(payload["40"]["path"], "/tmp/tiptilt_40MHz.npz")

        client = FakeEtcd()
        set_tiptilt("/data/obs/shift_73MHz_map.npz", 12.5, frequency_mhz=None, client=client)
        payload = json.loads(client.get(TIPTILT_ETCD_KEY)[0].decode())
        self.assertEqual(payload["73"]["frequency_mhz"], 73)

        client = FakeEtcd()
        set_tiptilt("/tmp/tiptilt_40MHz.npz", 12.5, 80, client=client)
        payload = json.loads(client.get(TIPTILT_ETCD_KEY)[0].decode())
        self.assertEqual(payload["80"]["frequency_mhz"], 80)

    def test_set_rejects_filename_without_one_frequency(self):
        client = FakeEtcd()
        with self.assertRaises(ValueError):
            set_tiptilt("/tmp/tiptilt.npz", 10, client=client)
        with self.assertRaises(ValueError):
            set_tiptilt("/tmp/tiptilt_40MHz_80MHz.npz", 10, client=client)
        with self.assertRaises(ValueError):
            set_tiptilt("/tmp/tiptilt_0MHz.npz", 10, client=client)
        self.assertEqual(client.store, {})

    def test_get_returns_cell_value(self):
        location = _location()
        obstime_unix = Time("2026-01-01T00:00:00", scale="utc").unix
        az, el, dra, ddec = _grid_maps()
        client = FakeEtcd()
        with tempfile.TemporaryDirectory() as directory:
            path = _write_map(directory, az, el, dra, ddec, obstime_unix)
            set_tiptilt(path, 60, 40, client=client)
            coord = _coord_at(location, obstime_unix, 90.0, 45.0)
            got_dra, got_ddec = get_tiptilt(coord, 40, location=location, client=client)
        self.assertAlmostEqual(got_dra, dra[1, 1], delta=1e-6)
        self.assertAlmostEqual(got_ddec, ddec[1, 1], delta=1e-6)

    def test_missing_key_returns_zero(self):
        coord = SkyCoord(0 * u.deg, 0 * u.deg, frame="fk5")
        dra, ddec = get_tiptilt(coord, 40, location=_location(), client=FakeEtcd())
        self.assertEqual((dra, ddec), (0.0, 0.0))

    def test_expired_map_returns_zero(self):
        client = FakeEtcd()
        client.put(TIPTILT_ETCD_KEY, json.dumps({
            "path": "/tmp/tiptilt.npz",
            "ttl_sec": 10.0,
            "written_unix": time.time() - 100.0,
            "frequency_mhz": 40,
        }))
        coord = SkyCoord(0 * u.deg, 0 * u.deg, frame="fk5")
        dra, ddec = get_tiptilt(coord, 40, location=_location(), client=client)
        self.assertEqual((dra, ddec), (0.0, 0.0))

    def test_outside_map_returns_zero(self):
        location = _location()
        obstime_unix = Time("2026-01-01T00:00:00", scale="utc").unix
        az, el, dra, ddec = _grid_maps()
        client = FakeEtcd()
        with tempfile.TemporaryDirectory() as directory:
            path = _write_map(directory, az, el, dra, ddec, obstime_unix)
            set_tiptilt(path, 60, 40, client=client)
            coord = _coord_at(location, obstime_unix, 90.0, 5.0)
            got = get_tiptilt(coord, 40, location=location, client=client)
        self.assertEqual(got, (0.0, 0.0))

    def test_unreadable_file_returns_zero(self):
        client = FakeEtcd()
        missing = os.path.join(tempfile.gettempdir(), "mnc-tiptilt-missing.npz")
        set_tiptilt(missing, 60, 40, client=client)
        coord = SkyCoord(0 * u.deg, 0 * u.deg, frame="fk5")
        dra, ddec = get_tiptilt(coord, 40, location=_location(), client=client)
        self.assertEqual((dra, ddec), (0.0, 0.0))
        self.assertEqual(get_tiptilt_path(40, client=client), missing)

    def test_npy_dict_returns_cell_value(self):
        location = _location()
        obstime_unix = Time("2026-01-01T00:00:00", scale="utc").unix
        az, el, dra, ddec = _grid_maps()
        client = FakeEtcd()
        with tempfile.TemporaryDirectory() as directory:
            path = _write_map(
                directory, az, el, dra, ddec, obstime_unix, name="flow_40MHz.npy")
            set_tiptilt(path, 60, 40, client=client)
            coord = _coord_at(location, obstime_unix, 90.0, 45.0)
            got = get_tiptilt(coord, 40, location=location, client=client)
        self.assertEqual(got, (float(dra[1, 1]), float(ddec[1, 1])))

    def test_plain_npy_array_returns_zero_with_clear_reason(self):
        client = FakeEtcd()
        coord = SkyCoord(0 * u.deg, 0 * u.deg, frame="fk5")
        log = MagicMock()
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "flow_40MHz.npy")
            numpy.save(path, numpy.zeros((4, 4)))
            set_tiptilt(path, 60, 40, client=client)
            with patch("mnc.tiptilt._logger", return_value=log):
                dra, ddec = get_tiptilt(coord, 40, location=_location(), client=client)
        self.assertEqual((dra, ddec), (0.0, 0.0))
        message = log.warning.call_args[0][0]
        self.assertIn("expected a .npz/.npy named-array map or a flow", message)
        self.assertIn(path, message)

    def test_flow_npy_zenith_converts_west_north_to_dra_ddec(self):
        location = _location()
        obstime = Time("2025-10-30T05:17:42", scale="utc")
        client = FakeEtcd()
        n = 5
        c = n // 2
        flow = numpy.zeros((n, n, 2), dtype="<f4")
        flow[c, c, 0] = 3.0   # west arcsec
        flow[c, c, 1] = 5.0   # north arcsec
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "flow_82MHz_20251030_051742.npy")
            numpy.save(path, flow)
            set_tiptilt(path, 60, 82, client=client)
            coord = _coord_at(location, obstime.unix, 0.0, 90.0)
            got = get_tiptilt(coord, 82, location=location, client=client)
        # dra = -west, ddec = north (REQUIRES VERIFICATION)
        self.assertAlmostEqual(got[0], -3.0, places=6)
        self.assertAlmostEqual(got[1], 5.0, places=6)

    def test_flow_npy_below_horizon_returns_zero(self):
        location = _location()
        obstime = Time("2025-10-30T05:17:42", scale="utc")
        client = FakeEtcd()
        flow = numpy.ones((5, 5, 2), dtype="<f4")
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "flow_82MHz_20251030_051742.npy")
            numpy.save(path, flow)
            set_tiptilt(path, 60, 82, client=client)
            coord = _coord_at(location, obstime.unix, 0.0, -1.0)
            got = get_tiptilt(coord, 82, location=location, client=client)
        self.assertEqual(got, (0.0, 0.0))

    def test_example_flow_file_loads_when_present(self):
        path = os.path.abspath("flow_82MHz_20251030_051742.npy")
        if not os.path.exists(path):
            self.skipTest("example flow map not in working directory")
        location = _location()
        obstime = Time("2025-10-30T05:17:42", scale="utc")
        client = FakeEtcd()
        set_tiptilt(path, 60, 82, client=client)
        coord = _coord_at(location, obstime.unix, 0.0, 90.0)
        dra, ddec = get_tiptilt(coord, 82, location=location, client=client)
        self.assertTrue(numpy.isfinite(dra) and numpy.isfinite(ddec))
        self.assertNotEqual((dra, ddec), (0.0, 0.0))

    def test_get_tiptilt_path_is_none_without_a_publication(self):
        self.assertIsNone(get_tiptilt_path(40, client=FakeEtcd()))

    def test_failed_get_logs_reason_and_path(self):
        client = FakeEtcd()
        missing = os.path.join(tempfile.gettempdir(), "mnc-tiptilt-missing.npz")
        set_tiptilt(missing, 60, 40, client=client)
        coord = SkyCoord(0 * u.deg, 0 * u.deg, frame="fk5")
        log = MagicMock()
        with patch("mnc.tiptilt._logger", return_value=log):
            get_tiptilt(coord, 40, location=_location(), client=client)
            get_tiptilt(coord, 40, location=_location(), client=client)
        # The same reason is warned once, not on every call.
        self.assertEqual(log.warning.call_count, 1)
        for call in log.warning.call_args_list:
            message = call[0][0]
            self.assertIn("FileNotFoundError", message)
            self.assertIn(missing, message)
            self.assertIn("frequency_mhz=40", message)

    def test_shift_change_is_logged_once(self):
        location = _location()
        obstime_unix = Time("2026-01-01T00:00:00", scale="utc").unix
        az, el, dra, ddec = _grid_maps()
        dra2 = dra + 10.0
        ddec2 = ddec - 4.0
        coord = _coord_at(location, obstime_unix, 90.0, 45.0)
        client = FakeEtcd()
        log = MagicMock()
        with tempfile.TemporaryDirectory() as directory:
            first = _write_map(directory, az, el, dra, ddec, obstime_unix, name="a.npz")
            second = _write_map(directory, az, el, dra2, ddec2, obstime_unix, name="b.npz")
            set_tiptilt(first, 60, 40, client=client)
            with patch("mnc.tiptilt._logger", return_value=log):
                get_tiptilt(coord, 40, location=location, client=client)
                get_tiptilt(coord, 40, location=location, client=client)
                set_tiptilt(second, 60, 40, client=client)
                get_tiptilt(coord, 40, location=location, client=client)
                self.assertEqual(log.info.call_count, 2)
                client.put(TIPTILT_ETCD_KEY, json.dumps({
                    "40": {
                        "path": second,
                        "ttl_sec": 10.0,
                        "written_unix": time.time() - 100.0,
                        "frequency_mhz": 40,
                    },
                }))
                get_tiptilt(coord, 40, location=location, client=client)
        self.assertEqual(log.warning.call_count, 1)
        self.assertIn("expired", log.warning.call_args[0][0])

    def test_frequencies_are_kept_until_their_own_ttl_expires(self):
        location = _location()
        obstime_unix = Time("2026-01-01T00:00:00", scale="utc").unix
        az, el, dra, ddec = _grid_maps()
        dra_73 = dra + 3.0
        ddec_73 = ddec - 1.0
        coord = _coord_at(location, obstime_unix, 90.0, 45.0)
        client = FakeEtcd()
        with tempfile.TemporaryDirectory() as directory:
            path_40 = _write_map(directory, az, el, dra, ddec, obstime_unix, name="a.npz")
            path_73 = _write_map(directory, az, el, dra_73, ddec_73, obstime_unix, name="b.npz")
            set_tiptilt(path_40, 60, 40, client=client)
            set_tiptilt(path_73, 60, 73, client=client)
            payload = json.loads(client.get(TIPTILT_ETCD_KEY)[0].decode())
            self.assertEqual(set(payload), {"40", "73"})
            self.assertEqual(payload["40"]["path"], path_40)
            self.assertEqual(payload["73"]["path"], path_73)
            self.assertEqual(get_tiptilt_path(40, client=client), path_40)
            self.assertEqual(get_tiptilt_path(73, client=client), path_73)

            got_40 = get_tiptilt(coord, 40, location=location, client=client)
            got_73 = get_tiptilt(coord, 73, location=location, client=client)
            self.assertAlmostEqual(got_40[0], dra[1, 1], delta=1e-6)
            self.assertAlmostEqual(got_73[0], dra_73[1, 1], delta=1e-6)
            self.assertEqual(
                get_tiptilt(coord, 99, location=location, client=client),
                (0.0, 0.0),
            )

            payload["40"]["written_unix"] = time.time() - 100.0
            payload["40"]["ttl_sec"] = 10.0
            client.put(TIPTILT_ETCD_KEY, json.dumps(payload))
            self.assertEqual(
                get_tiptilt(coord, 40, location=location, client=client),
                (0.0, 0.0),
            )
            still_73 = get_tiptilt(coord, 73, location=location, client=client)
            self.assertAlmostEqual(still_73[0], dra_73[1, 1], delta=1e-6)

            set_tiptilt(path_40, 60, 40, client=client)
            payload = json.loads(client.get(TIPTILT_ETCD_KEY)[0].decode())
            self.assertEqual(set(payload), {"40", "73"})
            self.assertGreater(payload["40"]["written_unix"], time.time() - 5.0)

            payload["73"]["written_unix"] = time.time() - 100.0
            payload["73"]["ttl_sec"] = 10.0
            client.put(TIPTILT_ETCD_KEY, json.dumps(payload))
            set_tiptilt(path_40, 60, 80, client=client)
            payload = json.loads(client.get(TIPTILT_ETCD_KEY)[0].decode())
            self.assertEqual(set(payload), {"40", "80"})

    def test_subband_mhz_matches_known_names(self):
        width_mhz = 192 * CHAN_BW / 1e6
        offset_mhz = 48 * CHAN_BW / 1e6
        centers = [18.0 - width_mhz + n * width_mhz for n in range(len(SUBBAND_FREQUENCIES_MHZ))]
        for center, name in zip(centers, SUBBAND_FREQUENCIES_MHZ):
            for sample in (center, center - offset_mhz, center + offset_mhz):
                self.assertEqual(subband_mhz(_band(sample)), name)

    def test_subband_mhz_rejects_a_distant_mean(self):
        self.assertIsNone(subband_mhz(_band(5.0)))

    def test_set_beam_pointings_commands_each_subband(self):
        control, calls = _pointing_control([18.0, 18.0, 23.0, 23.0])
        control.set_beam_pointings(
            {18: (30.0, 40.0), 23: (50.0, 45.0)}, load_time=12.0,
            nominal=(20.0, 35.0), etcd_client=FakeEtcd())
        by_pipeline = {}
        for pipeline_id, args, kwds in calls:
            by_pipeline.setdefault(pipeline_id, []).append(args[1])
            self.assertEqual(kwds["load_time"], 12.0)
        self.assertEqual(set(by_pipeline), {0, 1, 2, 3})
        self.assertTrue(numpy.array_equal(by_pipeline[0][0], by_pipeline[1][0]))
        self.assertTrue(numpy.array_equal(by_pipeline[2][0], by_pipeline[3][0]))
        self.assertFalse(numpy.array_equal(by_pipeline[0][0], by_pipeline[2][0]))

    def test_set_beam_pointings_leaves_unlisted_subband(self):
        control, calls = _pointing_control([18.0, 23.0])
        control.set_beam_pointings(
            {18: (30.0, 40.0)}, nominal=(30.0, 40.0), etcd_client=FakeEtcd())
        self.assertEqual({pipeline_id for pipeline_id, _args, _kwds in calls}, {0})

    def test_set_beam_pointings_validates_before_commanding(self):
        control, calls = _pointing_control([18.0, 23.0])
        with self.assertRaises(AssertionError):
            control.set_beam_pointings(
                {18: (30.0, 40.0), 23: (10.0, 95.0)},
                nominal=(30.0, 40.0), etcd_client=FakeEtcd())
        self.assertEqual(calls, [])

    def test_set_beam_pointings_requires_nominal(self):
        control, calls = _pointing_control([18.0])
        with self.assertRaises(ValueError):
            control.set_beam_pointings({18: (30.0, 40.0)}, etcd_client=FakeEtcd())
        self.assertEqual(calls, [])

    def test_publish_commanded_pointing_writes_mcs_json(self):
        client = FakeEtcd()
        publish_commanded_pointing(3, 123.4, 45.6, client=client, timestamp=1000.0)
        key = POINTING_ETCD_KEY_TEMPLATE % 3
        payload = json.loads(client.store[key].decode())
        self.assertEqual(payload["timestamp"], 1000.0)
        self.assertEqual(payload["unit"], "deg")
        self.assertEqual(payload["value"]["nominal"], {"az_deg": 123.4, "el_deg": 45.6})
        self.assertNotIn("commanded_by_frequency_mhz", payload["value"])

    def test_set_beam_pointing_publishes_nominal_defaulting_to_commanded(self):
        control, _calls = _pointing_control([18.0])
        client = FakeEtcd()
        control.set_beam_pointing(12.5, 60.0, degrees=True, etcd_client=client)
        payload = json.loads(client.store[POINTING_ETCD_KEY_TEMPLATE % 1].decode())
        self.assertEqual(payload["value"]["nominal"], {"az_deg": 12.5, "el_deg": 60.0})
        self.assertNotIn("commanded_by_frequency_mhz", payload["value"])
        self.assertEqual(payload["unit"], "deg")

    def test_set_beam_pointings_publishes_nominal_and_per_subband(self):
        control, _calls = _pointing_control([18.0, 23.0])
        client = FakeEtcd()
        control.set_beam_pointings(
            {18: (30.0, 40.0), 23: (50.0, 45.0)},
            nominal=(25.0, 42.0), etcd_client=client)
        payload = json.loads(client.store[POINTING_ETCD_KEY_TEMPLATE % 1].decode())
        self.assertEqual(payload["value"]["nominal"], {"az_deg": 25.0, "el_deg": 42.0})
        by_freq = payload["value"]["commanded_by_frequency_mhz"]
        self.assertEqual(by_freq["18"], {"az_deg": 30.0, "el_deg": 40.0})
        self.assertEqual(by_freq["23"], {"az_deg": 50.0, "el_deg": 45.0})

    def _run_track(self, log=None):
        location = _location()
        control = RecordingControl(EarthLocation.from_geocentric(*_Station(location).ecef, unit=u.m))
        tracker = BeamTracker(control, update_interval=30)
        clock = _Clock()

        def now():
            return Time(clock.t, format="unix", scale="utc")

        def reject_tiptilt(*_args, **_kwds):
            raise AssertionError("tip-tilt maps should not be read")

        patches = [
            patch("mnc.xengine_beamformer_control.time.time", clock.time),
            patch("mnc.xengine_beamformer_control.time.sleep", clock.sleep),
            patch("mnc.xengine_beamformer_control.Time.now", now),
            patch("mnc.xengine_beamformer_control.get_tiptilt_sample", side_effect=reject_tiptilt),
            patch("mnc.xengine_beamformer_control.get_tiptilt_status", side_effect=reject_tiptilt),
        ]
        if log is not None:
            patches.append(patch("mnc.xengine_beamformer_control.logger", log))
        for p in patches:
            p.start()
        try:
            tracker.track("12:00:00", dec="+30:00:00", duration=0.05)
        finally:
            for p in reversed(patches):
                p.stop()
        self.assertEqual(len(control.pointings), 1)
        self.assertEqual(control.subband_pointings, [])
        return control.pointings[0], control

    def _expected_altaz(self, load_time, dra_as, ddec_as, control):
        puto = min(0.05, 30.0) / 2.0
        obstime = Time(load_time - 2 + puto, format="unix", scale="utc")
        location = EarthLocation.from_geocentric(*control.station.ecef, unit=u.m)
        sc = SkyCoord(
            Angle("12:00:00", unit="hourangle"),
            Angle("+30:00:00", unit="deg"),
            frame="fk5",
        )
        sc_pt = apply_fk5_offsets(sc, dra_as, ddec_as)
        return sc_pt.transform_to(AltAz(obstime=obstime, location=location))

    def _tiptilt_control(self, centers_mhz=(18.0, 23.0)):
        location = _location()
        control = RecordingControl(EarthLocation.from_geocentric(*_Station(location).ecef, unit=u.m))
        control.freqs = [_band(c) for c in centers_mhz]
        control.pipelines = [object() for _c in centers_mhz]
        return control

    def _run_tiptilt_track(self, control, sampler, statuser, duration=0.05,
                           update_interval=30, **track_kwds):
        """Run a tip-tilt track with a fake clock; return (clock, log)."""

        tracker = BeamTracker(control, update_interval=update_interval)
        clock = _Clock()
        log = MagicMock()

        def now():
            return Time(clock.t, format="unix", scale="utc")

        def sample(coord, frequency_mhz, location=None, client=None):
            return sampler(clock, frequency_mhz)

        def status(frequency_mhz, client=None, now=None):
            return statuser(clock, frequency_mhz)

        with patch("mnc.xengine_beamformer_control.time.time", clock.time), \
             patch("mnc.xengine_beamformer_control.time.sleep", clock.sleep), \
             patch("mnc.xengine_beamformer_control.Time.now", now), \
             patch("mnc.xengine_beamformer_control.get_tiptilt_sample", side_effect=sample), \
             patch("mnc.xengine_beamformer_control.get_tiptilt_status", side_effect=status), \
             patch("mnc.xengine_beamformer_control.logger", log):
            tracker.track("12:00:00", dec="+30:00:00", duration=duration, tiptilt=True,
                          **track_kwds)
        return clock, log

    def test_track_zero_shift_matches_uncorrected_pointing(self):
        (az, alt, degrees, load_time, nominal), control = self._run_track()
        self.assertTrue(degrees)
        aa = self._expected_altaz(load_time, 0.0, 0.0, control)
        self.assertAlmostEqual(az, aa.az.deg, delta=1e-6)
        self.assertAlmostEqual(alt, aa.alt.deg, delta=1e-6)
        self.assertAlmostEqual(nominal[0], aa.az.deg, delta=1e-6)
        self.assertAlmostEqual(nominal[1], aa.alt.deg, delta=1e-6)

    def test_track_disabled_logs_beam_and_publishes_epoch_and_radec(self):
        log = MagicMock()
        (_az, _alt, _deg, load_time, _nom), control = self._run_track(log=log)
        texts = _info_texts(log)
        prefix = "Beam 1 (12:00:00 +30:00:00): "
        self.assertIn(prefix + "tip-tilt DISABLED (not requested)", texts)
        self.assertIn(prefix + "track ended (tip-tilt disabled)", texts)
        self.assertTrue(all(t.startswith(prefix) for t in texts), texts)
        kwds = control.pointing_kwds[0]
        self.assertEqual(kwds["tiptilt"], {"status": "disabled"})
        self.assertAlmostEqual(kwds["epoch_unix"], load_time - 2 + 0.025, places=6)
        self.assertAlmostEqual(kwds["nominal_radec"][0], 180.0, places=6)
        self.assertAlmostEqual(kwds["nominal_radec"][1], 30.0, places=6)

    def test_track_tiptilt_uses_one_direction_per_subband(self):
        control = self._tiptilt_control()

        def sampler(clock, frequency_mhz):
            if frequency_mhz == 18:
                return TipTiltSample(3600.0, 0.0, None, "/tmp/map_18.npz", 18,
                                     0.0, 0.0, clock.t - 100.0, clock.t + 500.0)
            if frequency_mhz == 23:
                return TipTiltSample(0.0, 0.0, "missing frequency", None, 23,
                                     float("nan"), float("nan"), None, None)
            raise AssertionError("unexpected subband %s" % frequency_mhz)

        def statuser(clock, frequency_mhz):
            if frequency_mhz == 18:
                return TipTiltStatus(18, "/tmp/map_18.npz", None, 500.0, clock.t - 100.0, 100.0)
            return TipTiltStatus(23, None, "missing frequency", None, None, None)

        _clock, log = self._run_tiptilt_track(control, sampler, statuser)

        self.assertEqual(control.pointings, [])
        self.assertEqual(len(control.subband_pointings), 1)
        pointings, degrees, load_time, nominal = control.subband_pointings[0]
        self.assertTrue(degrees)
        self.assertEqual(set(pointings), {18, 23})
        corrected = self._expected_altaz(load_time, 3600.0, 0.0, control)
        uncorrected = self._expected_altaz(load_time, 0.0, 0.0, control)
        self.assertAlmostEqual(pointings[18][0], corrected.az.deg, delta=1e-6)
        self.assertAlmostEqual(pointings[18][1], corrected.alt.deg, delta=1e-6)
        self.assertAlmostEqual(pointings[23][0], uncorrected.az.deg, delta=1e-6)
        self.assertAlmostEqual(pointings[23][1], uncorrected.alt.deg, delta=1e-6)
        self.assertAlmostEqual(nominal[0], uncorrected.az.deg, delta=1e-6)
        self.assertAlmostEqual(nominal[1], uncorrected.alt.deg, delta=1e-6)

        texts = _info_texts(log)
        prefix = "Beam 1 (12:00:00 +30:00:00): "
        enabled = [t for t in texts if t.startswith(prefix + "tip-tilt ENABLED:")]
        self.assertEqual(len(enabled), 1, texts)
        self.assertIn("/tmp/map_18.npz (18 MHz, map age 100 s, valid 500 s more)", enabled[0])
        self.assertIn("no valid map for 23 MHz (missing frequency)", enabled[0])
        updates = [t for t in texts if t.startswith(prefix + "tip-tilt update:")]
        self.assertEqual(len(updates), 1)
        self.assertIn("18 MHz", updates[0])
        self.assertIn("dra 3600.000", updates[0])
        self.assertIn("applied, map age 100 s", updates[0])
        self.assertIn("23 MHz", updates[0])
        self.assertIn("uncorrected", updates[0])

        kwds = control.subband_kwds[0]
        info = kwds["tiptilt"]
        self.assertEqual(info["status"], "uncorrected")
        self.assertEqual(info["by_frequency_mhz"]["18"]["status"], "applied")
        self.assertEqual(info["by_frequency_mhz"]["18"]["map_path"], "/tmp/map_18.npz")
        self.assertAlmostEqual(info["by_frequency_mhz"]["18"]["dra_arcsec"], 3600.0)
        self.assertEqual(info["by_frequency_mhz"]["23"]["reason"], "missing frequency")
        self.assertEqual(set(kwds["radec_by_frequency_mhz"]), {18, 23})
        self.assertAlmostEqual(kwds["radec_by_frequency_mhz"][23][0], 180.0, places=6)
        self.assertGreater(abs(kwds["radec_by_frequency_mhz"][18][0] - 180.0), 0.5)

    def test_track_tiptilt_one_line_when_maps_agree(self):
        control = self._tiptilt_control()

        def sampler(clock, frequency_mhz):
            return TipTiltSample(1.5, -2.5, None, "/tmp/all.npz", frequency_mhz,
                                 0.0, 0.0, clock.t - 60.0, clock.t + 500.0)

        def statuser(clock, frequency_mhz):
            return TipTiltStatus(frequency_mhz, "/tmp/all.npz", None, 500.0, clock.t - 60.0, 60.0)

        _clock, log = self._run_tiptilt_track(control, sampler, statuser)
        texts = _info_texts(log)
        enabled = [t for t in texts if "tip-tilt ENABLED:" in t]
        self.assertIn("/tmp/all.npz (18,23 MHz", enabled[0])
        updates = [t for t in texts if "tip-tilt update:" in t]
        self.assertEqual(len(updates), 1)
        self.assertIn("dra 1.500 arcsec, ddec -2.500 arcsec (applied, map age 60 s)", updates[0])
        self.assertNotIn("18 MHz", updates[0])
        self.assertEqual(_info_texts(log, "warning"), [])

    def test_track_tiptilt_logs_when_no_maps_published(self):
        control = self._tiptilt_control()

        def sampler(clock, frequency_mhz):
            return TipTiltSample(0.0, 0.0, "missing key", None, frequency_mhz,
                                 float("nan"), float("nan"), None, None)

        def statuser(clock, frequency_mhz):
            return TipTiltStatus(frequency_mhz, None, "missing key", None, None, None)

        _clock, log = self._run_tiptilt_track(control, sampler, statuser)
        texts = _info_texts(log)
        self.assertTrue(
            any("Beam 1 (12:00:00 +30:00:00): tip-tilt requested but NOT APPLIED: "
                "no valid map for 18,23 MHz (missing key)" in t for t in texts),
            texts)

    def test_track_tiptilt_warns_when_map_expires_during_track(self):
        control = self._tiptilt_control()

        def sampler(clock, frequency_mhz):
            return TipTiltSample(1.0, 1.0, None, "/tmp/all.npz", frequency_mhz,
                                 0.0, 0.0, clock.t - 60.0, clock.t + 200.0)

        def statuser(clock, frequency_mhz):
            return TipTiltStatus(frequency_mhz, "/tmp/all.npz", None, 200.0, clock.t - 60.0, 60.0)

        _clock, log = self._run_tiptilt_track(
            control, sampler, statuser, duration=1800.0, update_interval=1800.0,
            tiptilt_grace_sec=300.0)
        warnings = _info_texts(log, "warning")
        expiring = [t for t in warnings if "expires in" in t]
        self.assertEqual(len(expiring), 1, warnings)
        self.assertIn("tip-tilt map for 18,23 MHz expires in 200 s but the track lasts 1800 s", expiring[0])
        self.assertIn("held for up to 300 s", expiring[0])

    def test_track_tiptilt_holds_last_good_then_drops_to_uncorrected(self):
        control = self._tiptilt_control(centers_mhz=(18.0,))
        start = {}

        def sampler(clock, frequency_mhz):
            t0 = start.setdefault("t", clock.t)
            if clock.t - t0 < 10.0:
                return TipTiltSample(3600.0, 0.0, None, "/tmp/m.npz", 18,
                                     0.0, 0.0, t0 - 100.0, t0 + 20.0)
            return TipTiltSample(0.0, 0.0, "expired", "/tmp/m.npz", 18,
                                 float("nan"), float("nan"), None, t0 + 20.0)

        def statuser(clock, frequency_mhz):
            return TipTiltStatus(18, "/tmp/m.npz", None, 20.0, clock.t - 100.0, 100.0)

        # Updates at t0, t0+30, t0+60, t0+90; the map is unusable from t0+30.
        _clock, log = self._run_tiptilt_track(
            control, sampler, statuser, duration=100.0, update_interval=30,
            tiptilt_grace_sec=40.0)

        shifts = [kwds["tiptilt"]["by_frequency_mhz"]["18"] for kwds in control.subband_kwds]
        self.assertEqual([s["status"] for s in shifts],
                         ["applied", "held", "held", "uncorrected"])
        self.assertEqual([s["dra_arcsec"] for s in shifts], [3600.0, 3600.0, 3600.0, 0.0])
        self.assertEqual(shifts[1]["reason"], "expired")

        warnings = _info_texts(log, "warning")
        held = [t for t in warnings if "-> HELD" in t]
        dropped = [t for t in warnings if "HELD -> UNCORRECTED" in t]
        self.assertEqual(len(held), 1, warnings)
        self.assertIn("tip-tilt APPLIED -> HELD for 18 MHz (expired; holding last good "
                      "correction for up to 40 s)", held[0])
        self.assertEqual(len(dropped), 1, warnings)
        self.assertIn("40 s grace exceeded", dropped[0])
        self.assertTrue(all(t.startswith("Beam 1 (12:00:00 +30:00:00): ") for t in warnings))

        ended = [t for t in _info_texts(log) if "tip-tilt track ended" in t]
        self.assertEqual(len(ended), 1)
        self.assertIn("applied 1/4 updates, held 2, uncorrected 1 (70 s not fully corrected)", ended[0])

    def test_track_tiptilt_logs_recovery_once(self):
        control = self._tiptilt_control(centers_mhz=(18.0,))
        start = {}

        def sampler(clock, frequency_mhz):
            t0 = start.setdefault("t", clock.t)
            if 10.0 < clock.t - t0 < 40.0:
                return TipTiltSample(0.0, 0.0, "expired", "/tmp/a.npz", 18,
                                     float("nan"), float("nan"), None, None)
            return TipTiltSample(5.0, 0.0, None, "/tmp/b.npz", 18,
                                 0.0, 0.0, clock.t - 30.0, clock.t + 500.0)

        def statuser(clock, frequency_mhz):
            return TipTiltStatus(18, "/tmp/a.npz", None, 500.0, clock.t - 30.0, 30.0)

        _clock, log = self._run_tiptilt_track(
            control, sampler, statuser, duration=100.0, update_interval=30,
            tiptilt_grace_sec=0.0)
        texts = _info_texts(log)
        recovered = [t for t in texts if "UNCORRECTED -> APPLIED" in t]
        self.assertEqual(len(recovered), 1, texts)
        self.assertIn("for 18 MHz (map /tmp/b.npz, map age 30 s)", recovered[0])

    def test_track_tiptilt_reports_unmatched_pipelines_once(self):
        control = self._tiptilt_control(centers_mhz=(18.0, 5.0))

        class _Pipe(object):
            host = "lxdlwagpu03"
            pipeline_id = 2

        control.pipelines = [object(), _Pipe()]
        calls = []
        control._pointing_delays = lambda az, alt, degrees=True: numpy.zeros(NSTAND * NPOL)
        control.set_beam_delays = lambda delays, pol, load_time=None, pipelines=None: calls.append(pipelines)

        def sampler(clock, frequency_mhz):
            return TipTiltSample(1.0, 0.0, None, "/tmp/m.npz", 18,
                                 0.0, 0.0, clock.t - 10.0, clock.t + 500.0)

        def statuser(clock, frequency_mhz):
            return TipTiltStatus(18, "/tmp/m.npz", None, 500.0, clock.t - 10.0, 10.0)

        _clock, log = self._run_tiptilt_track(
            control, sampler, statuser, duration=100.0, update_interval=30)
        warnings = _info_texts(log, "warning")
        unmatched = [t for t in warnings if "do not match a known subband" in t]
        self.assertEqual(len(unmatched), 1, warnings)
        self.assertIn("tip-tilt cannot be applied to 1 of 2 pipelines "
                      "(lxdlwagpu03:2 5.00-5.00 MHz)", unmatched[0])
        self.assertFalse(any("subband name unavailable" in t for t in warnings))
        # The unmatched pipeline is still pointed (uncorrected) on every update.
        self.assertEqual(len(calls), 4 * NPOL)

    def test_track_warns_when_update_is_slow(self):
        control = self._tiptilt_control(centers_mhz=(18.0,))

        def sampler(clock, frequency_mhz):
            clock.t += 3.0  # pretend the map lookup is slow
            return TipTiltSample(1.0, 0.0, None, "/tmp/m.npz", 18,
                                 0.0, 0.0, clock.t - 10.0, clock.t + 500.0)

        def statuser(clock, frequency_mhz):
            return TipTiltStatus(18, "/tmp/m.npz", None, 500.0, clock.t - 10.0, 10.0)

        _clock, log = self._run_tiptilt_track(control, sampler, statuser)
        warnings = _info_texts(log, "warning")
        self.assertTrue(
            any("longer than the 2 s lead before delays load" in t for t in warnings),
            warnings)

    def test_get_tiptilt_logs_beam_and_keeps_beams_separate(self):
        location = _location()
        obstime_unix = Time("2026-01-01T00:00:00", scale="utc").unix
        az, el, dra, ddec = _grid_maps()
        coord = _coord_at(location, obstime_unix, 90.0, 45.0)
        client = FakeEtcd()
        log = MagicMock()
        with tempfile.TemporaryDirectory() as directory:
            path = _write_map(directory, az, el, dra, ddec, obstime_unix)
            set_tiptilt(path, 60, 40, client=client)
            with patch("mnc.tiptilt._logger", return_value=log):
                get_tiptilt(coord, 40, location=location, client=client, beam=2)
                get_tiptilt(coord, 40, location=location, client=client, beam=3)
                get_tiptilt(coord, 40, location=location, client=client, beam=2)
        texts = _info_texts(log)
        self.assertEqual(len(texts), 2, texts)
        self.assertTrue(texts[0].startswith("Beam 2: tip-tilt shift for 40 MHz"))
        self.assertTrue(texts[1].startswith("Beam 3: tip-tilt shift for 40 MHz"))

    def test_get_tiptilt_warns_on_reason_change_and_recovery(self):
        location = _location()
        obstime_unix = Time("2026-01-01T00:00:00", scale="utc").unix
        az, el, dra, ddec = _grid_maps()
        coord = _coord_at(location, obstime_unix, 90.0, 45.0)
        client = FakeEtcd()
        log = MagicMock()
        with tempfile.TemporaryDirectory() as directory:
            path = _write_map(directory, az, el, dra, ddec, obstime_unix)
            expired = json.dumps({"40": {
                "path": path, "ttl_sec": 10.0,
                "written_unix": time.time() - 100.0, "frequency_mhz": 40}})
            with patch("mnc.tiptilt._logger", return_value=log):
                client.put(TIPTILT_ETCD_KEY, expired)
                get_tiptilt(coord, 40, location=location, client=client, beam=1)
                get_tiptilt(coord, 40, location=location, client=client, beam=1)
                set_tiptilt(path, 60, 40, client=client)
                get_tiptilt(coord, 40, location=location, client=client, beam=1)
        warnings = _info_texts(log, "warning")
        self.assertEqual(len(warnings), 1, warnings)
        self.assertIn("Beam 1: tip-tilt unavailable (expired)", warnings[0])
        self.assertTrue(
            any(t.startswith("Beam 1: tip-tilt available again") for t in _info_texts(log)))

    def test_get_tiptilt_sample_reports_reason_and_times(self):
        location = _location()
        obstime_unix = Time("2026-01-01T00:00:00", scale="utc").unix
        az, el, dra, ddec = _grid_maps()
        client = FakeEtcd()
        with tempfile.TemporaryDirectory() as directory:
            path = _write_map(directory, az, el, dra, ddec, obstime_unix)
            before = time.time()
            set_tiptilt(path, 60, 40, client=client)
            coord = _coord_at(location, obstime_unix, 90.0, 45.0)
            good = get_tiptilt_sample(coord, 40, location=location, client=client)
            outside = get_tiptilt_sample(
                _coord_at(location, obstime_unix, 90.0, 5.0), 40, location=location, client=client)
        self.assertIsNone(good.reason)
        self.assertAlmostEqual(good.dra_arcsec, dra[1, 1], delta=1e-6)
        self.assertEqual(good.path, path)
        self.assertAlmostEqual(good.map_obstime_unix, obstime_unix)
        self.assertGreaterEqual(good.expires_unix, before + 60.0)
        self.assertEqual(outside.reason, "outside map")
        self.assertEqual((outside.dra_arcsec, outside.ddec_arcsec), (0.0, 0.0))
        missing = get_tiptilt_sample(coord, 40, location=location, client=FakeEtcd())
        self.assertEqual(missing.reason, "missing key")

    def test_get_tiptilt_status_checks_ttl_and_map_age(self):
        obstime_unix = Time("2026-01-01T00:00:00", scale="utc").unix
        az, el, dra, ddec = _grid_maps()
        client = FakeEtcd()
        with tempfile.TemporaryDirectory() as directory:
            path = _write_map(directory, az, el, dra, ddec, obstime_unix)
            set_tiptilt(path, 60, 40, client=client)
            now = time.time()
            valid = get_tiptilt_status(40, client=client, now=now)
            self.assertIsNone(valid.reason)
            self.assertEqual(valid.path, path)
            self.assertGreater(valid.expires_in_sec, 55.0)
            self.assertAlmostEqual(valid.map_age_sec, now - obstime_unix, places=3)

            client.put(TIPTILT_ETCD_KEY, json.dumps({"40": {
                "path": path, "ttl_sec": 10.0,
                "written_unix": now - 100.0, "frequency_mhz": 40}}))
            expired = get_tiptilt_status(40, client=client, now=now)
            self.assertEqual(expired.reason, "expired")
            self.assertAlmostEqual(expired.expires_in_sec, -90.0, places=3)
            self.assertEqual(expired.path, path)

        self.assertEqual(get_tiptilt_status(40, client=FakeEtcd()).reason, "missing key")
        missing_file = FakeEtcd()
        set_tiptilt(os.path.join(tempfile.gettempdir(), "mnc-tiptilt-missing.npz"), 60, 40,
                    client=missing_file)
        self.assertIn("FileNotFoundError", get_tiptilt_status(40, client=missing_file).reason)

    def test_publish_commanded_pointing_writes_optional_keys(self):
        client = FakeEtcd()
        publish_commanded_pointing(
            2, 10.0, 20.0,
            commanded_by_frequency_mhz={55: {"az_deg": 11.0, "el_deg": 21.0,
                                             "ra_deg": 101.0, "dec_deg": 31.0}},
            client=client, timestamp=1000.0, epoch_unix=1015.0,
            nominal_radec=(100.0, 30.0),
            tiptilt={"status": "applied"})
        payload = json.loads(client.store[POINTING_ETCD_KEY_TEMPLATE % 2].decode())
        value = payload["value"]
        self.assertEqual(payload["timestamp"], 1000.0)
        self.assertEqual(value["epoch_unix"], 1015.0)
        self.assertEqual(value["nominal"],
                         {"az_deg": 10.0, "el_deg": 20.0, "ra_deg": 100.0, "dec_deg": 30.0})
        self.assertEqual(value["commanded_by_frequency_mhz"]["55"],
                         {"az_deg": 11.0, "el_deg": 21.0, "ra_deg": 101.0, "dec_deg": 31.0})
        self.assertEqual(value["tiptilt"], {"status": "applied"})

    def test_set_beam_pointings_publishes_radec_by_frequency(self):
        control, _calls = _pointing_control([18.0])
        client = FakeEtcd()
        control.set_beam_pointings(
            {18: (30.0, 40.0)}, nominal=(25.0, 42.0), etcd_client=client,
            epoch_unix=5.0, nominal_radec=(1.0, 2.0),
            radec_by_frequency_mhz={18: (1.5, 2.5)}, tiptilt={"status": "held"})
        value = json.loads(client.store[POINTING_ETCD_KEY_TEMPLATE % 1].decode())["value"]
        self.assertEqual(value["commanded_by_frequency_mhz"]["18"],
                         {"az_deg": 30.0, "el_deg": 40.0, "ra_deg": 1.5, "dec_deg": 2.5})
        self.assertEqual(value["nominal"]["ra_deg"], 1.0)
        self.assertEqual(value["epoch_unix"], 5.0)
        self.assertEqual(value["tiptilt"], {"status": "held"})


if __name__ == "__main__":
    unittest.main()
