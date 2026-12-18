import os
import glob
import fcntl
import scipy.io as mat
import time
import numpy as np
import getpass
import fcntl
from contextlib import contextmanager

from mnc import myarx as a
from mnc import common
from lwa_antpos import mapping
from observing import obsstate
from observing.daynight import SUN_ALT_THRESHOLD_DEG

DATAPATH = '/home/pipeline/opsdata'
DAYONLY = True
SETTINGS_LOG_NAME = 'arxAndF-settings.log'

# Fixed default settings files (basenames in DATAPATH) per time of day. Also used by
# the "settings" service (~pipeline/opsdata/switchsetting_fixed_utc.py).
DEFAULT_SETTINGS = {
    'day': '20251120a-settingsAll-day-FW7p5.mat',
    'night': '20251120a-settingsAll-night-FW7p5.mat',
}


@contextmanager
def settings_log_lock(path=DATAPATH, exclusive=True):
    """Serialize access to arxAndF-settings.log via a sidecar lock file.

    Uses fcntl advisory locks (work over NFSv4). Writers should use exclusive=True;
    readers may use exclusive=False for a shared lock.
    """
    lock_path = os.path.join(path, SETTINGS_LOG_NAME + '.lock')
    # 'a+' creates the lock file if needed without truncating
    with open(lock_path, 'a+') as lockf:
        fcntl.flock(lockf.fileno(), fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH)
        try:
            yield
        finally:
            fcntl.flock(lockf.fileno(), fcntl.LOCK_UN)

LIST_SETTINGS = sorted([(fn, os.path.basename(fn).split('-')[0]) for fn in glob.glob(DATAPATH + '/*settings*mat')], key=lambda x: x[1])
if len(LIST_SETTINGS):
    if DAYONLY:
        LATEST_SETTINGS = [l[0] for l in LIST_SETTINGS if 'day' in os.path.basename(l[0])][-1]
    else:
        LATEST_SETTINGS = LIST_SETTINGS[-1][0]
else:
    LATEST_SETTINGS = None

# LATEST_SETTINGS is the legacy import-time day-only pick kept for backward
# compatibility (callers holding it explicitly). New callers should use
# default_settings_filename() instead, which selects the file matching the
# current time of day.
LEGACY_DEFAULT = LATEST_SETTINGS


def _latest_file_for_kind(kind):
    """Return the latest settings file whose basename contains `kind` ('day'/'night'), or None."""
    matches = [fn for fn, _ in LIST_SETTINGS if kind in os.path.basename(fn)]
    return matches[-1] if matches else None


def default_file_for_kind(kind):
    """Return the full path of the fixed default settings file for 'day'/'night', or None if missing."""
    path = os.path.join(DATAPATH, DEFAULT_SETTINGS[kind])
    if os.path.exists(path):
        return path
    logger.warning('Default %s settings file not found: %s', kind, path)
    return None


def latest_day_settings():
    """Return the latest day settings file, or None if none exist."""
    return _latest_file_for_kind('day')


def latest_night_settings():
    """Return the latest night settings file, or None if none exist."""
    return _latest_file_for_kind('night')


def _sun_alt_deg(when=None):
    """Return the sun altitude (degrees) at `when` (UTC), or None if unavailable.

    Same approach as the fixed-LST calibration scheduler
    (/opt/devel/solarpipe/operation/lst_caltable_service.py): OVRO station
    from lwa_antpos + astropy, with UT1-UTC fixed to 0 (the deployed astropy
    has no IERS table covering 2026). Imports are lazy so this works in
    environments without astropy.
    """
    try:
        import astropy.units as u
        from astropy.coordinates import AltAz, EarthLocation, get_body
        from astropy.time import Time
        from astropy.utils import iers
        from lwa_antpos.station import Station

        iers.conf.auto_download = False
        station = Station('ovro')
        obs = EarthLocation.from_geocentric(*station.ecef, unit=u.m)

        t = Time(when) if when is not None else Time.now()
        t.delta_ut1_utc = 0.0

        sc = get_body('sun', t, location=obs)
        return sc.transform_to(AltAz(obstime=t, location=obs)).alt.deg
    except Exception as exc:
        logger.warning('Could not compute sun altitude: %s', exc)
        return None


def _last_loaded_settings_file():
    """Return the path of the last settings loaded (recorded in obsstate), or None."""
    try:
        last = obsstate.read_latest_setting()
    except Exception as exc:
        logger.warning('Could not read last-loaded setting from obsstate: %s', exc)
        return None
    if not isinstance(last, dict):
        return None
    name = last.get('filename')
    if not name:
        return None
    path = str(name)
    if not os.path.isabs(path):
        path = os.path.join(DATAPATH, os.path.basename(path))
    if not os.path.exists(path):
        logger.warning('Last-loaded settings file does not exist: %s', path)
        return None
    return path


def default_settings_filename(time_of_day=None, now=None):
    """Pick the settings file appropriate for `now` (default: now).

    The day/night file is the fixed default in DEFAULT_SETTINGS.

    Precedence:
      1. `time_of_day` ('day' or 'night') — forced selection;
      2. computed sun altitude at `now` (day if above SUN_ALT_THRESHOLD_DEG, else night);
      3. last-loaded setting recorded in obsstate (auto mode only);
      4. None (caller reports a clear error).

    Returns a path, or None if nothing suitable exists.
    """
    if time_of_day is not None:
        if time_of_day not in ('day', 'night'):
            raise ValueError(
                "time_of_day must be 'day', 'night', or None (got %r)" % (time_of_day,)
            )
        candidate = default_file_for_kind(time_of_day)
        if candidate is not None:
            logger.info('Selected %s settings (forced): %s', time_of_day, candidate)
            return candidate
        logger.warning('No %s settings file found (forced); not falling back to another time of day', time_of_day)
        return None

    alt = _sun_alt_deg(now)
    if alt is None:
        logger.info('Sun altitude unavailable; using last-loaded setting')
        return _last_loaded_settings_file()

    kind = 'day' if alt > SUN_ALT_THRESHOLD_DEG else 'night'
    candidate = default_file_for_kind(kind)
    if candidate is not None:
        logger.info('Selected %s settings (sun alt %.1f deg): %s', kind, alt, candidate)
        return candidate

    last = _last_loaded_settings_file()
    if last is not None:
        logger.warning('No %s settings file found; using last-loaded setting %s', kind, last)
        return last
    logger.warning('No %s settings file available and no last-loaded setting found', kind)
    return None

# Constants
DELAY_OFFSET = 10 # minimum delay
ADC_CLOCK = 196000000    # sampling clock frequency, Hz
snaps = range(1,12)

# PFB firmware hardcodes the lowest FFT shift stages (see lwa_f.blocks.pfb.Pfb).
_PFB_STAGES = 13
_PFB_SHIFT_MASK = 0b11111
_PFB_SHIFT_VAL = 0b11111


def _effective_fft_shift(shift):
    """Return the FFT shift value after PFB firmware masking."""
    shift = int(shift) & (2**_PFB_STAGES - 1)
    if shift & _PFB_SHIFT_MASK != _PFB_SHIFT_VAL:
        shift = (_PFB_SHIFT_VAL + (shift & ~_PFB_SHIFT_MASK)) & (2**_PFB_STAGES - 1)
    return shift

logger = common.get_logger(__name__)

def dsig2feng(digitalSignal): # From digital sig num calculate F-unit location and signal
    funit = int(digitalSignal/64) + 1  # location, 1:11
    fsig = digitalSignal % 64          # FPGA signal number, 0:63
    return (funit,fsig)

def a2arx(asig): # asig to ARX address and ARX channel number
    adr = int(asig/16)
    chan = asig - 16*adr + 1  # channel number is 1-based
    adr += 1                  # address is 1-based
    return(adr,chan)

try:
    from lwa_f import snap2_feng_etcd_client
    ec = snap2_feng_etcd_client.Snap2FengineEtcdControl(common.ETCD_HOST)
    logger.info('Connected to ETCD host %s' % common.ETCD_HOST)
except ImportError:
    logger.warning('No f-eng library found. Skipping.')


class Settings():
    """ Class to handle settings and configuration.
    Initially defined as from reading of matlab file created by Larry.
    Ultimately, can be generalized to include etcd reading.
    """

    def __init__(self, filename=None):
        """ Read configuration data file.

        If filename is None, the file appropriate for the current time of
        day is selected automatically (see default_settings_filename).
        """

        self.filename = filename if filename is not None else default_settings_filename()
        if self.filename is None:
            raise RuntimeError(
                'No settings file found. Provide one explicitly '
                '(--settings) or make sure day/night settings exist under %s.' % DATAPATH
            )
        self.read_settings(filename=self.filename)

    def read_settings(self, filename=None, filenum=None):
        """ Reads a settings file defined by full path or a time-sorted index (use list_settings to print them in order)
        if filename is defined, it will be used.
        """

        if filenum is not None and filename is None:
            filename = LIST_SETTINGS[filenum][0]
            self.filename = filename

        if self.filename is not None:
            self.config = mat.loadmat(self.filename, squeeze_me=True)
            logger.info(f'Read data file {self.filename}')
            logger.info(f'Data file internal time: {time.asctime(time.gmtime(self.config["time"]))}')
            self.cfgkeys = self.config.keys()
        else:
#            self.config = <read from etcd>
            pass

    def list_settings(self):
        """ Show time ordered list of settings files.
        
        """

        for j,k in LIST_SETTINGS:
            logger.info(f'{j}: {k[0]}')

    def get_last_settings(self):
        """ Use obsstate to read last settings loaded.
        """

        try:
            return obsstate.read_latest_setting()
        except Exception as exc:
            logger.warn(f"Failed to read settings from database. Using logfile")
            with open(os.path.join(DATAPATH, 'arxAndF-settings.log'), 'r') as f:
                fcntl.flock(f.fileno(), fcntl.LOCK_SH)
                return os.path.join(DATAPATH, f.readlines()[-1].split()[-2])

    def load_feng(self, zero_unused_feng_input=False):
        """ Load settings for f-engine to the SNAP2 boards.
        """
        
        logger.info(f'Loading settings to SNAP2 boards: {snaps}')

        #=================================
        # SET F ENGINE FFT SHIFT SCHEDULE
        #---------------------------------

        if 'fftShift' in self.cfgkeys:
            fftshift = self.config['fftShift']
        else:
            fftshift = 0x1FFC

        for i in snaps:
            ec.send_command(i,'pfb','set_fft_shift',kwargs={'shift':int(fftshift)})

        expected_shift = _effective_fft_shift(fftshift)
        pfb_shift = ec.send_command(0, 'pfb', 'get_fft_shift', n_response_expected=11)
        missing = [snap for snap in snaps if pfb_shift.get(snap) is None]
        mismatched = {
            snap: got for snap, got in pfb_shift.items()
            if got is not None and got != expected_shift
        }
        if len(pfb_shift) != 11 or missing or mismatched:
            if missing:
                logger.warning(
                    'Missing PFB FFT shift response from SNAPs %s (expected 0x%x).',
                    missing, expected_shift,
                )
            if mismatched:
                logger.warning(
                    'PFB FFT shift mismatch on SNAPs %s (expected 0x%x): %s',
                    list(mismatched.keys()), expected_shift,
                    {snap: '0x%x' % got for snap, got in mismatched.items()},
                )
            if not missing and not mismatched:
                logger.warning('Not all SNAPs set to FFT shift. Check logs.')
            return False

        logger.info('All SNAPs set to FFT shift 0x%x.', expected_shift)

        #=====================================
        # LOAD F ENGINE EQUALIZATION FUNCTIONS
        #-------------------------------------

        coef = self.config['coef']   # must include this key
        dsigDone = []
        logger.info('LOADING EQUALIZATION COEFFICIENTS')
        print('LOADING EQUALIZATION COEFFICIENTS')

        k = 'eq0'   # coax length = ref+-50m
        if k in self.cfgkeys:
            dsig = self.config[k]
            for i in dsig:
                loc = dsig2feng(i)
                if not loc[0] in snaps: continue
                ec.send_command(loc[0],'eq','set_coeffs',kwargs={'stream':int(int(loc[1])),'coeffs':coef[0].tolist()})
                dsigDone.append(i)
            print('eq0:',dsig)

        k = 'eq1'   # coax: shortest
        if k in self.cfgkeys:
            dsig = self.config[k]
            for i in dsig:
                loc = dsig2feng(i)
                if not loc[0] in snaps: continue
                ec.send_command(loc[0],'eq','set_coeffs',kwargs={'stream':int(loc[1]),'coeffs':coef[1].tolist()})
                dsigDone.append(i)
            print('eq1:',dsig)

        k = 'eq2'   # coax: next 40m
        if k in self.cfgkeys:
            dsig = self.config[k]
            for i in dsig:
                loc = dsig2feng(i)
                if not loc[0] in snaps: continue
                ec.send_command(loc[0],'eq','set_coeffs',kwargs={'stream':int(loc[1]),'coeffs':coef[2].tolist()})
                dsigDone.append(i)
            print('eq2:',dsig)

        k = 'eq3'   # coax: next 40m
        if k in self.cfgkeys:
            dsig = self.config[k]
            for i in dsig:
                loc = dsig2feng(i)
                if not loc[0] in snaps: continue
                ec.send_command(loc[0],'eq','set_coeffs',kwargs={'stream':int(loc[1]),'coeffs':coef[3].tolist()})
                dsigDone.append(i)
            print('eq3:',dsig)

        k = 'eq4'   # coax: next 40m
        if k in self.cfgkeys:
            dsig = self.config[k]
            for i in dsig:
                loc = dsig2feng(i)
                ec.send_command(loc[0],'eq','set_coeffs',kwargs={'stream':int(loc[1]),'coeffs':coef[4].tolist()})
                dsigDone.append(i)
            print('eq4:',dsig)

        k = 'eq5'   # coax: longest
        if k in self.cfgkeys:
            dsig = self.config[k]
            for i in dsig:
                loc = dsig2feng(i)
                if not loc[0] in snaps: continue        
                ec.send_command(loc[0],'eq','set_coeffs',kwargs={'stream':int(loc[1]),'coeffs':coef[5].tolist()})
                dsigDone.append(i)
            print('eq5:',dsig)

        k = 'eq6'   # fiber
        if k in self.cfgkeys:
            dsig = self.config[k]
            for i in dsig:
                loc = dsig2feng(i)
                if not loc[0] in snaps: continue
                ec.send_command(loc[0],'eq','set_coeffs',kwargs={'stream':int(loc[1]),'coeffs':coef[6].tolist()})
                dsigDone.append(i)
            print('eq6:',dsig)

        for i in range(704):  # all others
            if i in dsigDone: continue
            loc = dsig2feng(i)
            if not loc[0] in snaps: continue    
            ec.send_command(loc[0],'eq','set_coeffs',kwargs={'stream':int(loc[1]),'coeffs':coef[0].tolist()})
    
        #=============================
        # LOAD F ENGINE DELAY SETTINGS
        #-----------------------------

        if 'delay_dsig' in self.config.keys():
            delays_ns = np.array(self.config['delay_dsig']) # delays in order of digital sig No., nanoseconds
    
            max_delay_ns = delays_ns.max()
            delays_clocks = np.round(delays_ns*1e-9 * ADC_CLOCK).astype(int)
            max_delay_clocks = delays_clocks.max()

            relative_delays_clocks = max_delay_clocks - delays_clocks
            max_relative_delay_clocks = delays_clocks.max()

            delays_to_apply_clocks = relative_delays_clocks + DELAY_OFFSET

            logger.info('LOADING DELAYS')
            print('LOADING DELAYS')
            print('Maximum delay: %f ns' % max_delay_ns)
            print('Maximum delay: %d ADC clocks' % max_delay_clocks)
            print('Maximum relative delay: %d ADC clocks' % max_relative_delay_clocks)
            print('Maximum delay to be applied: %d ADC clocks' % delays_to_apply_clocks.max())
            print('Minimum delay to be applied: %d ADC clocks' % delays_to_apply_clocks.min())

            for dsig in range(len(delays_ns)):
                sig = dsig2feng(dsig)
                if not sig[0] in snaps: continue
                snap_id = sig[0]
                input_id = sig[1]
                ec.send_command(snap_id, 'delay', 'set_delay', kwargs={'stream':input_id, 'delay':int(delays_to_apply_clocks[dsig])})

        #============================
        # SET UNUSED F INPUTS TO ZERO
        #----------------------------

        logger.info('TURNING OFF SPECIFIED SIGNALS')
        print('TURNING OFF SPECIFIED SIGNALS')
        if 'off' in self.cfgkeys:
            off = self.config['off']
            for dsig in off:
                if zero_unused_feng_input:
                    # Set F engine input to zero
                    feng = dsig2feng(dsig)
                    fpga = feng[0]
                    fsig = feng[1]
                    ec.send_command(fpga, 'input', 'use_zero', kwargs={'stream':int(fsig)})

                # Turn off ARX input DC power (FEE or photodiode)
                antname = mapping.correlator_to_antname(dsig//2)
                pol = 'A' if (dsig % 2 == 0) else 'B'
                address, channel = mapping.antpol_to_arx(antname, pol)
                a.feeOff(address, channel)
            print('Turned off',len(off),'signals: dsig=',off)        

        return True


    def load_arx(self):
        """ Load settings for ARX
        """
        #======================
        # NOW LOAD ARX SETTINGS
        #----------------------

        adrs = self.config['adrs']
        settings = self.config['settings']
        logger.info('LOADING ARX SETTINGS')
        print('LOADING ARX SETTINGS')
        print('addresses: ',adrs)

        for i in range(len(adrs)):
            codes = ''
            for j in range(16):
                s = settings[i][j]
                codes += a.chanCode(s[0],s[1],s[2],s[3])
            try:
                a.raw(adrs[i],'SETA'+codes)
                print('Loaded: ',adrs[i],codes)
            except:
                continue

    def update_log(self, path=DATAPATH):
        """ Add line to logging file (exclusive-locked against concurrent writers).
        """

        with open(os.path.join(path, 'arxAndF-settings.log'), 'a') as f:
            fcntl.flock(f.fileno(), fcntl.LOCK_EX)
            t = time.time()
            print(time.asctime(time.gmtime(t)), t, getpass.getuser(), os.path.basename(self.filename), self.config['time'], sep='\t',file=f)


def update(filename=None, time_of_day=None):
    """ Load ARX and F-engine settings and record them in the log/obsstate.

    `filename` forces an explicit file; passing both `filename` and
    `time_of_day` is an error (they cannot both drive the selection).
    With no filename, the settings appropriate for now are chosen
    automatically (day/night by computed sun altitude); pass
    `time_of_day='day'`/`'night'` to force the selection.
    """
    if filename is not None and time_of_day is not None:
        raise ValueError('filename and time_of_day cannot both be given')
    if filename is None:
        filename = default_settings_filename(time_of_day=time_of_day)
    settings = Settings(filename=filename)
    # watch out for the order of load_arx and load_feng, load_feng currently calls feeOff through ARX.
    settings.load_arx()
    status = settings.load_feng()
    if status:
        settings.update_log()   # TODO: migrate away from this and to obsstate
        try:
            obsstate.add_settings(filename)
        except Exception as exc:
            logger.warning(f'Could not add settings to obsstate. {exc}')

    return status
