import os
import glob
import json
import time
import numpy
import ipaddress
from threading import RLock
from textwrap import fill as tw_fill
from concurrent.futures import ThreadPoolExecutor, wait as thread_pool_wait
import asyncio
from typing import List

from lwa352_pipeline_control import Lwa352PipelineControl
from casacore import tables
from observing import obsstate

import astropy.units as u
from astropy.time import Time, TimeDelta
from astropy.coordinates import SkyCoord, Angle, EarthLocation, AltAz
from astropy.coordinates import solar_system_ephemeris, get_body
from astropy.constants import c as speedOfLight
speedOfLight = speedOfLight.to('m/ns').value


from lwa_antpos.station import ovro

from mnc.common import NPIPELINE, chan_to_freq, ETCD_HOST, get_logger
from mnc.tiptilt import apply_fk5_offsets, get_tiptilt_sample, get_tiptilt_status

logger = get_logger(__name__)

NCHAN_PIPELINE = 96
NPIPELINE_SUBBAND = 2
NPIPELINE_SERVER = 4

NSUBBAND = NPIPELINE // NPIPELINE_SUBBAND
NSERVER = NPIPELINE // NPIPELINE_SERVER

#: Integer subband names in MHz. These are the rounded centers of the sixteen
#: 192-channel subbands whose centers are ``13.40625 + n * 4.59375`` MHz.
SUBBAND_FREQUENCIES_MHZ = (13, 18, 23, 27, 32, 36, 41, 46, 50, 55, 59, 64, 69, 73, 78, 82)
_SUBBAND_MATCH_MHZ = 2.0

#: Last published topocentric pointing for beam N. Format with the beam number:
#: ``POINTING_ETCD_KEY_TEMPLATE % beam`` → ``/mon/beamformer/{beam}/pointing``.
POINTING_ETCD_KEY_TEMPLATE = "/mon/beamformer/%d/pointing"


def subband_mhz(freq_hz):
    """Return the subband name in MHz for a pipeline frequency array.

    ``freq_hz`` is the channel frequencies in Hz, as stored on
    ``BeamPointingControl.freqs``. The name is the nearest entry of
    ``SUBBAND_FREQUENCIES_MHZ`` to the mean frequency in MHz. Both pipelines
    of one subband select the same name, including a pipeline whose mean sits
    about 1.15 MHz from the subband center. Returns ``None`` when the mean is
    more than 2 MHz from every name.
    """

    center_mhz = float(numpy.mean(freq_hz) / 1e6)
    name = min(SUBBAND_FREQUENCIES_MHZ, key=lambda mhz: abs(mhz - center_mhz))
    if abs(name - center_mhz) > _SUBBAND_MATCH_MHZ:
        return None
    return name


def _pointing_to_deg(az, alt, degrees=True):
    """Return ``(az_deg, el_deg)`` as floats from az/alt in deg or rad."""

    if degrees:
        return float(az), float(alt)
    return float(numpy.degrees(az)), float(numpy.degrees(alt))


def _fk5_radec_deg(coord):
    """Return ``(ra_deg, dec_deg)`` of ``coord`` in FK5, or ``None`` on failure."""

    try:
        sc = coord.transform_to("fk5")
        return float(sc.ra.deg), float(sc.dec.deg)
    except Exception:
        return None


def _normalize_nominal(nominal, degrees=True):
    """Return ``(az_deg, el_deg)`` from a ``nominal`` ``(az, el)`` pair."""

    if not isinstance(nominal, (tuple, list)) or len(nominal) != 2:
        raise ValueError("nominal must be an (az, el) pair")
    return _pointing_to_deg(nominal[0], nominal[1], degrees=degrees)


def _direction_json(direction):
    """Return az/el (and RA/Dec when present) from a direction mapping."""

    out = {
        "az_deg": float(direction["az_deg"]),
        "el_deg": float(direction["el_deg"]),
    }
    if direction.get("ra_deg") is not None and direction.get("dec_deg") is not None:
        out["ra_deg"] = float(direction["ra_deg"])
        out["dec_deg"] = float(direction["dec_deg"])
    return out


def publish_commanded_pointing(beam, nominal_az_deg, nominal_el_deg,
                               commanded_by_frequency_mhz=None,
                               client=None, timestamp=None,
                               epoch_unix=None, nominal_radec=None,
                               tiptilt=None):
    """Publish nominal and commanded pointing for ``beam`` to etcd.

    Writes MCS-style JSON to ``/mon/beamformer/{beam}/pointing``::

        {"timestamp": <unix>, "unit": "deg",
         "value": {
             "epoch_unix": <unix>,
             "nominal": {"az_deg": ..., "el_deg": ...,
                         "ra_deg": ..., "dec_deg": ...},
             "commanded_by_frequency_mhz": {
                 "<mhz>": {"az_deg": ..., "el_deg": ...,
                           "ra_deg": ..., "dec_deg": ...}, ...
             },
             "tiptilt": {"status": ..., "by_frequency_mhz": {...}}
         }}

    ``nominal_*`` is the frequency-independent topocentric direction (degrees),
    before tip-tilt. When ``commanded_by_frequency_mhz`` is provided it maps
    subband MHz names to the directions actually sent as delays (after
    tip-tilt); each entry may also carry ``ra_deg``/``dec_deg``. Omit it when
    commanded equals nominal (no tip-tilt).

    Optional keys, written only when given:

    - ``epoch_unix``: the time the az/el were computed for. ``timestamp`` is
      the publish time, which can differ by the tracker's update offset.
    - ``nominal_radec``: ``(ra_deg, dec_deg)`` of the target (FK5), added to
      ``nominal``.
    - ``tiptilt``: a JSON-ready dict describing the tip-tilt state, e.g.
      ``{"status": "applied", "by_frequency_mhz": {"55": {...}}}``.

    ``client`` is an etcd-like object with ``put`` and ``close``; the default
    connects to ``ETCD_HOST`` / ``ETCD_PORT`` and is closed before return.
    Connection and ``put`` failures are logged and do not raise, so beam
    commanding is not interrupted by monitor publish.
    """

    if timestamp is None:
        timestamp = time.time()
    nominal = {
        "az_deg": float(nominal_az_deg),
        "el_deg": float(nominal_el_deg),
    }
    if nominal_radec is not None:
        nominal["ra_deg"] = float(nominal_radec[0])
        nominal["dec_deg"] = float(nominal_radec[1])
    value = {"nominal": nominal}
    if epoch_unix is not None:
        value["epoch_unix"] = float(epoch_unix)
    if commanded_by_frequency_mhz:
        value["commanded_by_frequency_mhz"] = {
            str(int(freq)): _direction_json(direction)
            for freq, direction in sorted(
                commanded_by_frequency_mhz.items(), key=lambda item: int(item[0]))
        }
    if tiptilt is not None:
        value["tiptilt"] = tiptilt
    payload = json.dumps({"timestamp": timestamp, "value": value, "unit": "deg"})
    key = POINTING_ETCD_KEY_TEMPLATE % int(beam)

    own = False
    etcd = client
    try:
        if etcd is None:
            import etcd3
            from mnc.common import ETCD_PORT
            etcd = etcd3.client(host=ETCD_HOST, port=ETCD_PORT)
            own = True
        etcd.put(key, payload)
    except Exception as exc:
        logger.warning("Failed to publish commanded pointing to %s: %s" % (key, exc))
    finally:
        if own and etcd is not None:
            try:
                etcd.close()
            except Exception:
                pass


NSTAND = 352
NPOL = 2

NINPUT_CAL_FOR_GOOD = int(NSTAND*NPOL*0.90)


def _build_repr(name, attrs=[]):
    name = '.'.join(name.split('.')[-2:])
    output = "<%s" % name
    first = True
    for key,value in attrs:
        output += "%s %s=%s" % (('' if first else ','), key, value)
        first = False
    output += ">"
    return output


class AllowedPipelineFailure(object):
    """
    Context manager to ignore failures while controlling the pipelines.
    """
    
    def __init__(self, pipeline):
        self.pipeline = pipeline
        
    def __enter__(self):
        return self
        
    def __exit__(self, exc_type, exc_value, exc_traceback):
        if exc_type:
            logger.warn(f"Failed to command {self.pipeline.host} (pipeline {self.pipeline.pipeline_id})")
        return True


class PipelineTaskPool(list):
    def __init__(self, objects=[]):
        list.__init__(self, objects)
        
    def __getattr__(self, item):
        with ThreadPoolExecutor(8) as pool:
            results = {}
            for i,obj in enumerate(self):
                results[pool.submit(lambda x: getattr(x, item), obj)] = i
        output = PipelineTaskPool([None,]*len(self))
        for result in thread_pool_wait(results).done:
            i = results[result]
            output[i] = result.result()
        return output
        
    def __call__(self, *args, **kwds):
        with ThreadPoolExecutor(8) as pool:
            results = {}
            for i,obj in enumerate(self):
                results[pool.submit(lambda x: x.__call__(*args, **kwds), obj)] = i
        output = [None,]*len(self)
        for result in thread_pool_wait(results).done:
            i = results[result]
            with AllowedPipelineFailure(self[i].__self__):
                output[i] = result.result()
        return output


_BEAM_DEST_LOCK = RLock()


class BeamPointingControl(object):
    """
    Class to provide high level control over a beam.
    """
    
    def __init__(self, beam, servers=None, nserver=8, npipeline_per_server=4, station=ovro, etcdhost=ETCD_HOST):
        # Validate
        assert(beam in list(range(1,16+1)))
        assert(nserver <= NSERVER)
        assert(nserver*npipeline_per_server <= NPIPELINE)
        if servers is not None:
            assert(len(servers) <= NSERVER)
            
        # Save the beam
        self.beam = beam
        
        # Save the station so that we know where to point from
        self.station = station
        
        # Figure out the servers to control
        if servers is None:
            servers = []
            for s in range(nserver):
                servers.append(f"lxdlwagpu{s+1:02d}")
                
        # Contect to the pipelines
        self.pipelines = []
        for hostname in servers:
            for i in range(npipeline_per_server):
                p = Lwa352PipelineControl(hostname, i, etcdhost=etcdhost, log=logger.getChild('Lwa352PipelineControl'))
                self.pipelines.append(p)
                
        # Query the pipelines to figure out the frequency ranges they are sending
        # and what their beam calibration state is (>=90% of inputs = good)
        self.freqs = []
        self._cal_set = []
        for p in self.pipelines:
            metadata = p.beamform.get_bifrost_status()
            freq = chan_to_freq(metadata['chan0'] + numpy.arange(metadata['nchan']))
            self.freqs.append(freq)
            
            cal_state0 = metadata['stats'][f"cal_gains{2*(self.beam-1)+0}"]
            cal_state1 = metadata['stats'][f"cal_gains{2*(self.beam-1)+1}"]
            if isinstance(cal_state0, str):
                cal_state0 = [1 if f.find('True') != -1 else 0 for f in cal_state0.split(',')]
            if isinstance(cal_state1, str):
                cal_state1 = [1 if f.find('True') != -1 else 0 for f in cal_state1.split(',')]
            cal_state = [s0 or s1 for s0,s1 in zip(cal_state0, cal_state1)]
            if sum(cal_state) >= NINPUT_CAL_FOR_GOOD:
                self._cal_set.append(True)
            else:
                self._cal_set.append(False)
                
        # Make a variable to keep track of a "gain"
        self._gain = 1.0
        
        # Initially set uniform antenna weighting for a natural beam shape
        self.set_beam_weighting(fnc=lambda x: 1.0)
        
    def __repr__(self):
        n = self.__class__.__module__+'.'+self.__class__.__name__
        a = [(attr,getattr(self, attr, None)) for attr in ('beam',)]
        return tw_fill(_build_repr(n,a), subsequent_indent='    ')
        
    @property
    def cal_set(self):
        """
        Boolean as to whether or not all pipelines have had a calibration set.
        """
        
        return all(self._cal_set)
        
    def set_beam_dest(self, addr=None, port=None, addr_base='10.41.0.97', port_base=20001):
        """
        Set the destination IP address and UDP port for the beam data.  Defaults
        to what is currently used by the "dr-beam-N" services on lwateng.
        """
        
        # If an address is not explicitly provided, find what is should be using
        # addr_base and the beam number.
        if addr is None:
            addr = ipaddress.IPv4Address(addr_base) + (self.beam - 1) // 2
            addr = str(addr)
        # If a port was not explicitly provided, find what is should be using
        # port_base and the beam number.
        if port is None:
            port = port_base + (self.beam - 1) % 2
            
        with _BEAM_DEST_LOCK:
            for p in self.pipelines:
                with AllowedPipelineFailure(p):
                    # Get the current settings for the pipeline
                    metadata = p.beamform_output.get_bifrost_status()
                    addrs = json.loads(metadata['stats']['dest_ip'].replace("'", '"'))
                    ports = json.loads(metadata['stats']['dest_port'])
                    while len(addrs) < 16:
                        addrs.extend(addrs)
                    addrs = addrs[:16]
                    while len(ports) < 16:
                        ports.extend(ports)
                    ports = ports[:16]
                    # Update this beam
                    addrs[self.beam-1] = addr
                    ports[self.beam-1] = port
                    # Send them out again
                    p.beamform_output.set_destination(addrs, ports)
                    
    def set_beam_vlbi_dest(self, addr='10.41.0.97', port=21001):
        """
        Set the destination IP address and UDP port for the VLBI version of the
        beam data.  Defaults to what is currently used by the "dr-tengine"
        service on lwateng.
        """
        
        # Validate that this is the correct beam
        if self.beam != 1:
            raise RuntimeError("The VLBI beam is controlled through beam 1")
            
        for p in self.pipelines:
            with AllowedPipelineFailure(p):
                p.beamform_vlbi_output.set_destination(addr, port)
                
    def _freq_range_to_pipeline(self, first_freq, last_freq):
        """
        Given the first and last values of a frequency range in Hz, return the
        pipeline index where that frequency can be found in the data.  Raises a
        ValueError if there does not appear to be a corresponding pipeline.
        """
        
        for i,freq in enumerate(self.freqs):
            if first_freq == freq[0] and last_freq == freq[-1]:
                return i
        raise ValueError(f"Cannot associate {first_freq/1e6:.3f} to {last_freq/1e6:.3f} MHz with any pipeline currently under control")
        
    def set_beam_calibration(self, caltable, verbose=True, flag_ants: List[int]=[]):
        """
        Given a a CASA measurement set containing a bandpass calibration, load
        the bandpass calibration into the appropriate pipeline(s).
        """
        
        # Validate
        assert(os.path.exists(caltable))
        assert(os.path.isdir(caltable))
        assert(os.path.exists(os.path.join(caltable, 'SPECTRAL_WINDOW')))
        assert(os.path.isdir(os.path.join(caltable, 'SPECTRAL_WINDOW')))
        
        # Load in the calibration data and normalize it
        tab = tables.table(caltable, ack=False)
        caldata = tab.getcol('CPARAM')[...]
        flgdata = tab.getcol('FLAG')[...]
        tab.close()
        
        # Load in the frequency information for the calibration
        tab = tables.table(os.path.join(caltable, 'SPECTRAL_WINDOW'), ack=False)
        calfreq = tab.getcol('CHAN_FREQ')[...]
        calfreq = calfreq.ravel()
        tab.close()
        
        logger.info(f"Loaded {caldata.shape[0]} by {caldata.shape[1]} by {caldata.shape[2]} complex gains covering {calfreq[0]/1e6:.3f} to {calfreq[-1]/1e6:.3f} MHz")
            
        # Validate the calibration data structure
        assert(caldata.shape[0] == NSTAND)
        assert(caldata.shape[1] == NCHAN_PIPELINE*NPIPELINE_SUBBAND)
        assert(caldata.shape[2] == NPOL)
        
        # Find the pipelines that should correspond to the specified subband
        # TODO: Use the freuqency information to figure this out for the user
        subband_pipelines = []
        subband_pipeline_index = []
        for i in range(NPIPELINE_SUBBAND):
            ## Get the frequency range for the pipeline in the subband
            subband_freq = calfreq[i*NCHAN_PIPELINE:(i+1)*NCHAN_PIPELINE]
            
            ## Try to map that frequency to a pipeline.  If it works, save the
            ## pipeline to subband_pipelines.
            try:
                j = self._freq_range_to_pipeline(subband_freq[0], subband_freq[-1])
                subband_pipelines.append(self.pipelines[j])
                subband_pipeline_index.append(j)
                logger.info(f"Found pipeline {j} covering {self.freqs[j][0]/1e6:.3f} to {self.freqs[j][-1]/1e6:.3f} MHz")
            except ValueError:
                pass
                
        # Issue a warning if we don't seem to have the right number of pipelines
        # for the subband
        if len(subband_pipelines) != NPIPELINE_SUBBAND:
            logger.warning(f"Found {len(subband_pipelines)} pipelines associated with these data instead of the expected {NPIPELINE_SUBBAND}")
            
            
        num_chan=len(subband_pipelines)*NCHAN_PIPELINE
        norm_factors=numpy.ones((num_chan,NPOL),dtype=float)
        flagged_ant=numpy.array(flag_ants)
       
       
        #### setting the normalisation for each channel and polarisation
        for i in range(num_chan):
            for j in range(NPOL):
                pos=numpy.where(flgdata[:,i,j])[0] 
                num_flagged_ant=len(numpy.union1d(pos,flagged_ant))  
                gain_antcount = (len(self.station.antennas)-num_flagged_ant) 
                if gain_antcount!=0:
                    norm_factors[i,j]=gain_antcount  ### if gain_antcount is 0, that is all antennas are flagged for a channel,pol pair, 
                                                    ### then normalisation is not needed as anyway that channel will be flagged in the data
            
        # Set the coefficients - this is slow
        async def push_gains(pp, ii, beam_id, input_id, g):
            with AllowedPipelineFailure(pp):
                pp.beamform.update_calibration_gains(beam_id, input_id, g)
            self._cal_set[ii] = True
        
          

        loop = asyncio.new_event_loop()
        to_execute = []
        for i,(p,ii) in enumerate(zip(subband_pipelines, subband_pipeline_index)):
            for j in range(NSTAND):
                for pol in range(NPOL):
                    cal = 1./caldata[j,i*NCHAN_PIPELINE:(i+1)*NCHAN_PIPELINE,pol].ravel()
                    cal = numpy.where(numpy.isfinite(cal), cal, 0)
                    flg = flgdata[j,i*NCHAN_PIPELINE:(i+1)*NCHAN_PIPELINE,pol].ravel()
                    cal *= (1-flg)/norm_factors[i*NCHAN_PIPELINE:(i+1)*NCHAN_PIPELINE,pol]
                    to_execute.append(push_gains(p, ii, 2*(self.beam-1)+pol, NPOL*j+pol, cal))
        loop.run_until_complete(asyncio.gather(*to_execute, loop=loop))
        loop.close()
    
    def set_beam_gain(self, gain, flag_ants: List[int]=[]):
        """
        Set the "gain" for beam 1 - this is a multiplicative scalar used during
        beamforming.
        flag_ants is a list of antenna (correlator) numbers to flag.

        .. note:: A change to the gain can only activated by an update to the
                  pointing direction.
        """
        
        assert(gain >= 0)
        
        #gain_antcount = (len(self.station.antennas)-len(flag_ants))**2
        self._gain = float(gain)#/gain_antcount
        
    def set_beam_weighting(self, fnc=lambda x: 1.0,
                           flag_ants: List[int]=[]):
        """
        Set the beamformer antenna weighting using the provided function.  The
        function should accept a single floating point input of an antenna's
        distance from the array center (in meters) and return a weight between
        0 and 1, inclusive.
        flag_ants is a list of antenna (correlator) numbers to flag.
        """
        
        fnc2 = lambda x: numpy.clip(fnc(numpy.sqrt(x[0]**2 + x[1]**2)), 0, 1)
        self._weighting = numpy.array([0. if corr_num in flag_ants else fnc2(ant.enz) for corr_num, ant in enumerate(self.station.antennas)])
        self._weighting = numpy.repeat(self._weighting, 2)   # TODO: evaluate different weigthing per pol
        
    def set_beam_delays(self, delays, pol=0, load_time=None, pipelines=None):
        """
        Set the beamformer delays to the specified values in ns for the given
        polarization.  ``pipelines`` defaults to every pipeline on this
        instance.  Pass a subset to command one subband.
        """
        
        # Validate
        assert(delays.size == NSTAND*NPOL)
        if pipelines is None:
            pipelines = self.pipelines
        
        # Make up some dummy amplitudes
        amps = numpy.zeros(NSTAND*NPOL, dtype=numpy.float32)
        amps[pol::NPOL] = self._gain
        amps *= self._weighting
        
        # Set the delays and amplitudes
        ptp = PipelineTaskPool(pipelines)
        ptp.beamform.update_delays(2*(self.beam-1)+pol, delays, amps, load_time=load_time, time_unit='time')

    def _pointing_delays(self, az, alt, degrees=True):
        """Return the delay vector for one topocentric azimuth and altitude."""

        if degrees:
            az *= numpy.pi/180.0
            alt *= numpy.pi/180.0
        assert(az >= 0 and az < 2*numpy.pi)
        assert(alt >= 0 and alt <= numpy.pi/2)

        zen = numpy.array([0, 0, 1])
        zen_delay = [numpy.dot(zen, ant.enz)/speedOfLight for ant in self.station.antennas]
        direction = numpy.array([numpy.cos(alt)*numpy.sin(az),
                                 numpy.cos(alt)*numpy.cos(az),
                                 numpy.sin(alt)])
        dir_delay = [numpy.dot(direction, ant.enz)/speedOfLight for ant in self.station.antennas]
        delays = numpy.array(dir_delay) - numpy.array(zen_delay)
        delays = numpy.repeat(delays, NPOL)
        delays = delays.max() - delays
        return delays

    def _pipelines_by_subband(self):
        """Group ``self.pipelines`` by :func:`subband_mhz`.

        Pipelines whose mean frequency is not one of the named subbands are
        stored under ``None``.
        """

        groups = {}
        for pipeline, freq in zip(self.pipelines, self.freqs):
            groups.setdefault(subband_mhz(freq), []).append(pipeline)
        return groups

    def _unmatched_pipeline_descriptions(self):
        """Describe pipelines that :func:`subband_mhz` cannot name.

        Returns a list like ``["lxdlwagpu03:0 41.20-43.50 MHz", ...]``.
        """

        out = []
        for pipeline, freq in zip(self.pipelines, self.freqs):
            if subband_mhz(freq) is not None:
                continue
            host = getattr(pipeline, "host", "?")
            pid = getattr(pipeline, "pipeline_id", "?")
            try:
                lo = float(numpy.min(freq)) / 1e6
                hi = float(numpy.max(freq)) / 1e6
                out.append("%s:%s %.2f-%.2f MHz" % (host, pid, lo, hi))
            except (TypeError, ValueError):
                out.append("%s:%s" % (host, pid))
        return out
        
    def set_beam_pointing(self, az, alt, degrees=True, load_time=None,
                          nominal=None, etcd_client=None, epoch_unix=None,
                          nominal_radec=None, tiptilt=None):
        """
        Given a topocentric pointing in azimuth and altitude (elevation), point
        the beam in that direction.  The `degrees` keyword determines if the
        coordinates are interpreted in degrees (True) or radians (False).
        After commanding delays, publishes to ``/mon/beamformer/{beam}/pointing``.
        ``nominal`` is an optional ``(az, el)`` for the frequency-independent
        direction before tip-tilt; when omitted it defaults to the commanded
        ``(az, alt)``.  ``etcd_client``, ``epoch_unix``, ``nominal_radec``, and
        ``tiptilt`` are forwarded to :func:`publish_commanded_pointing`.
        """
        
        # Issue a warning if it doesn't look like we've been calibrated
        if not self.cal_set:
            logger.warn("Calibration is not set, your results may be suspect")

        az_deg, el_deg = _pointing_to_deg(az, alt, degrees=degrees)
        if nominal is None:
            nom_az_deg, nom_el_deg = az_deg, el_deg
        else:
            nom_az_deg, nom_el_deg = _normalize_nominal(nominal, degrees=degrees)
        delays = self._pointing_delays(az, alt, degrees=degrees)
        for pol in range(NPOL):
            self.set_beam_delays(delays, pol, load_time=load_time)
        publish_commanded_pointing(
            self.beam, nom_az_deg, nom_el_deg, client=etcd_client,
            epoch_unix=epoch_unix, nominal_radec=nominal_radec, tiptilt=tiptilt)

    def set_beam_pointings(self, pointings, degrees=True, load_time=None,
                           nominal=None, etcd_client=None, epoch_unix=None,
                           nominal_radec=None, radec_by_frequency_mhz=None,
                           tiptilt=None):
        """Point each subband at its own azimuth and altitude.

        ``pointings`` maps a subband name in MHz, one of
        ``SUBBAND_FREQUENCIES_MHZ``, to an ``(az, alt)`` pair.  ``degrees``
        and ``load_time`` match :meth:`set_beam_pointing`.  The same
        ``load_time`` is sent to every subband.  Every pair is validated
        before any pipeline is commanded.  A name this instance does not host
        is skipped after a warning.  Pipelines whose subband is absent from
        ``pointings`` are left unchanged.

        ``nominal`` is the frequency-independent ``(az, el)`` before tip-tilt
        and is required to publish a complete monitor point.  Applied commanded
        directions are published under
        ``value["commanded_by_frequency_mhz"]``.  ``radec_by_frequency_mhz``
        optionally maps the same subband names to the corrected
        ``(ra_deg, dec_deg)``, published alongside each commanded az/el.
        ``epoch_unix``, ``nominal_radec``, and ``tiptilt`` are forwarded to
        :func:`publish_commanded_pointing`.
        """

        if not self.cal_set:
            logger.warn("Calibration is not set, your results may be suspect")
        if not isinstance(pointings, dict):
            raise ValueError("pointings must map frequency_mhz to (az, alt)")
        if nominal is None:
            raise ValueError("nominal (az, el) is required when publishing per-subband pointings")
        nom_az_deg, nom_el_deg = _normalize_nominal(nominal, degrees=degrees)

        delays_for = {}
        deg_for = {}
        for frequency_mhz, direction in pointings.items():
            if type(frequency_mhz) is not int or frequency_mhz not in SUBBAND_FREQUENCIES_MHZ:
                raise ValueError("frequency_mhz must be one of SUBBAND_FREQUENCIES_MHZ")
            if not isinstance(direction, (tuple, list)) or len(direction) != 2:
                raise ValueError("each pointing must be an (az, alt) pair")
            # Capture degrees before _pointing_delays, which may mutate array inputs.
            az_deg, el_deg = _pointing_to_deg(direction[0], direction[1], degrees=degrees)
            deg_for[frequency_mhz] = {"az_deg": az_deg, "el_deg": el_deg}
            radec = (radec_by_frequency_mhz or {}).get(frequency_mhz)
            if radec is not None:
                deg_for[frequency_mhz]["ra_deg"] = float(radec[0])
                deg_for[frequency_mhz]["dec_deg"] = float(radec[1])
            delays_for[frequency_mhz] = self._pointing_delays(direction[0], direction[1], degrees=degrees)

        groups = self._pipelines_by_subband()
        commanded = {}
        for frequency_mhz, delays in delays_for.items():
            pipelines = groups.get(frequency_mhz)
            if not pipelines:
                logger.warning(
                    "Beam %s: no pipelines for tip-tilt subband %d MHz"
                    % (self.beam, frequency_mhz))
                continue
            for pol in range(NPOL):
                self.set_beam_delays(delays, pol, load_time=load_time, pipelines=pipelines)
            commanded[frequency_mhz] = deg_for[frequency_mhz]

        if commanded:
            publish_commanded_pointing(
                self.beam,
                nom_az_deg,
                nom_el_deg,
                commanded_by_frequency_mhz=commanded,
                client=etcd_client,
                epoch_unix=epoch_unix,
                nominal_radec=nominal_radec,
                tiptilt=tiptilt,
            )
            
    def set_beam_target(self, target_or_ra, dec=None, load_time=None, verbose=True):
        """
        Given the name of an astronomical target, 'sun', or 'zenith', compute the
        current topocentric position of the body and point the beam at it.  If
        the 'dec' keyword is not None, the target is intepreted to be a RA.
        """
        
        # Force to string
        target_or_ra = str(target_or_ra)
        if dec is not None:
            dec = str(dec)
            
        # Figure out what to do with the name
        nominal_radec = None
        epoch_unix = load_time
        if target_or_ra.lower() in ('z', 'zen', 'zenith'):
            ## Zenith is easy
            az, alt = 0.0, 90.0
        else:
            ## Load in where we are
            obs = EarthLocation.from_geocentric(*self.station.ecef, unit=u.m)
            
            ## Resolve the name into coordinates
            if dec is not None:
                ra = Angle(target_or_ra, unit='hourangle')
                dec = Angle(dec, unit='deg')
                sc = SkyCoord(ra, dec, frame='fk5')
                logger.debug(f"Resolved '{target_or_ra}, {dec}' to RA {sc.ra}, Dec. {sc.dec}")
                    
            elif target_or_ra.lower() in solar_system_ephemeris.bodies:
                if target_or_ra.lower().startswith('earth'):
                    raise ValueError(f"Invalid target: '{target_or_ra}'")
                    
                sc = get_body(target_or_ra.lower(), Time.now(), location=obs)
                logger.debug(f"Resolved '{target_or_ra}' to {target_or_ra.lower()}")
            else:
                sc = SkyCoord.from_name(target_or_ra)
                logger.debug(f"Resolved '{target_or_ra}' to RA {sc.ra}, Dec. {sc.dec}")
                    
            ## Figure out where it is right now (or at least at the load time)
            if load_time is not None:
                compute_time = Time(load_time, format='unix', scale='utc')
            else:
                compute_time = Time.now()
                load_time = compute_time.utc.unix
            aa = sc.transform_to(AltAz(obstime=compute_time, location=obs))
            az = aa.az.deg
            alt = aa.alt.deg
            epoch_unix = compute_time.utc.unix
            nominal_radec = _fk5_radec_deg(sc)
            logger.info(f"Beam {self.beam}: currently at azimuth {aa.az}, altitude {aa.alt}")
                
        # Point the beam
        self.set_beam_pointing(az, alt, degrees=True, load_time=load_time,
                               epoch_unix=epoch_unix, nominal_radec=nominal_radec)


#: Seconds between computing a pointing update and when its delays load.
LOAD_LEAD_SEC = 2.0

#: Default seconds a subband keeps its last good tip-tilt correction after
#: its map stops being usable.
DEFAULT_TIPTILT_GRACE_SEC = 600.0

TIPTILT_APPLIED = "applied"
TIPTILT_HELD = "held"
TIPTILT_UNCORRECTED = "uncorrected"
TIPTILT_DISABLED = "disabled"
_STATE_RANK = {TIPTILT_APPLIED: 0, TIPTILT_HELD: 1, TIPTILT_UNCORRECTED: 2}


class _BeamLog(object):
    """Prefix every message with the beam and target.

    The module ``logger`` is looked up on every call so it can be replaced
    (e.g. in tests) after a track has started.
    """

    def __init__(self, prefix):
        self.prefix = prefix

    def debug(self, msg):
        logger.debug(self.prefix + msg)

    def info(self, msg):
        logger.info(self.prefix + msg)

    def warning(self, msg):
        logger.warning(self.prefix + msg)


def _fmt_freqs(freqs):
    return ",".join("%d" % f for f in sorted(freqs))


def _fmt_sec(seconds):
    return "?" if seconds is None else "%.0f s" % seconds


def _log_tiptilt_transitions(blog, state, results, grace):
    """Log each change between applied, held, and uncorrected once."""

    changes = {}
    for frequency_mhz, result in results.items():
        old = state.get(frequency_mhz)
        new = result["state"]
        state[frequency_mhz] = new
        if old is None or old == new:
            continue
        reason = None if new == TIPTILT_APPLIED else result["reason"]
        changes.setdefault((old, new, reason), []).append(frequency_mhz)

    for (old, new, reason), freqs in sorted(changes.items(), key=lambda item: min(item[1])):
        freq_text = _fmt_freqs(freqs)
        if new == TIPTILT_HELD:
            blog.warning(
                "tip-tilt %s -> HELD for %s MHz (%s; holding last good correction for up to %.0f s)"
                % (old.upper(), freq_text, reason, grace))
        elif new == TIPTILT_UNCORRECTED and old == TIPTILT_HELD:
            blog.warning(
                "tip-tilt HELD -> UNCORRECTED for %s MHz (%s; %.0f s grace exceeded, pointing uncorrected)"
                % (freq_text, reason, grace))
        elif new == TIPTILT_UNCORRECTED:
            blog.warning(
                "tip-tilt %s -> UNCORRECTED for %s MHz (%s; pointing uncorrected)"
                % (old.upper(), freq_text, reason))
        else:
            first = results[min(freqs)]
            blog.info(
                "tip-tilt %s -> APPLIED for %s MHz (map %s, map age %s)"
                % (old.upper(), freq_text, first["path"], _fmt_sec(first["map_age"])))


def _log_tiptilt_update(blog, results):
    """Log one pointing update: one line, grouping subbands that share a correction."""

    if not results:
        return

    def detail(result):
        text = result["state"]
        if result["map_age"] is not None:
            text += ", map age %s" % _fmt_sec(result["map_age"])
        return text

    distinct = set((r["path"], r["state"]) for r in results.values())
    if len(distinct) <= 1:
        # One map and one state: one direction + one correction.
        ordered = [results[f] for f in sorted(results)]
        chosen = next((r for r in ordered if r["path"] is not None), ordered[0])
        blog.info(
            "tip-tilt update: azimuth %s, altitude %s, dra %.3f arcsec, ddec %.3f arcsec (%s)"
            % (chosen["az"], chosen["alt"], chosen["dra"], chosen["ddec"], detail(chosen)))
        return
    bits = []
    for frequency_mhz in sorted(results):
        r = results[frequency_mhz]
        bits.append(
            "%d MHz az %s el %s dra %.3f ddec %.3f (%s)"
            % (frequency_mhz, r["az"], r["alt"], r["dra"], r["ddec"], detail(r)))
    blog.info("tip-tilt update: %s" % "; ".join(bits))


class BeamTracker(object):
    """
    Simple class to track a target using a fully calibrated BeamPointingControl
    instance.
    """
    
    def __init__(self, control_instance, update_interval=30):
        if not isinstance(control_instance, BeamPointingControl):
            raise ValueError("Expected control_instance to be of type BeamPointingControl")
        self.control_instance = control_instance
        self.update_interval = update_interval
        
    def __repr__(self):
        n = self.__class__.__module__+'.'+self.__class__.__name__
        a = [(attr,getattr(self, attr, None)) for attr in ('control_instance', 'update_interval')]
        return tw_fill(_build_repr(n,a), subsequent_indent='    ')
        
    def track(self, target_or_ra, dec=None, duration=0, start_time=None, verbose=True,
              tiptilt=False, tiptilt_grace_sec=DEFAULT_TIPTILT_GRACE_SEC):
        """
        Given a target name and a tracking duration in seconds, start tracking
        the source.  If the 'dec' keyword is not None, the target is intepreted
        to be a RA.  If the duration is less than or equal to zero the default
        of 12 hours is used.  ``tiptilt`` defaults to False and the track does
        not read a tip-tilt map.  When ``tiptilt`` is True, each subband this
        instance controls is pointed from its own published map.  A subband
        with no usable map is still pointed, at the uncorrected direction.

        ``tiptilt_grace_sec`` is how long a subband keeps its last good
        correction after its map stops being usable (expired, missing,
        unreadable, or target outside the map).  After that the subband is
        pointed uncorrected until a usable map appears.  Pass 0 to drop to the
        uncorrected direction immediately.

        Logging: every line starts with ``Beam N (target):``.  The tip-tilt
        state (ENABLED, DISABLED, or requested but NOT APPLIED, with maps,
        map age, and remaining validity) is logged once when the track starts,
        with a warning when a map will expire before the track ends.  Each
        pointing update logs the commanded direction and correction.  Changes
        between applied, held, and uncorrected are logged once each.  A
        summary is logged when the track ends.
        
        .. note:: The tracking can be canceled at any time with a control-C.
        """
        
        # Force to string
        target_or_ra = str(target_or_ra)
        if dec is not None:
            dec = str(dec)
        label = target_or_ra if dec is None else "%s %s" % (target_or_ra, dec)
        blog = _BeamLog("Beam %s (%s): " % (getattr(self.control_instance, 'beam', '?'), label))
            
        # Load in where we are
        obs = EarthLocation.from_geocentric(*self.control_instance.station.ecef, unit=u.m)
        
        # Resolve the name into coordinates
        if target_or_ra.lower() in solar_system_ephemeris.bodies:
            if target_or_ra.lower().startswith('earth'):
                raise ValueError(f"Invalid target: '{target_or_ra}'")
                
            sc = get_body(target_or_ra.lower(), Time.now(), location=obs)
            logger.debug(f"Resolved '{target_or_ra}' to {target_or_ra.lower()}")
        else:
            if dec is not None:
                ra = Angle(target_or_ra, unit='hourangle')
                dec = Angle(dec, unit='deg')
                sc = SkyCoord(ra, dec, frame='fk5')
                logger.debug(f"Resolved '{target_or_ra}, {dec}' to RA {sc.ra}, Dec. {sc.dec}")
            else:
                sc = SkyCoord.from_name(target_or_ra)
                logger.debug(f"Resolved '{target_or_ra}' to RA {sc.ra}, Dec. {sc.dec}")
        nominal_radec = _fk5_radec_deg(sc)
                    
        # Figure out the duration of the tracking
        if duration <= 0:
            duration = 86400.0/2
            
        # Set the pointing update time offset - this is half the update interval
        # so that we should end up with a nice scalloped pattern
        puto = TimeDelta(min([duration, self.update_interval])/2.0, format='sec')
        
        # Set the tracking stop time    
        if start_time is None:
            start_time = time.time()
        t_stop = start_time + duration

        grace = DEFAULT_TIPTILT_GRACE_SEC if tiptilt_grace_sec is None else max(0.0, float(tiptilt_grace_sec))
        state = {}       # frequency_mhz -> applied / held / uncorrected
        last_good = {}   # frequency_mhz -> last valid correction
        bad_since = {}   # frequency_mhz -> time its map first became unusable
        history = []     # (t_mark, worst tip-tilt state of that update)
        if not tiptilt:
            blog.info("tip-tilt DISABLED (not requested)")
        else:
            state = self._log_tiptilt_start(blog, duration, grace)
        
        try:
            # Go!
            t = time.time()
            while t < t_stop:
                ## Get a time marker so that we can account for how long the
                ## update takes
                t_mark = time.time()
                
                ## Point.  sc itself is left unchanged.  The default path does
                ## not read a tip-tilt map.  Nominal az/el is always the
                ## uncorrected target direction at the update epoch.
                epoch = Time.now()+puto
                epoch_unix = float(epoch.utc.unix)
                aa_nom = sc.transform_to(AltAz(obstime=epoch, location=obs))
                nominal = (float(aa_nom.az.deg), float(aa_nom.alt.deg))
                if not tiptilt:
                    blog.info(
                        f"moving to azimuth {aa_nom.az}, altitude {aa_nom.alt} (no tip-tilt)")
                    self.control_instance.set_beam_pointing(
                        nominal[0], nominal[1], degrees=True, load_time=t_mark+LOAD_LEAD_SEC,
                        nominal=nominal, epoch_unix=epoch_unix, nominal_radec=nominal_radec,
                        tiptilt={"status": TIPTILT_DISABLED})
                    history.append((t_mark, TIPTILT_DISABLED))
                else:
                    worst = self._tiptilt_update(
                        blog, sc, obs, epoch, aa_nom, nominal, nominal_radec, t_mark,
                        state, last_good, bad_since, grace)
                    history.append((t_mark, worst))
                
                ## Find how much time we used and when we should sleep until
                t_used = time.time() - t_mark
                if t_used > self.update_interval:
                    blog.warning(
                        "pointing update took %.1f s, longer than the %g s update interval"
                        % (t_used, self.update_interval))
                elif t_used > LOAD_LEAD_SEC:
                    blog.warning(
                        "pointing update took %.1f s, longer than the %g s lead before "
                        "delays load; this update loaded late" % (t_used, LOAD_LEAD_SEC))
                t_sleep_until = t + self.update_interval - t_used
                
                ## Sleep to wait it out in increments of 0.01 s so that a control-C
                ## doesn't take forever to register
                while t < t_sleep_until and t < t_stop:
                    time.sleep(0.01)
                    t = time.time()
                    
        except KeyboardInterrupt:
            # We gave up, end it now
            pass
        finally:
            self._log_track_end(blog, tiptilt, history, t_stop)

    def _log_tiptilt_start(self, blog, duration, grace):
        """Log the tip-tilt state at track start; return the initial state per subband."""

        ctrl = self.control_instance
        groups = ctrl._pipelines_by_subband()
        frequencies = sorted(freq for freq in groups if freq is not None)
        unmatched = ctrl._unmatched_pipeline_descriptions()
        if unmatched:
            blog.warning(
                "tip-tilt cannot be applied to %d of %d pipelines (%s) because their "
                "frequencies do not match a known subband; they will be pointed "
                "without correction" % (len(unmatched), len(ctrl.pipelines), "; ".join(unmatched)))
        if not frequencies:
            blog.info(
                "tip-tilt requested but NOT APPLIED: no pipelines on this beam match a "
                "known subband")
            return {}

        now = time.time()
        statuses = {freq: get_tiptilt_status(freq, now=now) for freq in frequencies}
        valid = dict((f, s) for f, s in statuses.items() if s.reason is None)
        invalid = dict((f, s) for f, s in statuses.items() if s.reason is not None)

        missing_text = None
        if invalid:
            by_reason = {}
            for freq, status in invalid.items():
                by_reason.setdefault(status.reason, []).append(freq)
            missing_text = "; ".join(
                "%s MHz (%s)" % (_fmt_freqs(freqs), reason)
                for reason, freqs in sorted(by_reason.items(), key=lambda item: min(item[1])))

        if not valid:
            blog.info(
                "tip-tilt requested but NOT APPLIED: no valid map for %s; pointing "
                "uncorrected until a map is published" % missing_text)
        else:
            by_path = {}
            for freq, status in valid.items():
                by_path.setdefault(status.path, []).append(status)
            parts = []
            for path in sorted(by_path, key=str):
                group = by_path[path]
                ages = [s.map_age_sec for s in group if s.map_age_sec is not None]
                left = [s.expires_in_sec for s in group if s.expires_in_sec is not None]
                parts.append("%s (%s MHz, map age %s, valid %s more)" % (
                    path, _fmt_freqs(s.frequency_mhz for s in group),
                    _fmt_sec(max(ages) if ages else None),
                    _fmt_sec(min(left) if left else None)))
            if missing_text:
                parts.append("no valid map for " + missing_text)
            blog.info(
                "tip-tilt ENABLED: %d subbands, update every %g s, last good correction "
                "held up to %g s; maps: %s"
                % (len(frequencies), self.update_interval, grace, "; ".join(parts)))

            soonest = None
            for status in valid.values():
                if status.expires_in_sec is None:
                    continue
                if soonest is None or status.expires_in_sec < soonest.expires_in_sec:
                    soonest = status
            if soonest is not None and soonest.expires_in_sec < duration:
                expiring = [f for f, s in valid.items()
                            if s.expires_in_sec is not None and s.expires_in_sec < duration]
                blog.warning(
                    "tip-tilt map for %s MHz expires in %.0f s but the track lasts %.0f s; "
                    "corrections will be held for up to %.0f s, then lapse unless a new map "
                    "is published"
                    % (_fmt_freqs(expiring), soonest.expires_in_sec, duration, grace))

        return dict((freq, TIPTILT_APPLIED if freq in valid else TIPTILT_UNCORRECTED)
                    for freq in frequencies)

    def _tiptilt_update(self, blog, sc, obs, epoch, aa_nom, nominal, nominal_radec, t_mark,
                        state, last_good, bad_since, grace):
        """Compute and command one tip-tilt pointing update; return its worst state."""

        ctrl = self.control_instance
        epoch_unix = float(epoch.utc.unix)
        groups = ctrl._pipelines_by_subband()
        now = time.time()
        results = {}
        for frequency_mhz in sorted(freq for freq in groups if freq is not None):
            sample = get_tiptilt_sample(sc, frequency_mhz, location=obs)
            if sample.reason is None:
                current = TIPTILT_APPLIED
                dra_as, ddec_as = sample.dra_arcsec, sample.ddec_arcsec
                path, map_obstime = sample.path, sample.map_obstime_unix
                last_good[frequency_mhz] = (dra_as, ddec_as, path, map_obstime)
                bad_since.pop(frequency_mhz, None)
            else:
                first_bad = bad_since.setdefault(frequency_mhz, now)
                held = last_good.get(frequency_mhz)
                if held is not None and now - first_bad < grace:
                    current = TIPTILT_HELD
                    dra_as, ddec_as, path, map_obstime = held
                else:
                    current = TIPTILT_UNCORRECTED
                    dra_as, ddec_as = 0.0, 0.0
                    path, map_obstime = sample.path, None
            results[frequency_mhz] = {
                "state": current,
                "reason": sample.reason,
                "dra": float(dra_as),
                "ddec": float(ddec_as),
                "path": path,
                "map_age": None if map_obstime is None else float(now - map_obstime),
            }

        _log_tiptilt_transitions(blog, state, results, grace)

        pointings = {}
        radec_by = {}
        for frequency_mhz, result in results.items():
            if result["dra"] == 0.0 and result["ddec"] == 0.0:
                aa = aa_nom
                radec = nominal_radec
            else:
                sc_pt = apply_fk5_offsets(sc, result["dra"], result["ddec"])
                aa = sc_pt.transform_to(AltAz(obstime=epoch, location=obs))
                radec = (float(sc_pt.ra.deg), float(sc_pt.dec.deg))
            result["az"], result["alt"] = aa.az, aa.alt
            pointings[frequency_mhz] = (float(aa.az.deg), float(aa.alt.deg))
            if radec is not None:
                radec_by[frequency_mhz] = radec

        if results:
            worst = max((r["state"] for r in results.values()), key=lambda s: _STATE_RANK[s])
        else:
            worst = TIPTILT_UNCORRECTED
        _log_tiptilt_update(blog, results)

        unmatched = groups.get(None)
        if not pointings:
            # Nothing can be matched to a map: point every pipeline uncorrected.
            ctrl.set_beam_pointing(
                nominal[0], nominal[1], degrees=True, load_time=t_mark+LOAD_LEAD_SEC,
                nominal=nominal, epoch_unix=epoch_unix, nominal_radec=nominal_radec,
                tiptilt={"status": TIPTILT_UNCORRECTED, "reason": "no named subbands"})
            return worst

        tiptilt_info = {
            "status": worst,
            "by_frequency_mhz": dict(
                (str(freq), {
                    "status": r["state"],
                    "reason": r["reason"],
                    "dra_arcsec": r["dra"],
                    "ddec_arcsec": r["ddec"],
                    "map_path": r["path"],
                    "map_age_sec": r["map_age"],
                })
                for freq, r in sorted(results.items())),
        }
        ctrl.set_beam_pointings(
            pointings, degrees=True, load_time=t_mark+LOAD_LEAD_SEC, nominal=nominal,
            epoch_unix=epoch_unix, nominal_radec=nominal_radec,
            radec_by_frequency_mhz=radec_by, tiptilt=tiptilt_info)
        if unmatched:
            blog.debug(
                "tip-tilt: %d pipelines without a known subband pointed uncorrected"
                % len(unmatched))
            delays = ctrl._pointing_delays(nominal[0], nominal[1], degrees=True)
            for pol in range(NPOL):
                ctrl.set_beam_delays(
                    delays, pol, load_time=t_mark+LOAD_LEAD_SEC, pipelines=unmatched)
        return worst

    def _log_track_end(self, blog, tiptilt, history, t_stop):
        """Log a one-line summary when a track ends."""

        if not tiptilt:
            blog.info("track ended (tip-tilt disabled)")
            return
        n = len(history)
        counts = dict((s, 0) for s in _STATE_RANK)
        not_full_sec = 0.0
        t_end = min(time.time(), t_stop)
        for i, (t0, worst) in enumerate(history):
            counts[worst] = counts.get(worst, 0) + 1
            t1 = history[i + 1][0] if i + 1 < n else t_end
            if worst != TIPTILT_APPLIED:
                not_full_sec += max(0.0, t1 - t0)
        blog.info(
            "tip-tilt track ended: applied %d/%d updates, held %d, uncorrected %d "
            "(%.0f s not fully corrected)"
            % (counts[TIPTILT_APPLIED], n, counts[TIPTILT_HELD],
               counts[TIPTILT_UNCORRECTED], not_full_sec))


def create_and_calibrate(beam, servers=None, nserver=8, npipeline_per_server=4,
                         cal_directory='/home/pipeline/caltables/latest/', force=False,
                         etcdhost=ETCD_HOST, flag_ants: List[int]=[]):
    """
    Wraper to create a new BeamPointingControl instance and load bandpass
    calibration data from a directory.
    cal_directory is where to look for tables to be applied.
    force will require (un)application of tables, even if the beam already has it set.
    """
    
    # Create the instance
    control_instance = BeamPointingControl(beam,
                                           servers=servers,
                                           nserver=nserver,
                                           npipeline_per_server=npipeline_per_server,
                                           station=ovro,
                                           etcdhost=etcdhost)

    # Find the calibration files
    if not control_instance.cal_set or force == True:
        if cal_directory == '/pathshouldnotexist':
            calfiles = []
        else:
            calfiles = glob.glob(os.path.join(cal_directory, '*.bcal'))
            if len(calfiles) == 0:
                logger.warn(f"No calibration data found in '{cal_directory}'")
            else:
                def _bcal_timestamp(path):
                    name = os.path.basename(path)
                    parts = name.split('_', 2)
                    if len(parts) >= 2:
                        return f"{parts[0]}_{parts[1]}"
                    return name

                latest_ts = max(_bcal_timestamp(f) for f in calfiles)
                calfiles = sorted(f for f in calfiles if _bcal_timestamp(f) == latest_ts)
                logger.info(f"Using {len(calfiles)} calibration table(s) from {latest_ts}")
        
        # Load the calibration data, if found
        for calfile in calfiles:
            control_instance.set_beam_calibration(calfile, beam, flag_ants= flag_ants)
            try:
                obsstate.add_calibrations(calfile, beam)
            except Exception as exc:
                logger.warn(f"Failed to set caltable in obsstate for {calfile}: {exc}")
    else:
        logger.info(f"Calibration already set for beam {beam}. To overload, use force=True")
       
    # Start up the data flow
    control_instance.set_beam_dest()
    if control_instance.beam == 1:
       control_instance.set_beam_vlbi_dest()
        
    # Done
    return control_instance
