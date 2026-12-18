import os.path
import click
from mnc import settings, control
from mnc import myarx
from mnc.fengmon import get_ant_autocorr
from lwa_antpos import mapping
import matplotlib.pyplot as plt
import numpy as np
import warnings

warnings.filterwarnings('ignore', module='astropy._erfa')


@click.group('lwamnc')
def cli():
    pass


@cli.command()
@click.argument('antpol')
def arx_off(antpol):
    """ Turn off ARX front end for a specific ant-pol.
    """

    assert 'A' in antpol.upper() or 'B' in antpol.upper()
    address, channel = mapping.antpol_to_arx(antpol[:-1], antpol[-1])
    myarx.feeOff(address, channel)


@cli.command()
@click.argument('antpol')
def arx_on(antpol):
    """ Turn on ARX front end for a specific ant-pol.
    """

    assert 'A' in antpol.upper() or 'B' in antpol.upper()
    address, channel = mapping.antpol_to_arx(antpol[:-1], antpol[-1])
    myarx.feeOn(address, channel)


@cli.command()
@click.option('--filename', default=None)
@click.option('--time-of-day', 'time_of_day', default=None, type=click.Choice(['day', 'night']),
              help='Force day or night settings selection (default: auto by the sun). Cannot be combined with --filename.')
def load_settings(filename, time_of_day):
    """ Load ARX and F-engine settings
    """

    if filename is not None and time_of_day is not None:
        raise click.UsageError('--time-of-day cannot be combined with --filename.')
    settings.update(filename, time_of_day=time_of_day)


@cli.command()
@click.option('--full', is_flag=True, default=False, show_default=True)
@click.option('--force', is_flag=True, default=False, show_default=True)
@click.option('--xhosts', default=None, type=str, help="Comma-delimited string with xhost server names (e.g., 'lxdlwagpu01,lxdlwagpu02')")
def start_xengine(full, force, xhosts):
    """ Turn on x-engine with basic mnc-python interface
    """

    if xhosts is not None:
        xhosts = xhosts.split(',')

    con = control.Controller(xhosts=xhosts)
    con.configure_xengine(full=full, force=force)


def _resolve_fpg_file(fpg):
    """Return fpg_file for Controller.start_fengine.

    ``fpg`` may be None (do not upload a bitstream), ``'default'`` (the
    standard image), or a filesystem path to a ``.fpg`` file.
    """

    if fpg is None or fpg == 'default':
        return fpg
    if not os.path.exists(fpg):
        raise click.BadParameter(f'fpg file not found: {fpg}', param_hint='--fpg')
    return os.path.abspath(fpg)


@cli.command()
@click.option('--initialize/--no-initialize', default=True, show_default=True,
              help='Reset firmware blocks and relock timing. Sufficient for routine use.')
@click.option('--program', is_flag=True, default=False, show_default=True,
              help='Reboot FPGAs from the image in flash and train ADC links, then initialize.')
@click.option('--fpg', '--new-fpg', '--new_fpg', 'fpg', default=None, type=str,
              help="Upload a .fpg file (path, or 'default' for the standard image) before programming. "
                   "Skipped if flash already holds the same bitstream.")
@click.option('--force', is_flag=True, default=False, show_default=True,
              help='With --fpg, rewrite flash even if it already holds the same bitstream.')
@click.option('--settings', 'settings_file', default=None, type=str,
              help='Path to a settings file to load instead of the automatic selection.')
@click.option('--time-of-day', 'time_of_day', default=None, type=click.Choice(['day', 'night']),
              help='Force day or night settings selection (default: auto by the sun). Cannot be combined with --settings.')
def start_fengine(initialize, program, fpg, force, settings_file, time_of_day):
    """ Start f-engine with basic mnc-python interface.

    With no options, initializes the f-engines (lwa_f cold_start initialize=True).
    --program reboots from flash and trains ADC links. --fpg uploads a new
    bitstream first. --force is rarely needed.
    Settings are loaded after initialization/programming; --settings forces an
    explicit file, --time-of-day forces day/night selection (not combinable with
    --settings), and by default the settings appropriate for the current time of
    day are chosen automatically.
    """

    fpg_file = _resolve_fpg_file(fpg)
    if force and fpg_file is None:
        raise click.UsageError('--force requires --fpg.')

    if settings_file is not None:
        if not os.path.exists(settings_file):
            raise click.BadParameter(f'settings file not found: {settings_file}', param_hint='--settings')
        settings_file = os.path.abspath(settings_file)
        if time_of_day is not None:
            raise click.UsageError('--time-of-day cannot be combined with --settings.')

    con = control.Controller()
    con.start_fengine(initialize=initialize, program=program, fpg_file=fpg_file, force=force,
                      settings_file=settings_file, time_of_day=time_of_day)


@cli.command()
@click.option('--subsystem', default=None)
def print_gonogo(subsystem):
    """ Check all subsystems and print the go/no-go status for each one.
    This is meant to summarize observing state, but for more detail, check the System Health Dashboard.
    May optionally print status of a single subsystem (feng, xeng, dr).
    """

    from mnc import mcs, control
    from astropy import time

    t_stale = 10
    con = None

    if subsystem in ['feng', None]:
        from dateutil.parser import parse
        from dsautils import dsa_store
        ls = dsa_store.DsaStore()
        status_f =  []
        for snapnum in range(1, 12):
            status = ls.get_dict(f'/mon/snap/{snapnum:02}/status')
            t_age = time.Time.now().unix-time.Time(parse(status['timestamp'])).unix
            status_f.append((str(snapnum), (status['ok'] and t_age < t_stale)))
    else:
        status_f = None
    
    if subsystem in ['xeng', None]:
        con = control.Controller()
        status_x = []
        hostids = [f'{pp.host[-2:]}{pp.pipeline_id}' for pp in con.pipelines]
        for host in con.xhosts:
            for ii in range(con.npipeline):
                hostid = host[-2:] + str(ii)
                if hostid in hostids:
                    pp = con.pipelines[hostids.index(hostid)]
                    t_age = time.Time.now().unix-pp.capture.get_bifrost_status()['time']
                    rate = pp.capture.get_bifrost_status()['gbps']
                    status_x.append((hostid, (rate > 10 and t_age < t_stale)))
                else:
                    status_x.append((hostid, False))
    else:
        status_x = None

    if subsystem in ['dr', None]:
        if con is None:
            con = control.Controller()
        recorders = con.conf['dr']['recorders'].copy()
        if 'drvs' in recorders:
            recorders.remove('drvs')
            for num in con.drvnums[::2]:  # one per pair
                recorders.append('drvs'+str(num))

        if 'drvf' in recorders:
            recorders.remove('drvf')
            for num in con.drvnums[::2]:  # one per pair
                recorders.append('drvf'+str(num))
        status_dr = []
        for dr in recorders:
            summary = mcs.Client(dr).read_monitor_point('summary')
            t_age = time.Time.now().unix-summary.timestamp
            status_dr.append((dr.lstrip('dr'), (summary.value == 'normal' and t_age < t_stale)))
    else:
        status_dr = None

    return status_f, status_x, status_dr


@cli.command()
@click.option('--corrnum', default=None, type=int)
@click.option('--antnum', default=None, type=int)
@click.option('--ascii', default=False, is_flag=True, show_default=True)
def plot_autocorr(corrnum, antnum, ascii):
    """ Use f-engine to create summary of antenna and RFI issues
    corrnum ranges from 0-704.
    antnum ranges from 0-352.
    """

    import matplotlib
    if ascii:
        matplotlib.use('module://drawilleplot')
    else:
        matplotlib.use('Agg')

    if corrnum is not None and antnum is None:
        antname = mapping.correlator_to_antname(corrnum)
    elif corrnum is None and antnum is not None:
        antname = f"LWA-{antnum:03d}"

    speca, specb = get_ant_autocorr(corrnum=corrnum, antnum=antnum)
    spcloga = 10.*np.log10(speca)
    spclogb = 10.*np.log10(specb)

    f = plt.figure(figsize=(21, 12))
    if ascii:
        plt.subplot(211)
        plt.plot(np.linspace(0., 98.304, len(spcloga)), spcloga, label=f'{antname}A', linewidth=5)
        plt.legend(loc='upper right', prop={'size': 20})
        plt.subplot(212)
        plt.plot(np.linspace(0., 98.304, len(spclogb)), spclogb, label=f'{antname}B', linewidth=5)
        plt.legend(loc='upper right', prop={'size': 20})
    else:
        plt.plot(np.linspace(0., 98.304, len(spcloga)), spcloga, label=f'{antname}A', linewidth=2, rasterized=True)
        plt.plot(np.linspace(0., 98.304, len(spclogb)), spclogb, label=f'{antname}B', linewidth=2, rasterized=True)
        plt.legend(loc='upper right', prop={'size': 20})

    plt.xlabel('frequency [MHz]')
    plt.ylabel('power')
    plt.grid()
    plt.xlim([0, 98.304])

    plt.tight_layout()
    if ascii:
        plt.show()
    else:
        plt.savefig(f'{antname}.pdf')
    plt.close()
