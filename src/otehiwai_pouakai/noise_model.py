"""Per-pixel uncertainty for reduced frames.

The reduction stage writes a 1-sigma uncertainty image alongside every
reduced frame as an image extension named ``ERR`` (the HST/JWST layout:
science array in the primary HDU, same units in ``ERR``). Every later
stage carries the extension through, so the calibrated product has an
error image that is consistent with its pixels.

The variance of a dark-subtracted, flat-fielded pixel is

    var(red) = [ max(S - D, 0)/g + RN^2 + var(D) ] / F^2  +  red^2 var(F) / F^2

in ADU^2, with S the raw science pixel, D and F the master dark and flat,
g the gain (e-/ADU) and RN the read noise (ADU). The first term is the
Poisson noise of the detected electrons, the second the read noise of the
science frame, the third the noise of the master dark (its per-pixel
standard deviation over the stacked frames divided by the number of
frames; read noise over sqrt(N) when the master carries no standard
deviation), and the last the noise of the master flat propagated through
the division. Dark-current shot noise is absorbed into the Poisson term
only through the signal above the master dark, which is negligible at the
operating temperature of the B&C camera.

Gain and read noise come from the frame header (``GAIN`` in e-/ADU and
``RDNOISE`` in e-) when present, otherwise from the measured values in
DETECTORS for the frame's readout mode.
"""

import logging

import numpy as np
import pandas as pd
from astropy.io import fits

from . import config
from .dark_masters import normalize_readout

logger = logging.getLogger(__name__)

# Measured from pairs of bias frames (read noise) and pairs of equally
# exposed flat frames (gain) in the Octans archive, 2019-08 to 2026-01,
# for the B&C FLI camera: 500KHz from 19 bias pairs over 6 nights and 72
# flat pairs over 5 nights, 2MHz from 102 bias pairs over 24 nights and
# 170 flat pairs over 17 nights. Values are medians; the spreads are
# robust standard deviations across pairs. Script:
# mjo_instrument_evaluation/octans/gain_readnoise.py.
DETECTORS = {
    '500KHZ': {'gain': 1.325, 'gain_err': 0.010, 'rn_adu': 6.31, 'rn_err': 0.04,
                'source': 'Octans bias/flat pairs 2019-2026, measured 2026-12-05'},
    '2MHZ': {'gain': 1.374, 'gain_err': 0.021, 'rn_adu': 8.69, 'rn_err': 0.32,
              'source': 'Octans bias/flat pairs 2019-2026, measured 2026-12-05'},
}


def detector_parameters(header, readout=None):
    """
    Gain (e-/ADU) and read noise (ADU) for a frame.

    Header keywords GAIN (e-/ADU) and RDNOISE (e-) take precedence. The
    readout mode, from `readout` or the READOUTM keyword, selects the
    measured values in DETECTORS otherwise. Returns (gain, rn_adu,
    source) or None when neither is available.
    """
    gain = header.get('GAIN')
    rdnoise = header.get('RDNOISE')
    if gain is not None and rdnoise is not None:
        try:
            gain = float(gain)
            rdnoise = float(rdnoise)
            if gain > 0 and rdnoise >= 0:
                return gain, rdnoise / gain, 'header GAIN/RDNOISE'
        except (TypeError, ValueError):
            pass

    if readout is None:
        readout = header.get('READOUTM')
    if readout is None:
        return None
    key = normalize_readout(readout).upper()
    entry = DETECTORS.get(key)
    if entry is None:
        return None
    return entry['gain'], entry['rn_adu'], entry['source']


def master_nimages(filename, catalogue):
    """Number of frames in a master from its catalogue row, or None."""
    try:
        masters = pd.read_csv(config.catalogue_file(catalogue))
        row = masters.loc[masters['filename'] == filename, 'nimages']
        return int(row.iloc[0]) if len(row) else None
    except Exception:
        return None


def master_uncertainty(filename, rn_adu=None, nimages=None):
    """
    Per-pixel 1-sigma uncertainty of a master frame.

    Masters built by this pipeline store the per-pixel standard deviation
    of the stacked frames in their second HDU and the number of frames as
    NCOMBINE; the uncertainty of the mean is std/sqrt(N). Without the
    standard deviation the read noise over sqrt(N) is used for a dark and
    zero for a flat (rn_adu None). Without N a single frame is assumed.
    """
    std = None
    try:
        with fits.open(filename, memmap=False) as hdul:
            n = hdul[0].header.get('NCOMBINE', nimages)
            if len(hdul) > 1 and hdul[1].data is not None:
                std = hdul[1].data.astype(np.float64)
    except Exception as e:
        logger.warning(f'{filename}: could not read master uncertainty ({e})')
        n = nimages
    try:
        n = max(int(n), 1)
    except (TypeError, ValueError):
        n = 1
    if std is not None:
        return std / np.sqrt(n)
    if rn_adu is None:
        return None
    return rn_adu / np.sqrt(n)


def reduction_error(sci, dark, flat, gain, rn_adu, dark_err=None, flat_err=None):
    """
    1-sigma uncertainty (ADU) of (sci - dark)/flat, see the module
    docstring. dark_err and flat_err are per-pixel uncertainties (arrays
    or scalars) of the masters; None omits that term.
    """
    signal = sci - dark
    var = np.maximum(signal, 0) / gain + rn_adu ** 2
    if dark_err is not None:
        var = var + np.square(dark_err)
    with np.errstate(divide='ignore', invalid='ignore'):
        var = var / np.square(flat)
        if flat_err is not None:
            reduced = signal / flat
            var = var + np.square(reduced) * np.square(flat_err) / np.square(flat)
        err = np.sqrt(var)
    err[~np.isfinite(err)] = np.nan
    return err


def error_hdu(err, bunit='adu'):
    """Image extension holding a 1-sigma uncertainty map, named ERR."""
    hdu = fits.ImageHDU(np.asarray(err, dtype=np.float32), name='ERR')
    hdu.header['BUNIT'] = (bunit, 'Same units as the primary image')
    hdu.header['ERRTYPE'] = ('1-sigma', 'Standard deviation per pixel')
    return hdu


def read_error(hdul):
    """The ERR extension of an open HDUList as float64, or None."""
    if 'ERR' in hdul and hdul['ERR'].data is not None:
        return hdul['ERR'].data.astype(np.float64)
    return None
