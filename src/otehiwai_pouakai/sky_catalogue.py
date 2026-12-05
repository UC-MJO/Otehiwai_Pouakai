"""
Calibration-catalogue downloads for calibrimbore, made once per field and cached on disk.

calibrimbore's estimate_mag queries the catalogue (SkyMapper or PS1) once for the star magnitudes and again for every
0.2 deg patch of stars to fit the stellar-locus extinction. `region` downloads one cone that covers the frame plus the
extinction radius, so both come from one table, and caches it so repeat pointings of a field reuse it.
`slr_extinction` is calibrimbore's get_extinctions run on that table.
"""
import os

import numpy as np
import pandas as pd

CACHE_DIR = '~/.cache/pouakai_catalogue_cache/'


def angular_sep(ra1, dec1, ra2, dec2):
    """Angular separation in degrees (haversine)."""
    ra1, dec1, ra2, dec2 = map(np.deg2rad, (ra1, dec1, ra2, dec2))
    h = np.sin((dec2 - dec1) / 2)**2 + np.cos(dec1) * np.cos(dec2) * np.sin((ra2 - ra1) / 2)**2
    return np.rad2deg(2 * np.arcsin(np.sqrt(np.clip(h, 0, 1))))


def region(system, ra, dec, radius, cache_dir=CACHE_DIR, decimals=2):
    """
    Catalogue stars within `radius` deg of (ra, dec) from calibrimbore's region query for `system`
    ('skymapper' or 'ps1'). The centre is rounded to `decimals` and the radius rounded up, so repeat pointings of a
    field share one cached table; cache_dir=None always downloads.
    """
    ra, dec = round(float(ra), decimals), round(float(dec), decimals)
    radius = np.ceil(float(radius) * 10**decimals) / 10**decimals
    path = None
    if cache_dir is not None:
        cache_dir = os.path.expanduser(cache_dir)
        path = os.path.join(cache_dir, f'{system}_{ra:.{decimals}f}_{dec:+.{decimals}f}_{radius:.{decimals}f}.csv')
        if os.path.exists(path):
            return pd.read_csv(path)
    from calibrimbore import bill
    query = {'skymapper': bill.get_skymapper_region, 'ps1': bill.get_ps1_region}[system]
    cat = query(ra, dec, size=radius).reset_index(drop=True)
    if path is not None:
        os.makedirs(cache_dir, exist_ok=True)
        tmp = f'{path}.{os.getpid()}'
        cat.to_csv(tmp, index=False)
        os.replace(tmp, path)
    return cat


def slr_extinction(mags, cat, system, radius=0.2):
    """
    E(B-V) for each star in `mags` (dict or DataFrame with ra, dec) as calibrimbore's get_extinctions computes it,
    from the stars of `cat`: a stellar-locus fit (Tonry_reduce) to the catalogue stars within `radius` deg of the first
    star without a value, given to every star within `radius` of it, until all stars have one.
    """
    from calibrimbore.bill import Tonry_reduce
    ra = np.asarray(mags['ra'], dtype=float)
    dec = np.asarray(mags['dec'], dtype=float)
    cra, cdec = cat['ra'].values, cat['dec'].values
    ebv = np.full(len(ra), np.nan)
    while np.isnan(ebv).any():
        i = np.where(np.isnan(ebv))[0][0]
        near = angular_sep(cra, cdec, ra[i], dec[i]) < radius
        e, _ = Tonry_reduce(cat[near].reset_index(drop=True), system=system)
        ind = np.sqrt((ra - ra[i])**2 + (dec - dec[i])**2) < radius
        ind[i] = True
        ebv[ind] = e
    return ebv
