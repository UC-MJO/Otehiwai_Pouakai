"""
Fringe correction.

Sky emission lines interfere inside the thin CCD and leave a fringe pattern that is fixed on the detector (set by
the device thickness) and whose amplitude follows the line emission, so it changes from frame to frame. In the Octans
i band it reaches +-2 % of the sky with periods of 30-80 px.

`build_template` makes the pattern from many reduced frames of different fields: each frame's background-subtracted
residual is divided by its sky level with sources masked, the frames are median combined (each rescaled to the
template amplitude), and the result is low-pass filtered in Fourier space. The fringes are smooth harmonic patterns,
so the filter keeps all of their power and removes the pixel noise of the median. `fit_fringe` scales the template
to one frame by weighted least squares on source-free pixels and subtracts it.
"""
import logging
import os

import numpy as np
from astropy.io import fits
from astropy.stats import sigma_clipped_stats
from scipy.ndimage import binary_dilation

from . import config

logger = logging.getLogger(__name__)


def template_path(band, fringe_dir=None):
    """Master fringe file for `band` in `fringe_dir` (default: the POUAKAI_MASTER_FRINGE_DIR setting)."""
    fringe_dir = config.master_fringe_dir() if fringe_dir is None else fringe_dir
    return os.path.join(fringe_dir, f'master_fringe_{band}.fits')


def read_template(path):
    """Template and its 1-sigma error (fractions of the sky), or (None, None) if the file does not exist."""
    if not os.path.exists(path):
        return None, None
    with fits.open(path, memmap=False) as hdul:
        tmpl = hdul[0].data.astype(np.float64)
        err = hdul['ERR'].data.astype(np.float64) if 'ERR' in hdul else None
    return tmpl, err


def lowpass(image, min_period, taper=1.25):
    """
    Low-pass filter `image` keeping Fourier modes with period > `min_period` px, cosine tapered to zero at
    min_period / taper. NaN pixels are ignored (the filtered image is divided by the filtered weight); pixels with
    filtered weight < 0.5 are NaN. Also returns the noise reduction factor for white noise, sqrt(mean(w^2)).
    """
    valid = np.isfinite(image)
    filled = np.where(valid, image, 0.0)
    ny, nx = image.shape
    k = np.hypot(np.fft.fftfreq(ny)[:, None], np.fft.rfftfreq(nx)[None, :])
    k1, k2 = 1.0 / min_period, taper / min_period
    w = np.clip((k2 - k) / (k2 - k1), 0, 1)
    w = 0.5 - 0.5 * np.cos(np.pi * w)
    num = np.fft.irfft2(np.fft.rfft2(filled) * w, s=image.shape)
    den = np.fft.irfft2(np.fft.rfft2(valid.astype(float)) * w, s=image.shape)
    out = np.full(image.shape, np.nan)
    good = den > 0.5
    out[good] = num[good] / den[good]
    # full-plane mean of w^2 (rfft holds half the plane; the doubled columns carry twice the weight)
    w2 = np.sum(w[:, 1:] ** 2) * 2 + np.sum(w[:, 0] ** 2)
    if nx % 2 == 0:
        w2 -= np.sum(w[:, -1] ** 2)
    return out, np.sqrt(w2 / (ny * nx))


def source_mask(data, error, nsig=2.0, npixels=5, dilate=6, edge=2):
    """Pixels of detected sources (segmentation at `nsig` per-pixel S/N, dilated by `dilate` px) and the edges."""
    from photutils.segmentation import detect_sources
    with np.errstate(divide='ignore', invalid='ignore'):
        snr = data / error
    snr[~np.isfinite(snr)] = 0
    seg = detect_sources(snr, nsig, npixels=npixels)
    mask = np.zeros(data.shape, bool) if seg is None else binary_dilation(seg.data > 0, iterations=dilate)
    mask[:edge] = mask[-edge:] = True
    mask[:, :edge] = mask[:, -edge:] = True
    return mask


def frame_residual(data, sky, mask, clip=5.0):
    """
    Background-subtracted frame divided by its sky level, masked pixels and > `clip` sigma outliers set to NaN.
    None if no finite pixel is left.
    """
    r = data / sky
    bad = mask | ~np.isfinite(r)
    if np.all(bad):
        return None
    _, med, std = sigma_clipped_stats(r[~bad], sigma=3)
    r = r - med
    bad |= np.abs(r) > clip * std
    r[bad] = np.nan
    return r.astype(np.float32)


def fit_fringe(data, error, template, mask, template_err=None, clip=5.0, n_iter=3, min_pixels=1000):
    """
    Scale `template` to a background-subtracted frame: data ~ A * template on unmasked finite pixels, weighted by
    1/error^2 with `clip` sigma rejection. Returns the corrected data, its error (template error scaled by A added
    in quadrature), A (ADU per unit template) and its error. With fewer than `min_pixels` usable pixels the frame is
    returned unchanged with A = NaN.
    """
    use = ~mask & np.isfinite(template) & np.isfinite(data) & np.isfinite(error) & (error > 0)
    if np.sum(use) < min_pixels:
        return data, error, np.nan, np.nan
    d, t, w = data[use], template[use], 1.0 / error[use] ** 2
    keep = np.ones(d.size, bool)
    for _ in range(n_iter):
        den = np.sum(w[keep] * t[keep] ** 2)
        if np.sum(keep) < min_pixels or not den > 0:
            return data, error, np.nan, np.nan
        amp = np.sum(w[keep] * d[keep] * t[keep]) / den
        keep = np.abs(d - amp * t) < clip * error[use]
    amp_err = 1.0 / np.sqrt(np.sum(w[keep] * t[keep] ** 2))
    model = np.where(np.isfinite(template), amp * template, 0.0)
    out_err = error
    if template_err is not None:
        out_err = np.sqrt(error ** 2 + np.where(np.isfinite(template_err), amp * template_err, 0.0) ** 2)
    return data - model, out_err, amp, amp_err


def build_template(paths, out_path, min_period=12.0, n_iter=2, mask_nsig=2.0, mask_dilate=6, clip=5.0,
                   min_frames=5):
    """
    Fringe template from reduced, background-subtracted frames (Pouakai red files with an ERR extension and REDSKY).
    Each frame's residual is data / REDSKY with sources masked; the residuals are median combined, every frame is
    then rescaled by its fitted amplitude relative to the median and the median repeated `n_iter` times. The median
    is low-pass filtered at `min_period` px. Writes the template (fraction of the sky) with an ERR extension
    (1.2533 x MAD-based scatter / sqrt(N), scaled by the filter's white-noise reduction) and returns it.
    """
    res, names = [], []
    for p in paths:
        with fits.open(p, memmap=False) as hdul:
            data = hdul[0].data.astype(np.float64)
            err = hdul['ERR'].data.astype(np.float64)
            sky = float(hdul[0].header['REDSKY'])
        if not np.isfinite(sky) or sky <= 0:
            logger.warning(f'{p}: no positive REDSKY, skipped')
            continue
        mask = source_mask(data, err, nsig=mask_nsig, dilate=mask_dilate)
        r = frame_residual(data, sky, mask, clip=clip)
        if r is None:
            logger.warning(f'{p}: no finite sky pixels, skipped')
            continue
        res.append(r)
        names.append(os.path.basename(p))
    if len(res) < min_frames:
        raise ValueError(f'{len(res)} usable frames, need at least {min_frames}')
    cube = np.array(res)
    del res
    amps = np.ones(len(cube))
    tmpl = np.nanmedian(cube, axis=0)
    for _ in range(n_iter):
        ok = np.isfinite(tmpl)
        for i in range(len(cube)):
            m = ok & np.isfinite(cube[i])
            amps[i] = np.sum(cube[i][m] * tmpl[m]) / np.sum(tmpl[m] ** 2) if np.any(m) else np.nan
        amps /= np.nanmedian(amps)
        amps[~np.isfinite(amps)] = 1.0
        tmpl = np.nanmedian(cube / amps[:, None, None].astype(np.float32), axis=0)
    scaled = cube / amps[:, None, None].astype(np.float32)
    n = np.sum(np.isfinite(scaled), axis=0)
    mad = np.nanmedian(np.abs(scaled - tmpl), axis=0) * 1.4826
    del scaled, cube
    raw_err = 1.2533 * mad / np.sqrt(np.maximum(n, 1))
    smooth, noise_factor = lowpass(tmpl, min_period)
    err_s, _ = lowpass(raw_err, min_period)
    err_s = err_s * noise_factor
    hdr = fits.Header()
    hdr['NFRAMES'] = (len(names), 'Frames combined')
    hdr['MINPER'] = (min_period, 'Low-pass filter: shortest period kept (px)')
    hdr['NOISEFAC'] = (noise_factor, 'White-noise reduction of the filter')
    hdr['UNITS'] = ('sky', 'Fraction of the sky level')
    for i, (nm, a) in enumerate(zip(names, amps)):
        hdr[f'FR{i:04d}'] = (nm[:60], f'amp {a:.3f}')
    hdul = fits.HDUList([fits.PrimaryHDU(smooth.astype(np.float32), header=hdr),
                         fits.ImageHDU(err_s.astype(np.float32), name='ERR')])
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    tmp = out_path + '.part'
    hdul.writeto(tmp, overwrite=True)
    os.replace(tmp, out_path)
    logger.info(f'fringe template {out_path}: {len(names)} frames, amplitudes {np.min(amps):.2f}-{np.max(amps):.2f}')
    return smooth, err_s, amps, names
