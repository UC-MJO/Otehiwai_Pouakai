"""
Photometric calibration for astronomical images.

This module takes a science frame (image + WCS) and works out how to convert
raw, instrumental star brightnesses into real, catalog-calibrated magnitudes.
It does this by:

1. Detecting point sources in the frame (DAOFind).
2. Cross-matching them against Gaia and a photometric reference catalog,
   and estimating how much each star's measured flux is contaminated by
   its neighbours (rather than just throwing out anything with a close
   neighbour).
3. Building an effective PSF (ePSF) model from clean, isolated stars and
   using it to measure precise instrumental fluxes for every star,
   including ones in crowded groups.
4. Predicting each matched star's catalog magnitude with `calibrimbore`
   (`sauron`), which already applies its own colour term and extinction
   correction internally.
5. Fitting a zeropoint (instrumental mag -> catalog mag offset) from those
   matches, using an inverse-variance-weighted, iteratively sigma-clipped
   estimator so faint/noisy stars don't get the same say as bright,
   well-measured ones.
6. Optionally fitting a smooth, position-dependent zeropoint surface across
   the frame and rescaling the image onto a uniform photometric zeropoint
   (ZP=25), while still keeping the per-position zeropoint information
   available for later use (`get_local_zeropoint` / `load_zeropoint_surface`
   + `interpolate_zeropoint_surface`).

The main entry point is the `cal_photom` class -- construct it with an
image (via `file=` or `data=`/`wcs=`/`header=`) and it runs the full
detect -> match -> PSF-fit -> calibrate pipeline. See its docstring for
the available options (aperture-correction, crowding
controls, whether to rescale the saved image, etc.).

Note on narrowband filters: calibrimbore only has synthetic-photometry
models for broadband filters (decam/skymapper/lsst/ps1-family). Narrowband
emission-line filters (Halpha, OIII, SII, etc.) cannot be calibrated this
way, since their flux doesn't vary smoothly with stellar colour the way
broadband flux does -- see `NarrowbandFilterError` below.
"""

import numpy as np
import matplotlib.pyplot as plt

from . import config

from astropy import units as u
from astropy.io import fits
from astropy.stats import sigma_clip, mad_std, sigma_clipped_stats
from astropy.coordinates import SkyCoord
from astropy.visualization import SqrtStretch, simple_norm, ImageNormalize
from astropy.wcs import WCS
from astropy.nddata import Cutout2D
from astropy.time import Time
from astropy.table import QTable

import astroscrappy

from photutils.detection import DAOStarFinder
from photutils.aperture import (SkyCircularAperture, CircularAperture,
                                 CircularAnnulus, aperture_photometry, ApertureStats)

from scipy.ndimage import convolve, gaussian_filter, map_coordinates
from scipy.spatial import cKDTree
from scipy.interpolate import griddata
from scipy.optimize import minimize

from .gaia_query import get_gaia_region, gaia_cone
from . import sky_catalogue, analytic_psf
from .psf_photometry import (build_epsf, build_epsf_adaptive, photometry, do_aperture_photometry,
                             compute_aperture_correction,
                             mag_error, local_flux_contamination, PSFGroupingError)
from .noise_model import read_error
from .spatial_epsf import build_gridded_epsf
from .frame_quality import sep_extract_sources, assess_frame_quality, mask_crowded_regions
from .provenance import build_provenance_dict

from copy import deepcopy
import warnings
import os
import logging

logger = logging.getLogger(__name__)

warnings.filterwarnings("ignore", category=UserWarning, module="sklearn")
warnings.filterwarnings('ignore')

# Recognised filter -> calibrimbore band-name mapping. Add an entry here to
# support calibrating a new filter. Anything not listed (or listed in
# _NARROWBAND_FILTERS below) raises a FilterMappingError from `_get_filter`
# instead of calibrating against the wrong band.
_FILTER_MAP = {
    'V': 'bessell_V',
    'I': 'bessell_I',
    'Blue': 'bessell_B',
    'Red': 'bessell_R',
    'g': 'sloan_g',
    'r': 'sloan_r',
    'i': 'sloan_i',
    'z': 'sloan_z',
}

# Narrowband emission-line filters this pipeline's FITS headers can carry.
# These are intentionally NOT in _FILTER_MAP: calibrimbore only ships
# synthetic photometry for broadband filters (decam/skymapper/lsst/ps1
# families), and narrowband flux is driven by emission-line strength
# rather than varying smoothly with broadband stellar colour, so
# calibrimbore's approach doesn't apply here. If you need photometric
# calibration for narrowband imaging, use a dedicated narrowband
# standard-star calibration method instead -- this pipeline will raise
# NarrowbandFilterError rather than attempt it.
_NARROWBAND_FILTERS = {'Halpha', 'OIII', 'SII', 'Methane', 'NII', 'SIII', 'Hbeta'}


class FilterMappingError(ValueError):
    """Raised when a FITS FILTER header value has no known calibration mapping."""


class NarrowbandFilterError(FilterMappingError):
    """
    Raised specifically for narrowband emission-line filters (Halpha,
    OIII, SII, etc.), which cannot be calibrated by this pipeline's
    broadband, colour-based method. Subclasses FilterMappingError, so
    existing `except FilterMappingError` handlers still catch it, while
    callers that want to treat "narrowband, not supported" differently
    from "unrecognised filter string" can catch this type specifically.
    """
    pass


def interpolate_zeropoint_surface(zp_surface, x, y, order=1):
    """
    Interpolate a fitted zeropoint surface at pixel position(s) (x, y).

    Standalone -- works on a plain 2D array, independent of any live
    `cal_photom` object. This is exactly the function you need to
    recover a position-dependent zeropoint from a SAVED surface (see
    `load_zeropoint_surface`) after the pipeline run that produced it
    has finished and the `cal_photom` instance no longer exists --
    e.g. for a calibrated frame you're revisiting later.

    Parameters
    ----------
    zp_surface : 2D ndarray
        A zeropoint surface as produced by `cal_photom.Fit_surface` /
        `ZP_correction` (same shape as the science frame it was fit to).
    x, y : float or array_like
        Pixel position(s) to interpolate at. Fractional (sub-pixel)
        values are fine -- that's the point of interpolating rather than
        indexing.
    order : int
        Spline order for `scipy.ndimage.map_coordinates` -- 1 (default)
        is bilinear, smooth and robust; use 0 for nearest-neighbour, or
        higher for a smoother (but potentially ringing, near sharp
        surface features) interpolation.

    Returns
    -------
    float or ndarray -- matches the shape of the input x/y.
    """
    x = np.atleast_1d(np.asarray(x, dtype=float))
    y = np.atleast_1d(np.asarray(y, dtype=float))
    # map_coordinates indexes as (row, col) = (y, x), and clips to the
    # nearest valid pixel at the edges rather than extrapolating wildly.
    coords = np.vstack([y, x])
    values = map_coordinates(zp_surface, coords, order=order, mode='nearest')
    return float(values[0]) if values.size == 1 else values


def load_zeropoint_surface(path):
    """
    Load a zeropoint surface saved by core_reduction.calibrating_internal
    (one `.npy` file per calibrated frame, under `<save_location>/zp/`).
    Pass the result straight to `interpolate_zeropoint_surface`.
    """
    return np.load(path)


class cal_photom():
    def __init__(self, file=None, data=None, wcs=None, mask=None,
                 header=None, ax=None, threshold=10.0, run=True,
                 cal_model='ckmodel', rescale=True,
                 plot=True, floor=None, radius_override=None, use_catalogue=True,
                 band_override=None,
                 isolation_radius_px=21.0, match_tol_px=2.5,
                 max_contamination_frac=0.05,
                 max_calibration_stars=150,
                 group_min_separation_px=None,
                 group_min_separation_fwhm_factor=2.0,
                 max_group_size=25,
                 use_grouping=True,
                 epsf_sampling_candidates=(3, 2),
                 assess_spatial_variation=True,
                 pixel_scale_arcsec=0.72, error=None,
                 epsf_size=11, psf_fit_shape=11, psf_localbkg_radii=(9, 13),
                 spatial_psf_grid=None, spatial_psf_min_stars=15, deblend=True,
                 cosmic_noise_from_error=True, aperture_radius_fwhm=np.sqrt(2),
                 linearity_limit=None, psf_iterative=False, catalogue_cache=True,
                 epsf_min_snr=None, epsf_min_stars=10, psf_model='gausspoly',
                 psf_widths=(0.5, 1.0, 2.0, 4.0), psf_degrees=(4, 4, 2, 0), psf_spatial_order=1,
                 psf_build_radius_fwhm=2.0, psf_fit_radius_fwhm=1.5, psf_fit_background=False,
                 psf_position_prior=True, psf_local_bkg_fwhm=None, psf_weights='error', psf_bkg_box_fwhm=8,
                 zp_intrinsic_scatter=True, gaia_release='dr4', refine_wcs=True, wcs_sip_degree=3,
                 catalogue_cache_dir=sky_catalogue.CACHE_DIR):
        '''
        Parameters
        ----------
        epsf_size : int
            Side (pixels) of the star cutouts the ePSF is built from, and
            so of the ePSF footprint that defines the fitted flux.
        psf_fit_shape : int
            Side (pixels, odd) of the box of pixels used in each PSF fit.
        psf_localbkg_radii : (float, float) or None
            Annulus (pixels) for the per-star local background in the PSF
            fit; None uses the background-subtracted image as it is.
        psf_model : str
            'gausspoly' (default): analytic_psf.GaussPolyPSF, Gaussians of widths `psf_widths` x
            sigma times 2-D polynomials of degrees `psf_degrees` (the
            HOTPANTS kernel basis), coefficients varying as a polynomial of
            order `psf_spatial_order` over the detector, built from the
            stars `epsf_min_snr` selects within `psf_build_radius_fwhm`
            FWHM and fitted to each star (x, y, flux) within
            `psf_fit_radius_fwhm` FWHM, weighted by the error image.
            `psf_fit_background` (False none, True a constant, an int a
            polynomial surface of that order) fits a background over each
            star's disk simultaneously with the PSF, in the model build
            and in every star fit. The
            ePSF options (epsf_size, psf_fit_shape, psf_localbkg_radii,
            spatial_psf_grid, psf_iterative) apply to 'epsf' only. 'epsf':
            photutils ePSF on a pixel grid; on Octans frames its flux scale
            varies by 11 % between frames and its per-star scatter is
            1.3-1.6x that of 'gausspoly' with psf_spatial_order=1.
        psf_local_bkg_fwhm : (float, float) or None
            'gausspoly' only: annulus (inner, outer radius in FWHM) whose
            sigma-clipped median is subtracted from each star as a fixed
            local background before the fit, as the aperture photometry
            does (4, 6 FWHM there). None relies on the image's global
            background subtraction.
        psf_bkg_box_fwhm : float or None
            'gausspoly' only: subtract a residual background surface on
            boxes of this many FWHM (sources masked, see
            _background_surface) before building the model and fitting.
            Default 8 (about 38 px on Octans). None uses the image as
            reduced (100 px boxes), which leaves local sky errors: on
            J0623 the faint-star scatter is up to 1.2x larger. Fitting
            the background simultaneously (psf_fit_background) is noisier
            than this surface for all stars.
        psf_weights : str
            'gausspoly' only: 'error' (default) weights the fit by the
            ERR image; 'model' by the annulus sky variance plus the
            expected source variance (model flux / GAIN), so the weights
            do not follow the noise in the data. 'model' needs
            psf_local_bkg_fwhm and GAIN in the header.
        zp_intrinsic_scatter : bool
            True (default) weights the per-star zero points by
            1/(err^2 + s^2) with the intrinsic scatter s fitted so the
            reduced chi-square is 1 (written as ZP_SINT); without it the
            brightest stars set the zero point and their catalogue errors
            move it from frame to frame (0.008-0.02 mag on Octans frames
            against 0.001 with it). See _weighted_clipped_zeropoint.
        refine_wcs : bool
            True (default) refits the frame's TAN-SIP WCS (SIP degree
            `wcs_sip_degree`) to the detected stars matched to Gaia, with
            4-sigma clipping, before calibration matching; the refined WCS
            is used for everything after and written to the calibrated
            file (WCSREF, WCSRMS). The solve-field SIP fit leaves cubic
            residuals above 1 px on Octans frames.
        wcs_sip_degree : int
            See `refine_wcs`.
        gaia_release : str
            Gaia data release for the source catalogue ('dr4'); positions
            are moved from each source's ref_epoch to the frame time.
        psf_position_prior : bool
            'gausspoly' only. True (default) fits each star's position with
            a Gaussian prior about its Gaia position through the frame WCS,
            of width the frame's WCS uncertainty (the robust scatter of the
            bright model stars about their Gaia positions), so faint stars
            cannot move onto noise peaks. False fits positions freely.
        epsf_min_snr : float or None
            Only matched stars with at least this aperture S/N build the
            ePSF (all are still fitted); if fewer than `epsf_min_stars`
            pass, the brightest `epsf_min_stars` are used. None builds it
            from every matched star (S/N > 10).
        epsf_min_stars : int
            See `epsf_min_snr`.
        catalogue_cache : bool
            True (default) takes the catalogue magnitudes and the stellar-locus
            extinction from one catalogue cone per field, cached in
            `catalogue_cache_dir` (sky_catalogue). False uses calibrimbore's
            own queries (one per 0.2 deg patch for the extinction).
        catalogue_cache_dir : str or None
            Cache directory for those cones; None downloads every time.
        psf_iterative : bool
            False (default) fits the PSF once at each detected source. True
            re-detects with DAOStarFinder and fits new residual-image
            detections for up to 30 passes (photutils IterativePSFPhotometry).
        spatial_psf_grid : (int, int) or None
            (nx, ny) grid of ePSFs combined into a GriddedPSFModel, so the
            PSF fitted to each star follows its position; None fits one
            ePSF for the whole frame.
        spatial_psf_min_stars : int
            Calibration stars a grid node needs for its own ePSF; nodes
            with fewer use the frame's global ePSF.
        linearity_limit : float or None
            Highest trustworthy pixel value (ADU above bias and dark, i.e.
            the reduced image plus the subtracted sky REDSKY). A star with
            any pixel at or above it within 5 px of its centre is treated
            as saturated and not used. None keeps the older test: a star is
            saturated when 10 % of its 11 x 11 box exceeds 45000 ADU.
        aperture_radius_fwhm : float
            Radius of the photometric aperture (flux_ap, mag_ap) in units of
            the frame's measured FWHM.
        cosmic_noise_from_error : bool
            Give astroscrappy the frame's variance (ERR^2) and gain for its
            noise model when the ERR map exists; False uses astroscrappy's
            defaults (gain 1, read noise 6.5 e-, noise from the data).
        deblend : bool
            Subtract the modelled flux of neighbours (local_flux_contamination
            on this frame's measured fluxes) from each star before
            computing magnitudes.
        error : 2D ndarray or None
            1-sigma uncertainty per pixel matching `data`. Read from the
            ERR extension when `file` is given. Weights the PSF fits,
            sets the aperture flux errors, follows the ZP=25 recast and
            is written as the ERR extension of the calibrated frame.
        rescale : bool
            If True (default), fit a smooth zeropoint surface and
            rescale `self.data` onto a uniform photometric scale of
            ZP=25 everywhere (`ZP_correction` + `Recast_image_scale`) --
            this is what actually gets written to the saved calibrated
            FITS file. The fitted surface itself is also saved
            separately (see core_reduction.calibrating_internal's
            `zp/` output) and can be interpolated at any position via
            `get_local_zeropoint` / `interpolate_zeropoint_surface`, so
            the per-position information isn't lost even though the
            saved image itself is flattened to one scale. Set False to
            skip the recast and keep `self.data` at its native
            instrumental scale (the zeropoint surface diagnostics below
            still run, just without being applied to the image).
        isolation_radius_px : float
            Max search radius (px) for the flux-contamination estimate
            (see `matching_sources`) -- NOT a hard exclusion radius
            anymore. Stars farther apart than this are never considered
            as mutual contaminants at all, since a Gaussian PSF's
            contribution is already negligible well before typical
            values of this parameter.
        max_contamination_frac : float
            A Gaia-matched star is usable for calibration if the
            estimated fraction of its own flux contaminated by nearby
            neighbours (see `matching_sources`) is below this. Relaxed
            automatically, up to a ceiling, if too few stars survive.
        max_calibration_stars : int or None
            Cap on how many usable stars are actually fed into ePSF
            building / IterativePSFPhotometry (see `matching_sources`).
            A well-chosen ~100-200 bright, clean stars gives a
            statistically excellent zeropoint -- feeding in every last
            usable star (which can be several hundred in a rich field)
            gains little additional precision but risks a much larger,
            harder-to-fit simultaneous multi-star PSF group solve, which
            empirically produced wildly unstable per-star flux
            measurements (see the aperture-correction sanity bound in
            psf_photometry.compute_aperture_correction for the symptom
            this was added to address). None disables the cap.
        pixel_scale_arcsec : float
            Plate scale, used only for converting FWHM into arcsec for
            frame-level quality-gate reporting/thresholds
            (frame_quality.assess_frame_quality). Default matches this
            instrument's 0.72"/px; update if reused with different optics.
        match_tol_px : float
            Maximum pixel distance for nearest-neighbour matching steps
            (Gaia<->detection, and PSF-fit<->detection). Default of 2.5px
            reflects typical combined WCS-solution residual (often
            ~0.3-0.7px for a good solve, worse for noisier frames) plus
            DAOFind centroid scatter (~0.1-0.3px) -- a tolerance much
            tighter than this (e.g. 1.0px, the previous default) rejects
            many genuine matches purely from positional noise rather than
            an actual mismatch, which manifests as widespread "too few
            calibration stars" failures unrelated to the underlying data
            quality. If you are still seeing many such failures with this
            default, check REDFLAT/zp_sigma trends first -- it may indicate
            a genuine WCS quality problem rather than a tolerance issue.
        epsf_sampling_candidates : sequence of int
            ePSF oversampling factors to try, in order of preference,
            via psf_photometry.build_epsf_adaptive -- e.g. (3, 2) tries
            3x oversampling first and falls back to 2x (with a logged
            warning) only if this frame's calibration star sample can't
            support it (too few stars, or their sub-pixel centroid
            offsets don't spread out enough across the finer grid --
            see build_epsf_adaptive's docstring). Set to a single-value
            tuple, e.g. (2,), to always use a fixed oversampling with no
            adaptive fallback (the previous behaviour).
        assess_spatial_variation : bool
            If True (default), fit a diagnostic-only spatial zeropoint
            surface after a successful calibration (does NOT touch
            self.data, runs independently of `rescale`) -- the "0th-
            order capture" of spatially-varying PSF/flat-field/
            vignetting response: rather than modelling PSF SHAPE
            variation directly, the per-star zeropoint residual (which
            already reflects whatever the ACTUAL local response
            delivered for that star) is fit as a smooth 2D surface, and
            its amplitude reported as `self.zp_surface_ptp` /
            `self.zp_surface_rms` (mag). A planar (tip/tilt) fit is
            also stored as `self.zp_plane_coeffs = (c0, cx, cy)` -- a
            compact, 3-number way to apply a first-order position-
            dependent correction without shipping a full grid.

            IMPORTANT -- what to actually RECORD as "the" zeropoint for
            general use: `self.zeropoint_results['zp_median']` (written
            to the ZP header key) remains the right single scalar value
            for general use, unchanged by any of this -- it's already
            the robust, sigma-clipped, position-independent central
            estimate, i.e. the 0th-order term of the surface itself.
            zp_surface_ptp/rms exist so you can SEE whether that single
            value is good enough for a given frame (small ptp relative
            to zp_err -> yes, just use ZP everywhere) or whether it's
            worth applying the planar correction for specific
            high-precision positions (large ptp -> use
            get_local_zeropoint(x, y) instead of the bare header ZP for
            those). Most frames should not need the latter.
        '''
        self.file = file
        self.data = data
        self.wcs = wcs
        self.header = header
        self.mask = mask
        self.hdu = None
        self.error = error
        self.band = None
        self.image_floor = floor
        self.radius_override = radius_override
        self.use_catalogue = use_catalogue
        self._band_override = band_override
        self.sources = None
        self.cal_sys = None
        self.cal_model = cal_model.lower()
        self.sauron = None
        self.zps = None
        self.phot_table = None
        self.rescale = rescale
        self.isolation_radius_px = isolation_radius_px
        self.match_tol_px = match_tol_px
        self.max_contamination_frac = max_contamination_frac
        self.max_calibration_stars = max_calibration_stars
        self.group_min_separation_px = group_min_separation_px
        self.group_min_separation_fwhm_factor = group_min_separation_fwhm_factor
        self.max_group_size = max_group_size
        self.use_grouping = use_grouping
        self.epsf_sampling_candidates = tuple(epsf_sampling_candidates)
        self.epsf_size = int(epsf_size)
        self.psf_fit_shape = int(psf_fit_shape)
        self.psf_localbkg_radii = psf_localbkg_radii
        self.psf_iterative = bool(psf_iterative)
        self.catalogue_cache = bool(catalogue_cache)
        self.epsf_min_snr = epsf_min_snr
        self.psf_model = psf_model
        self.psf_widths = tuple(psf_widths)
        self.psf_degrees = tuple(psf_degrees)
        self.psf_spatial_order = int(psf_spatial_order)
        self.psf_build_radius_fwhm = float(psf_build_radius_fwhm)
        self.psf_fit_radius_fwhm = float(psf_fit_radius_fwhm)
        self.psf_fit_background = psf_fit_background
        self.psf_position_prior = bool(psf_position_prior)
        self.psf_local_bkg_fwhm = None if psf_local_bkg_fwhm is None else tuple(psf_local_bkg_fwhm)
        self.psf_weights = psf_weights
        self.psf_bkg_box_fwhm = psf_bkg_box_fwhm
        self.psf_bkg_surface_rms = None
        self.gaia_release = gaia_release
        self.refine_wcs = bool(refine_wcs)
        self.zp_intrinsic_scatter = bool(zp_intrinsic_scatter)
        self.wcs_sip_degree = int(wcs_sip_degree)
        self.wcs_refined = False
        self.wcs_rms_px = None
        self.wcs_sigma_px = None
        self.analytic_psf = None
        self.epsf_min_stars = int(epsf_min_stars)
        self.catalogue_cache_dir = catalogue_cache_dir
        self.spatial_psf_grid = spatial_psf_grid
        self.spatial_psf_min_stars = spatial_psf_min_stars
        self.deblend = deblend
        self.cosmic_noise_from_error = cosmic_noise_from_error
        self.aperture_radius_fwhm = float(aperture_radius_fwhm)
        self.linearity_limit = linearity_limit
        self.zeropoint_results_ap = None
        self.spatial_psf_nodes = None
        self.assess_spatial_variation = assess_spatial_variation
        self.zp_surface_ptp = np.nan
        self.zp_surface_rms = np.nan
        self.zp_plane_coeffs = None
        self.zp_surface = None
        self.set_background_value = None
        self.recast_newzp = None
        self._pixel_scale_arcsec = pixel_scale_arcsec
        self.zeropoint_results = None
        self.epsf_quality = None
        self.frame_quality = None
        self.median_contam_frac = np.nan

        if run:
            self.cal_files_location = config.validate_calibration_inputs()
            self._load_image()
            self._clean_cosmics()
            self._starfinding()

            # Frame-level quality gate (item 3): assessed immediately
            # after detection, before any of the expensive downstream
            # work (Gaia query, ePSF build, iterative PSF photometry) --
            # a fail-verdict frame stops here rather than spending that
            # work on a frame already known to be degraded (cloud,
            # tracking failure, severe guiding error). Self-contained per
            # frame: no comparison against this field's own history is
            # made (this pipeline serves a multi-purpose pointed
            # observing program, not a survey with guaranteed repeat
            # visits -- see frame_quality.py's module docstring).
            self.frame_quality = assess_frame_quality(
                self.sources, self.background_rms,
                redflat_systematic=self.header.get('REDFLAT', None),
                pixel_scale_arcsec=self._pixel_scale_arcsec,
            )
            if self.frame_quality.verdict == 'fail':
                reasons = '; '.join(self.frame_quality.reasons)
                logger.warning(f'Frame quality check failed; aborting calibration. Reasons: {reasons}')
                self.zeropoint_results = None
                self.calibration_df = None
                return
            elif self.frame_quality.verdict == 'warn':
                logger.warning(f'Frame quality warning(s): {"; ".join(self.frame_quality.reasons)}')

            # This frame's actual measured PSF FWHM, computed once here and
            # reused for every aperture-photometry/aperture-correction call
            # below (falls back to 3.2px only if frame-quality metrics are
            # unavailable). Using the real per-frame FWHM keeps aperture
            # radii derived from it -- including
            # compute_aperture_correction's r_large=r_large_factor*fwhm --
            # correctly sized to this frame's actual PSF width; an
            # oversized aperture would pick up nearby stars' flux and
            # extra background noise, both of which bias the PSF-to-
            # aperture flux ratio that function computes.
            self.measured_fwhm_px = (self.frame_quality.metrics.get('fwhm_px', 3.2)
                                      if self.frame_quality is not None else 3.2)

            # REDFLAT is written by core_reduction.reduction_script as a
            # per-frame diagnostic of background-subtraction quality (std
            # of per-tile residual sky after subtraction, in flux units).
            # Propagated into the photometric error budget below via
            # do_aperture_photometry's redflat_systematic parameter --
            # see that function's docstring for why this is a distinct
            # error term from the per-annulus local sky scatter it
            # already includes. Falls back to None (no extra term) if
            # REDFLAT is absent or non-finite, e.g. for an older reduced
            # frame that predates this header key.
            self.redflat_systematic = self.header.get('REDFLAT', None)
            if self.redflat_systematic is not None and not np.isfinite(self.redflat_systematic):
                self.redflat_systematic = None

            _, _, snr, _ = do_aperture_photometry(
                self.data, self.positions, fwhm=self.measured_fwhm_px,
                redflat_systematic=self.redflat_systematic, error=self.error,
            )

            self.create_saturation_mask()

            snr_mask = snr > 10
            keep = snr_mask & self.sat_mask

            self.positions = self.positions[keep]
            self.sources = self.sources[keep]
            self.sources['snr_ap'] = np.asarray(snr)[keep]
            # `ref_id` is the single identity that survives every later
            # filtering/matching/re-indexing step below.
            self.sources['ref_id'] = np.arange(len(self.sources))

            self.catalogue_sources()
            if self.refine_wcs:
                self._refine_wcs()
            self.matching_sources(max_contamination_frac=self.max_contamination_frac,
                                   max_calibration_stars=self.max_calibration_stars)

            if len(self.sources) < 5:
                logger.warning('Too few isolated, catalog-matched stars after matching_sources(); aborting calibration.')
                self.zeropoint_results = None
                self.calibration_df = None
                return

            epsf_stars = self.sources
            if self.epsf_min_snr is not None:
                order = np.argsort(-np.asarray(self.sources['snr_ap']))
                n = max(int(np.sum(np.asarray(self.sources['snr_ap']) >= self.epsf_min_snr)), self.epsf_min_stars)
                epsf_stars = self.sources[np.sort(order[:n])]
            self.epsf_nstars = len(epsf_stars)
            if self.psf_model == 'gausspoly':
                result_table = self._gausspoly_photometry(epsf_stars)
            else:
                epsf_data, epsf, epsf_quality = build_epsf_adaptive(
                    self.data, epsf_stars, sampling_candidates=self.epsf_sampling_candidates,
                    size=self.epsf_size,
                )
                self.epsf_quality = epsf_quality

                if epsf is None:
                    reasons = '; '.join(epsf_quality.reasons) if epsf_quality.reasons else 'unknown reason'
                    logger.warning(f'ePSF build failed; aborting calibration. Reasons: {reasons}')
                    self.zeropoint_results = None
                    self.calibration_df = None
                    return

                if epsf_quality.verdict == 'warn':
                    logger.warning(f'ePSF build quality warning(s): {"; ".join(epsf_quality.reasons)}')

                # PSF photometry on exactly the matched/isolated star positions
                # (not the full re-detected source list), so identity carries
                # through cleanly.
                matched_positions = np.column_stack(
                    (self.sources['x'], self.sources['y'])
                )

                # group_min_separation_px (see __init__ docstring) controls
                # how large a simultaneous multi-star fit group can get --
                # exposed for tuning per target type rather than fixed
                # pipeline-wide (see calibration_diagnostics.py's grouping-
                # stability sweep).
                if self.group_min_separation_px is None:
                    resolved_min_separation = self.measured_fwhm_px * self.group_min_separation_fwhm_factor
                    logger.info(f'Deriving group_min_separation_px from measured FWHM: '
                                f'{self.measured_fwhm_px:.2f}px * {self.group_min_separation_fwhm_factor} '
                                f'= {resolved_min_separation:.2f}px')
                else:
                    resolved_min_separation = self.group_min_separation_px

                psf_model = epsf
                if self.spatial_psf_grid is not None:
                    nx, ny = self.spatial_psf_grid
                    psf_model, spatial = build_gridded_epsf(
                        self.data, epsf_stars, self.data.shape,
                        oversampling=epsf_quality.metrics.get('oversampling_used', self.epsf_sampling_candidates[0]),
                        nx=nx, ny=ny, min_stars_per_node=self.spatial_psf_min_stars, size=self.epsf_size,
                    )
                    self.spatial_psf_nodes = sum(e is not None for e in spatial.node_epsf)
                    logger.info(f'Spatial PSF: {self.spatial_psf_nodes}/{nx * ny} grid nodes have their own ePSF')

                result_table = photometry(
                    self.data, psf_model, matched_positions, self.daofind,
                    progress_bar=False, max_iter=30, tol=1e-4, size=self.psf_fit_shape,
                    min_separation=resolved_min_separation, fwhm=self.measured_fwhm_px,
                    max_group_size=self.max_group_size, use_grouping=self.use_grouping,
                    error=self.error, localbkg_radii=self.psf_localbkg_radii,
                    iterative=self.psf_iterative,
                )
                result_table = result_table.to_pandas()

            # IterativePSFPhotometry's output order corresponds to the
            # input init_params order for single-iteration, non-grouped
            # fits; we still re-match by position (with a tight tolerance)
            # rather than assume row order survives, since grouping/
            # iteration can reorder or drop rows.
            result_table = self._attach_ref_id(result_table, self.sources, tol=self.match_tol_px)
            result_table = result_table[np.isfinite(result_table['ref_id'])].copy()
            result_table['ref_id'] = result_table['ref_id'].astype(int)

            psf_positions = result_table[['x_fit', 'y_fit']].values

            flux_ap, err_ap, snr_ap, bkg_term_psf = do_aperture_photometry(
                self.data, psf_positions, fwhm=self.measured_fwhm_px,
                redflat_systematic=self.redflat_systematic, error=self.error,
                radius_fwhm=self.aperture_radius_fwhm,
            )

            result_table['flux_err'] = np.sqrt(
                bkg_term_psf**2 + result_table['flux_err'].values**2
            )
            result_table['flux_ap'] = flux_ap
            result_table['flux_ap_err'] = err_ap

            # Aperture correction from high-SNR, ISOLATED stars only (see
            # compute_aperture_correction's docstring). Restricting to
            # isolated stars avoids an oversized/mis-sized aperture
            # picking up neighbour flux or excess background noise, which
            # would otherwise produce unreliable correction factors even
            # on ostensibly "sparse" fields.
            psf_snr_tmp = result_table['flux_fit'].values / result_table['flux_err'].values
            corr, corr_err = compute_aperture_correction(
                self.data, psf_positions, result_table['flux_fit'].values,
                fwhm=self.measured_fwhm_px, redflat_systematic=self.redflat_systematic,
                error=self.error,
            )
            if np.isfinite(corr) and corr > 0:
                result_table['flux_fit_corr'] = result_table['flux_fit'] * corr
                result_table['flux_err_corr'] = result_table['flux_err'] * corr
                self.aperture_correction = (corr, corr_err)
            else:
                result_table['flux_fit_corr'] = result_table['flux_fit']
                result_table['flux_err_corr'] = result_table['flux_err']
                self.aperture_correction = (1.0, np.nan)
                logger.warning('Aperture correction failed (non-finite/non-positive); using uncorrected PSF flux.')

            # ------------------------------------------------------------
            # Flux DEBLENDING: using the now fully-measured, aperture-
            # corrected instrumental flux of EVERY fitted source in the
            # frame (not just the calibration candidates -- result_table
            # at this point still holds every star IterativePSFPhotometry
            # fit), estimate how much of each candidate's own flux is
            # actual measured contamination from real nearby sources, and
            # subtract it before computing sysmag. This is the
            # "theoretical cumulative flux vs actual cumulative flux"
            # correction: theoretical = flux_fit_corr (what got measured,
            # including any neighbour leakage); actual = flux_fit_deblend
            # (theoretical minus the modelled neighbour contribution).
            #
            # Unlike matching_sources' contamination estimate (which uses
            # Gaia G magnitude as a brightness PROXY, since PSF flux
            # doesn't exist yet at that stage), this uses REAL measured
            # instrumental fluxes in the pipeline's own photometric
            # system -- a more accurate correction now that photometry
            # has actually been done.
            fwhm_px = (self.frame_quality.metrics.get('fwhm_px', 3.5)
                       if self.frame_quality is not None else 3.5)
            all_xy = result_table[['x_fit', 'y_fit']].values
            all_flux = result_table['flux_fit_corr'].values

            contam_flux, contam_frac = local_flux_contamination(
                all_xy, all_flux, all_xy, all_flux, fwhm_px=fwhm_px,
                max_radius_px=self.isolation_radius_px,
            )
            result_table['contam_flux'] = contam_flux
            result_table['contam_frac'] = contam_frac

            if not self.deblend:
                contam_flux = np.zeros_like(contam_flux)
            deblended_flux = result_table['flux_fit_corr'].values - contam_flux
            # A correction that would drive flux non-positive means the
            # model has no reliable signal to recover -- fall back to the
            # uncorrected flux rather than propagate a nonsensical
            # negative/zero value into -2.5*log10 below.
            bad_deblend = ~np.isfinite(deblended_flux) | (deblended_flux <= 0)
            deblended_flux[bad_deblend] = result_table['flux_fit_corr'].values[bad_deblend]
            result_table['flux_fit_deblend'] = deblended_flux

            # The correction's own uncertainty (deliberately conservative:
            # 30% of the correction itself) is folded into the flux error
            # in quadrature, so a star that got a large correction also
            # gets an appropriately larger error -- it doesn't silently
            # look as precise as an uncontaminated star of the same
            # brightness.
            result_table['flux_err_corr'] = np.sqrt(
                result_table['flux_err_corr'].values**2 + (0.3 * contam_flux) ** 2
            )

            self.median_contam_frac = float(np.nanmedian(contam_frac)) if len(contam_frac) else np.nan
            n_meaningfully_contaminated = int((contam_frac > 0.01).sum())
            if n_meaningfully_contaminated:
                logger.info(f'Flux deblending: {n_meaningfully_contaminated}/{len(result_table)} '
                            f'detected sources had >1% estimated flux contamination from '
                            f'neighbours; corrected before computing sysmag (fwhm={fwhm_px:.2f}px)')
            # ------------------------------------------------------------

            result_table['snr'] = (
                result_table['flux_fit_deblend'] / result_table['flux_err_corr']
            )

            filt_result_table = result_table[(result_table['snr'] > 10)].copy()
            filt_result_table = filt_result_table.reset_index(drop=True)

            calibration_df = self._calibration_photometry(filt_result_table)

            if calibration_df is None or len(calibration_df) < 5:
                logger.warning('Too few calibration stars after matching; aborting calibration.')
                self.zeropoint_results = None
                self.calibration_df = calibration_df
                return

            calibration_df['sysmag'] = -2.5 * np.log10(calibration_df['flux_fit_deblend'])
            calibration_df['sysmag_err'] = mag_error(
                calibration_df['flux_fit_deblend'].values,
                calibration_df['flux_err_corr'].values,
                0.0,
            )

            self.calibration_df = calibration_df

            self._load_sauron()
            self.predict_mags()
            self.estimate_zeropoint(mag_limit=19.0, sigma=3.0, maxiters=5)

            if self.zeropoint_results is not None:
                self.magnitude_limit(snr_lim=threshold)

                self.calibration_df['ra'] = self.ra
                self.calibration_df['dec'] = self.dec
                self.calibration_df['mag'] = (
                    self.calibration_df['sysmag'].values + self.zeropoint_results['zp_median']
                )
                self.calibration_df['mag_err'] = mag_error(
                    calibration_df['flux_fit_deblend'].values,
                    calibration_df['flux_err_corr'].values,
                    self.zeropoint_results['zp_err'],
                )
                self.calibration_df['zp_err'] = self.zeropoint_results['zp_err']
                self.calibration_df['zp_sigma'] = self.zeropoint_results['zp_sigma']
                self.calibration_df['zp_median'] = self.zeropoint_results['zp_median']
                self.calibration_df['zp_Neff'] = self.zeropoint_results['N_eff']
                self.calibration_df['maglim3'] = self.maglim3
                self.calibration_df['maglim5'] = self.maglim5
                self.calibration_df['maglim10'] = self.maglim10
                self.calibration_df['pred_mag'] = self.pred_mag
                if self.pred_mag_err is not None:
                    self.calibration_df['pred_mag_err'] = self.pred_mag_err
                self._aperture_magnitudes(mag_limit=19.0, sigma=3.0, maxiters=5)

                self.calibration_df = self.calibration_df[
                    np.isfinite(self.calibration_df['mag'].values)
                ].copy()
                self.calibration_df = self.calibration_df.reset_index(drop=True)

                # rescale=True (default) applies the actual recast --
                # self.data becomes uniform ZP=25 everywhere -- via the
                # fitted spatial ZP surface (ZP_correction/
                # Recast_image_scale). Run BEFORE the diagnostic below so
                # it can reuse this exact surface (self.zp_surface)
                # rather than fitting a second, separate one.
                if self.rescale:
                    self.ZP_correction()
                    self.Recast_image_scale()

                # Spatial zeropoint variation summary (ptp/rms) and a
                # compact planar fit -- see assess_spatial_zeropoint_
                # variation's and __init__'s assess_spatial_variation
                # docstrings for the full reasoning. Reuses self.zp_surface
                # from the rescale step above if it ran; otherwise fits
                # its own (diagnostic-only, self.data left untouched).
                if self.assess_spatial_variation:
                    self.assess_spatial_zeropoint_variation()

    # ------------------------------------------------------------------
    # Identity-preserving matching helpers
    # ------------------------------------------------------------------

    def _attach_ref_id(self, table, ref_sources, tol=1.0):
        """
        Match rows of `table` (with x_fit/y_fit columns) back to
        `ref_sources` (with x/y/ref_id columns) by nearest neighbour within
        `tol` pixels. Adds a `ref_id` column (NaN if unmatched).
        """
        ref_xy = np.column_stack((np.asarray(ref_sources['x']), np.asarray(ref_sources['y'])))
        ref_ids = np.asarray(ref_sources['ref_id'])

        query_xy = table[['x_fit', 'y_fit']].values
        tree = cKDTree(ref_xy)
        dist, idx = tree.query(query_xy, distance_upper_bound=tol)

        valid = np.isfinite(dist) & (idx < len(ref_xy))

        table = table.copy()
        table['ref_id'] = np.nan
        table.loc[valid, 'ref_id'] = ref_ids[idx[valid]]
        return table

    # ------------------------------------------------------------------
    # Image loading / source finding
    # ------------------------------------------------------------------

    def _load_image(self):
        if self.file is not None:
            hdul = fits.open(self.file)
            self.hdu = hdul[0]
            self.header = self.hdu.header
            self.data = self.hdu.data
            if self.error is None:
                self.error = read_error(hdul)
            self.wcs = WCS(self.header)
            self._get_filter()
        else:
            self._get_filter()

    def _get_filter(self):
        if self._band_override is not None:
            self.band = self._band_override
            return

        raw = self.header['FILTER'].strip(' ')

        if raw in _FILTER_MAP:
            self.band = _FILTER_MAP[raw]
            return

        if raw in _NARROWBAND_FILTERS:
            raise NarrowbandFilterError(
                f"Filter header value {raw!r} is a narrowband emission-line filter. "
                "calibrimbore has no bundled filter-response data or synthetic-photometry "
                "model for any narrowband filter (confirmed against its package data -- only "
                "broadband decam/skymapper/lsst/ps1 bands are supported), and narrowband flux "
                "is driven by emission-line strength rather than varying smoothly with "
                "broadband stellar colour, so this pipeline's calibrimbore-based zeropoint "
                "method is not physically applicable to this filter. Narrowband photometric "
                "calibration needs a different method (e.g. dedicated narrowband standard "
                "stars), not a calibrimbore band mapping."
            )

        raise FilterMappingError(
            f"Filter header value {raw!r} has no entry in _FILTER_MAP. "
            "Add an entry for it there before calibrating this filter."
        )

    def _starfinding(self):
        sources, positions, background_rms, crowd_frac = sep_extract_sources(
            self.data, thresh_sigma=5.0, minarea=5,
        )
        self.background_rms = background_rms
        self.crowd_frac = crowd_frac
        if crowd_frac > 0:
            logger.info(f'{self.file}: excluded {crowd_frac:.1%} of frame as crowded/core '
                        f'region before source detection')

        _, _, std = sigma_clipped_stats(self.data, sigma=3)
        self.daofind = DAOStarFinder(fwhm=4, threshold=10.0 * std)

        self.positions = positions
        self.sources = sources

    def _refine_wcs(self, clip=4.0, n_iter=3, min_stars=30):
        """Refit the TAN-SIP WCS to the detected stars matched to Gaia (positions at the frame epoch), clipping
        stars more than `clip` robust sigma from the fit, then recompute the Gaia pixel positions. Keeps the solve-field
        WCS if fewer than `min_stars` match. Sets wcs_refined and wcs_rms_px (robust residual per axis, pooled)."""
        from astropy.wcs.utils import fit_wcs_from_points
        sx, sy = np.asarray(self.sources['x'], float), np.asarray(self.sources['y'], float)
        ra, dec = self.gaia_sources['ra'].to_numpy(), self.gaia_sources['dec'].to_numpy()
        gx, gy = self.gaia_sources['x'].to_numpy(), self.gaia_sources['y'].to_numpy()
        w = None
        # First match generously around the solve-field WCS, then rematch at the normal tolerance with the refit.
        for tol in (2 * self.match_tol_px, self.match_tol_px):
            dist, idx = cKDTree(np.column_stack((sx, sy))).query(np.column_stack((gx, gy)), distance_upper_bound=tol)
            ok = idx < len(sx)
            gi, si = np.where(ok)[0], idx[ok]
            order = np.argsort(dist[ok])
            gi, si = gi[order], si[order]
            _, first = np.unique(si, return_index=True)
            gi, si = gi[first], si[first]
            if len(gi) < min_stars:
                logger.info(f'WCS refinement stopped: {len(gi)} Gaia matches within {tol:.1f} px (< {min_stars})')
                break
            world = SkyCoord(ra[gi] * u.deg, dec[gi] * u.deg)
            use = np.ones(len(gi), bool)
            for _ in range(n_iter):
                w = fit_wcs_from_points((sx[si][use], sy[si][use]), world[use], proj_point='center',
                                        projection='TAN', sip_degree=self.wcs_sip_degree)
                px, py = w.all_world2pix(ra[gi], dec[gi], 0, quiet=True)
                both = np.concatenate([use, use])
                sig = 1.4826 * np.median(np.abs(np.concatenate([px - sx[si], py - sy[si]])[both]))
                use = (np.abs(px - sx[si]) < clip * sig) & (np.abs(py - sy[si]) < clip * sig)
            gx, gy = w.all_world2pix(ra, dec, 0, quiet=True)
        if w is None:
            return
        self.wcs = w
        self.wcs_refined = True
        self.wcs_rms_px = float(sig)
        self.gaia_sources['x'] = gx
        self.gaia_sources['y'] = gy
        logger.info(f'WCS refined on {use.sum()}/{len(gi)} Gaia stars: residual {sig:.3f} px per axis')

    def matching_sources(self, min_isolated_target=15,
                          max_contamination_frac=0.05,
                          contamination_frac_ceiling=0.5,
                          contamination_frac_step=1.6,
                          max_calibration_stars=150):
        """
        Cross-match detected sources to Gaia positions and select a
        "clean" calibration subset using a CONTINUOUS, PSF-aware
        contamination estimate rather than a hard isolation-radius
        binary cutoff.

        How the contamination filter works
        --------------------------------------------------------------------
        Rather than applying a single fixed exclusion radius around every
        Gaia-matched star, this estimates a `contamination_frac` for each
        one (via `psf_photometry.local_flux_contamination`) -- the
        fraction of its own flux that a Gaussian PSF model (width = this
        frame's actual measured FWHM, from frame_quality's
        assess_frame_quality) predicts is leaking in from every OTHER
        matched star, using Gaia G magnitude as a relative flux proxy (no
        instrumental flux exists yet at this stage -- PSF photometry
        hasn't run). A star is kept if contamination_frac is below
        `max_contamination_frac` (default 5%). This naturally adapts to
        both the frame's actual PSF width (tighter pairs resolve cleanly
        in good seeing) and each star's brightness (a faint star near a
        bright one isn't a real contamination concern, and vice versa),
        so bright, useful calibration stars in crowded fields aren't
        discarded just for having any neighbour nearby.

        If fewer than `min_isolated_target` stars survive, the threshold
        is relaxed (multiplied by `contamination_frac_step` each round)
        up to `contamination_frac_ceiling`.

        max_calibration_stars : int or None
            After the contamination filter, if more than this many stars
            remain usable, keep only the `max_calibration_stars`
            BRIGHTEST (by Gaia G magnitude) rather than every survivor.
            Feeding an unbounded number of stars (can be several hundred
            in a rich field) into one simultaneous IterativePSFPhotometry
            group-fit solve can produce unstable per-star flux
            measurements. A few hundred -- or even ~100 -- bright, clean
            stars already give a statistically excellent zeropoint; this
            cap trades away a small amount of extra precision from
            marginal/faint additional stars for a much more numerically
            stable fit. Set to None to disable the cap.
        group_min_separation_px : float or None
            Passed to psf_photometry.photometry's SourceGrouper --
            stars closer than this (px) are fit SIMULTANEOUSLY as one
            joint group. If None (default), derived automatically per
            frame as `fwhm_px * group_min_separation_fwhm_factor` using
            this frame's actual measured PSF FWHM, rather than a fixed
            pixel value. Anchoring to the frame's own resolution element
            (a small multiple of FWHM, matching the physical scale at
            which PSFs actually overlap) keeps grouping accurate across
            frames with different seeing: a separation far larger than
            the actual PSF width would needlessly group stars that
            aren't blended in reality, while one smaller than the PSF
            width could split a genuinely blended pair into two
            independent, poorly-constrained fits. Pass an explicit
            numeric value here only to override this per-frame
            derivation.
        group_min_separation_fwhm_factor : float
            Multiplier applied to this frame's measured fwhm_px to
            derive group_min_separation_px when that is None. 2.0
            (default) means stars within 2 PSF-widths of each other are
            treated as a blend requiring a joint fit -- consistent with
            typical crowded-field photometry practice (e.g. DAOPHOT-style
            grouping radii). Only used when group_min_separation_px is
            None.
        max_group_size : int
            Target ceiling on how many stars IterativePSFPhotometry will
            ever fit SIMULTANEOUSLY in one group, regardless of
            group_min_separation_px. SourceGrouper links stars
            TRANSITIVELY (A near B near C near D... all end up in one
            group even if A and D are far apart), so in a dense field a
            single group can grow very large very quickly.
            group_min_separation_px is automatically shrunk (down to a
            2px floor) whenever the group it would produce exceeds this
            ceiling -- see psf_photometry.pick_safe_group_separation.
            This is a no-op for typical sparse fields.
        use_grouping : bool
            If False, bypasses simultaneous group-fitting entirely
            (every source fit independently), which can be more stable
            per-star than even a small simultaneous group for a
            genuinely dense field. This pipeline's flux-deblending step
            (using actual measured fluxes, after photometry) already
            corrects for residual neighbour contamination, so this is a
            reasonable choice for dense fields rather than a loss of
            deblending capability. See
            calibration_diagnostics.py's grouping-stability sweep to
            compare against simultaneous-group results for your data
            before choosing a default per target type.
        """
        n_detected = len(self.sources)

        gx = self.gaia_sources["x"].to_numpy()
        gy = self.gaia_sources["y"].to_numpy()
        has_mag = 'phot_g_mean_mag' in self.gaia_sources.columns
        gmag = (self.gaia_sources["phot_g_mean_mag"].to_numpy() if has_mag
                else np.full(len(gx), np.nan))
        gaia_xy = np.column_stack((gx, gy))
        n_gaia_candidates = len(gaia_xy)

        sx = np.array(self.sources["x"])
        sy = np.array(self.sources["y"])
        src_xy = np.column_stack((sx, sy))

        tree = cKDTree(src_xy)
        dist, idx = tree.query(gaia_xy, distance_upper_bound=self.match_tol_px)

        valid = idx < len(src_xy)
        gaia_idx = np.where(valid)[0]
        src_idx = idx[valid]
        dist = dist[valid]

        order = np.argsort(dist)
        gaia_idx = gaia_idx[order]
        src_idx = src_idx[order]

        _, unique = np.unique(src_idx, return_index=True)
        gaia_idx = gaia_idx[unique]
        src_idx = src_idx[unique]
        n_matched = len(gaia_idx)

        matched_xy = gaia_xy[gaia_idx]
        matched_mag = gmag[gaia_idx]

        n_no_mag = int((~np.isfinite(matched_mag)).sum())
        if has_mag and n_no_mag:
            logger.info(f'matching_sources: {n_no_mag}/{n_matched} matched stars have no Gaia '
                        f'G magnitude; treated as median-brightness for contamination purposes')
        elif not has_mag:
            logger.info('matching_sources: no phot_g_mean_mag column available -- contamination '
                        'estimate falls back to treating all matched stars as equal brightness')

        finite_mag = matched_mag[np.isfinite(matched_mag)]
        fill_mag = float(np.median(finite_mag)) if finite_mag.size else 18.0
        matched_mag_filled = np.where(np.isfinite(matched_mag), matched_mag, fill_mag)
        matched_flux_proxy = 10.0 ** (-0.4 * matched_mag_filled)

        fwhm_px = 3.5
        if self.frame_quality is not None and 'fwhm_px' in self.frame_quality.metrics:
            fwhm_px = self.frame_quality.metrics['fwhm_px']

        contam_flux, contamination_frac = local_flux_contamination(
            matched_xy, matched_flux_proxy, matched_xy, matched_flux_proxy,
            fwhm_px=fwhm_px, max_radius_px=self.isolation_radius_px,
        )

        thresh = max_contamination_frac
        isolated_mask = np.zeros(n_matched, dtype=bool)
        while True:
            isolated_mask = contamination_frac < thresh
            n_isolated = int(isolated_mask.sum())

            logger.info(f'matching_sources: contamination_frac<{thresh:.3f} -> '
                        f'{n_isolated}/{n_matched} matched stars usable (fwhm={fwhm_px:.2f}px)')

            if n_isolated >= min_isolated_target or thresh >= contamination_frac_ceiling:
                break
            thresh = min(thresh * contamination_frac_step, contamination_frac_ceiling)

        self.contamination_frac_used = thresh
        if thresh != max_contamination_frac:
            logger.info(f'matching_sources: relaxed max_contamination_frac from '
                        f'{max_contamination_frac:.3f} to {thresh:.3f} to reach '
                        f'{int(isolated_mask.sum())} usable stars')

        final_gaia_idx = gaia_idx[isolated_mask]
        final_src_idx = src_idx[isolated_mask]
        final_mag = matched_mag_filled[isolated_mask]

        if max_calibration_stars is not None and len(final_gaia_idx) > max_calibration_stars:
            # Brightest first (ascending Gaia G mag) -- see docstring for
            # why capping matters more than maximizing raw star count.
            bright_order = np.argsort(final_mag)
            keep_bright = bright_order[:max_calibration_stars]
            logger.info(f'matching_sources: {len(final_gaia_idx)} usable stars exceeds '
                        f'max_calibration_stars={max_calibration_stars}; keeping the '
                        f'{max_calibration_stars} brightest')
            final_gaia_idx = final_gaia_idx[keep_bright]
            final_src_idx = final_src_idx[keep_bright]

        logger.info(f'matching_sources summary: {n_detected} detected -> '
                    f'{n_gaia_candidates} Gaia candidates in field -> {n_matched} matched -> '
                    f'{len(final_gaia_idx)} usable (contamination_frac<{thresh:.3f}'
                    f'{", brightness-capped" if max_calibration_stars is not None else ""})')

        gaia_clean = self.gaia_sources.iloc[final_gaia_idx].reset_index(drop=True)
        sources_clean = self.sources[final_src_idx]

        self.gaia_sources = gaia_clean
        self.sources = sources_clean
        self.sources['x_cat'] = gaia_clean['x'].to_numpy()
        self.sources['y_cat'] = gaia_clean['y'].to_numpy()
        self.positions = np.column_stack(
            (np.asarray(self.sources['x']), np.asarray(self.sources['y']))
        )

    def create_saturation_mask(self):
        sat_mask = []
        for i in range(len(self.positions)):
            x = self.positions[:, 0][i]
            y = self.positions[:, 1][i]
            if self.linearity_limit is None:
                sat_mask.append(not self.is_saturated_star(x, y, box=11, sat_level=45000, frac=0.10))
            else:
                sky = float(self.header.get('REDSKY', 0.0) or 0.0)
                sat_mask.append(not self.is_saturated_star(x, y, box=11, sat_level=self.linearity_limit - sky,
                                                           frac=1e-9))

        sat_mask = np.array(sat_mask, dtype=bool)
        self.sat_mask = sat_mask

    def catalogue_sources(self, radius_arcmin=None):
        """
        Parameters
        ----------
        radius_arcmin : float or None
            Gaia cone-search radius. If None (default), computed from the
            actual image footprint (center-to-corner distance) plus a 10%
            margin, so the corners of the frame are always covered.
        """
        if radius_arcmin is None:
            ny, nx = self.data.shape
            pix_scale_deg = np.sqrt(np.abs(np.linalg.det(self.wcs.pixel_scale_matrix)))
            half_diag_px = 0.5 * np.hypot(nx, ny)
            radius_arcmin = (half_diag_px * pix_scale_deg * 60.0) * 1.1

        ra0, dec0 = self.wcs.all_pix2world(self.data.shape[1] // 2, self.data.shape[0] // 2, 0)

        cat = gaia_cone(ra0, dec0, radius_arcmin, release=self.gaia_release)
        tab = deepcopy(cat)

        gaia_epoch = Time(tab['ref_epoch'].to_numpy(dtype=float), format='jyear', scale='tcb')
        image_time = Time(self.header['JD'], format='jd', scale='utc')

        # Missing pm -> pm=0 rather than dropping the star -- Gaia's
        # pmra/pmdec are NaN for a real fraction of sources (fainter
        # stars, and disproportionately so in crowded fields where
        # Gaia's own astrometric solution quality degrades), and
        # SkyCoord.apply_space_motion silently propagates a NaN pm into
        # a NaN sky position, which the pixel-bounds filter below then
        # drops with no record of why. Treating missing pm as pm=0 is a
        # much smaller error than dropping the star: over the ~9-10yr
        # baseline from the Gaia epoch (DR4 2017.5) to a typical observation,
        # even a large 5 mas/yr proper motion is only ~0.05" of drift --
        # negligible next to match_tol_px (2.5px = ~1.8" at 0.72"/px).
        pmra = np.nan_to_num(tab['pmra'].values, nan=0.0)
        pmdec = np.nan_to_num(tab['pmdec'].values, nan=0.0)
        n_missing_pm = int((~np.isfinite(tab['pmra'].values)).sum())
        if n_missing_pm:
            logger.info(f'catalogue_sources: {n_missing_pm}/{len(tab)} Gaia sources had no '
                        f'proper motion; treating as pm=0 rather than dropping them')

        c = SkyCoord(
            ra=tab['ra'].values * u.deg, dec=tab['dec'].values * u.deg,
            pm_ra_cosdec=pmra * u.mas / u.yr,
            pm_dec=pmdec * u.mas / u.yr,
            obstime=gaia_epoch, frame='icrs',
        )
        c_img = c.apply_space_motion(new_obstime=image_time)

        tab['ra'] = c_img.ra.deg
        tab['dec'] = c_img.dec.deg

        x, y = self.wcs.all_world2pix(tab["ra"].values, tab["dec"].values, 0, quiet=True)
        tab['x'] = x
        tab['y'] = y

        finite_xy = np.isfinite(x) & np.isfinite(y)
        n_nonfinite = int((~finite_xy).sum())
        if n_nonfinite:
            logger.warning(f'catalogue_sources: {n_nonfinite} Gaia sources had a non-finite '
                            f'projected pixel position after space-motion correction; dropped')

        ind = (finite_xy &
            (x > 30) & (x < self.data.shape[1] - 30) &
            (y > 30) & (y < self.data.shape[0] - 30))

        tab = tab.iloc[ind].reset_index(drop=True)

        self.cat = tab
        # 'phot_g_mean_mag' is kept (not just x/y) specifically so
        # matching_sources() can compute the flux-contamination estimate.
        keep_cols = ['x', 'y', 'ra', 'dec']
        if 'phot_g_mean_mag' in tab.columns:
            keep_cols.append('phot_g_mean_mag')
        self.gaia_sources = tab[keep_cols]

    def _load_sauron(self):
        ra, dec = self.wcs.all_pix2world(self.calibration_df['x_fit'], self.calibration_df['y_fit'], 0)
        self.cal_sys = 'skymapper' if (dec < -25).any() else 'ps1'
        fname = '{filt}_{sys}_{model}.npy'.format(filt=self.band, sys=self.cal_sys, model=self.cal_model)
        self.sauron_state_filename = fname
        states = getattr(self, 'cal_files_location', None)
        if states is None:
            states = config.validate_calibration_inputs()
        state_file = config.require_input_file(states + fname, 'POUAKAI_CAL_FILES_DIR')
        # Astroquery must create its own logger before we configure it.
        from astroquery import log as astroquery_log

        astroquery_log.setLevel(logging.WARNING)
        from calibrimbore import sauron

        self.sauron = sauron(load_state=state_file)

    def predict_mags(self):
        """
        Predict each calibration star's composite magnitude via
        calibrimbore's `sauron.estimate_mag`.

        Note on calibrimbore's internal colour correction: `estimate_mag`
        already applies a fitted cubic colour-correction term (against
        PS1 g-r) and Fitzpatrick99 extinction internally, using the
        `cubic_coeff`/`gr_lims` baked into the loaded `.npy` state file
        (set when the sauron object was originally built/trained per
        filter, via `cubic_corr=True`). This is why `cal_photom` does NOT
        also fit a colour term at the per-frame zeropoint stage -- doing
        so would either duplicate or fight calibrimbore's own correction,
        using far fewer stars per frame than calibrimbore's original
        training set. Stars whose PS1 g-r falls outside `gr_lims` are
        already returned as NaN by `estimate_mag` and are correctly
        dropped by the `np.isfinite` filter in `estimate_zeropoint`.

        `estimate_mag` always returns a single array (verified directly
        against calibrimbore's source) -- it never returns a per-star
        catalog magnitude uncertainty, so `pred_mag_err` always stays
        None and the zeropoint weighting in `estimate_zeropoint` falls
        back to instrumental error alone. This is accurately documented
        here rather than implying calibrimbore provides catalog errors
        that it does not.
        """
        ra, dec = self.wcs.all_pix2world(self.calibration_df['x_fit'].values, self.calibration_df['y_fit'].values, 0)
        self.ra = ra
        self.dec = dec
        self.pred_mag_err = None
        if self.sauron is not None:
            self.pred_mag = self._estimate_mag(ra, dec)
        self.sauron = None

    def _gausspoly_photometry(self, psf_stars):
        """PSF photometry of every matched star with an analytic_psf.GaussPolyPSF built from `psf_stars`. Weighted
        by the error image (by the background rms when the image has none). Returns a DataFrame with x_fit, y_fit,
        flux_fit, flux_err, chi2nu."""
        fwhm = self.measured_fwhm_px
        err = self.error if self.error is not None else np.full(self.data.shape, float(self.background_rms))
        data = self.data
        if self.psf_bkg_box_fwhm is not None:
            bmap = self._background_surface(self.psf_bkg_box_fwhm)
            self.psf_bkg_surface_rms = float(np.nanstd(bmap))
            self.psf_bkg_surface = bmap
            data = self.data - bmap
        xs, ys = np.asarray(self.sources['x'], float), np.asarray(self.sources['y'], float)
        f_all = do_aperture_photometry(data, np.column_stack((xs, ys)), fwhm=fwhm,
                                       redflat_systematic=self.redflat_systematic, error=self.error)[0]
        px, py = np.asarray(psf_stars['x'], float), np.asarray(psf_stars['y'], float)
        pf = do_aperture_photometry(data, np.column_stack((px, py)), fwhm=fwhm,
                                    redflat_systematic=self.redflat_systematic, error=self.error)[0]
        cat = {}
        if self.psf_position_prior and 'x_cat' in self.sources.colnames:
            cat = dict(x_cat=np.asarray(self.sources['x_cat'], float), y_cat=np.asarray(self.sources['y_cat'], float),
                       psf_x_cat=np.asarray(psf_stars['x_cat'], float), psf_y_cat=np.asarray(psf_stars['y_cat'], float))
        psf, out = analytic_psf.build_and_fit(
            data, err, px, py, pf, xs, ys, f_all, fwhm, widths=self.psf_widths, degrees=self.psf_degrees,
            spatial_order=self.psf_spatial_order, build_radius_fwhm=self.psf_build_radius_fwhm,
            fit_radius_fwhm=self.psf_fit_radius_fwhm, background=self.psf_fit_background,
            build_background=self.psf_fit_background,
            local_bkg_fwhm=self.psf_local_bkg_fwhm, model_weights=self.psf_weights == 'model',
            gain=self.header.get('GAIN'), **cat)
        self.analytic_psf = psf
        self.wcs_sigma_px = psf.wcs_sigma
        if psf.wcs_sigma is not None:
            logger.info(f'PSF positions: Gaia prior of width {psf.wcs_sigma:.3f} px (WCS uncertainty), '
                        f'model offset ({psf.wcs_offset[0]:.3f}, {psf.wcs_offset[1]:.3f}) px')
        ok = np.isfinite(out['x_fit']) & np.isfinite(out['y_fit']) & np.isfinite(out['flux_fit'])
        return out[ok].reset_index(drop=True)

    def _background_surface(self, box_fwhm, mask_sigma=2.0, dilate_fwhm=1.0, exclude_percentile=50.0):
        """Residual background surface of the (already sky-subtracted) image on boxes of `box_fwhm` FWHM: photutils
        Background2D with sigma-clipped medians and a 3x3 box filter, sources above `mask_sigma` x the background rms
        masked and grown by `dilate_fwhm` FWHM; boxes more than `exclude_percentile` % masked are interpolated."""
        from photutils.segmentation import detect_sources
        from photutils.background import Background2D, MedianBackground
        from photutils.utils import circular_footprint
        fwhm = self.measured_fwhm_px
        mask = ~np.isfinite(self.data)
        segm = detect_sources(np.where(mask, 0, self.data), mask_sigma * float(self.background_rms), npixels=5)
        if segm is not None:
            mask |= segm.make_source_mask(footprint=circular_footprint(max(1, int(round(dilate_fwhm * fwhm)))))
        box = max(int(round(box_fwhm * fwhm)), 5)
        bkg = Background2D(self.data, box, mask=mask, filter_size=(3, 3), exclude_percentile=exclude_percentile,
                           bkg_estimator=MedianBackground())
        return bkg.background

    def _estimate_mag(self, ra, dec, extinction_radius=0.2, match_radius=5 / 60**2):
        """calibrimbore estimate_mag with the catalogue magnitudes and the stellar-locus extinction taken from one
        cached catalogue cone (sky_catalogue) covering the frame plus `extinction_radius` deg. Falls back to
        calibrimbore's own queries when catalogue_cache is False or the cone would exceed 1 deg, where calibrimbore
        switches SkyMapper to VizieR DR1.1."""
        system = self.sauron.system
        ok = np.isfinite(ra) & np.isfinite(dec)
        if not self.catalogue_cache or system not in ('skymapper', 'ps1') or not ok.any():
            return self.sauron.estimate_mag(ra=ra, dec=dec, close=True)
        ra0, dec0 = np.nanmedian(ra[ok]), np.nanmedian(dec[ok])
        radius = 1.1 * np.max(sky_catalogue.angular_sep(ra[ok], dec[ok], ra0, dec0)) + extinction_radius
        if radius > 1:
            logger.info(f'Catalogue cone {radius:.2f} deg exceeds 1 deg; using calibrimbore queries')
            return self.sauron.estimate_mag(ra=ra, dec=dec, close=True)
        cat = sky_catalogue.region(system, ra0, dec0, radius, cache_dir=self.catalogue_cache_dir)
        mags = self.sauron._match_sources(np.asarray(ra), np.asarray(dec), cat, match_radius)
        self.sauron.get_extinctions = lambda m: sky_catalogue.slr_extinction(m, cat, system, extinction_radius)
        return self.sauron.estimate_mag(mags=mags)

    # ------------------------------------------------------------------
    # Calibration set construction (identity-preserving)
    # ------------------------------------------------------------------

    def _calibration_photometry(self, filt_result_table):
        """
        Build the calibration table directly from `ref_id`, which is
        propagated from the isolated/Gaia-matched detection set all the
        way through PSF photometry. This guarantees that the star used
        to predict a catalog magnitude is the same star whose
        instrumental flux was measured, with no re-matching by position
        against a separate, unfiltered position list.
        """
        if 'ref_id' not in filt_result_table.columns:
            return None

        calibration_df = filt_result_table.drop_duplicates(
            subset='ref_id', keep='first'
        ).reset_index(drop=True)

        return calibration_df

    # ------------------------------------------------------------------
    # Magnitude limit
    # ------------------------------------------------------------------

    def magnitude_limit(self, snr_lim=10, mag_limit=19, snr_max=400, grid=24, edge=60, min_fill=0.8):
        """
        Point-source limiting magnitudes of the frame (maglim3, maglim5, maglim10, header MAGLIM3/5/10).

        With the analytic PSF and an error image: the flux error of an optimal PSF-weighted extraction,
        1 / sigma_F^2 = sum(PSF_i^2 / ERR_i^2) over the fit disk (psf_fit_radius_fwhm x FWHM), evaluated on a
        `grid` x `grid` set of source-free positions (sources above 2 x the background rms masked and grown by
        2 FWHM, positions with less than `min_fill` of the disk unmasked skipped, `edge` px from the edges) and taken
        as the median; m_n = zp - 2.5 log10(n x apcorr x sigma_F), apcorr being the aperture correction the zero point
        is defined with. Checked against forced photometry at Gaia positions: the measured S/N = 5 and 10 crossings
        agree with it to 0.03-0.05 mag.

        Without them, the former estimate: a line in log S/N fitted to the calibration stars between snr_lim and
        snr_max and brighter than mag_limit, extrapolated to S/N = 3 and 5 (optimistic by up to several mag).
        """
        self.maglim10 = np.nan
        if self.analytic_psf is not None and self.error is not None:
            sigma_f = self._psf_flux_noise(grid=grid, edge=edge, min_fill=min_fill)
            if np.isfinite(sigma_f) and sigma_f > 0:
                zp = self.zeropoint_results['zp_median']
                apcorr = self.aperture_correction[0] if np.isfinite(self.aperture_correction[0]) else 1.0
                self.sigma_f_psf = sigma_f
                self.maglim3 = zp - 2.5 * np.log10(3 * apcorr * sigma_f)
                self.maglim5 = zp - 2.5 * np.log10(5 * apcorr * sigma_f)
                self.maglim10 = zp - 2.5 * np.log10(10 * apcorr * sigma_f)
                return
        sysmag = self.calibration_df['sysmag'].values
        snr = self.calibration_df['snr'].values
        zps = self.zps

        base = (self._zp_mask & np.isfinite(sysmag) & np.isfinite(snr) &
                np.isfinite(zps))

        if np.nansum(base) < 5:
            raise RuntimeError("Too few calibration stars after ZP masking.")

        mag = sysmag[base] + zps[base]
        snr = snr[base]

        mask = ((mag < mag_limit) & (snr > snr_lim) & (snr < snr_max) & (snr > 1))

        if np.nansum(mask) < 5:
            raise RuntimeError("Too few stars to estimate magnitude limit.")

        mag = mag[mask]
        snr = snr[mask]

        p0 = [-1.0, np.nanmedian(mag)]

        result = minimize(self._maglim_objective, p0, args=(snr, mag))
        snr_model = result.x

        resid = mag - self._fitted_line(snr, snr_model)
        good = ~sigma_clip(resid, sigma=3).mask

        result2 = minimize(self._maglim_objective, snr_model, args=(snr[good], mag[good]))
        self.snr_model = result2.x

        self.maglim5 = self.fitted_line(5)
        self.maglim3 = self.fitted_line(3)

    def _psf_flux_noise(self, grid=24, edge=60, min_fill=0.8):
        """Median over a grid of source-free positions of the flux error of an optimal extraction with the analytic
        PSF, 1 / sqrt(sum(PSF^2 / ERR^2)) over the fit disk (see magnitude_limit). NaN if no position qualifies."""
        from photutils.segmentation import detect_sources
        from photutils.utils import circular_footprint
        psf, fwhm = self.analytic_psf, self.measured_fwhm_px
        data = self.data - getattr(self, 'psf_bkg_surface', 0.0)
        radius = self.psf_fit_radius_fwhm * fwhm
        mask = ~np.isfinite(data)
        segm = detect_sources(np.where(mask, 0, data), 2.0 * float(self.background_rms), npixels=5)
        if segm is not None:
            mask |= segm.make_source_mask(footprint=circular_footprint(max(1, int(round(2 * fwhm)))))
        ny, nx = data.shape
        sig = []
        for x in np.linspace(edge, nx - edge, grid):
            for y in np.linspace(edge, ny - edge, grid):
                pix = analytic_psf._stamp(data, self.error, x, y, radius, mask)
                if pix is None or len(pix[2]) < min_fill * np.pi * radius**2:
                    continue
                xx, yy, _, e = pix
                m = psf.coefficients(x, y) @ psf.basis(xx - x, yy - y)
                sig.append(1.0 / np.sqrt(np.sum(m**2 / e**2)))
        return float(np.nanmedian(sig)) if len(sig) else np.nan

    def _maglim_objective(self, var, snr, mag):
        """Pure objective function -- no side effects on self.snr_model."""
        mod_mag = self._fitted_line(snr, var)
        diff = (mag - mod_mag) ** 2
        return np.nansum(diff)

    @staticmethod
    def _fitted_line(sn, params):
        return params[1] + params[0] * np.log10(sn)

    def fitted_line(self, sn):
        return self._fitted_line(sn, self.snr_model)

    # ------------------------------------------------------------------
    # Zeropoint surface (spatially varying ZP / image rescale)
    # ------------------------------------------------------------------

    def assess_spatial_zeropoint_variation(self, smoother=100):
        """
        Summarise how much the zeropoint varies spatially across the
        frame -- see __init__'s assess_spatial_variation docstring for
        the full reasoning. If `rescale=True` already ran
        (ZP_correction/Recast_image_scale), this REUSES that exact
        surface (self.zp_surface) rather than fitting a second one;
        otherwise it fits its own diagnostic-only surface (self.data is
        never touched by this method itself).

        Sets/returns
        ------------
        self.zp_surface_ptp : float (mag)
            Peak-to-peak range of the surface. The headline "how much
            does the zeropoint vary across this frame" number.
        self.zp_surface_rms : float (mag)
            Standard deviation of the surface -- less sensitive to a
            single noisy corner than ptp.
        self.zp_plane_coeffs : (c0, cx, cy) or None
            Least-squares planar fit to the per-star zeropoints:
            zp(x, y) ~= c0 + cx*x + cy*y. A compact (3-number), always-
            computable alternative to the full surface grid.

        Returns (ptp, rms), or (nan, nan) if there's no successful
        zeropoint result yet, or too few spatially-usable calibration
        stars to fit anything meaningful.
        """
        if self.zeropoint_results is None or self.calibration_df is None:
            return np.nan, np.nan

        if self.zp_surface is not None:
            estimate = self.zp_surface
        else:
            try:
                estimate, _ = self.Fit_surface(mask=None, smoother=smoother)
            except Exception as e:
                logger.warning(f'assess_spatial_zeropoint_variation: Fit_surface failed ({e}); skipping')
                return np.nan, np.nan

        valid = np.isfinite(estimate)
        if valid.sum() < 4:
            return np.nan, np.nan

        ptp = float(np.nanmax(estimate[valid]) - np.nanmin(estimate[valid]))
        rms = float(np.nanstd(estimate[valid]))
        self.zp_surface_ptp = ptp
        self.zp_surface_rms = rms

        # Compact planar fit, straight from the per-star zeropoints
        # (self.zps) -- cheap and always computable given >=4 non-
        # collinear stars, unlike the full griddata surface which needs
        # a denser spatial spread to be trustworthy.
        ind = np.isfinite(self.zps)
        if ind.sum() >= 4:
            x = self.calibration_df['x_fit'].values[ind]
            y = self.calibration_df['y_fit'].values[ind]
            z = self.zps[ind]
            design = np.column_stack([np.ones_like(x), x, y])
            coeffs, *_ = np.linalg.lstsq(design, z, rcond=None)
            self.zp_plane_coeffs = tuple(float(c) for c in coeffs)

        zp_err = self.zeropoint_results['zp_err']
        logger.info(f'Spatial zeropoint variation: ptp={ptp:.4f} mag, rms={rms:.4f} mag '
                    f'(zp_err={zp_err:.4f} mag for reference -- ptp << zp_err means the single '
                    f'ZP header value is fine everywhere on this frame)')

        return ptp, rms

    def get_local_zeropoint(self, x, y, use_plane=False):
        """
        Position-dependent zeropoint estimate, for the (uncommon) case
        where zp_surface_ptp/rms indicated the single header ZP value
        isn't good enough for a specific high-precision measurement.
        Most photometry should just use the header ZP -- see __init__'s
        assess_spatial_variation docstring.

        Parameters
        ----------
        x, y : float or array_like
            Pixel position(s).
        use_plane : bool
            If False (default), smoothly interpolates the full gridded
            surface (self.zp_surface) via `interpolate_zeropoint_surface`
            -- the same surface that's saved to the zp/ output folder
            and (if rescale=True) actually applied to the saved image.
            If True, uses the compact planar fit (self.zp_plane_coeffs)
            instead -- coarser, but always available even when no
            gridded surface exists (rescale=False and Fit_surface was
            never run).

        Returns
        -------
        float or ndarray -- local zeropoint estimate(s), or the plain
        `zeropoint_results['zp_median']` (with a warning) if no spatial
        fit is available at all.
        """
        zp_global = self.zeropoint_results['zp_median'] if self.zeropoint_results else np.nan

        if not use_plane:
            if self.zp_surface is not None:
                return interpolate_zeropoint_surface(self.zp_surface, x, y)
            logger.warning('get_local_zeropoint: no gridded zp_surface available '
                            '(neither rescale=True nor assess_spatial_zeropoint_variation has '
                            'produced one); falling back to the planar fit if available')

        if self.zp_plane_coeffs is None:
            logger.warning('get_local_zeropoint: no planar fit available either '
                            '(assess_spatial_zeropoint_variation has not run); '
                            'returning the global zp_median instead')
            return zp_global
        c0, cx, cy = self.zp_plane_coeffs
        return c0 + cx * np.asarray(x) + cy * np.asarray(y)

    def Fit_surface(self, mask=None, smoother=100, step=2):
        """Smooth zero-point surface from the per-star zero points: linear interpolation between stars (nearest
        outside their hull, flagged 128|4 in the bitmask), then a Gaussian of width `smoother` pixels. The surface is
        built on a grid every `step` pixels and interpolated bilinearly to every pixel; step=1 builds it per pixel."""
        ind = np.isfinite(self.zps)
        if mask is not None:
            ind = ind & mask

        x_data = self.calibration_df['x_fit'].values[ind]
        y_data = self.calibration_df['y_fit'].values[ind]
        z_data = self.zps[ind]
        ny, nx = np.shape(self.data)

        if z_data.size < 4:
            # Not enough points for a meaningful surface; return a flat
            # surface at the median ZP rather than letting griddata fail.
            flat = np.full((ny, nx), np.nanmedian(z_data) if z_data.size else np.nan)
            bitmask = np.full((ny, nx), 128 | 4, dtype=int)
            return flat, bitmask

        step = max(int(step), 1)
        gx, gy = np.arange(0, nx, step), np.arange(0, ny, step)
        xx, yy = np.meshgrid(gx, gy)
        pts = (np.round(x_data), np.round(y_data))
        estimate = griddata(pts, z_data, (xx, yy), method='linear')
        outside = np.isnan(estimate)
        nearest = griddata(pts, z_data, (xx, yy), method='nearest')
        estimate[outside] = nearest[outside]
        estimate = gaussian_filter(estimate, smoother / step)

        if step == 1:
            bitmask = np.where(outside, 128 | 4, 0)
            return estimate, bitmask
        fy, fx = np.mgrid[0:ny, 0:nx] / step
        full = map_coordinates(estimate, [fy, fx], order=1, mode='nearest')
        bitmask = np.where(map_coordinates(outside.astype(float), [fy, fx], order=0, mode='nearest') > 0.5, 128 | 4, 0)
        return full, bitmask

    def ZP_correction(self, sigma=2):
        """Correct the zeropoint for residual spatial (e.g. background/
        flat-field) variation, using the existing self.zps array."""
        # The wide surface only clips outlier stars, so a coarser grid is enough (within 0.002 mag of per pixel).
        tmp, _ = self.Fit_surface(mask=None, smoother=200, step=8)
        x_data = (self.calibration_df['x_fit'].values + 0.5).astype(int)
        y_data = (self.calibration_df['y_fit'].values + 0.5).astype(int)
        diff = (self.zps - tmp[y_data.astype(int), x_data.astype(int)])
        cut = ~sigma_clip(diff, sigma=sigma).mask
        estimate, bitmask = self.Fit_surface(mask=cut, smoother=30, step=2)
        self.zp_surface = estimate
        self.zp_surface_bitmask = bitmask

    def Recast_image_scale(self, newzp=25, set_background=500):
        """
        Recast the image onto a uniform zeropoint scale (ZP=newzp
        everywhere via the fitted zp_surface), then add a constant
        `set_background` offset.

        Why the added offset
        ---------------------
        The recast multiplies (data - floor_val) by a per-pixel scale
        factor derived from the zeropoint surface, then adds floor_val
        back. Background-dominated (near-zero, or slightly negative
        after sky subtraction) pixels can end up negative after that
        scaling -- which then breaks anything downstream expecting
        positive flux (e.g. -2.5*log10(flux), or a simple SNR ratio).
        Adding a fixed positive offset AFTER the rescale shifts the
        whole frame comfortably positive without changing any pixel's
        flux RELATIVE to any other (a constant additive shift, not a
        multiplicative one) -- relative photometry between any two
        pixels/stars in the frame is completely unaffected; this is
        purely a "make raw pixel values usable directly" convenience.
        The value used is recorded (self.set_background_value, written
        to the FITS header as SETBKG by core_reduction.py) specifically
        so it can be subtracted back out by anyone who needs the true,
        offset-free recast flux scale.

        Parameters
        ----------
        newzp : float
            Target uniform zeropoint (mag) for every pixel after the
            recast.
        set_background : float
            Constant flux offset added after rescaling.
        """
        if self.image_floor is not None:
            floor_val = np.nanmedian(self.image_floor)
        else:
            floor_val = np.nanmedian(self.data)

        scale = 10 ** ((self.zp_surface - newzp) / -2.5)
        new_image = ((self.data - floor_val) * scale) + floor_val
        new_image = new_image + set_background

        self.data = new_image
        if self.error is not None:
            self.error = self.error * scale
        self.set_background_value = set_background
        self.recast_floor_value = float(floor_val)   # added back unscaled: written to the header as FLOOR
        self.recast_newzp = newzp

    # ------------------------------------------------------------------
    # Saturation
    # ------------------------------------------------------------------

    def is_saturated_star(self, x, y, box=11, sat_level=45000, frac=0.10):
        cutout = Cutout2D(self.data, position=(x, y), size=(box, box), mode='partial', fill_value=np.nan).data

        if cutout is None:
            return True

        npix = np.isfinite(cutout).sum()
        if npix == 0:
            return True

        sat_frac = np.nansum(cutout > sat_level) / npix
        return sat_frac >= frac

    # ------------------------------------------------------------------
    # Zeropoint estimation (weighted)
    # ------------------------------------------------------------------

    def estimate_zeropoint(self, mag_limit=19.0, sigma=3.0, maxiters=5):
        """
        Robust, inverse-variance-weighted photometric zeropoint estimation.

        Per-star zeropoint:  zp_i = pred_mag_i - sysmag_i
        Per-star weight:     w_i  = 1 / (sysmag_err_i^2 + pred_mag_err_i^2)

        If catalog magnitude errors are unavailable (calibrimbore's
        `estimate_mag` not returning them), falls back to weighting by
        instrumental magnitude error alone -- still a strict improvement
        over unweighted, since it stops faint/noisy stars contributing
        equally to bright/precise ones.

        zp_err is the standard error of the weighted mean over the
        clipped stars, sqrt(1 / sum w_i), multiplied by the square root of
        the reduced chi-square of the residuals when that exceeds 1 (the
        stars scatter more than their errors allow, e.g. catalogue or
        colour-term errors). No floor is added.

        Returns
        -------
        results : dict with zp_median, zp_sigma, zp_err, zp_chi2nu, N_eff.
        (Field name `zp_median` is kept for backward compatibility even
        though the estimator is now weighted-mean-based, not a simple
        median; downstream code/headers referencing `zp_median` need no
        changes.)
        """
        zps_og = self.pred_mag - self.calibration_df['sysmag'].values
        zps_og = np.asarray(zps_og, dtype=float)

        sysmag_err = self.calibration_df['sysmag_err'].values
        if self.pred_mag_err is not None:
            pred_err = np.asarray(self.pred_mag_err, dtype=float)
        else:
            pred_err = np.zeros_like(zps_og)

        zp_errs_og = np.sqrt(sysmag_err ** 2 + pred_err ** 2)
        # Guard against zero/non-finite per-star errors swamping the
        # weighted mean with infinite weight.
        zp_errs_og = np.where(
            np.isfinite(zp_errs_og) & (zp_errs_og > 1e-6), zp_errs_og, np.nan
        )

        self.pred_mag = np.asarray(self.pred_mag, dtype=float)
        good = ((self.pred_mag < mag_limit) & np.isfinite(self.pred_mag) &
                np.isfinite(zps_og) & np.isfinite(zp_errs_og))

        self.zps = np.full_like(zps_og, np.nan, dtype=float)
        self.zps[good] = zps_og[good]
        self._zp_mask = good

        if np.nansum(good) < 5:
            logger.warning("Too few calibration stars after magnitude cut.")
            self.zeropoint_results = None
            return

        zp, zp_sigma, n_eff, keep_mask, zp_err, chi2nu, s_int = self._weighted_clipped_zeropoint(
            zps_og[good], zp_errs_og[good], sigma=sigma, maxiters=maxiters, intrinsic=self.zp_intrinsic_scatter,
        )

        if n_eff < 5:
            logger.warning("Too few calibration stars after clipping.")
            self.zeropoint_results = None
            return

        results = {
            "zp_median": zp, "zp_sigma": zp_sigma, "zp_err": zp_err,
            "zp_chi2nu": chi2nu, "N_eff": n_eff, "zp_sint": s_int,
        }
        self.zeropoint_results = results

    def _aperture_magnitudes(self, mag_limit=19.0, sigma=3.0, maxiters=5):
        """
        Calibrated aperture magnitudes (mag_ap, mag_ap_err) for the
        calibration table, with their own zero point (zp_ap, zp_ap_err)
        fitted to the catalogue magnitudes exactly as estimate_zeropoint
        does for the PSF magnitudes, on the aperture fluxes (flux_ap,
        flux_ap_err) measured with the ERR map.
        """
        df = self.calibration_df
        with np.errstate(divide='ignore', invalid='ignore'):
            sysmag_ap = -2.5 * np.log10(df['flux_ap'].values)
            sysmag_ap_err = 2.5 / np.log(10) * df['flux_ap_err'].values / df['flux_ap'].values
        pred = np.asarray(self.pred_mag, dtype=float)
        pred_err = (np.asarray(self.pred_mag_err, dtype=float) if self.pred_mag_err is not None
                    else np.zeros_like(pred))
        zps = pred - sysmag_ap
        errs = np.sqrt(sysmag_ap_err ** 2 + pred_err ** 2)
        good = (np.isfinite(zps) & np.isfinite(errs) & (errs > 1e-6) & (pred < mag_limit))
        if good.sum() < 5:
            return
        zp, zp_sigma, n, _, zp_err, chi2nu, s_int = self._weighted_clipped_zeropoint(
            zps[good], errs[good], sigma=sigma, maxiters=maxiters, intrinsic=self.zp_intrinsic_scatter)
        self.zeropoint_results_ap = {'zp_median': zp, 'zp_sigma': zp_sigma, 'zp_err': zp_err,
                                     'zp_chi2nu': chi2nu, 'N_eff': n, 'zp_sint': s_int}
        df['sysmag_ap'] = sysmag_ap
        df['mag_ap'] = sysmag_ap + zp
        df['mag_ap_err'] = np.sqrt(sysmag_ap_err ** 2 + zp_err ** 2)
        df['zp_ap'] = zp
        df['zp_ap_err'] = zp_err

    # ------------------------------------------------------------------
    # Cosmic ray cleaning
    # ------------------------------------------------------------------

    def _clean_cosmics(self):
        # astroscrappy builds its noise model from the data, the gain and
        # the read noise unless given the variance. The frame here is
        # already sky subtracted, so with the ERR map its variance (ADU^2)
        # and the gain are passed; otherwise its defaults apply.
        kwargs = dict(sigclip=4.5, sigfrac=0.3, objlim=5.0, cleantype='medmask')
        gain = self.header.get('GAIN') if self.header is not None else None
        if self.cosmic_noise_from_error and self.error is not None and gain is not None:
            kwargs.update(invar=np.ascontiguousarray(np.nan_to_num(self.error, nan=np.nanmax(self.error)) ** 2,
                                                     dtype=np.float32),
                          gain=float(gain))
        mask, clean = astroscrappy.detect_cosmics(self.data, **kwargs)
        self.cosmic_mask = mask
        self.data = clean

    @staticmethod
    def _weighted_clipped_zeropoint(zps, zp_errs, sigma=3.0, maxiters=5, intrinsic=True):
        """
        Weighted mean of the per-star zero points with iterative clipping.

        intrinsic=True (default): weights 1/(err^2 + s^2), where the intrinsic scatter s (catalogue and colour
        errors, the same for every star) is set so the reduced chi-square of the kept stars is 1 (s = 0 if it is
        already below 1); stars more than `sigma` x sqrt(err^2 + s^2) from the mean are clipped. Without s the
        brightest stars, whose photometric errors are far below the catalogue scatter, carry nearly all the weight,
        and the zero point follows their catalogue errors from frame to frame.
        intrinsic=False: weights 1/err^2, clipped at `sigma` x the robust scatter (mad_std) of the residuals, and
        the standard error scaled by sqrt(chi2nu) when chi2nu > 1.

        Returns (zp, zp_sigma, n, mask, zp_err, chi2nu, s): the weighted mean, the robust scatter of the kept
        residuals, the number kept, the input finiteness mask, the standard error of the weighted mean, the reduced
        chi-square of the kept residuals with the photometric errors alone, and the intrinsic scatter (0 when
        intrinsic=False).
        """
        zps = np.asarray(zps, dtype=float)
        zp_errs = np.asarray(zp_errs, dtype=float)

        mask = np.isfinite(zps) & np.isfinite(zp_errs) & (zp_errs > 0)
        zps = zps[mask]
        zp_errs = zp_errs[mask]

        if zps.size == 0:
            return np.nan, np.nan, 0, mask, np.nan, np.nan, np.nan

        if intrinsic:
            keep = np.ones(zps.size, bool)
            s_int = 0.0
            for _ in range(maxiters):
                d, e = zps[keep], zp_errs[keep]
                w = 1.0 / e**2
                m = np.sum(w * d) / np.sum(w)
                if keep.sum() > 1 and np.sum(w * (d - m)**2) / (keep.sum() - 1) > 1:
                    lo, hi = 0.0, max(np.ptp(d), 1e-6)
                    for _ in range(50):
                        s_int = 0.5 * (lo + hi)
                        w = 1.0 / (e**2 + s_int**2)
                        m = np.sum(w * d) / np.sum(w)
                        lo, hi = (s_int, hi) if np.sum(w * (d - m)**2) / (keep.sum() - 1) > 1 else (lo, s_int)
                else:
                    s_int = 0.0
                w_all = 1.0 / (zp_errs**2 + s_int**2)
                m = np.sum(w_all[keep] * zps[keep]) / np.sum(w_all[keep])
                new_keep = np.abs(zps - m) < sigma * np.sqrt(zp_errs**2 + s_int**2)
                if np.array_equal(new_keep, keep):
                    break
                keep = new_keep
            d, e = zps[keep], zp_errs[keep]
            w = 1.0 / (e**2 + s_int**2)
            zp = np.sum(w * d) / np.sum(w)
            resid = d - zp
            n_eff = d.size
            zp_sigma = mad_std(resid) if n_eff > 1 else 0.0
            zp_err = np.sqrt(1.0 / np.sum(w))
            chi2nu = np.sum(resid**2 / e**2) / (n_eff - 1) if n_eff > 1 else np.nan
            return zp, zp_sigma, n_eff, mask, zp_err, chi2nu, s_int

        weights = 1.0 / zp_errs ** 2

        zp = zps[0]
        for _ in range(maxiters):
            zp = np.sum(weights * zps) / np.sum(weights)
            resid = zps - zp
            std = mad_std(resid) if resid.size > 1 else 0.0

            if std == 0 or not np.isfinite(std):
                break

            keep = np.abs(resid) < sigma * std
            if keep.all():
                break

            zps = zps[keep]
            zp_errs = zp_errs[keep]
            weights = 1.0 / zp_errs ** 2

        zp = np.sum(weights * zps) / np.sum(weights)
        resid = zps - zp
        zp_sigma = mad_std(resid) if resid.size > 1 else 0.0
        n_eff = zps.size

        zp_err = np.sqrt(1.0 / np.sum(weights))
        chi2nu = np.sum(weights * resid ** 2) / (n_eff - 1) if n_eff > 1 else np.nan
        if np.isfinite(chi2nu) and chi2nu > 1:
            zp_err = zp_err * np.sqrt(chi2nu)

        return zp, zp_sigma, n_eff, mask, zp_err, chi2nu, 0.0
