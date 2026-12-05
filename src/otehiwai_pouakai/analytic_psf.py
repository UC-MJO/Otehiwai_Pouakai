"""
Analytic PSF: a sum of Gaussians of several widths, each multiplied by a 2-D polynomial (the kernel basis of
HOTPANTS, Becker 2015, after Alard & Lupton 1998), fitted to bright stars by weighted linear least squares. The
coefficients can vary as a polynomial in detector position. Stars are then fitted for position and flux with the
model, weighted by the error image.
"""
import numpy as np
import pandas as pd
from scipy.optimize import least_squares


def _gauss_moment(n):
    """Integral of t**n exp(-t**2/2) over the real line."""
    if n % 2:
        return 0.0
    return np.sqrt(2 * np.pi) * np.prod(np.arange(n - 1, 0, -2, dtype=float))


class GaussPolyPSF:
    """
    PSF(u, v; X, Y) = sum_k sum_{i+j<=d_k} c_kij(X, Y) (u/s_k)^i (v/s_k)^j exp(-(u^2+v^2)/(2 s_k^2)), normalised to
    unit integral within `norm_radius` pixels (the region the fit constrains; None integrates over the plane), where s_k = widths[k] * sigma, d_k = degrees[k], and each c_kij is a polynomial of order
    `spatial_order` in the detector position (X, Y) scaled to [-1, 1] over `shape` (ny, nx).
    """

    def __init__(self, sigma, shape, widths=(0.5, 1.0, 2.0, 4.0), degrees=(4, 4, 2, 0), spatial_order=0,
                 norm_radius=None, norm_oversample=5):
        self.sigma = float(sigma)
        self.shape = shape
        self.s = np.asarray(widths, float) * self.sigma
        self.degrees = tuple(degrees)
        self.terms = [(k, i, j) for k, d in enumerate(self.degrees) for i in range(d + 1) for j in range(d + 1 - i)]
        self.spatial_order = int(spatial_order)
        self.sterms = [(p, q) for p in range(self.spatial_order + 1) for q in range(self.spatial_order + 1 - p)]
        if norm_radius is None:
            self.term_int = np.array([self.s[k]**2 * _gauss_moment(i) * _gauss_moment(j) for k, i, j in self.terms])
        else:
            h = 1.0 / norm_oversample
            g = np.arange(-norm_radius, norm_radius + h / 2, h)
            u, v = np.meshgrid(g, g)
            inside = u**2 + v**2 <= norm_radius**2
            self.term_int = self.basis(u[inside], v[inside]).sum(axis=1) * h**2
        self.coeff = None

    def basis(self, u, v):
        """Basis terms at offsets (u, v) from the star centre: array (n_terms, n_pix)."""
        out = np.empty((len(self.terms), np.size(u)))
        n = 0
        for k, d in enumerate(self.degrees):
            s = self.s[k]
            us, vs = u / s, v / s
            g = np.exp(-0.5 * (us**2 + vs**2))
            for i in range(d + 1):
                for j in range(d + 1 - i):
                    out[n] = us**i * vs**j * g
                    n += 1
        return out

    def spatial(self, X, Y):
        """Spatial polynomial terms at detector position (X, Y)."""
        ny, nx = self.shape
        x, y = 2 * X / (nx - 1) - 1, 2 * Y / (ny - 1) - 1
        return np.array([x**p * y**q for p, q in self.sterms])

    def coefficients(self, X, Y):
        """Basis coefficients at (X, Y), normalised so the PSF integrates to 1."""
        a = self.spatial(X, Y) @ self.coeff
        return a / (a @ self.term_int)

    def evaluate(self, u, v, X, Y):
        return self.coefficients(X, Y) @ self.basis(u, v)

    def fit(self, data, error, x, y, flux, radius, clip=5.0, mask=None):
        """
        Fit the coefficients to stars at (x, y) with fluxes `flux` (any common scale), using the pixels within
        `radius` of each star, weighted by `error`; one pass of `clip`-sigma pixel rejection.
        """
        rows, targets = [], []
        for xc, yc, f in zip(x, y, flux):
            pix = _stamp(data, error, xc, yc, radius, mask)
            if pix is None:
                continue
            xx, yy, d, e = pix
            b = self.basis(xx - xc, yy - yc)
            sp = self.spatial(xc, yc)
            rows.append((f / e)[:, None] * np.einsum('l,mp->plm', sp, b).reshape(len(d), -1))
            targets.append(d / e)
        A, t = np.vstack(rows), np.concatenate(targets)
        sol = np.linalg.lstsq(A, t, rcond=None)[0]
        r = t - A @ sol
        good = np.abs(r) < clip * 1.4826 * np.median(np.abs(r))
        sol = np.linalg.lstsq(A[good], t[good], rcond=None)[0]
        self.coeff = sol.reshape(len(self.sterms), len(self.terms))
        return self


def _stamp(data, error, xc, yc, radius, mask=None):
    """Pixels within `radius` of (xc, yc): x, y, data, error; None if the circle leaves the image."""
    ny, nx = data.shape
    r = int(np.ceil(radius))
    x0, y0 = int(round(xc)), int(round(yc))
    if x0 - r < 0 or y0 - r < 0 or x0 + r >= nx or y0 + r >= ny:
        return None
    yy, xx = np.mgrid[y0 - r:y0 + r + 1, x0 - r:x0 + r + 1]
    d, e = data[yy, xx], error[yy, xx]
    ok = ((xx - xc)**2 + (yy - yc)**2 <= radius**2) & np.isfinite(d) & np.isfinite(e) & (e > 0)
    if mask is not None:
        ok &= ~mask[yy, xx]
    if ok.sum() < 10:
        return None
    return xx[ok].astype(float), yy[ok].astype(float), d[ok], e[ok]


def fit_star(data, error, psf, xc, yc, flux0, radius, mask=None, background=False, prior=None):
    """
    Weighted least-squares fit of x, y, flux (and a constant background if `background`) of one star with `psf`,
    starting at (xc, yc). `prior` = (x_p, y_p, sigma) adds a Gaussian prior of width sigma pixels on the position
    about (x_p, y_p). Returns x, y, flux, flux_err (from the covariance of the weighted fit, prior included), reduced
    chi-square of the pixels and pixel count.
    """
    pix = _stamp(data, error, xc, yc, radius, mask)
    if pix is None or not np.isfinite(flux0):
        return (np.nan,) * 6
    xx, yy, d, e = pix
    a = psf.coefficients(xc, yc)

    def resid(p):
        m = p[2] * (a @ psf.basis(xx - p[0], yy - p[1]))
        if background:
            m = m + p[3]
        r = (d - m) / e
        if prior is not None:
            r = np.concatenate([r, [(p[0] - prior[0]) / prior[2], (p[1] - prior[1]) / prior[2]]])
        return r

    p0 = [xc, yc, flux0 if flux0 > 0 else np.sum(d)] + ([0.0] if background else [])
    try:
        res = least_squares(resid, p0, method='lm', x_scale=[1, 1, max(abs(p0[2]), 1.0)] + ([1.0] if background else []))
    except Exception:
        return (np.nan,) * 6
    J = res.jac
    try:
        cov = np.linalg.inv(J.T @ J)
        ferr = np.sqrt(cov[2, 2])
    except np.linalg.LinAlgError:
        ferr = np.nan
    dof = max(len(d) - len(p0), 1)
    return res.x[0], res.x[1], res.x[2], ferr, np.sum(res.fun[:len(d)]**2) / dof, len(d)


def build_and_fit(data, error, psf_x, psf_y, psf_flux, x, y, flux0, fwhm, widths=(0.5, 1.0, 2.0, 4.0),
                  degrees=(4, 4, 2, 0), spatial_order=0, build_radius_fwhm=2.0, fit_radius_fwhm=1.5, n_iter=3,
                  mask=None, background=False, x_cat=None, y_cat=None, psf_x_cat=None, psf_y_cat=None,
                  min_wcs_stars=5):
    """
    Build a GaussPolyPSF from the stars at (psf_x, psf_y) and fit every star at (x, y) with it.

    The model stars start at their given positions and fluxes (`psf_flux`, e.g. aperture fluxes); each of `n_iter`
    passes refits the model and then those stars' positions and fluxes with it.

    With catalogue positions (x_cat, y_cat for every star, psf_x_cat, psf_y_cat for the model stars, e.g. Gaia
    through the frame WCS), the position of each star is fitted with a Gaussian prior about its catalogue position
    plus the median offset of the model stars from theirs (the model centre is defined only up to a shift); the prior
    width is the WCS uncertainty, the robust scatter of the model stars' fitted positions about their catalogue
    positions (both axes pooled). The offset and width are stored as psf.wcs_offset and psf.wcs_sigma (None without
    catalogue positions or with fewer than `min_wcs_stars` model stars).

    Returns the model and a DataFrame with x_init, y_init, x_fit, y_fit, flux_fit, flux_err, chi2nu and npix for
    every star in (x, y).
    """
    sigma = fwhm / (2 * np.sqrt(2 * np.log(2)))
    psf = GaussPolyPSF(sigma, data.shape, widths=widths, degrees=degrees, spatial_order=spatial_order,
                       norm_radius=build_radius_fwhm * fwhm)
    bx, by, bf = np.array(psf_x, float), np.array(psf_y, float), np.array(psf_flux, float)
    for it in range(n_iter):
        psf.fit(data, error, bx, by, bf, build_radius_fwhm * fwhm, mask=mask)
        if it < n_iter - 1:
            fits = [fit_star(data, error, psf, *p, build_radius_fwhm * fwhm, mask=mask) for p in zip(bx, by, bf)]
            fx, fy, ff = (np.array([f[i] for f in fits]) for i in range(3))
            ok = np.isfinite(fx) & np.isfinite(ff) & (ff > 0) & (np.hypot(fx - bx, fy - by) < 1.5)
            bx, by, bf = fx[ok], fy[ok], ff[ok]
    psf.wcs_offset, psf.wcs_sigma = None, None
    priors = [None] * len(x)
    if x_cat is not None and psf_x_cat is not None:
        fits = [fit_star(data, error, psf, *p, build_radius_fwhm * fwhm, mask=mask)
                for p in zip(psf_x, psf_y, psf_flux)]
        dx = np.array([f[0] for f in fits]) - np.asarray(psf_x_cat, float)
        dy = np.array([f[1] for f in fits]) - np.asarray(psf_y_cat, float)
        ok = np.isfinite(dx) & np.isfinite(dy)
        if ok.sum() >= min_wcs_stars:
            ox, oy = np.median(dx[ok]), np.median(dy[ok])
            r = np.concatenate([dx[ok] - ox, dy[ok] - oy])
            psf.wcs_offset = (float(ox), float(oy))
            psf.wcs_sigma = float(1.4826 * np.median(np.abs(r)))
            xp, yp = np.asarray(x_cat, float) + ox, np.asarray(y_cat, float) + oy
            priors = [(a, b, psf.wcs_sigma) if np.isfinite(a) and np.isfinite(b) else None for a, b in zip(xp, yp)]
            x, y = np.where(np.isfinite(xp), xp, x), np.where(np.isfinite(yp), yp, y)
    fits = [fit_star(data, error, psf, xi, yi, fi, fit_radius_fwhm * fwhm, mask=mask, background=background, prior=pr)
            for xi, yi, fi, pr in zip(x, y, flux0, priors)]
    out = pd.DataFrame(fits, columns=['x_fit', 'y_fit', 'flux_fit', 'flux_err', 'chi2nu', 'npix'])
    out.insert(0, 'y_init', np.asarray(y, float))
    out.insert(0, 'x_init', np.asarray(x, float))
    return psf, out
