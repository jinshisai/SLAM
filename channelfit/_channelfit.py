# -*- coding: utf-8 -*-
"""
This script makes model channel maps from the observed mom0 by assuming 2D velocity pattern.
The main class ChannelFit can be imported to do each steps separately.
"""

from typing import Any

import numpy as np
from numba import njit
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse
from astropy.io import fits
from astropy import constants, units, wcs
from scipy.signal import convolve
from scipy.interpolate import RegularGridInterpolator as RGI
from scipy.optimize import curve_fit
from scipy.special import erf
import warnings
from tqdm import tqdm
from utils import emcee_corner, ReadFits, keyword_aliases, rot

warnings.simplefilter('ignore', RuntimeWarning)

GG = constants.G.si.value
M_sun = constants.M_sun.si.value
au = units.au.to('m')
vunit = np.sqrt(GG * M_sun / au) * 1e-3


@njit(cache=True, error_model='numpy')
def _accumulate_surface(cube, velocities, surface_x, grid_y, channels,
                        profile, dv, profile_spacing, sqrt_mass,
                        rc, intensity_power, envelope_intensity, velocity_offset,
                        nq1, nq3):
    """Accumulate one surface without channel-sized temporary arrays.

    Keep IEEE arithmetic (no fastmath) and the NumPy implementation's
    truncation, clipping, operation order, and nan_to_num behavior for
    finite profile indices below 2**63. Nonfinite indices and indices
    at or above 2**63 contribute no emission.

    Coarser-layer centers are left untouched: get_Iunif replaces them with
    averaged finer-layer emission after all surfaces have been accumulated.
    """
    last = len(profile) - 1
    largest = np.finfo(np.float64).max
    # Integer exponents use a different Numba power implementation that can
    # raise at radius=0. Floating powers retain NumPy's IEEE inf/NaN behavior.
    power = float(intensity_power)
    for layer in range(surface_x.shape[0]):
        for y in range(surface_x.shape[1]):
            for x in range(surface_x.shape[2]):
                if (layer < surface_x.shape[0] - 1
                        and nq1 <= y < nq3 and nq1 <= x < nq3):
                    continue
                radius = np.hypot(surface_x[layer, y, x], grid_y[layer, y, x])
                velocity = velocities[layer, y, x] * sqrt_mass
                radial_weight = radius ** (-power) if power != 0 else 1.0
                for channel in range(len(channels)):
                    index = ((channels[channel] - velocity - velocity_offset)
                             / dv / profile_spacing + last // 2 + 0.5)
                    if not np.isfinite(index) or index >= 9223372036854775808.0:
                        continue
                    # Preserve truncation and endpoint clipping otherwise.
                    if index < 0:
                        i = 0
                    else:
                        i = min(int(index), last)
                    value = profile[i]
                    if not radius < rc:
                        value = value * envelope_intensity
                    value = value / (envelope_intensity + 1)
                    if intensity_power != 0:
                        value = value * radial_weight
                    if np.isnan(value):
                        value = 0.0
                    elif np.isinf(value):
                        value = largest if value > 0 else -largest
                    cube[channel, layer, y, x] += value


@njit(cache=True)
def _apply_bilinear_mapping(values, iy0, iy1, ix0, ix1, weights,
                            outside, nans, output):
    """Apply one spatial mapping to every channel without fastmath."""
    for channel in range(values.shape[0]):
        for pixel in range(len(iy0)):
            if nans[pixel]:
                output[channel, pixel] = np.nan
            elif outside[pixel]:
                output[channel, pixel] = 0.
            else:
                output[channel, pixel] = (
                    values[channel, iy0[pixel], ix0[pixel]] * weights[0, pixel]
                    + values[channel, iy0[pixel], ix1[pixel]] * weights[1, pixel]
                    + values[channel, iy1[pixel], ix0[pixel]] * weights[2, pixel]
                    + values[channel, iy1[pixel], ix1[pixel]] * weights[3, pixel]
                )


def _bilinear_mapping(yaxis, xaxis, query_y, query_x):
    """Build indices/weights with RGI's inclusive bounds and zero fill."""
    def axis_mapping(axis, query):
        # RGI converts axes and evaluation coordinates to double precision.
        axis = np.asarray(axis, dtype=np.float64)
        ascending = np.all(np.diff(axis) > 0)
        descending = np.all(np.diff(axis) < 0)
        if not (ascending or descending):
            raise ValueError('Interpolation axes must be strictly monotonic.')
        grid = axis if ascending else axis[::-1]
        safe = np.where(np.isfinite(query), query, grid[0])
        lower = np.searchsorted(grid, safe, side='right') - 1
        lower = lower.clip(0, len(grid) - 2)
        fraction = (safe - grid[lower]) / (grid[lower + 1] - grid[lower])
        outside = (query < grid[0]) | (query > grid[-1])
        if ascending:
            return lower, lower + 1, fraction, outside
        return len(grid) - 1 - lower, len(grid) - 2 - lower, fraction, outside

    # Offsets have already been subtracted, preserving NumPy's original
    # subtraction precision before matching RGI's coordinate conversion.
    qy = np.asarray(query_y, dtype=np.float64).ravel()
    qx = np.asarray(query_x, dtype=np.float64).ravel()
    iy0, iy1, fy, outside_y = axis_mapping(yaxis, qy)
    ix0, ix1, fx, outside_x = axis_mapping(xaxis, qx)
    weights = np.array([(1-fy)*(1-fx), (1-fy)*fx, fy*(1-fx), fy*fx])
    return (iy0, iy1, ix0, ix1, weights, outside_y | outside_x,
            np.isnan(qy) | np.isnan(qx))


def avefour(a: np.ndarray) -> np.ndarray:
    """Average adjacent 2-by-2 spatial pixels in a cube.

    Args:
        a (numpy.ndarray): Array with shape (nchannel, ny, nx). Both spatial
            dimensions must be even.

    Returns:
        numpy.ndarray: Averaged array with shape (nchannel, ny / 2, nx / 2).
    """
    b = (a[:, 0::2, 0::2] + a[:, 0::2, 1::2]
         + a[:, 1::2, 0::2] + a[:, 1::2, 1::2]) / 4.
    return b


@keyword_aliases(sigma='rms', threshold='cutoff')
def makemom012(d: np.ndarray, v: np.ndarray, rms: float,
               cutoff: float = 3) -> dict[str, np.ndarray | float]:
    """Calculate integrated intensity, mean velocity, and velocity dispersion.

    Args:
        d (numpy.ndarray): Channel cube with shape (len(v), ny, nx).
        v (numpy.ndarray): Increasing channel velocities, assumed uniformly
            spaced. Their units set the velocity units of the output maps.
        rms (float): RMS noise per channel in the same intensity units as d.
        cutoff (float, optional): Noise multiplier for masking moments 1
            and 2 in both channel intensity and integrated intensity.
            Moment 0 uses all channels. Defaults to 3.

    Returns:
        dict: Maps under ``mom0``, ``mom1``, and ``mom2``, and the integrated
        intensity noise under ``sigma_mom0``. Masked moments 1 and 2 are NaN.
    """
    dmasked = np.nan_to_num(d)
    dv = np.min(v[1:] - v[:-1])
    mom0 = np.sum(dmasked, axis=0) * dv
    sigma_mom0 = rms * dv * np.sqrt(len(d))
    dmasked[dmasked < cutoff * rms] = 0
    dsum = np.sum(dmasked, axis=0)
    with np.errstate(divide='ignore', invalid='ignore'):
        mom1 = np.sum(dmasked * v[:, None, None], axis=0) / dsum
        Iv2 = np.sum(dmasked * (v[:, None, None] - mom1)**2, axis=0)
        mom2 = np.sqrt(Iv2 / dsum)
    mom1[mom0 < cutoff * sigma_mom0] = np.nan
    mom2[mom0 < cutoff * sigma_mom0] = np.nan
    return {'mom0': mom0, 'mom1': mom1, 'mom2': mom2,
            'sigma_mom0': sigma_mom0}


def cosine_taper_2d(f: np.ndarray, x: np.ndarray, y: np.ndarray,
                    length: float) -> np.ndarray:
    """Apply a cosine taper to the edges of a 2D image.

    Args:
        f (numpy.ndarray): 2D image with shape (len(y), len(x)).
        x (numpy.ndarray): 1D coordinates along the x axis.
        y (numpy.ndarray): 1D coordinates along the y axis.
        length (float): Taper width at each edge, in the same units as x
            and y. Must be finite and positive. The same physical width is
            used along both axes. If the taper regions overlap, the weights
            remain symmetric but do not reach one, and a warning is issued.

    Returns:
        numpy.ndarray: Tapered 2D image.

    Raises:
        ValueError: If length is not finite and positive.
    """

    if not np.isfinite(length) or length <= 0:
        raise ValueError('Taper length must be finite and positive.')
    if 2 * length > min(x.max() - x.min(), y.max() - y.min()):
        warnings.warn(
            'The edge-taper regions overlap. Even the image center is '
            'attenuated; use a wider input image.',
            stacklevel=2,
        )

    def taper_1d(coord: np.ndarray) -> np.ndarray:
        """Calculate cosine weights from the nearest edge of an axis.

        Args:
            coord (numpy.ndarray): 1D coordinates in the same units as length.

        Returns:
            numpy.ndarray: Symmetric weights between zero and one, using the
            enclosing function's taper length.
        """
        cmin = coord.min()
        cmax = coord.max()
        dist = np.minimum(coord - cmin, cmax - coord)
        return 0.5 * (1.0 - np.cos(np.pi * np.clip(dist / length, 0, 1)))

    wx = taper_1d(x)
    wy = taper_1d(y)
    taper = wy[:, None] * wx[None, :]
    return f * taper


@keyword_aliases(sigma='rms', threshold='cutoff')
def clean(data: np.ndarray, beam: np.ndarray, rms: float,
          cutoff: float = 2, gain: float = 0.01,
          weakestcomponent: float = 0.3,
          savetxt: str | None = None, loadtxt: str | None = None) -> np.ndarray:
    """Deconvolve an image by iteratively subtracting positive beam components.

    Args:
        data (numpy.ndarray): 2D image to deconvolve.
        beam (numpy.ndarray): 2D beam kernel whose sum gives the beam area
            in pixels.
        rms (float): RMS noise in the same units as data.
        cutoff (float, optional): Stop when the residual peak is below
            this multiple of rms. Defaults to 2.
        gain (float, optional): Fraction of the residual peak removed per
            iteration, subject to weakestcomponent. Defaults to 0.01.
        weakestcomponent (float, optional): Minimum subtraction amplitude
            in units of rms before beam-area normalization. Defaults to 0.3.
        savetxt (str or None, optional): Output text file for the deconvolved
            image. Defaults to None.
        loadtxt (str or None, optional): Text file to load instead of running
            deconvolution. Returns immediately when supplied. Defaults to None.

    Returns:
        numpy.ndarray: CLEAN components plus the residual divided by the
        beam area, or the loaded image.
    """
    if loadtxt is not None:
        print(f'Load deconvolved moment 0 from {loadtxt}.')
        cleancomponent = np.loadtxt(loadtxt)
        return cleancomponent

    shape = np.shape(data)
    cleancomponent = data * 0
    cleanresidual = data * 1
    beamarea = np.sum(beam)  # pixel/beam
    cc0 = np.zeros_like(data)
    residual_rms = 10000 * rms
    for i in range(10000000):
        if i == 10000000 - 1:
            print('\n10,000,000 iterations achived in CLEAN.')
            break
        if (peak := np.nanmax(cleanresidual)) < cutoff * rms:
            print('\nThreshold achieved in CLEAN. '
                  f'(rms={residual_rms / rms:.2f}rms, '
                  f'peak={peak / rms:.2f}rms)')
            break
        print(f'\rCLEAN reached {peak / rms:.2f}rms in Moment 0.  ', end='')
        ip, jp = np.unravel_index(np.nanargmax(cleanresidual), shape)
        cc = cc0 * 1  # for deep copy
        lp = cleanresidual[ip, jp]
        cc[ip, jp] = max(gain * lp, weakestcomponent * rms) / beamarea  # Jy/pixel
        newresidual = cleanresidual - convolve(cc, beam, mode='same')
        residual_rms = np.sqrt(np.nanmean(newresidual**2))
        cleancomponent = cleancomponent + cc
        cleanresidual = newresidual
    cleancomponent = cleancomponent + cleanresidual / beamarea
    if savetxt is not None:
        np.savetxt(savetxt, cleancomponent)
    return cleancomponent


@keyword_aliases(sigma='rms')
def modeldeconvolve(data: np.ndarray, x: np.ndarray, y: np.ndarray,
                    bmaj: float, bmin: float, bpa: float, rms: float,
                    savetxt: str | None = None, loadtxt: str | None = None,
                    direct: bool = False, progressbar: bool = True
                    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Fit a nonnegative intensity grid convolved with a Gaussian beam.

    Args:
        data (numpy.ndarray): 2D image with shape (len(y), len(x)).
        x (numpy.ndarray): Uniformly spaced x coordinates.
        y (numpy.ndarray): Uniformly spaced y coordinates, in the units of x.
        bmaj (float): Beam major-axis FWHM in coordinate units. Must span at
            least two y pixels for the model-grid stride to be nonzero.
        bmin (float): Beam minor-axis FWHM in coordinate units. Must span at
            least two x pixels for the model-grid stride to be nonzero.
        bpa (float): Beam position angle in degrees.
        rms (float): RMS noise in the same units as data, used by the
            iterative fit for thresholding and uncertainties.
        savetxt (str or None, optional): Text file for the flattened fitted
            model-grid intensities. Defaults to None.
        loadtxt (str or None, optional): Text file containing model-grid
            intensities to use instead of fitting. Defaults to None.
        direct (bool, optional): Fit all grid intensities jointly. False uses
            20 passes of individual grid-point fits. Defaults to False.
        progressbar (bool, optional): Show progress for the iterative fit.
            Defaults to True.

    Returns:
        tuple: Deconvolved image on the input grid, model x coordinates,
        model y coordinates, and 2D model-grid intensities in the rotated frame.
    """
    nx = len(x)
    ny = len(y)
    dx = np.abs(x[1] - x[0])
    dy = np.abs(y[1] - y[0])
    xskip = int(np.floor(bmin / 2 / dx))
    yskip = int(np.floor(bmaj / 2 / dy))
    nxh = int(np.floor((nx - 1) / 2 / xskip)) * xskip
    nyh = int(np.floor((ny - 1) / 2 / yskip)) * yskip
    nxnew = 2 * nxh + 1
    nynew = 2 * nyh + 1
    xoff = int((nx - nxnew) / 2)
    yoff = int((ny - nynew) / 2)
    xi = x[::-1]
    yi = y
    di = data[:, ::-1]
    xi = xi[xoff:nxnew + xoff]
    yi = yi[yoff:nynew + yoff]
    di = di[yoff:nynew + yoff, xoff:nxnew + xoff]
    Xi, Yi = np.meshgrid(xi, yi)
    Xg = (Xi - xi[nxh]) / (bmin / 2)
    Yg = (Yi - yi[nyh]) / (bmaj / 2)
    g = np.exp2(-Xg**2 - Yg**2)
    gsum = np.sum(g)
    xmodel = xi[::xskip]
    ymodel = yi[::yskip]
    xnpar = len(xmodel)
    ynpar = len(ymodel)
    f = RGI((yi, xi), di, method='linear',
            bounds_error=False, fill_value=0)
    drot = f(tuple(rot(Xi, Yi, -np.radians(bpa)))[::-1])
    Par0 = drot[::yskip, ::xskip].clip(0, None) / gsum
    if loadtxt is not None:
        popt = np.loadtxt(loadtxt)
        print(f'Load a deconvolved model of moment 0 from {loadtxt}.')
    elif direct:
        def model(x: np.ndarray, *par: float) -> np.ndarray:
            """Interpolate and convolve all fitted grid intensities.

            Args:
                x (array-like): Evaluation coordinate arrays in y, x order.
                *par (float): Flattened model-grid intensities.

            Returns:
                numpy.ndarray: Flattened beam-convolved image.
            """
            values = np.reshape(par, (ynpar, xnpar))
            f = RGI((ymodel, xmodel), values, method='linear',
                    bounds_error=False, fill_value=0)
            f = convolve(f(tuple(x)), g, mode='same')
            return np.ravel(f)
        p0 = np.ravel(Par0)
        bounds = [np.zeros_like(p0), np.full_like(p0, np.max(drot))]
        popt, _ = curve_fit(model, [Yi, Xi], np.ravel(drot),
                            p0=p0, bounds=bounds)
        print('Found a deconvolved solution.')
    else:
        niter = 20
        if progressbar:
            bar = tqdm(total=niter * ynpar * xnpar)
            bar.set_description('Deconvolution')
        for _ in range(niter):
            ilist = np.arange(ynpar)
            jlist = np.arange(xnpar)
            for i_p in ilist:
                i_d = i_p * yskip
                for j_p in jlist:
                    j_d = j_p * xskip
                    if progressbar:
                        bar.update(1)
                    p0 = Par0[i_p, j_p]
                    dd = drot[i_d, j_d]
                    if dd < 2 * rms:
                        Par0[i_p, j_p] = 0
                    else:
                        bounds = [0, dd]

                        def model(x: np.ndarray, par: float) -> float:
                            """Predict the intensity at the grid point currently being fitted.

                            Args:
                                x (array-like): Evaluation coordinate arrays in y, x order.
                                par (float): Trial intensity replacing the current model-grid value.

                            Returns:
                                float: Intensity integrated against the beam centered on that point.
                            """
                            values = Par0 + 0
                            values[i_p, j_p] = par
                            f = RGI((ymodel, xmodel), values, method='linear',
                                    bounds_error=False, fill_value=0)
                            ff = f(tuple(x))
                            gg = np.roll(g, (i_d - nyh, j_d - nxh), axis=(0, 1))
                            return np.sum(ff * gg)
                        popt, _ = curve_fit(model, [Yi, Xi], dd, p0=p0,
                                            sigma=[rms], absolute_sigma=True,
                                            bounds=bounds)
                        Par0[i_p, j_p] = popt[0]
        print('Found a deconvolved solution.')
        print('')
        popt = np.ravel(Par0)
    if savetxt is not None:
        np.savetxt(savetxt, popt)
    zmodel = np.reshape(popt, (ynpar, xnpar))
    f = RGI((ymodel, xmodel), zmodel,
            method='linear', bounds_error=False, fill_value=0)
    decon = f(tuple(rot(*np.meshgrid(x, y), np.radians(bpa)))[::-1])
    return decon, xmodel, ymodel, zmodel


def ftdeconvolve(data: np.ndarray, x: np.ndarray, y: np.ndarray,
                 bmaj: float, bmin: float, bpa: float,
                 tikhonov_threshold: float = 6.25e-2,
                 savetxt: str | None = None, loadtxt: str | None = None
                 ) -> np.ndarray:
    """
    Deconvolve an image with a Gaussian beam using zero-order Tikhonov
    regularization in Fourier space.

    Notes
    -----
    The FFT calculation assumes periodic (circular) convolution, so boundary
    pixels can be affected by wrap-around and other edge artifacts. The input
    image should contain an emission-free margin of at least one beam major
    axis around the scientifically useful region; a wider margin is
    preferable.

    A cosine taper is applied to the input within one beam major-axis width
    of each boundary before calculating the Tikhonov solution. Pixels in
    the tapered region should not be interpreted quantitatively.

    For an even-sized axis, the first row or column is temporarily omitted to
    construct an odd-sized FFT grid and restored as zeros after deconvolution.
    This assumes that the input boundaries contain no significant emission.
    """
    if loadtxt is not None:
        print(f'Load deconvolved moment 0 from {loadtxt}.')
        dnew = np.loadtxt(loadtxt)
        return dnew

    xd = x[int(len(x) % 2 == 0):]
    yd = y[int(len(y) % 2 == 0):]
    d = data[int(len(y) % 2 == 0):, int(len(x) % 2 == 0):]
    d = cosine_taper_2d(d, xd, yd, length=bmaj)
    ny, nx = np.shape(d)
    nyh, nxh = (ny - 1) // 2, (nx - 1) // 2
    dx, dy = x[1] - x[0], y[1] - y[0]
    xg = np.linspace(-nxh * dx, nxh * dx, nx)
    yg = np.linspace(-nyh * dy, nyh * dy, ny)
    s, t = rot(*np.meshgrid(xg, yg), np.radians(bpa))
    g = np.exp2(-4 * ((t / bmaj)**2 + (s / bmin)**2))
    u = np.fft.fftshift(np.fft.fftfreq(nx, d=dx))
    v = np.fft.fftshift(np.fft.fftfreq(ny, d=dy))
    u, v = np.meshgrid(u, v)
    phase0 = 2 * np.pi * (u * (xg[-1] + dx) + v * (yg[-1] + dy))
    FTg = np.fft.fftshift(np.fft.fft2(g)) * np.exp(-1j * phase0)
    phase0 = 2 * np.pi * (u * (xd[-1] + dx) + v * (yd[-1] + dy))
    FTd = np.fft.fftshift(np.fft.fft2(d)) * np.exp(-1j * phase0)
    abs_FTg = np.abs(FTg)
    thre = tikhonov_threshold * np.max(abs_FTg)
    inverse_filter = np.conj(FTg) / (abs_FTg**2 + thre**2)
    # ----------------------------------------------------------------
    # FTdnew is the zero-order Tikhonov solution on the periodic FFT grid:
    #
    #   argmin_X sum(|FTg * X - FTd|^2 + thre^2 * |X|^2).
    #
    # By Parseval's theorem, this is equivalent, up to the common FFT
    # normalization, to minimizing
    #
    #   sum(|g (*) dnew - d|^2 + thre^2 * |dnew|^2),
    #
    # where (*) denotes circular convolution and d is the tapered input.
    # ----------------------------------------------------------------
    FTdnew = FTd * inverse_filter
    print('Tikhonov regularization is used for Fourier-space deconvolution '
          + f'with a transition at {tikhonov_threshold:.4f} times'
          + ' the FT[beam] peak.')
    dnew = np.real(np.fft.ifft2(np.fft.ifftshift(FTdnew * np.exp(1j * phase0))))
    if len(x) % 2 == 0:
        dnew = np.concatenate((np.zeros((np.shape(dnew)[0], 1)), dnew), axis=1)
    if len(y) % 2 == 0:
        dnew = np.concatenate((np.zeros((1, np.shape(dnew)[1])), dnew), axis=0)
    if savetxt is not None:
        np.savetxt(savetxt, dnew)
    return dnew


def _periodic_distance_axis(n):
    """
    Periodic distance from index 0 on a length-n grid:
    [0, 1, 2, ..., floor(n/2), ..., 2, 1]
    """
    idx = np.arange(n)
    return np.minimum(idx, n - idx)


def make_periodic_gp_kernel(
    shape,
    kernel="rbf",
    sigma_f=1.0,
    length_scale_pix=3.0,
):
    """
    Create a stationary GP covariance kernel image on a periodic grid.

    This kernel image is used to build the covariance eigenvalues by FFT.

    Parameters
    ----------
    shape : tuple[int, int]
        Shape (ny, nx).
    kernel : {"rbf", "matern32", "matern52"}
        Choice of GP kernel.
    sigma_f : float
        Prior standard deviation of the latent image.
    length_scale_pix : float
        Correlation length in pixels.

    Returns
    -------
    kimg : ndarray
        Kernel image whose FFT gives the prior power per Fourier mode.
    """
    ny, nx = shape
    dy = _periodic_distance_axis(ny)
    dx = _periodic_distance_axis(nx)
    yy, xx = np.meshgrid(dy, dx, indexing="ij")
    r = np.sqrt(xx**2 + yy**2)

    ell = float(length_scale_pix)
    if ell <= 0:
        raise ValueError("length_scale_pix must be > 0")

    if kernel == "rbf":
        kimg = np.exp(-0.5 * (r / ell) ** 2)
    elif kernel == "matern32":
        z = np.sqrt(3.0) * r / ell
        kimg = (1.0 + z) * np.exp(-z)
    elif kernel == "matern52":
        z = np.sqrt(5.0) * r / ell
        kimg = (1.0 + z + z**2 / 3.0) * np.exp(-z)
    else:
        raise ValueError("kernel must be one of: 'rbf', 'matern32', 'matern52'")

    # normalize
    kimg /= kimg.sum()
    kimg *= sigma_f**2

    return kimg


def _pad_to_shape(arr, out_shape):
    """Zero-pad a 2D array to out_shape, centering the original array."""
    in_y, in_x = arr.shape
    out_y, out_x = out_shape
    if in_y > out_y or in_x > out_x:
        raise ValueError("Input array is larger than output shape.")

    y0 = (out_y - in_y) // 2
    x0 = (out_x - in_x) // 2

    out = np.zeros(out_shape, dtype=float)
    out[y0:y0 + in_y, x0:x0 + in_x] = arr
    return out, (y0, x0)


def _crop_center(arr, shape):
    """Crop the central region of arr to shape."""
    in_y, in_x = arr.shape
    out_y, out_x = shape
    y0 = (in_y - out_y) // 2
    x0 = (in_x - out_x) // 2
    return arr[y0:y0 + out_y, x0:x0 + out_x]


def gpdeconvolve(
    image: np.ndarray, noise_std: float,
    bmaj: float, bmin: float, bpa: float,
    dx: float, dy: float,
    kernel: str = "rbf",
    sigma_f: float | None = None,
    scale_length: float = 1.0,
    pad_factor: int = 2,
    noise_clip_threshold: float = -1,
):
    """
    Gaussian prior deconvolution of a 2D image using Fourier-domain posterior mean
    based on Gaussian Process (GP).

    Model
    -----
    y = H f + n,
     where y is the vectorized, observed image, H is the beam convolution matrix,
     f is the true image to guess, n is the intrinsic thermal noise.

    Assumptions
    -----------
    f ~ N(0, K); K is the covariance matrix
    n ~ N(0, noise_std^2 I); I is the identity matrix

    Parameters
    ----------
    image : ndarray
        Observed 2D image (ny, nx).
    noise_std : float
        Standard deviation of the image noise in the same intensity unit
        as the image.
    bmaj : float
        Beam major FWHM. Unit can be arbitral
        but must be the same as that of the pixel length.
    bmin : float
        Beam minor FWHM. Unit can be arbitral
        but must be the same as that of the pixel length.
    bpa : float
        Position angle of the beam (deg).
    dx : float
        pixel size along x axis. Unit can be arbitral
        but must be the same as that of the beam size.
    dy : float
        pixel size along y axis. Unit can be arbitral
        but must be the same as that of the beam size.
    kernel : {"rbf", "matern32", "matern52"}
        Kernel that determines the covariance of the prior. Default is RBF.
    sigma_f : float or None
        Prior standard deviation of the latent image in unit of sigma_int,
        which is the intrinsic noise in the FT domain. This parameter determines how top-hat
        the filtering function is. A larger value results in a more top-hat filter.
        To conserve the image flux density, values more than 10 are recommended.
        If None, estimated from the image flux density.
    scale_length : float
        GP correlation length in a unit of the beam size.
        E.g., scale_length = 2 means the correlation length is twice the beam size.
    pad_factor : int
        Zero-padding factor to reduce FFT wrap-around artifacts.
        1 means no extra padding. 2 is a good default.
    noise_clip_threshold : float
        Threshold to clip noise in the deconvolved model image.
        If negative values are given, no noise clipping will be performed.

    Returns
    -------
    result : dict
        Dictionary containing:
        - "deconvolved": posterior mean latent image in Jy/pixel
        - "reconvolved": posterior mean convolved back with the PSF
        - "residual": image - reconvolved
        - "FT_image": Fourier transform of the input image in Jy.
        - "FT_beam": Fourier transform of the beam.
        - "posterior_filter": GP Filter function in the Fourier space.
        - "yfreq": Frequency in the Fourier space, corresponding to the y axis in the image domain.
        - "xfreq": Frequency in the Fourier space, corresponding to the x axis in the image domain.
    """
    image = np.asarray(image, dtype=float)

    if image.ndim != 2:
        raise ValueError("image and psf must both be 2D arrays")
    if noise_std <= 0:
        raise ValueError("noise_std must be > 0")

    # Padded shape; always odd size for simplicity in FFT
    ny, nx = image.shape
    py = int(pad_factor * ny)
    px = int(pad_factor * nx)
    py = py + 1 if py % 2 == 0 else py
    px = px + 1 if px % 2 == 0 else px
    padded_shape = (py, px)

    # Pad image to a larger grid to reduce periodic wrap-around.
    image_pad, _ = _pad_to_shape(image, padded_shape)

    # Generate PSF
    pyh, pxh = (py - 1) // 2, (px - 1) // 2
    xg = np.linspace(-pxh * dx, pxh * dx, px)
    yg = np.linspace(-pyh * dy, pyh * dy, py)
    s, t = rot(*np.meshgrid(xg, yg), np.radians(bpa))
    psf_pad = np.exp2(-4 * ((t / bmaj)**2 + (s / bmin)**2))
    # psf_pad[psf_pad <= 1e-6] = 0.    # Set a floor at five sigma to prevent numeric errors in division

    # intrinsic noise
    beam_area = bmaj * bmin * np.pi / (4.*np.log(2.))    # in au^2 for default
    pix_area = np.abs(dx * dy)                          # in au for default
    sig_int = noise_std * np.sqrt(2. * pix_area / beam_area)    # deconvolved noise in Jy/pixel
    sig_int *= np.sqrt(nx * ny)    # Jy/pixel to Jy in Fourier space

    # Normalize PSF if needed.
    psf_sum = psf_pad.sum()
    if psf_sum <= 0:
        raise ValueError("PSF sum must be positive")
    psf_pad = psf_pad / psf_sum

    # Fourier-domain quantities.
    # PSF is assumed centered in the middle of the array.
    # ifftshift moves its center to [0,0] for correct FFT convolution.
    Hhat = np.fft.fft2(np.fft.ifftshift(psf_pad))
    Yhat = np.fft.fft2(image_pad)

    if sigma_f is None:
        sigma_f = np.nanmax(np.abs(Yhat)) * pix_area / beam_area    # flux in Jy
    else:
        sigma_f *= sig_int    # scaled by sig_int

    # Build GP kernel on the padded grid.
    length_scale_pix = (bmaj + bmin)\
        / (np.abs(dx) + np.abs(dy)) / (2.0 * np.sqrt(2.0 * np.log(2.0))) * scale_length
    kimg = make_periodic_gp_kernel(
        padded_shape,
        kernel=kernel,
        sigma_f=sigma_f,
        length_scale_pix=length_scale_pix,
    )

    # Prior power for each Fourier mode.
    # Numerical round-off can make tiny negative values; clip them.
    Shat = np.real(np.fft.fft2(kimg))

    # Posterior mean in Fourier space:
    # F_post = Shat / (Shat + sig_int^2) / Hhat * Y
    denom = Shat + sig_int**2
    Ghat = Shat / denom
    Ghat[Ghat <= 1e-6] = 0.    # Set a floor corresponding 5sigma of Gaussian to prevent numeric errors
    Fhat_post = Ghat / Hhat * Yhat

    # Back to image space.
    f_post_pad = np.real(np.fft.ifft2(Fhat_post))

    if noise_clip_threshold > 0.:
        noise_dec = estimate_noise(f_post_pad)
        f_post_pad[f_post_pad < noise_clip_threshold * noise_dec] = 0.

    # Reconvolution for consistency check.
    reconv_pad = np.real(np.fft.ifft2(Hhat * np.fft.fft2(f_post_pad)))

    # Crop back to original image size.
    deconvolved = _crop_center(f_post_pad, image.shape)
    reconvolved = _crop_center(reconv_pad, image.shape)
    residual = image - reconvolved

    # for check
    yfreq = np.fft.fftfreq(py)    # unshifted; np.fft.fftshift if shifted
    xfreq = np.fft.fftfreq(px)    # unshifted; np.fft.fftshift if shifted

    return {
        "deconvolved": deconvolved * pix_area / beam_area,    # in Jy/pixel
        "reconvolved": reconvolved,
        "residual": residual,
        "FT_image": Yhat * pix_area / beam_area,    # in Jy
        "FT_beam": Hhat,
        "posterior_filter": Ghat,
        "yfreq": yfreq,
        "xfreq": xfreq,
    }


def _diagnose_gpdeconvolution(result, data, outname=None):
    '''
    Make diagnostic plots for GP deconvolution.
    '''
    # radial plot
    qy, qx = np.meshgrid(result['yfreq'], result['xfreq'], indexing="ij")
    q_radius = np.sqrt(qx**2 + qy**2)
    n_bins = np.max([len(result['yfreq']), len(result['xfreq'])]) // 2
    k_max = np.nanmax(q_radius)

    outname_prof = 'gpdeconv_diagnostic_profiles.png'
    outname_maps = 'gpdeconv_diagnostic_maps.png'
    if outname is not None:
        outname_prof = outname + '_' + outname_prof
        outname_maps = outname + '_' + outname_maps

    # figure
    fig, axes = plt.subplots(1, 2, figsize=(8.27, 3.6))
    ax1, ax2 = axes
    cmap = plt.get_cmap('viridis')

    amp_profs = []
    for _d, label, ci in zip(
        [result['FT_beam'], result['posterior_filter']],
        ['Beam', 'GP filter'],
        [0.3, 0.6],
    ):
        k_profile, amp_profile = radial_profile(
            np.abs(_d),
            q_radius,
            n_bins=n_bins,
            r_max=k_max,
        )
        ax1.plot(k_profile, amp_profile, label=label,
                 color=cmap(ci), lw=2.)
        amp_profs.append(amp_profile)
    for _d, label in zip([result['FT_image']], ['FT[img]']):
        k_profile, amp_profile = radial_profile(
            np.abs(_d),
            q_radius,
            n_bins=n_bins,
            r_max=k_max,
        )
        ax1.plot(k_profile, amp_profile / np.nanmax(amp_profile), label=label,
                 color=cmap(0.), lw=2)
        amp_profs.append(amp_profile)
    ax1.legend()
    ax1.set_ylabel('Normalized amplitude')

    ax2.set_ylabel('Amplitude')
    ax2.plot(k_profile, amp_profs[-1],
             color=cmap(0.), lw=2, label='FT[img] (Before deconv.)')
    ax2.plot(k_profile, amp_profs[1] / amp_profs[0] * amp_profs[-1],
             color=cmap(0.3), lw=2, label='FT[img] (Deconvolved)')
    ax2.legend()

    k_plt_max = np.nanmin(k_profile[amp_profs[0] <= 4.e-5])
    for ax in axes:
        ax.set_xlim(0, k_plt_max)
        # ax.set_ylim(-1e-4,1e-4)
        ax.set_xlabel('Frequency')
    fig.tight_layout()
    fig.savefig(outname_prof, dpi=300)
    plt.close()

    # 2D plot
    fig, axes = plt.subplots(2, 2, figsize=(12, 12))
    axs = axes.ravel()

    # data
    im0 = axs[0].imshow(data, origin="lower")
    axs[0].set_title("Observed data")
    plt.colorbar(im0, ax=axs[0], fraction=0.046)

    im1 = axs[1].imshow(result['deconvolved'], origin="lower")
    axs[1].set_title("Model (deconvolved)")
    plt.colorbar(im1, ax=axs[1], fraction=0.046)

    im2 = axs[2].imshow(result['reconvolved'], origin="lower")
    axs[2].set_title("Model (convolved)")
    plt.colorbar(im2, ax=axs[2], fraction=0.046)

    im3 = axs[3].imshow(result['residual'], origin="lower")
    axs[3].set_title("Residual")
    plt.colorbar(im3, ax=axs[3], fraction=0.046)

    for ax in axs:
        ax.set_xticks([])
        ax.set_yticks([])
        # ny, nx = data.shape
        # ax.set_xlim(nx//2 -10,nx//2 +10)
        # ax.set_ylim(ny//2 -20,ny//2 + 0)

    fig.tight_layout()
    fig.savefig(outname_maps, dpi=300)
    plt.close()


@keyword_aliases(thr='cutoff')
def estimate_noise(_d, nitr=1000, cutoff=2.):
    '''
    Estimate map noise

    _d (array): Data
    nitr (int): Number of the maximum iteration
    cutoff (float): Threshold of the each iteration
    '''

    d = _d.copy().ravel()
    rms = np.sqrt(np.nanmean(d*d))
    for i in range(nitr):
        rms_p = rms
        d[d >= cutoff*rms] = np.nan
        rms = np.sqrt(np.nanmean(d*d))

        if (rms - rms_p)*(rms - rms_p) < 1e-20:
            return rms

    print('Reach maximum number of iteration.')
    return rms


def radial_profile(values: np.ndarray,
                   radius: np.ndarray,
                   n_bins: int,
                   r_max: float | None = None,
                   ) -> tuple[np.ndarray, np.ndarray]:
    """Return an azimuthally averaged radial profile."""
    valid = np.isfinite(values) & np.isfinite(radius)
    if r_max is None:
        r_max = float(np.nanmax(radius[valid]))
    edges = np.linspace(0.0, r_max, n_bins + 1)
    which = np.digitize(radius[valid], edges) - 1
    in_range = (0 <= which) & (which < n_bins)
    which = which[in_range]
    vals = values[valid][in_range]

    sums = np.bincount(which, weights=vals, minlength=n_bins)
    counts = np.bincount(which, minlength=n_bins)
    profile = np.full(n_bins, np.nan, dtype=float)
    filled = counts > 0
    profile[filled] = sums[filled] / counts[filled]
    centers = 0.5 * (edges[:-1] + edges[1:])
    return centers, profile


class ChannelFit(ReadFits):
    """Fit a Keplerian disk or infalling envelope model directly to channel maps.

    Args:
        disk (bool, optional): Whether to include the disk component. Defaults
            to True.
        envelope (bool, optional): Whether to include the envelope component.
            Defaults to False.
        scaling (str, optional): Method used to set the model intensity.
            ``'uniform'`` does not use the observed moment-0 map as a spatial
            template: the intensity follows the ``pI`` and ``Ienv`` model,
            and one global scale factor is fitted to the cube. Each method
            whose name begins with ``'mom0'`` instead normalizes the
            velocity-integrated model at every sky position to a deconvolved
            observed moment-0 map. ``'mom0clean'`` obtains that map with
            CLEAN, ``'mom0model'`` uses a nonnegative model-grid
            deconvolution, and ``'mom0ft'`` uses zero-order Tikhonov
            regularization in Fourier space. Defaults to ``'uniform'``.
        progressbar (bool, optional): Whether to display progress bars during
            deconvolution and fitting. Defaults to True.
    """

    def __init__(self,
                 disk: bool = True,
                 envelope: bool = False,
                 scaling: str = 'uniform',
                 progressbar: bool = True,
                 scaling_gp_args: dict[str, Any] = {
                     'scale_length': 2.,
                     'kernel': 'rbf',
                     'sigma_f': None,
                     'pad_factor': 2,
                     'noise_clip_threshold': -1}) -> None:
        """Initialize channel-map fitting options."""
        self.paramkeys = ['Mstar', 'Rc', 'cs', 'h1', 'h2',
                          'pI', 'Rin', 'Ienv',
                          'xoff', 'yoff', 'voff', 'incloff', 'paoff']
        self.disk = disk
        self.envelope = envelope
        self.scaling = scaling
        self.progressbar = progressbar
        self.scaling_gp_args = scaling_gp_args

    @keyword_aliases(sigma='rms')
    def makegrid(self, cubefits: str,
                 pa: float = 0, incl: float = 90, dist: float = 1,
                 center: str | None = None, vsys: float = 0,
                 rmax: float = 1e4,
                 vlim: list[float] = [-100, 0, 0, 100],
                 rms: float | None = None, nlayer: int = 3,
                 xskip: int = 1, yskip: int = 1,
                 skipto: int | bool | None = False,
                 gaussmargin: float = 1.6,
                 tikhonov_threshold: float = 6.25e-2,
                 savedeconvolved: str | None = None,
                 loaddeconvolved: str | None = None,
                 signmajor: int | None = None,
                 signminor: int | None = None) -> None:
        """Read a cube and prepare the observational and nested model grids.

        Args:
            cubefits (str): Required input channel-map FITS file.
            pa (float, optional): Position angle of the disk major axis in
                degrees. Defaults to 0.
            incl (float, optional): Disk inclination in degrees. Defaults to
                90.
            dist (float, optional): Source distance in pc. Defaults to 1.
            center (str or None, optional): Sky coordinates of the model
                center. Defaults to None.
            vsys (float, optional): Systemic velocity in km/s. Defaults to 0.
            rmax (float, optional): Half-width of the fitted area in au.
                Defaults to 1e4.
            vlim (list, optional): Boundaries of the fitted blue and red
                velocity ranges, relative to ``vsys``, in km/s. Defaults to
                [-100, 0, 0, 100].
            rms (float or None, optional): RMS noise of the cube. None means
                automatic estimation. Defaults to None.
            nlayer (int, optional): Number of nested model-grid layers.
                Defaults to 3.
            xskip (int, optional): Pixel stride along the x axis. Defaults to
                1.
            yskip (int, optional): Pixel stride along the y axis. Defaults to
                1.
            skipto (int, bool, or None, optional): Approximate number of
                pixels per beam minor axis after resampling. False or None
                disables automatic resampling. Defaults to False.
            gaussmargin (float, optional): Beam-kernel margin in units of the
                beam major axis. Defaults to 1.6.
            tikhonov_threshold (float, optional): Regularization threshold for
                Fourier deconvolution. Defaults to 6.25e-2.
            savedeconvolved (str or None, optional): File in which to save the
                deconvolved moment-0 map. Defaults to None.
            loaddeconvolved (str or None, optional): File from which to load a
                previously deconvolved moment-0 map. Defaults to None.
            signmajor (int or None, optional): Sign of the rotational
                line-of-sight velocity. +1 makes the positive major-axis side (i.e., pa)
                redshifted and -1 makes it blueshifted. Zero suppresses the
                rotational contribution. None determines the sign from the
                observed moment-1 map. Defaults to None.
            signminor (int or None, optional): Sign of the radial-infall
                line-of-sight velocity. For inward motion, +1 makes the
                positive minor-axis side blueshifted (i.e., pa+90) and -1 makes it
                redshifted. Zero suppresses the radial contribution. This
                option affects only a model with radial motion, such as when
                ``envelope=True``. None determines the sign from the observed
                moment-1 map. Defaults to None.
        """
        if cubefits is None:
            raise ValueError('cubefits must be supplied.')
        self._rgi_cache = None
        self.read_cubefits(cubefits, center, dist, vsys,
                           -rmax, rmax, -rmax, rmax, None, None,
                           xskip, yskip, rms)
        dpix = min([np.abs(self.dx), np.abs(self.dy)])
        if type(skipto) is int:
            iskip = int(self.bmin / (dpix / xskip) / skipto)
            if iskip == 0:
                print('WARNING: \'skipto\' is ignored because the beam minor axis is smaller than \'skipto\' pixels.')
                iskip = 1
            self.read_cubefits(cubefits, center, dist, vsys,
                               -rmax, rmax, -rmax, rmax, None, None,
                               iskip, iskip, rms)
            dpix = min([np.abs(self.dx), np.abs(self.dy)])
            ibmaj = self.bmaj / dpix
            ibmin = self.bmin / dpix
            print(f'Adopt xskip={iskip:d} and yskip={iskip:d}.')
            print(f'Beam major/minor axis is {ibmaj:.1f}/{ibmin:.1f} pixels.')
        v = self.v
        self.incl0 = incl
        pa_rad = np.radians(pa)
        self.pa_rad = pa_rad
        self.cospa = np.cos(pa_rad)
        self.sinpa = np.sin(pa_rad)
        self.X, self.Y = np.meshgrid(self.x, self.y)

        self.v_nanblue = v[v < vlim[0]]
        self.v_blue = v[(vlim[0] <= v) * (v <= vlim[1])]
        self.v_nanmid = v[(vlim[1] < v) * (v < vlim[2])]
        self.v_red = v[(vlim[2] <= v) * (v <= vlim[3])]
        self.v_nanred = v[vlim[3] < v]
        self.v_valid = np.r_[self.v_blue, self.v_red]

        self.data_blue = self.data[(vlim[0] <= v) * (v <= vlim[1])]
        self.data_red = self.data[(vlim[2] <= v) * (v <= vlim[3])]
        self.data_valid = np.append(self.data_blue, self.data_red, axis=0)

        m = makemom012(self.data_valid, self.v_valid, self.rms)
        self.mom0 = m['mom0']
        self.mom1 = m['mom1']
        self.mom2 = m['mom2']
        self.sigma_mom0 = m['sigma_mom0']
        X, Y = rot(self.X, self.Y, pa_rad)
        if signmajor is None:
            self.signmajor = np.sign(np.nansum(self.mom1 * Y))
        else:
            self.signmajor = signmajor
        if signminor is None:
            self.signminor = np.sign(np.nansum(self.mom1 * X)) * (-1)
        else:
            self.signminor = signminor

        # 2d nested grid on the disk plane.
        # x and y are minor and major axis coordinates before projection.
        r_need = rmax + gaussmargin * self.bmaj
        npix = int(2 * r_need / dpix + 0.5)
        npix = int(4 * np.ceil(npix / 4))
        self.nq1 = npix // 2 - npix // 2 // 2
        self.nq3 = self.nq1 + npix // 2
        self.nlayer = nlayer  # down to dpix / 2**(nlayer-1)
        xnest = [None] * nlayer
        ynest = [None] * nlayer
        Xnest = [None] * nlayer
        Ynest = [None] * nlayer
        Rnest = [None] * nlayer
        for l in range(nlayer):
            n = npix // 2 - 0.5
            s = np.linspace(-n, n, npix) * dpix / 2**l
            X, Y = np.meshgrid(s, s)
            R = np.hypot(X, Y)
            xnest[l] = s
            ynest[l] = s
            Xnest[l] = X
            Ynest[l] = Y
            Rnest[l] = R
        self.xnest = np.array(xnest)
        self.ynest = np.array(ynest)
        self.Xnest = np.array(Xnest)
        self.Ynest = np.array(Ynest)
        self.Xnest, self.Ynest = rot(self.Xnest, self.Ynest, pa_rad)
        self.Xnest0 = self.Xnest * 1
        self.Ynest0 = self.Ynest * 1
        print(f'{len(self.v_valid):d} channels will be fitted.')
        print('-------- nested grid --------')
        for l in range(len(xnest)):
            print(f'x, dx, npix: +/-{xnest[l][-1]:.2f},'
                  + f' {xnest[l][1]-xnest[l][0]:.2f} au,'
                  + f' {npix:d}')
        print('-----------------------------')

        ngauss = int(gaussmargin * self.bmaj / dpix + 0.5)  # 0.5 is for rounding
        xb = (np.arange(2 * ngauss + 1) - ngauss) * dpix
        yb = (np.arange(2 * ngauss + 1) - ngauss) * dpix
        xb, yb = rot(*np.meshgrid(xb, yb), np.radians(self.bpa))
        gaussbeam = np.exp2(-4 * ((yb / self.bmaj)**2 + (xb / self.bmin)**2))
        self.pixperbeam = np.sum(gaussbeam)
        self.gaussbeam = gaussbeam  # The 1st (x) axis is in the model order.

        n_need = int(r_need / dpix + 0.5)
        self.ineed0 = npix // 2 - n_need
        self.ineed1 = npix // 2 + n_need
        self.xneed = self.xnest[0][self.ineed0:self.ineed1]
        self.yneed = self.ynest[0][self.ineed0:self.ineed1]

        if 'mom0' in self.scaling:
            # Change the 1st (x) axis to the observational order.
            self.gaussbeam = self.gaussbeam[:, ::-1]
        if self.scaling == 'mom0clean':
            self.mom0decon = clean(data=self.mom0, beam=self.gaussbeam,
                                   rms=self.sigma_mom0, cutoff=2,
                                   savetxt=savedeconvolved,
                                   loadtxt=loaddeconvolved)
        elif self.scaling == 'mom0model':
            d = modeldeconvolve(x=self.x, y=self.y, data=self.mom0,
                                bmaj=self.bmaj, bmin=self.bmin, bpa=self.bpa,
                                rms=self.sigma_mom0,
                                savetxt=savedeconvolved,
                                loadtxt=loaddeconvolved,
                                progressbar=self.progressbar)
            self.mom0decon, self.xdecon, self.ydecon, self.zdecon = d
        elif self.scaling == 'mom0ft':
            self.mom0decon = ftdeconvolve(x=self.x, y=self.y, data=self.mom0,
                                          bmaj=self.bmaj, bmin=self.bmin,
                                          bpa=self.bpa,
                                          tikhonov_threshold=tikhonov_threshold,
                                          savetxt=savedeconvolved,
                                          loadtxt=loaddeconvolved)
        elif self.scaling == 'mom0gp':
            res = gpdeconvolve(self.mom0, self.sigma_mom0,
                               self.bmaj, self.bmin, self.bpa, self.dx, self.dy,
                               **self.scaling_gp_args)
            self.mom0decon = res["deconvolved"]
        if 'mom0' in self.scaling:
            c = convolve(self.mom0decon, self.gaussbeam, mode='same')
            self.resdecon = self.mom0 - c
            maxres = np.max(self.resdecon) / self.sigma_mom0
            rmsres = np.sqrt(np.mean(self.resdecon**2)) / self.sigma_mom0
            print(f'Max and rms are {maxres:.1f}rms '
                  + f'and {rmsres:.1f}rms in Moment 0 residual.')

    def diagnose_gpdeconvolution(self, outname: str | None = None) -> None:
        res = gpdeconvolve(self.mom0, self.sigma_mom0,
                           self.bmaj, self.bmin, self.bpa, self.dx, self.dy,
                           **self.scaling_gp_args)
        _diagnose_gpdeconvolution(res, self.mom0, outname=outname)

    def update_pa(self, pa: float) -> None:
        """Rotate the stored reference grids by a position-angle offset.

        Args:
            pa (float): Position-angle offset in degrees.
        """
        self.Xnest, self.Ynest = rot(self.Xnest0, self.Ynest0, np.radians(pa))

    def update_incl(self, incl: float) -> None:
        """Update inclination trigonometric factors relative to the base angle.

        Args:
            incl (float): Offset in degrees from the inclination set by makegrid.
        """
        i = np.radians(self.incl0 + incl)
        self.sini = np.sin(i)
        self.cosi = np.cos(i)
        self.tani = np.tan(i)

    def update_xdisk(self, h1: float, h2: float = -1) -> None:
        """Update line-of-sight intersections with the two emitting surfaces.

        Args:
            h1 (float): First surface height divided by radius. Negative values
                disable the surface; values below 0.01 use a thin disk.
            h2 (float, optional): Second surface height divided by radius, with
                the same conventions as h1. Defaults to -1.

        The four entries stored in ``self.xdisk`` contain up to two intersections
        per surface; disabled or unavailable branches are None.
        """
        x = [None] * 4
        for i, hdisk in zip([0, 2], [h1, h2]):
            if hdisk < 0:
                x1 = None
                x2 = None
            elif hdisk < 0.01:
                x1 = self.Xnest / self.cosi
                x2 = self.Xnest / self.cosi
            else:
                Xcosi = self.Xnest * self.cosi
                a = self.tani**(-2) - hdisk**2
                b = (1 + hdisk**2) * Xcosi
                c = (self.tani**2 - hdisk**2) * Xcosi**2 \
                    - hdisk**2 * self.Ynest**2
                if -1e-3 < a < 1e-3:
                    x1 = Xcosi + c / b / 2
                    x2 = None
                else:
                    zsini1 = np.full_like(self.Xnest, np.nan)
                    zsini2 = np.full_like(self.Xnest, np.nan)
                    c = (D := b**2 - a * c) >= 0
                    sqrtD = np.sqrt(D[c])
                    zsini1[c] = (b[c] + sqrtD) / a
                    zsini2[c] = (b[c] - sqrtD) / a
                    x1 = Xcosi + zsini1
                    x2 = Xcosi + zsini2
            x[i], x[i + 1] = x1, x2
        self.xdisk = x

    def update_prof(self, cs: float) -> None:
        """Update the sampled Gaussian profile integrated over a channel.

        Args:
            cs (float): Gaussian velocity dispersion in km/s. Values below
                0.01 times the channel width use a top-hat profile.
        """
        cs_over_dv = cs / self.dv
        w = max([cs_over_dv * 2.35482, 1])  # 2.35482 ~ sqrt(8ln2)
        vmax_over_w = 2  # in the unit of max(FWHM, dv)
        w_over_d = 11
        vmax = vmax_over_w * w
        d = w / w_over_d
        n = 2 * int(vmax_over_w * w_over_d) + 1
        v = np.linspace(-vmax, vmax, n)
        if cs_over_dv < 0.01:
            p = (1 + np.sign(v + 0.5)) * (1 - np.sign(v - 0.5)) / 4
        else:
            p = erf((v + 0.5) / np.sqrt(2) / cs_over_dv) \
                - erf((v - 0.5) / np.sqrt(2) / cs_over_dv)
            p[0] = p[n - 1] = 0
        self.prof, self.prof_n, self.prof_d = p, n - 1, d

    def update_getvlos(self, Rc: float, Rin: float) -> None:
        """Set the velocity evaluator for the current disk and envelope geometry.

        Args:
            Rc (float): Disk outer radius and disk-envelope transition radius
                in au.
            Rin (float): Inner emission cutoff radius in au.

        The evaluator stored in ``self.getvlos`` uses a one-solar-mass central
        object; get_Iunif applies the stellar-mass scaling.
        """
        def getvlos(x_in: np.ndarray | None,
                    h_in: float) -> np.ndarray | None:
            """Evaluate projected velocities for one emitting-surface intersection.

            Args:
                x_in (numpy.ndarray or None): Disk-plane coordinates in au on the
                    nested grids, or None for an unavailable intersection.
                h_in (float): Surface height divided by radius.

            Returns:
                numpy.ndarray or None: Velocities in km/s for a one-solar-mass central
                object, with excluded regions set to NaN. None if x_in is None.
            """
            if x_in is None:
                return None
            r = np.hypot(x_in, self.Ynest)
            c = r > Rc
            vp = r**(-1/2) * (1 + h_in**2)**(-3/4)
            vr = r * 0
            if self.envelope:
                vp[c] = np.sqrt(Rc) / r[c]
                vr[c] = -r[c]**(-1/2) * np.sqrt(2 - Rc / r[c])
            erot = self.Ynest * self.signmajor / r
            erad = x_in * self.signminor / r
            vlos = (vp * erot + vr * erad) * self.sini * vunit
            vlos[r < Rin] = np.nan
            if not self.envelope:
                vlos[c] = np.nan
            if not self.disk:
                vlos[~c] = np.nan
            return vlos
        self.getvlos = getvlos

    def update_vlos(self, h1: float, h2: float) -> None:
        """Update projected velocities for all stored surface intersections.

        Args:
            h1 (float): First surface height divided by radius.
            h2 (float): Second surface height divided by radius.
        """
        self.vlos = [self.getvlos(x, h) for x, h in zip(self.xdisk, [h1, h1, h2, h2])]

    def get_Iunif(self, Mstar: float, Rc: float, pI: float,
                  Ienv: float, offvsys: float) -> np.ndarray:
        """Build the intrinsic channel cube before final intensity scaling.

        Args:
            Mstar (float): Central stellar mass in solar masses.
            Rc (float): Disk-envelope intensity transition radius in au.
            pI (float): Radial intensity exponent, giving a factor of r**(-pI).
            Ienv (float): Envelope-to-disk intensity ratio at Rc before final
                intensity scaling.
            offvsys (float): Offset from the reference systemic velocity in km/s.

        Returns:
            numpy.ndarray: Cube with shape (len(self.v_valid), len(self.yneed),
            len(self.xneed)), combining surfaces and averaging finer grid layers.
        """
        Iunif = np.zeros((len(self.v_valid), *self.Ynest.shape), dtype=np.float64)
        for vlos_in, x_in in zip(self.vlos, self.xdisk):
            if vlos_in is None:
                continue
            _accumulate_surface(
                Iunif, vlos_in, x_in, self.Ynest, self.v_valid,
                self.prof, self.dv, self.prof_d, np.sqrt(Mstar),
                Rc, pI, Ienv, offvsys, self.nq1, self.nq3,
            )
        for l in range(self.nlayer - 1, 0, -1):
            Iunif[:, l - 1, self.nq1:self.nq3, self.nq1:self.nq3] \
                = avefour(Iunif[:, l, :, :])
        Iunif = Iunif[:, 0, self.ineed0:self.ineed1, self.ineed0:self.ineed1]  # v, y, x
        return Iunif

    def rgi2d(self, xoff: float, yoff: float,
              I_in: np.ndarray) -> np.ndarray:
        """Interpolate and shift each model channel onto the observational grid.

        Args:
            xoff (float): Model displacement along the x axis in au.
            yoff (float): Model displacement along the y axis in au.
            I_in (numpy.ndarray): Cube sampled on self.yneed and self.xneed.

        Returns:
            numpy.ndarray: Cube on the observational spatial grid, with zero
            intensity outside the input grid.

        Neighbor indices and bilinear weights are shared across channels.
        A single cached mapping is reused until offsets or grid values change;
        channel intensities may change without rebuilding the mapping.
        """
        # Retain RGI's behavior on degenerate axes, which normal model grids
        # do not use. The compiled bilinear path needs two points per axis.
        if len(self.yneed) < 2 or len(self.xneed) < 2:
            return np.array([
                RGI((self.yneed, self.xneed), c, method='linear',
                    bounds_error=False, fill_value=0)((self.Y-yoff, self.X-xoff))
                for c in I_in
            ])
        values = np.asarray(I_in, dtype=np.result_type(I_in.dtype, np.float64))
        if values.ndim != 3 or values.shape[1:] != (len(self.yneed), len(self.xneed)):
            raise ValueError('Cube spatial dimensions must match interpolation axes.')
        grids = (self.yneed, self.xneed, self.Y, self.X)
        # Scalar type affects NumPy promotion during offset subtraction;
        # compare types before values to avoid mixed-dtype equality rounding.
        offsets = (type(xoff), xoff, type(yoff), yoff)
        cache = getattr(self, '_rgi_cache', None)
        if (cache is None or cache[0] != offsets
                or any(a.dtype != b.dtype or not np.array_equal(a, b, equal_nan=True)
                       for a, b in zip(grids, cache[1]))):
            mapping = _bilinear_mapping(self.yneed, self.xneed,
                                        self.Y-yoff, self.X-xoff)
            # Copies detect both replacement and in-place changes to grids.
            cache = (offsets, tuple(a.copy() for a in grids), mapping)
            self._rgi_cache = cache
        output = np.empty((len(values), self.Y.size), dtype=values.dtype)
        _apply_bilinear_mapping(values, *cache[2], output)
        return output.reshape((len(values), *self.Y.shape))

    def get_scale(self, Iout: np.ndarray) -> float:
        """Calculate the least-squares intensity scale against the observed cube.

        Args:
            Iout (numpy.ndarray): Model cube matching self.data_valid in shape
                and channel order.

        Returns:
            float: Dot product of model and data divided by the squared model
            norm, or zero when that norm is zero.
        """
        fg = np.sum(Iout * self.data_valid)
        ff = np.sum(Iout * Iout)
        scale = 0.0 if ff == 0 else fg / ff
        return float(scale)

    def cubemodel(self, Mstar: float, Rc: float, cs: float,
                  h1: float = 0, h2: float = -1, pI: float = 0,
                  Rin: float = 0, Ienv: float = 0,
                  xoff: float = 0, yoff: float = 0, voff: float = 0,
                  incloff: float = 90, paoff: float = 0,
                  convolving: bool = True) -> np.ndarray:
        """Generate a scaled channel cube using the prepared model grids.

        Args:
            Mstar (float): Central stellar mass in solar masses.
            Rc (float): Disk outer radius and disk-envelope transition radius
                in au.
            cs (float): Gaussian velocity dispersion in km/s.
            h1 (float, optional): First surface height divided by radius.
                Negative values disable the surface. Defaults to 0.
            h2 (float, optional): Second surface height divided by radius.
                Negative values disable the surface. Defaults to -1.
            pI (float, optional): Radial intensity exponent for r**(-pI).
                Defaults to 0.
            Rin (float, optional): Inner emission cutoff radius in au.
                Defaults to 0.
            Ienv (float, optional): Envelope-to-disk intensity ratio at Rc before
                final intensity scaling. Defaults to 0.
            xoff (float, optional): Model x displacement in au. Defaults to 0.
            yoff (float, optional): Model y displacement in au. Defaults to 0.
            voff (float, optional): Systemic-velocity offset in km/s. Defaults to 0.
            incloff (float, optional): Offset from the makegrid inclination in
                degrees. Defaults to 90.
            paoff (float, optional): Offset from the makegrid position angle in
                degrees. Defaults to 0.
            convolving (bool, optional): Return the beam-convolved cube. False
                returns the intrinsic cube with the same intensity scaling.
                Defaults to True.

        Returns:
            numpy.ndarray: Model cube on the observational spatial grid for the
            selected channels in self.v_valid.

        Cached geometry and profiles are refreshed according to ``self.free``;
        fixed parameters must already have their corresponding caches prepared.
        """
        if self.free['paoff']:
            self.update_pa(paoff)
        if self.free['incloff']:
            self.update_incl(incloff)
        if self.free['cs']:
            self.update_prof(cs)
        if self.free['paoff'] or self.free['h1'] or self.free['h2']:
            self.update_xdisk(h1, h2)
        if self.free['paoff'] or self.free['Rc'] or self.free['Rin']:
            self.update_getvlos(Rc, Rin)
        if self.free['paoff'] or self.free['h1'] or self.free['h2'] \
                or self.free['Rc'] or self.free['Rin']:
            self.update_vlos(h1, h2)

        Iunif = self.get_Iunif(Mstar, Rc, pI, Ienv, voff)
        if 'mom0' in self.scaling:
            Iunif = self.rgi2d(xoff, yoff, Iunif)  # 1st axis in the observational order
            mom0unif = np.sum(Iunif, axis=0) * self.dv
            mom0unif[mom0unif < 0] = np.nan
            Iunif = Iunif * self.mom0decon / mom0unif
            Iunif = np.nan_to_num(Iunif)
        # The 1st (x) axis of Iunif is in the observational order
        # if 'mom0' in self.scaling because of rgi2d.
        # For this reason, self.gaussbeam is inverted in the x direction
        # in advance.
        Iout = convolve(Iunif, [self.gaussbeam], mode='same')
        if 'mom0' not in self.scaling:
            Iout = self.rgi2d(xoff, yoff, Iout)  # 1st axis in the observational order
            scale = self.get_scale(Iout)
            Iout = Iout * scale
            if not convolving:
                Iunif = self.rgi2d(xoff, yoff, Iunif)
                Iunif = Iunif * scale
        if not convolving:
            Iout = Iunif
        return Iout

    def fitting(self, Mstar_range: list[float] = [0.01, 10],
                Rc_range: list[float] = [1, 1000],
                cs_range: list[float] = [0.01, 1],
                h1_range: list[float] = [0.01, 1],
                h2_range: list[float] = [0.01, 1],
                pI_range: list[float] = [-2, 2],
                Rin_range: list[float] = [0, 1000],
                Ienv_range: list[float] = [0.01, 100],
                xoff_range: list[float] = [-100, 100],
                yoff_range: list[float] = [-100, 100],
                voff_range: list[float] = [-0.2, 0.2],
                incl_range: list[float] = [-45, 45],
                pa_range: list[float] = [-45, 45],
                fixed_params: dict[str, float | None] = {},
                filename: str = 'channelfit',
                show: bool = False,
                save_result: bool = True,
                save_corner: bool = True,
                print_result: bool = True,
                kwargs_emcee_corner: dict[str, Any] = {}
                ) -> dict[str, dict[str, float] | float | None]:
        """Fit the channel-map model parameters with MCMC.

        Args:
            Mstar_range (list, optional): Prior range of stellar mass in solar
                masses. Defaults to [0.01, 10].
            Rc_range (list, optional): Prior range of disk radius in au.
                Defaults to [1, 1000].
            cs_range (list, optional): Prior range of line width in km/s.
                Defaults to [0.01, 1].
            h1_range (list, optional): Prior range of the first disk scale
                height divided by radius. Defaults to [0.01, 1].
            h2_range (list, optional): Prior range of the second disk scale
                height divided by radius. Always h1 < h2, regardless of h1_range and h2_range. Defaults to [0.01, 1].
            pI_range (list, optional): Prior range of the radial intensity
                power-law index. Defaults to [-2, 2].
            Rin_range (list, optional): Prior range of inner radius in au.
                Defaults to [0, 1000].
            Ienv_range (list, optional): Prior range of ``Ienv``, the
                intrinsic intensity immediately outside ``Rc`` divided by
                that immediately inside ``Rc``, before final intensity
                scaling. ``Ienv=0`` gives no envelope emission, ``Ienv=1``
                gives equal intensity across ``Rc``, values between 0 and 1
                make the envelope fainter than the disk, and values greater
                than 1 make it brighter. This parameter matters only when the
                envelope component is enabled. Defaults to [0.01, 100].
            xoff_range (list, optional): Prior range of x offsets in au.
                Defaults to [-100, 100].
            yoff_range (list, optional): Prior range of y offsets in au.
                Defaults to [-100, 100].
            voff_range (list, optional): Prior range of velocity offsets (i.e., the offset of systemic velocity) in
                km/s. Defaults to [-0.2, 0.2].
            incl_range (list, optional): Prior range of inclination offsets in
                degrees, from ``incl`` givne in ``makegrid``. Defaults to [-45, 45].
            pa_range (list, optional): Prior range of position-angle offsets
                in degrees, from ``pa`` given in ``makegrid``. Defaults to [-45, 45].
            fixed_params (dict, optional): Values of parameters to hold fixed.
                Unspecified parameters remain free. Defaults to {}.
            filename (str, optional): Prefix for fitting products. Defaults to
                ``'channelfit'``.
            show (bool, optional): Whether to show the corner plot. Defaults to
                False.
            save_result (bool, optional): Whether to save fitted parameter
                values. Defaults to True.
            save_corner (bool, optional): Whether to save the corner plot.
                Defaults to True.
            print_result (bool, optional): Whether to print fitted values.
                Defaults to True.
            kwargs_emcee_corner (dict, optional): Additional arguments passed
                to ``emcee_corner``. Defaults to {}.

        Returns:
            dict: Best-fit, lower, median, and upper parameter dictionaries,
            together with the reduced chi-square value.
        """

        p_fixed = {k: fixed_params[k] if k in fixed_params else None for k in self.paramkeys}
        self.free = {k: p_fixed[k] is None for k in self.paramkeys}

        if not self.free['paoff']:
            self.update_pa(p_fixed['paoff'])
        if not self.free['incloff']:
            self.update_incl(p_fixed['incloff'])
        if not self.free['cs']:
            self.update_prof(p_fixed['cs'])
        if not (self.free['paoff'] or self.free['h1'] or self.free['h2']):
            self.update_xdisk(p_fixed['h1'], p_fixed['h2'])
        if not (self.free['paoff'] or self.free['Rc'] or self.free['Rin']):
            self.update_getvlos(p_fixed['Rc'], p_fixed['Rin'])
        if not (self.free['paoff'] or self.free['h1'] or self.free['h2']
                or self.free['Rc'] or self.free['Rin']):
            self.update_vlos(p_fixed['h1'], p_fixed['h2'])

        p_fixed = np.array([p_fixed[k] for k in self.paramkeys])
        self.chain = None
        self.lnp = None
        notfixed = np.equal(p_fixed, None)
        runfit = None in p_fixed

        def chi2(q: list[float] | np.ndarray) -> float:
            """Calculate chi-square with a correction for pixels per beam.

            Args:
                q (array-like): Full model parameter vector in self.paramkeys order,
                    in physical units rather than logarithmic sampling coordinates.

            Returns:
                float: Noise- and beam-area-normalized squared residual sum, or
                infinity if the model contains nonfinite values.
            """
            model = self.cubemodel(*q)
            if not np.all(np.isfinite(model)):
                return np.inf
            return np.nansum((self.data_valid - model)**2) \
                / self.rms**2 / self.pixperbeam

        def reduced_chi2(q: list[float] | np.ndarray) -> float:
            """Divide chi-square by the effective number of degrees of freedom.

            Args:
                q (array-like): Full model parameter vector in physical units and
                    self.paramkeys order.

            Returns:
                float: Reduced chi-square, counting an extra fitted intensity scale
                when moment-0 scaling is disabled. Infinity for nonpositive degrees of freedom.
            """
            n_data = np.count_nonzero(np.isfinite(self.data_valid)) \
                / self.pixperbeam
            n_free = np.count_nonzero(notfixed)
            if 'mom0' not in self.scaling:
                n_free += 1
            dof = n_data - n_free
            return chi2(q) / dof if dof > 0 else np.inf

        if runfit:
            ilog = np.array([0, 1, 7])
            i = ilog[np.not_equal(p_fixed[ilog], None)]
            p_fixed[i] = np.log10(p_fixed[i].astype('float'))
            labels = np.array(self.paramkeys).copy()
            labels[ilog] = ['log'+labels[i] for i in ilog]
            labels = labels[notfixed]
            kwargs0 = {'nwalkers_per_ndim': 16, 'nburnin': 200,
                       'nsteps': 500, 'labels': labels,
                       'rangelevel': None, 'range_corner': None,
                       'figname': f'{filename}.corner.png',
                       'show_corner': show}
            kw = dict(kwargs0, **kwargs_emcee_corner)
            if not save_corner:
                kw['figname'] = None
            if self.progressbar:
                total = kw['nwalkers_per_ndim'] * len(p_fixed[notfixed])
                total *= kw['nburnin'] + kw['nsteps'] + 2
                bar = tqdm(total=total)
                bar.set_description('Within the ranges')

            def lnprob(p: np.ndarray) -> float:
                """Evaluate the log likelihood after restoring fixed parameters.

                Args:
                    p (array-like): Free parameters in sampling coordinates, with Mstar,
                        Rc, and Ienv represented by their base-10 logarithms when free.

                Returns:
                    float: Minus half the chi-square, or negative infinity if both
                    surfaces are enabled and h1 exceeds h2.
                """
                if self.progressbar:
                    bar.update(1)
                q = p_fixed.copy()
                q[notfixed] = p
                q[ilog] = 10**q[ilog]
                h1, h2 = q[3], q[4]
                if min(h1, h2) >= 0 and h1 > h2:
                    return -np.inf

                return -0.5 * chi2(q)

            plim = np.array([Mstar_range, Rc_range,
                             cs_range, h1_range, h2_range,
                             pI_range, Rin_range, Ienv_range,
                             xoff_range, yoff_range, voff_range,
                             incl_range, pa_range])
            plim[ilog] = np.log10(plim[ilog])
            plim = plim[notfixed].T
            if type(r_c := kw['range_corner']) is dict:
                r_c = [r_c[k] if k in r_c else 0.8 for k in self.paramkeys]
                for i in ilog:
                    r_c[i] = r_c[i] if type(r_c[i]) is float else np.log10(r_c[i])
                r_c = [a for a, k in zip(r_c, self.paramkeys) if self.free[k]]
                kw['range_corner'] = r_c

            mcmc = emcee_corner(plim, lnprob, simpleoutput=False, **kw)
            i_mcmc = 4
            if kw.get('return_chain', False):
                chain_free = mcmc[i_mcmc]
                i_mcmc += 1
                chain = np.empty((len(p_fixed), chain_free.shape[1]), dtype=float)
                chain[notfixed] = chain_free
                chain[~notfixed] = p_fixed[~notfixed].astype(float)[:, None]
                chain[ilog] = 10**chain[ilog]
                self.chain = chain
            if kw.get('return_lnp', False):
                self.lnp = mcmc[i_mcmc]

            def get_p(i: int) -> np.ndarray:
                """Restore a full physical parameter vector from an MCMC summary.

                Args:
                    i (int): Summary index: 0 for best-fit, 1 for lower, 2 for median,
                        or 3 for upper values.

                Returns:
                    numpy.ndarray: Fixed and fitted parameters in self.paramkeys order,
                    with logarithmic sampling coordinates converted to physical values.
                """
                p = p_fixed.copy()
                p[notfixed] = mcmc[i]
                p[ilog] = 10**p[ilog]
                return p
            self.popt = get_p(0)
            self.plow = get_p(1)
            self.pmid = get_p(2)
            self.phigh = get_p(3)
        else:
            self.popt = p_fixed
            self.plow = p_fixed
            self.pmid = p_fixed
            self.phigh = p_fixed

        self.chi2r = reduced_chi2(self.popt)

        self.pa_rad = self.pa_rad + np.radians(self.popt[12])
        self.sinpa = np.sin(self.pa_rad)
        self.cospa = np.cos(self.pa_rad)
        ulist = ['Msun', 'au', 'km/s', '', '', '', 'au', '',
                 'au', 'au', 'km/s', 'deg', 'deg']
        digits = [2, 0, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2]
        if print_result:
            print('Parameter values (opt, low, mid, high):')
            for i, (k, d, u) in enumerate(zip(self.paramkeys, digits, ulist)):
                p = [self.popt[i], self.plow[i], self.pmid[i], self.phigh[i]]
                print(f'{k} = {p[0]:.{d}f}, {p[1]:.{d}f},'
                      + f' {p[2]:.{d}f}, {p[3]:.{d}f} {u}')
        if runfit and save_result:
            plist = [self.popt, self.plow, self.pmid, self.phigh]
            with open(filename+'.popt.txt', 'w') as f:
                f.write('#Rows:' + ','.join(self.paramkeys) + '\n')
                f.write('#Columns:' + ','.join(['popt', 'plow', 'pmid', 'phigh']) + '\n')
                np.savetxt(f, np.transpose(plist))
        self.popt = dict(zip(self.paramkeys, self.popt))
        self.plow = dict(zip(self.paramkeys, self.plow))
        self.pmid = dict(zip(self.paramkeys, self.pmid))
        self.phigh = dict(zip(self.paramkeys, self.phigh))
        return {'popt': self.popt, 'plow': self.plow, 'pmid': self.pmid,
                'phigh': self.phigh, 'chi2r': getattr(self, 'chi2r', None)}

    def make_model_products(self, **kwargs: float
                            ) -> dict[str, np.ndarray | fits.Header]:
        """Build model and residual cubes with an adjusted FITS header.

        Args:
            **kwargs: Parameters passed to cubemodel. Uses self.popt when no
                parameters are supplied; supplied values replace that dictionary.

        Returns:
            dict: Cubes under ``model``, ``residual``, and ``beforeconvolving``,
            plus the cropped-grid FITS ``header``. Unmodeled channels contain NaN.

        All model parameters are marked free to refresh cached model quantities.
        """
        h = self.header.copy()
        h['NAXIS1'] = len(self.x)
        h['NAXIS2'] = len(self.y)
        h['NAXIS3'] = len(self.v)
        h['CRPIX1'] = h['CRPIX1'] - self.offpix[0]
        h['CRPIX2'] = h['CRPIX2'] - self.offpix[1]
        h['CRPIX3'] = h['CRPIX3'] - self.offpix[2]
        nx = h['NAXIS1']
        ny = h['NAXIS2']
        for k in self.free.keys():
            self.free[k] = True
        p = self.popt if kwargs == {} else kwargs
        m = self.cubemodel(**p)
        m0 = self.cubemodel(**p, convolving=False)

        def concat(m: np.ndarray) -> np.ndarray:
            """Restore omitted velocity channels as NaN planes.

            Args:
                m (numpy.ndarray): Model cube containing the selected velocity channels.

            Returns:
                numpy.ndarray: Cube covering self.v, with NaN in excluded channels.
            """
            if len(self.v_red) > 0:
                m_blue = m[self.v_valid < np.min(self.v_red)]
            else:
                m_blue = m * 1
                m_red = np.full((0, ny, nx), np.nan)
            if len(self.v_blue) > 0:
                m_red = m[np.max(self.v_blue) < self.v_valid]
            else:
                m_red = m * 1
                m_blue = np.full((0, ny, nx), np.nan)
            nanblue = np.full((len(self.v_nanblue), ny, nx), np.nan)
            nanmid = np.full((len(self.v_nanmid), ny, nx), np.nan)
            nanred = np.full((len(self.v_nanred), ny, nx), np.nan)
            model = nanblue
            if len(m_blue) > 0:
                model = np.append(model, m_blue, axis=0)
            if len(nanmid) > 0:
                model = np.append(model, nanmid, axis=0)
            if len(m_red) > 0:
                model = np.append(model, m_red, axis=0)
            if len(nanred) > 0:
                model = np.append(model, nanred, axis=0)
            return model

        model = concat(m)
        return {'model': model,
                'residual': self.data - model,
                'beforeconvolving': concat(m0),
                'header': h}

    def modeltofits(self, filehead: str = 'best', **kwargs: float) -> None:
        """Write the best-fit model and residual cubes to FITS files.

        Args:
            filehead (str, optional): Prefix of the output FITS files.
                Defaults to ``'best'``.
            **kwargs: Model parameters. The stored best-fit parameters are
                used when no values are supplied.
        """
        w = wcs.WCS(naxis=3)
        products = self.make_model_products(**kwargs)

        def tofits(d: np.ndarray, ext: str) -> None:
            """Write one model product using its adjusted FITS metadata.

            Args:
                d (numpy.ndarray): Cube to write.
                ext (str): Product suffix in the output name filehead.ext.fits.
                    For ``'beforeconvolving'``, set units to Jy/pixel and remove beam
                    metadata. Existing files are overwritten.
            """
            h = products['header'].copy()
            if ext == 'beforeconvolving':
                h['BUNIT'] = 'Jy/pixel'
                for k in ['BMAJ', 'BMIN', 'BPA']:
                    if k in h:
                        del h[k]
            header = w.to_header()
            hdu = fits.PrimaryHDU(d, header=header)
            for k in h.keys():
                if not ('COMMENT' in k or 'HISTORY' in k):
                    hdu.header[k] = h[k]
            hdu = fits.HDUList([hdu])
            hdu.writeto(f'{filehead}.{ext}.fits', overwrite=True)

        tofits(products['model'], 'model')
        tofits(products['residual'], 'residual')
        tofits(products['beforeconvolving'], 'beforeconvolving')

    def plotmom(self, mode: str, filename: str = 'mom01.png',
                save: bool = True, show: bool = False,
                **kwargs: float) -> None:
        """Plot moment-0 contours over a moment-1 image.

        Args:
            mode (str): Data product to plot: ``'obs'``, ``'model'``, or
                ``'residual'``.
            filename (str, optional): Output figure name. Defaults to
                ``'mom01.png'``.
            save (bool, optional): Whether to save the figure. Defaults to
                True.
            show (bool, optional): Whether to show the figure. Defaults to
                False.
            **kwargs: Model parameters used for model or residual plots.
        """
        if 'mod' in mode or 'res' in mode or 'clean' in mode:
            if kwargs != {}:
                self.popt = kwargs
            d = self.cubemodel(**self.popt)
            m = makemom012(d, self.v_valid, self.rms)
        if 'obs' in mode:
            mom0 = self.mom0
            mom1 = self.mom1
            label = 'Obs.'
        elif 'mod' in mode:
            mom0 = m['mom0']
            mom1 = m['mom1']
            label = 'Model'
        elif 'res' in mode:
            mom0 = self.mom0 - m['mom0']
            mom1 = self.mom1 - m['mom1']
            label = r'Obs. $-$ model'
        levels = np.arange(1, 20) * 3 * self.sigma_mom0
        levels = np.sort(np.r_[-levels, levels])
        fig = plt.figure()
        ax = fig.add_subplot(1, 1, 1)
        vplot = (np.nanpercentile(self.mom1, 99)
                 - np.nanpercentile(self.mom1, 1)) / 2.
        m = ax.pcolormesh(self.x, self.y, mom1, cmap='jet',
                          shading='nearest', vmin=-vplot, vmax=vplot)
        fig.colorbar(m, ax=ax, label=label + r' mom1 (km s$^{-1}$)')
        ax.contour(self.x, self.y, mom0, colors='gray', levels=levels)
        r = np.linspace(-1, 1, 3) * self.x.max() * 1.42
        ax.plot(r * self.sinpa, r * self.cospa, 'k:')
        ax.plot(r * self.cospa, -r * self.sinpa, 'k:')
        bpos = np.max(self.x) - 0.7 * self.bmaj
        e = Ellipse((bpos, -bpos), width=self.bmin, height=self.bmaj,
                    angle=self.bpa * np.sign(self.dx), facecolor='gray')
        ax.add_patch(e)
        ax.set_xlabel('R.A. offset (au)')
        ax.set_ylabel('Dec. offset (au)')
        ax.set_xlim(self.x.max() * 1.01, self.x.min() * 1.01)
        ax.set_ylim(self.y.min() * 1.01, self.y.max() * 1.01)
        ax.set_aspect(1)
        if save:
            fig.savefig(filename)
        if show:
            plt.show()
        plt.close()

    def plotdecon(self, filehead: str = 'test', save: bool = True,
                  show: bool = False) -> None:
        """Plot the deconvolved moment-0 map and its residual in noise units.

        Args:
            filehead (str, optional): Prefix for the output figures, saved as
                filehead.decon.png and filehead.resdecon.png. Defaults to ``'test'``.
            save (bool, optional): Save the figures. Defaults to True.
            show (bool, optional): Display the figures. Defaults to False.

        Prints a message and returns if deconvolution products are unavailable.
        """
        if not (hasattr(self, 'mom0decon') and hasattr(self, 'resdecon')):
            print('No deconvolution solutions and residual generated.')
            return
        cc = self.mom0decon / self.sigma_mom0
        cr = self.resdecon / self.sigma_mom0
        ccmax = np.max(cc)
        ccmin = np.min(cc)
        for c, vmin, vmax, s, ext in zip([cc, cr],
                                         [ccmin, -6],
                                         [ccmax, 6],
                                         ['deconvolved mom0', 'mom0 residual'],
                                         ['decon', 'resdecon']):
            fig = plt.figure()
            ax = fig.add_subplot(1, 1, 1)
            m = ax.pcolormesh(self.x, self.y, c, cmap='jet',
                              shading='nearest', vmin=vmin, vmax=vmax)
            fig.colorbar(m, ax=ax, label=f'{s} / ' + r'$\sigma$')
            r = np.linspace(-1, 1, 3) * self.x.max() * 1.42
            ax.plot(r * self.sinpa, r * self.cospa, ':', color='gray')
            ax.plot(r * self.cospa, -r * self.sinpa, ':', color='gray')
            bpos = np.max(self.x) - 0.7 * self.bmaj
            e = Ellipse((bpos, -bpos), width=self.bmin, height=self.bmaj,
                        angle=self.bpa * np.sign(self.dx), facecolor='gray')
            ax.add_patch(e)
            ax.set_xlabel('R.A. offset (au)')
            ax.set_ylabel('Dec. offset (au)')
            ax.set_xlim(self.x.max() * 1.01, self.x.min() * 1.01)
            ax.set_ylim(self.y.min() * 1.01, self.y.max() * 1.01)
            ax.set_aspect(1)
            if save:
                fig.savefig(f'{filehead}.{ext}.png')
            if show:
                plt.show()
            plt.close()
