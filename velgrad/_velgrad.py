# -*- coding: utf-8 -*-
"""
This script derives the 2D central position at each velocity channel from a
channel map in FITS form (AXIS1=deg, AXIS2=deg, AXIS3=Hz), and fits the
major-offset vs. velocity with a power-law function. The outputs are the
central points on the R.A.-Dec., major-minor, and major-velocity planes.
The main class VelGrad can be imported to perform each step separately:
get the central points, write them, fit them, output the fit result, and plot
the central points.
"""


from collections.abc import Callable
from typing import Literal

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse
from matplotlib.ticker import NullFormatter
from astropy import constants, units
from scipy.optimize import curve_fit

from utils import emcee_corner, ReadFits, rot


GG = constants.G.si.value
M_sun = constants.M_sun.si.value
au = units.au.to('m')
unit = 1.e6 * au / GG / M_sun


def gauss2d(xy: tuple[np.ndarray, np.ndarray] | np.ndarray,
            peak: float, cx: float, cy: float, wx: float, wy: float,
            pa: float) -> np.ndarray:
    """Evaluate a rotated elliptical Gaussian and flatten the result.

    Args:
        xy (tuple): Broadcast-compatible x and y coordinate arrays.
        peak (float): Peak intensity of the Gaussian.
        cx (float): Center along the x axis, in coordinate units.
        cy (float): Center along the y axis, in coordinate units.
        wx (float): Half-width at half maximum along the rotated s axis,
            in coordinate units.
        wy (float): Half-width at half maximum along the rotated t axis,
            in coordinate units.
        pa (float): Rotation angle passed to rot, in radians.

    Returns:
        numpy.ndarray: Flattened Gaussian intensities.
    """
    x, y = xy
    s, t = rot(x - cx, y - cy, pa)
    return np.ravel(peak * np.exp2(-s**2 / wx**2 - t**2 / wy**2))


def _emcee_options(kwargs_emcee_corner):
    """Copy sampler options and protect the velocity-gradient output contract."""
    options = dict(kwargs_emcee_corner or {})
    protected = {'bounds', 'log_prob_fn', 'args', 'simpleoutput',
                 'return_chain', 'return_lnp'}
    conflicts = protected.intersection(options)
    if conflicts:
        names = ', '.join(sorted(conflicts))
        raise ValueError(f'kwargs_emcee_corner cannot override internal arguments: {names}')
    return options


def emcee_custom(plim: np.ndarray, lnprob: Callable[[np.ndarray], float],
                 fixcenter: bool, return_chain: bool = False,
                 return_lnp: bool = False,
                 kwargs_emcee_corner: dict[str, object] | None = None,
                 parameter_names: tuple[str, ...] | None = None) -> list[np.ndarray]:
    """Run MCMC with the sampling settings used by velocity-gradient fits.

    Args:
        plim (numpy.ndarray): Lower and upper parameter bounds with shape
            (2, nparameter).
        lnprob (callable): Log-probability function accepting the sampled
            parameter vector.
        fixcenter (bool): Sample only the final parameter column and prepend
            two zero center offsets to the fitted values and uncertainties.
        return_chain (bool, optional): Append the sampled chain to the
            returned list. Defaults to False.
        return_lnp (bool, optional): Append sampled log probabilities to the
            returned list, after the chain if requested. Defaults to False.
        kwargs_emcee_corner (dict or None): Options overriding the sampling
            defaults. Bounds, likelihood arguments, simpleoutput, return_chain,
            and return_lnp are controlled internally or by explicit arguments.
        parameter_names (tuple or None): Canonical names for all prior columns.
            Used as default labels and for named corner ranges. With fixcenter,
            only the final name is sampled. Missing named ranges default to 0.8.

    Returns:
        list: Fitted parameters and uncertainties, followed by any requested
        chain and log probabilities. Optional sampling outputs retain only
        sampled parameters; they are not padded with fixed center offsets.
    """
    options = {'nwalkers_per_ndim': 16, 'nburnin': 2000, 'nsteps': 2000}
    if parameter_names is not None:
        if len(parameter_names) != plim.shape[1]:
            raise ValueError('parameter_names must match the prior columns')
        parameter_names = parameter_names[-1:] if fixcenter else parameter_names
        options['labels'] = list(parameter_names)
    options.update(_emcee_options(kwargs_emcee_corner))
    named_ranges = options.get('range_corner')
    if isinstance(named_ranges, dict):
        if parameter_names is None:
            raise ValueError('Named corner ranges require parameter_names')
        options['range_corner'] = [named_ranges.get(name, 0.8)
                                   for name in parameter_names]
    mcmc = emcee_corner(plim[:, -1:] if fixcenter else plim,
                        lnprob, simpleoutput=True,
                        return_chain=return_chain,
                        return_lnp=return_lnp, **options)
    popt, perr = mcmc[:2]
    i_mcmc = 2
    if fixcenter:
        popt = np.array([0, 0, popt[0]])
        perr = np.array([0, 0, perr[0]])
    output = [popt, perr]
    if return_chain:
        output.append(mcmc[i_mcmc])
        i_mcmc += 1
    if return_lnp:
        output.append(mcmc[i_mcmc])
    return output


def r_kep_out(v: float | np.ndarray, M_p: float, v_break: float,
              p_low: float, vsys: float) -> float | np.ndarray:
    """Evaluate a signed broken power law for radius as a function of velocity.

    Args:
        v (float or numpy.ndarray): Velocities in km/s.
        M_p (float): Radius-velocity normalization in au (km/s)**2, giving
            r_break = M_p / v_break**2.
        v_break (float): Positive break speed relative to vsys, in km/s.
        p_low (float): Exponent in radius proportional to speed**(-p_low)
            below the break. Above the break the exponent is 2.
        vsys (float): Systemic-velocity offset in the same frame as v, in km/s.

    Returns:
        float or numpy.ndarray: Signed radius in au, positive for v > vsys
        and negative for v < vsys. The expression is singular at v = vsys.
    """
    v_s, v_a = np.sign(v - vsys), np.abs(v - vsys)
    p = 2. + (p_low - 2.) * (1 + np.sign(v_break - v_a)) / 2.
    r_break = M_p / v_break**2
    radius = v_s * r_break * (v_a / v_break)**(-p)
    return float(radius) if np.ndim(radius) == 0 else radius


class VelGrad(ReadFits):
    """Measure emission centers, a velocity gradient, and dynamical mass."""

    def get_2Dcenter(self, cutoff: float = 5, vmask: list[float] = [0, 0],
                     minrelerr: float = 0, minabserr: float = 0,
                     method: Literal['mean', 'peak', 'gauss'] = 'mean') -> None:
        """Measure the two-dimensional emission center in each channel.

        Args:
            cutoff (float, optional): Intensity threshold in units of the RMS
                noise. Defaults to 5.
            vmask (list, optional): Velocity interval to exclude in km/s.
                Defaults to [0, 0].
            minrelerr (float, optional): Uncertainty floor as a fraction of the
                absolute measured coordinate. Defaults to 0.
            minabserr (float, optional): Uncertainty floor as a fraction of the
                beam major axis. Defaults to 0.
            method (str, optional): Center estimator: ``'mean'``, ``'peak'``,
                or ``'gauss'``. Defaults to ``'mean'``.

        Note:
            Fitting uses the largest of the measured uncertainty,
            ``minabserr * beam_major_axis``, and ``minrelerr * abs(coordinate)``.
            Both default to 0, imposing no additional floors. Positive values
            limit the weight of precise points and may change fit results.
        """
        dx, dy = self.dx, self.dy
        xmax, ymax = np.max(self.x), np.max(self.y)
        rms, data = self.rms, self.data

        def clipped_error(err: float, val: float) -> float:
            """Apply the relative and beam-based floors to a center uncertainty.

            Args:
                err (float): Estimated center uncertainty in au.
                val (float): Measured center coordinate in au.

            Returns:
                float: Maximum of err, minrelerr times the absolute coordinate,
                and minabserr times the beam major axis.
            """
            return float(max(err, minrelerr * np.abs(val), minabserr * self.bmaj))

        X_org, Y_org = np.meshgrid(self.x, self.y)
        xc, yc, dxc, dyc = [], [], [], []
        for d_org, v in zip(data, self.v):
            cond = d_org > cutoff * rms
            d, X, Y = d_org[cond], X_org[cond], Y_org[cond]
            xval, xerr, yval, yerr = np.nan, np.nan, np.nan, np.nan
            if (len(np.unique(X)) > 1 and len(np.unique(Y)) > 1
                    and (v < vmask[0] or vmask[1] < v)):
                beamarea = np.pi * self.bmaj * self.bmin / 4 / np.log(2)
                beamarea = beamarea / np.abs(self.dx * self.dy)  # pixel/beam
                corrected_rms = rms * np.sqrt(beamarea)
                if method == 'mean':
                    xval = np.sum(d * X) / np.sum(d)
                    xerr = corrected_rms \
                        * np.sqrt(np.sum((X - xval)**2)) / np.sum(d)
                    yval = np.sum(d * Y) / np.sum(d)
                    yerr = corrected_rms \
                        * np.sqrt(np.sum((Y - yval)**2)) / np.sum(d)
                elif method == 'peak':
                    xval = X[np.argmax(d)]
                    xerr = self.bmaj / (np.max(d) / rms)
                    yval = Y[np.argmax(d)]
                    yerr = self.bmaj / (np.max(d) / rms)
                elif method == 'gauss':
                    if len(d) < 7:
                        continue
                    bounds = [[0, -xmax, -ymax, dx, dy, 0],
                              [d.max() * 2, xmax, ymax, xmax, ymax, np.pi]]
                    try:
                        popt, pcov = curve_fit(gauss2d,
                                               (X.ravel(), Y.ravel()),
                                               d.ravel(), max_nfev=1000,
                                               sigma=X.ravel() * 0 + corrected_rms,
                                               absolute_sigma=True,
                                               bounds=bounds)
                        xval, yval = popt[[1, 2]]
                        xerr, yerr = np.sqrt(np.diag(pcov))[[1, 2]]
                    except RuntimeError:
                        pass
                xerr = clipped_error(xerr, xval)
                yerr = clipped_error(yerr, yval)
            xc.append(xval)
            dxc.append(xerr)
            yc.append(yval)
            dyc.append(yerr)
        xc, dxc, yc, dyc = np.array([xc, dxc, yc, dyc])
        self.center = {'xc': xc, 'dxc': dxc, 'yc': yc, 'dyc': dyc}

    def filtering(self, pa0: float = 0.0, fixcenter: bool = True,
                  axisfilter: bool = False, lowvelfilter: bool = False,
                  filename: str = 'velgrad',
                  save_points: bool = True,
                  print_result: bool = True,
                  return_chain: bool = False,
                  return_lnp: bool = False,
                  kwargs_emcee_corner: dict[str, object] | None = None
                  ) -> dict[str, float | dict[str, np.ndarray]]:
        """Fit a velocity-gradient axis and filter inconsistent channels.

        Args:
            pa0 (float, optional): Initial position angle in degrees. Defaults
                to 0.
            fixcenter (bool, optional): Whether to fix the gradient center at
                the image origin. Defaults to True.
            axisfilter (bool, optional): Whether to reject centers inconsistent
                with the fitted gradient axis. Defaults to False.
            lowvelfilter (bool, optional): Whether to reject low-velocity
                centers inside the maximum projected radius. Defaults to
                False.
            filename (str, optional): Prefix for the output point table.
                Defaults to ``'velgrad'``.
            save_points (bool, optional): Whether to write the retained channel
                centers. Defaults to True.
            print_result (bool, optional): Whether to print fit information in terminal.
                Defaults to True.
            return_chain (bool, optional): Whether to store the MCMC chain in
                ``self.chain_grad``. Defaults to False.
            return_lnp (bool, optional): Whether to store log probabilities in
                ``self.lnp_grad``. Defaults to False.
            kwargs_emcee_corner (dict or None): Options passed to emcee_corner
                for every preliminary and final gradient fit, overriding the
                defaults (8 walkers per dimension, 2000 burn-in, 8000 steps).
                Set figname/show_corner to save/display corner plots. A reused
                figname is overwritten by subsequent filtering passes. Named
                range_corner keys are xoff, yoff, pa; fixed offsets are omitted,
                missing entries use 0.8, and custom labels do not change keys.
                Use return_chain/return_lnp above to retain sampling outputs.
                The supplied dictionary is not modified. Defaults to None.

        Returns:
            dict: Best-fit center and position angle, their uncertainties, the
                reduced chi-square, and retained channel centers.
        """
        kwargs_emcee_corner = _emcee_options(kwargs_emcee_corner)
        xc = self.center['xc'] * 1
        yc = self.center['yc'] * 1
        dxc = self.center['dxc'] * 1
        dyc = self.center['dyc'] * 1
        n = len(self.v)
        n0 = np.argmin(np.abs(self.v))
        if not fixcenter:
            for i in range(n):
                j = 2 * n0 - i
                if j < 0 or n <= j:
                    xc[i] = yc[i] = dxc[i] = dyc[i] = np.nan
                elif np.isnan(xc[i]) or np.isnan(yc[i]):
                    xc[i] = yc[i] = dxc[i] = dyc[i] = np.nan
                    xc[j] = yc[j] = dxc[j] = dyc[j] = np.nan
        if not np.any(~np.isnan(xc) * ~np.isnan(yc)):
            print('No blue-red pair.')

        def bad_channels(x_in: np.ndarray, y_in: np.ndarray,
                         xoff: float, yoff: float, pa: float) -> np.ndarray:
            """Flag channel centers inconsistent with the fitted geometry.

            Args:
                x_in (numpy.ndarray): Channel-center x coordinates in au.
                y_in (numpy.ndarray): Channel-center y coordinates in au.
                xoff (float): Fitted center x offset in au.
                yoff (float): Fitted center y offset in au.
                pa (float): Fitted gradient position angle in degrees.

            Returns:
                numpy.ndarray: Rejection flags from the normalized symmetry and
                axis residuals. Symmetry is tested only when fixcenter is False;
                axis residuals are tested only when axisfilter is True. Returns
                all false-valued entries if no valid centers exist.
            """
            if np.all(np.isnan(x_in) | np.isnan(y_in)):
                return np.full_like(x_in, False, dtype=bool)
            x0 = x_in - xoff
            y0 = y_in - yoff
            if fixcenter:
                x = x0 * 0
                y = y0 * 0
            else:
                x = x0 + x0[::-1]
                y = y0 + y0[::-1]
            parad = np.radians(pa)
            d = x0 * np.cos(parad) - y0 * np.sin(parad)
            if not axisfilter:
                d = d * 0
            sx2 = np.clip(np.nanmean(x**2), 1e-10, None)
            sy2 = np.clip(np.nanmean(y**2), 1e-10, None)
            sd2 = np.clip(np.nanmean(d**2), 1e-10, None)
            a = x**2 / sx2 + y**2 / sy2 + d**2 / sd2
            if fixcenter:
                return a > 3.84  # 3.84, 6.65, 8.81 covers 95, 99, 99.7%
            else:
                return a > 7.82  # 7.82, 11.35, 13.94 covers 95, 99, 99.7%

        def chi2(p: list[float | np.ndarray] | np.ndarray,
                 x_in: np.ndarray, y_in: np.ndarray,
                 dx_in: np.ndarray, dy_in: np.ndarray) -> float:
            """Calculate the fitting objective for a center and gradient angle.

            Args:
                p (array-like): Center x offset in au, center y offset in au, and
                    gradient position angle in degrees.
                x_in (numpy.ndarray): Channel-center x coordinates in au.
                y_in (numpy.ndarray): Channel-center y coordinates in au.
                dx_in (numpy.ndarray): Uncertainties in x coordinates in au.
                dy_in (numpy.ndarray): Uncertainties in y coordinates in au.

            Returns:
                float: Sum of weighted axis residuals and, when the center is free,
                symmetry residuals between reversed channel pairs. Centers with
                NaN x or y coordinates are excluded.
            """
            xoff, yoff, pa = p
            c = ~np.isnan(x_in) & ~np.isnan(y_in)
            x, y, dx, dy = x_in[c], y_in[c], dx_in[c], dy_in[c]
            x = (x - xoff) / dx
            y = (y - yoff) / dy
            if fixcenter:
                d1 = x * 0
                d2 = y * 0
            else:
                d1 = (x + x[::-1])**2
                d2 = (y + y[::-1])**2
            parad = np.radians(pa)
            d3 = (x * np.cos(parad) - y * np.sin(parad))**2
            d3 = d3 / ((dx**2 + dy**2) / 2)
            return float(np.sum(d1 + d2 + d3))

        def low_velocity(x_in: np.ndarray, y_in: np.ndarray,
                         pa_in: float) -> np.ndarray:
            """Flag channels toward zero velocity from each side's largest offset.

            Args:
                x_in (numpy.ndarray): Center-subtracted x coordinates in au, in
                    channel order.
                y_in (numpy.ndarray): Center-subtracted y coordinates in au, in
                    channel order.
                pa_in (float): Gradient position angle in degrees.

            Returns:
                numpy.ndarray: Rejection flags between each side's largest absolute
                projected offset and the channel nearest zero velocity. All entries
                are false-valued when no valid centers exist.
            """
            parad = np.radians(pa_in)
            cospa = np.cos(parad)
            sinpa = np.sin(parad)
            c = np.full_like(x_in, False, dtype=bool)
            if np.all(np.isnan(x_in) | np.isnan(y_in)):
                return c
            x = x_in[:n0]
            y = y_in[:n0]
            if np.any(~np.isnan(x)) and np.any(~np.isnan(y)):
                imax = np.nanargmax(np.abs(x * sinpa + y * cospa))
                c[imax+1:n0+1] = True
            x = x_in[n0+1:]
            y = y_in[n0+1:]
            if np.any(~np.isnan(x)) and np.any(~np.isnan(y)):
                imax = np.nanargmax(np.abs(x * sinpa + y * cospa))
                c[n0:n0+1 + imax] = True
            return c.astype('bool')

        goodsolution = False
        xoff = yoff = pa_grad = np.nan
        self.chain_grad = None
        self.lnp_grad = None
        while not goodsolution:
            if np.all(np.isnan(xc) | np.isnan(yc)):
                print('No point survived.')
                break
            plim = np.array([[self.x.min(), self.y.min(), pa0 - 90.0],
                             [self.x.max(), self.y.max(), pa0 + 90.0]])
            if lowvelfilter:
                c1 = np.full_like(xc, False).astype(bool)
                for _ in range(4):
                    args = np.array([xc, yc, dxc, dyc]) * 1
                    args[0][c1] = args[1][c1] = args[2][c1] = args[3][c1] = np.nan
                    if fixcenter:
                        def lnprob(p: np.ndarray) -> float:
                            """Evaluate the gradient log likelihood with the center fixed at zero.

                            Args:
                                p (array-like): Sampled position angle in degrees, as a one-element
                                    parameter vector.

                            Returns:
                                float: Minus half the fitting objective for the current channel subset.
                            """
                            return -0.5 * chi2([0, 0, p], *args)
                    else:
                        def lnprob(p: np.ndarray) -> float:
                            """Evaluate the gradient log likelihood with a free center.

                            Args:
                                p (array-like): Center x and y offsets in au, followed by the gradient
                                    position angle in degrees.

                            Returns:
                                float: Minus half the fitting objective for the current channel subset.
                            """
                            return -0.5 * chi2(p, *args)
                    popt, perr = emcee_custom(
                        plim, lnprob, fixcenter,
                        kwargs_emcee_corner=kwargs_emcee_corner,
                        parameter_names=('xoff', 'yoff', 'pa'))
                    xoff, yoff, pa_grad = popt
                    if print_result:
                        print('xoff, yoff, pa ='
                              + f' {popt[0]:.2f}+/-{perr[0]:.2f} au,'
                              + f' {popt[1]:.2f}+/-{perr[1]:.2f} au,'
                              + f' {popt[2]:.2f}+/-{perr[2]:.2f} deg')
                    c1 = low_velocity(args[0] - xoff, args[1] - yoff, pa_grad)
                xc[c1] = yc[c1] = dxc[c1] = dyc[c1] = np.nan
            args = np.array([xc, yc, dxc, dyc])
            if fixcenter:
                def lnprob(p: np.ndarray) -> float:
                    """Evaluate the gradient log likelihood with the center fixed at zero.

                    Args:
                        p (array-like): Sampled position angle in degrees, as a one-element
                            parameter vector.

                    Returns:
                        float: Minus half the fitting objective for the current channel subset.
                    """
                    return -0.5 * chi2([0, 0, p], *args)
            else:
                def lnprob(p: np.ndarray) -> float:
                    """Evaluate the gradient log likelihood with a free center.

                    Args:
                        p (array-like): Center x and y offsets in au, followed by the gradient
                            position angle in degrees.

                    Returns:
                        float: Minus half the fitting objective for the current channel subset.
                    """
                    return -0.5 * chi2(p, *args)
            mcmc = emcee_custom(plim, lnprob, fixcenter,
                                return_chain=return_chain,
                                return_lnp=return_lnp,
                                kwargs_emcee_corner=kwargs_emcee_corner,
                                parameter_names=('xoff', 'yoff', 'pa'))
            popt, perr = mcmc[:2]
            i_mcmc = 2
            if return_chain:
                self.chain_grad = mcmc[i_mcmc]
                i_mcmc += 1
            if return_lnp:
                self.lnp_grad = mcmc[i_mcmc]
            xoff, yoff, pa_grad = popt
            if print_result:
                print('xoff, yoff, pa ='
                      + f' {popt[0]:.2f}+/-{perr[0]:.2f} au,'
                      + f' {popt[1]:.2f}+/-{perr[1]:.2f} au,'
                      + f' {popt[2]:.2f}+/-{perr[2]:.2f} deg')
            c2 = bad_channels(xc, yc, xoff, yoff, pa_grad)
            if np.any(c2):
                xc[c2] = yc[c2] = dxc[c2] = dyc[c2] = np.nan
            else:
                goodsolution = True

        xc, yc = xc - xoff, yc - yoff
        self.xoff, self.yoff, self.pa_grad = popt
        self.dxoff, self.dyoff, self.dpa_grad = perr
        self.kepler = {'xc': xc, 'dxc': dxc, 'yc': yc, 'dyc': dyc}
        dof = len(xc[~np.isnan(xc)]) - (1. if fixcenter else 3.)
        self.chi2r_grad = (chi2(popt, xc, yc, dxc, dyc) / dof
                           if dof > 0 else np.inf)

        if save_points:
            self.write_points(filename=filename, print_result=print_result)
        return {'xoff': self.xoff, 'yoff': self.yoff,
                'pa_grad': self.pa_grad,
                'dxoff': self.dxoff, 'dyoff': self.dyoff,
                'dpa_grad': self.dpa_grad,
                'chi2r_grad': self.chi2r_grad,
                'kepler': self.kepler}

    def write_points(self, filename: str = 'velgrad',
                     print_result: bool = True) -> np.ndarray:
        """Write the retained, center-subtracted channel positions to a table.

        Args:
            filename (str, optional): Output prefix; the table is written to
                filename.points.txt. Defaults to ``'velgrad'``.
            print_result (bool, optional): Print the output filename.
                Defaults to True.

        Returns:
            numpy.ndarray: Saved rows containing velocity in km/s, x and its
            uncertainty in au, and y and its uncertainty in au. Rows with NaN x
            coordinates are omitted. Requires self.kepler from filtering.
        """
        fname = filename + '.points.txt'
        res = np.c_[self.v, self.kepler['xc'], self.kepler['dxc'],
                    self.kepler['yc'], self.kepler['dyc']]
        res = res[~np.isnan(self.kepler['xc'])]
        np.savetxt(fname, res,
                   header='v (km/s), x (au), dx (au), y (au), dy (au)')
        if print_result:
            print(f'- Wrote to {fname}')
        return res

    def calc_mstar(self, incl: float = 90,
                   voff_range: list[float] = [-0.5, 0.5],
                   voff_fixed: float | None = 0,
                   minabserr: float = 0, minrelerr: float = 0,
                   print_result: bool = True,
                   return_chain: bool = False,
                   return_lnp: bool = False,
                   kwargs_emcee_corner: dict[str, object] | None = None
                   ) -> dict[str, float | np.ndarray | None]:
        """Fit a rotation profile and estimate the central stellar mass.

        Args:
            incl (float, optional): Inclination angle in degrees. Defaults to
                90.
            voff_range (list, optional): Prior range of the systemic-velocity
                offset in km/s. Defaults to [-0.5, 0.5].
            voff_fixed (float or None, optional): Fixed velocity offset in
                km/s. None fits the offset. Defaults to 0.
            minabserr (float, optional): Uncertainty floor as a fraction of the
                beam major axis. Defaults to 0.
            minrelerr (float, optional): Uncertainty floor as a fraction of the
                absolute measured coordinate. Defaults to 0.
            print_result (bool, optional): Whether to print fitted values in terminal.
                Defaults to True.
            return_chain (bool, optional): Whether to store the MCMC chain in
                ``self.chain_mstar``. Defaults to False.
            return_lnp (bool, optional): Whether to store log probabilities in
                ``self.lnp_mstar``. Defaults to False.
            kwargs_emcee_corner (dict or None): Options passed to emcee_corner,
                overriding the defaults (8 walkers per dimension, 2000 burn-in,
                8000 steps). Set figname/show_corner to save/display plots.
                Named range_corner keys are M_p, v_break, p_low, voff; fixed
                voff is omitted and missing entries use 0.8. p_low is sampled
                as the radius-versus-speed exponent, before the reciprocal
                used for terminal reporting. Use return_chain/return_lnp above
                to retain sampling outputs. The dictionary is not modified.
                Defaults to None.

        Returns:
            dict: Stellar mass and uncertainty, characteristic radius and
                velocity, fit parameters and uncertainties, and reduced
                chi-square.

        Note:
            Fitting uses the largest of the measured uncertainty,
            ``minabserr * beam_major_axis``, and ``minrelerr * abs(coordinate)``.
            Both default to 0, imposing no additional floors. Positive values
            limit the weight of precise points and may change fit results.
        """
        kwargs_emcee_corner = _emcee_options(kwargs_emcee_corner)
        self.incl = incl
        sini2 = np.sin(np.radians(incl))**2
        xc = self.kepler['xc'] * 1
        yc = self.kepler['yc'] * 1
        dxc = self.kepler['dxc'] * 1
        dyc = self.kepler['dyc'] * 1
        self.Rkep = np.nan
        self.Vkep = np.nan
        self.vmid = np.nan
        self.Mstar = np.nan
        self.popt = None
        self.chain_mstar = None
        self.lnp_mstar = None
        if not np.any(c := ~np.isnan(xc) * ~np.isnan(yc)):
            print('No point to calculate Rkep, Vkep, and Mstar.')
        else:
            v, x, y, dx, dy = self.v[c], xc[c], yc[c], dxc[c], dyc[c]
            sin_g = np.sin(np.radians(self.pa_grad))
            cos_g = np.cos(np.radians(self.pa_grad))
            r = x * sin_g + y * cos_g
            dr = np.hypot(dx * sin_g, dy * cos_g)
            dr = np.max([dr, minrelerr * np.abs(r),
                         [minabserr * self.bmaj] * len(dr)], axis=0)
            s_model = np.sign(np.sum(r * v))
            Rkep = np.max(np.abs(r)) / 0.760  # Appendix A in Aso+15_ApJ_812_27
            Vkep = np.min(np.abs(v))
            if print_result:
                print(f'Max r = {Rkep:.1f} au at v = {Vkep:.2f} km/s'
                      + ' (1/0.76 corrected)')
            self.Rkep = Rkep
            self.Vkep = Vkep

            def lnprob(p: np.ndarray) -> float:
                """Evaluate the radial-profile log likelihood for the selected centers.

                Args:
                    p (array-like): M_p in au (km/s)**2, break speed in km/s, and the
                        low-speed radius exponent. Includes a fourth systemic-velocity
                        offset in km/s when voff_fixed is None.

                Returns:
                    float: Minus half the squared radial residuals normalized by their
                    uncertainties, using the observed rotation sign.
                """
                if voff_fixed is None:
                    M_p, v_break, p_low, vsys = p
                else:
                    M_p, v_break, p_low = p
                    vsys = voff_fixed
                r_model = r_kep_out(v, M_p, v_break, p_low, vsys)
                chi2 = np.sum(((r - s_model * r_model) / dr)**2)
                return float(-0.5 * chi2)
            Mmin = np.min(np.abs(r)) * np.min(np.abs(v))**2
            Mmax = np.max(np.abs(r)) * np.max(np.abs(v))**2
            plim = np.array([[Mmin, np.min(np.abs(v)), -10, voff_range[0]],
                             [Mmax, np.max(np.abs(v)), 2, voff_range[1]]])
            if len(v) < 3:
                plim[0, 2] = 1.999
                plim[1, 2] = 2.001
            if voff_fixed is not None:
                plim = plim[:, :-1]
            mcmc = emcee_custom(plim, lnprob, False,
                                return_chain=return_chain,
                                return_lnp=return_lnp,
                                kwargs_emcee_corner=kwargs_emcee_corner,
                                parameter_names=(('M_p', 'v_break', 'p_low', 'voff')
                                                 if voff_fixed is None else
                                                 ('M_p', 'v_break', 'p_low')))
            popt, perr = mcmc[:2]
            i_mcmc = 2
            if return_chain:
                self.chain_mstar = mcmc[i_mcmc]
                i_mcmc += 1
            if return_lnp:
                self.lnp_mstar = mcmc[i_mcmc]
            dof = len(v) - len(popt)
            self.chi2r_mstar = -2. * lnprob(popt) / dof if dof > 0 else np.inf
            if voff_fixed is not None:
                popt = np.r_[popt, voff_fixed]
                perr = np.r_[perr, 0.0]

            M_p, vb, p_low, voff = popt
            dM_p, dvb, dp_low, dvoff = perr
            Mstar = M_p * unit / sini2
            dMstar = dM_p * unit / sini2
            Mstar /= 0.760  # Appendix A in Aso+15_ApJ_812_27
            dMstar /= 0.760
            p_low = 1 / p_low
            dp_low = p_low**2 * dp_low
            self.popt = popt
            self.perr = perr
            self.Mstar = Mstar
            self.dMstar = dMstar
            if print_result:
                print(f'voff = {voff:.3f} +/- {dvoff:.3f}')
                print(f'vb = {vb:.3f} +/- {dvb:.3f}')
                print(f'pout = {p_low:.3f} +/- {dp_low:.3f}')
                print(f'Mstar = {Mstar:.3f} +/- {dMstar:.3f} Msun (1/0.76 corrected)')
        return {'Mstar': self.Mstar, 'dMstar': getattr(self, 'dMstar', np.nan),
                'Rkep': self.Rkep, 'Vkep': self.Vkep,
                'popt': self.popt, 'perr': getattr(self, 'perr', None),
                'chi2r_mstar': getattr(self, 'chi2r_mstar', np.nan)}

    def plot_center(self, pa: float | None = None,
                    filehead: str = 'velgrad',
                    show_figs: bool = False,
                    title: str | None = None,
                    save: bool = True) -> None:
        """Plot channel centers on the sky and in position-velocity space.

        Args:
            pa (float or None, optional): Reference position angle in degrees.
                Defaults to None.
            filehead (str, optional): Prefix for the ``.radec.png`` and
                ``.majvel.png`` figures. Defaults to ``'velgrad'``.
            show_figs (bool, optional): Whether to show the figures. Defaults
                to False.
            title (str or None, optional): Figure title. Defaults to None.
            save (bool, optional): Whether to save the figures. Defaults to
                True.
        """
        plt.rcParams['font.size'] = 20
        plt.rcParams['axes.linewidth'] = 1.5
        plt.rcParams['xtick.direction'] = 'out'
        plt.rcParams['ytick.direction'] = 'out'
        plt.rcParams['xtick.major.size'] = 12
        plt.rcParams['ytick.major.size'] = 12
        plt.rcParams['xtick.minor.size'] = 8
        plt.rcParams['ytick.minor.size'] = 8
        plt.rcParams['xtick.major.width'] = 1.5
        plt.rcParams['ytick.major.width'] = 1.5
        plt.rcParams['xtick.minor.width'] = 1.5
        plt.rcParams['ytick.minor.width'] = 1.5

        kep = ~np.isnan(self.kepler['xc']) * ~np.isnan(self.kepler['yc'])
        if np.any(kep) > 0:
            vmax = np.abs(np.max(self.v[kep]))
        else:
            vmax = 1
        xmax, ymax = np.max(self.x), np.max(self.y)

        fig = plt.figure()
        ax = fig.add_subplot(1, 1, 1)
        r = np.linspace(-xmax * 1.5, xmax * 1.5, 5)
        if pa is not None:
            p = np.radians(pa)
            a = rot(0, r, -p)
            ax.plot(a[0], a[1], 'k-')
        p = np.radians(self.pa_grad)
        a = rot(0, r, -p)
        ax.plot(a[0] + self.xoff, a[1] + self.yoff, 'g-')
        a = rot(r / 1.5 * 0.5, 0, -p)
        ax.plot(a[0] + self.xoff, a[1] + self.yoff, 'g-')
        if np.any(kep):
            x, y = self.x, self.y
            z = np.sum(self.data[kep], axis=0) * self.dv
            mom0sigma = self.rms * self.dv * np.sqrt(len(kep))
            levels = np.array([3, 6, 12, 24, 48, 96, 192]) * mom0sigma
            ax.contour(x, y, z, levels=levels, colors='gray', linewidths=2)
        x = self.kepler['xc'] + self.xoff
        y = self.kepler['yc'] + self.yoff
        dx, dy = self.kepler['dxc'], self.kepler['dyc']
        ax.errorbar(x, y, xerr=dx, yerr=dy, color='g', fmt='.', zorder=4)
        w = self.v * 1
        if self.popt is not None:
            w = w - self.popt[3]
        m = ax.scatter(x, y, c=w, cmap='jet', s=50,
                       vmin=-vmax, vmax=vmax, zorder=5)
        x = self.center['xc']
        y = self.center['yc']
        dx, dy = self.center['dxc'], self.center['dyc']
        ax.errorbar(x, y, xerr=dx, yerr=dy, color='g', fmt='.', zorder=2)
        ax.scatter(x, y, c=self.v, cmap='jet', s=50,
                   vmin=-vmax, vmax=vmax, zorder=3)
        ax.scatter(x, y, c='w', s=15, zorder=3)
        fig.colorbar(m, ax=ax, label=r'velocity (km s$^{-1}$)')
        bpos = xmax - 0.7 * self.bmaj
        e = Ellipse((bpos, -bpos), width=self.bmin, height=self.bmaj,
                    angle=self.bpa * np.sign(self.dx), facecolor='khaki',
                    zorder=1)
        ax.add_patch(e)
        ax.set_aspect('equal', adjustable='box')
        ax.set_xlabel('R.A. offset (au)')
        ax.set_ylabel('Dec. offset (au)')
        ax.set_xlim(xmax * 1.01, -xmax * 1.01)  # au
        ax.set_ylim(-ymax * 1.01, ymax * 1.01)  # au
        ax.set_xticks(ax.get_yticks())
        ax.set_yticks(ax.get_xticks())
        ax.set_xlim(xmax * 1.01, -xmax * 1.01)  # au
        ax.set_ylim(-ymax * 1.01, ymax * 1.01)  # au
        if title is not None:
            ax.set_title(title)
        fig.tight_layout()
        if save:
            fig.savefig(filehead + '.radec.png', transparent=True)
            print(f'- Plotted in {filehead}.radec.png')
        if show_figs:
            plt.show()
        plt.close()

        x, y = self.kepler['xc'], self.kepler['yc']
        dx, dy = self.kepler['dxc'], self.kepler['dyc']
        x = np.abs(x * np.sin(p) + y * np.cos(p))
        dx = np.hypot(dx * np.sin(p), dy * np.cos(p))
        w = self.v * 1
        if self.popt is not None:
            w = w - self.popt[3]
        v = np.abs(w)
        xn = self.center['xc'] - self.xoff
        yn = self.center['yc'] - self.yoff
        dxn, dyn = self.center['dxc'], self.center['dyc']
        xn = np.abs(xn * np.sin(p) + yn * np.cos(p))
        dxn = np.hypot(dxn * np.sin(p), dyn * np.cos(p))

        if np.any(kep):
            x0 = np.exp(np.mean(np.log(x[kep])))
            v0 = np.exp(np.mean(np.log(v[kep])))
            ratiox = np.exp(np.max(np.abs(np.log(x[kep] / x0))))
            ratiov = np.exp(np.max(np.abs(np.log(v[kep] / v0))))
            ratio = max(ratiox, ratiov, 3.2)
            xmin = x0 / ratio
            xmax = x0 * ratio
            vmin = v0 / ratio
            vmax = v0 * ratio
        else:
            xmax = np.max(self.x) * 1.5
            xmin = xmax / 30
            vmax = np.max(self.v) * 1.5
            vmin = vmax / 30

        fig = plt.figure(figsize=(5.3, 5.3))
        ax = fig.add_subplot(1, 1, 1)
        ax.set_xlim(xmin * 0.99, xmax * 1.01)  # au
        ax.set_ylim(vmin * 0.99, vmax * 1.01)  # km/s
        ax.errorbar(x, v, xerr=dx, fmt='o', color='k', zorder=2)
        ax.plot(x[w < 0], v[w < 0], 'bo', zorder=3)
        ax.plot(x[w > 0], v[w > 0], 'ro', zorder=3)
        ax.plot(xn[w < 0], v[w < 0], 'bo', zorder=1)
        ax.plot(xn[w < 0], v[w < 0], 'wo', zorder=1, markersize=4)
        ax.plot(xn[w > 0], v[w > 0], 'ro', zorder=1)
        ax.plot(xn[w > 0], v[w > 0], 'wo', zorder=1, markersize=4)
        if ~np.isnan(self.Mstar):
            vp = np.abs(v[~np.isnan(x)])
            if vp.max() - vp.min() < 0.1:
                vp = (vp.max() + vp.min()) / 2.
                vp = np.array([vp - 0.05, vp + 0.05])
            vp = np.geomspace(vp.min(), vp.max(), 10001)
            M_p, v_break, p_low, _ = self.popt
            rp = r_kep_out(vp, M_p, v_break, p_low, 0)
            ax.plot(rp, vp, 'g-', zorder=4)
        ax.set_xscale('log')
        ax.set_yscale('log')

        def nice_ticks(ticks: np.ndarray,
                       tlim: tuple[float, float]) -> np.ndarray:
            """Add rounded tick positions near the limits of a logarithmic axis.

            Args:
                ticks (array-like): Existing tick positions.
                tlim (tuple): Positive lower and upper axis limits.

            Returns:
                numpy.ndarray: Sorted existing ticks plus a lower limit rounded up
                and an upper limit rounded down at their respective decimal orders.
                Duplicate ticks and ticks outside the limits are retained.
            """
            order = 10**np.floor(np.log10(tlow := tlim[0]))
            tlow = np.ceil(tlow / order) * order
            order = 10**np.floor(np.log10(tup := tlim[1]))
            tup = np.floor(tup / order) * order
            return np.sort(np.r_[ticks, tlow, tup])
        xticks = nice_ticks(ax.get_xticks(), (xmin, xmax))
        yticks = nice_ticks(ax.get_yticks(), (vmin, vmax))
        ax.set_xticks(xticks)
        ax.set_yticks(yticks)

        def nice_labels(ticks: np.ndarray) -> list[str]:
            """Format positive logarithmic tick positions in fixed-point notation.

            Args:
                ticks (numpy.ndarray): Positive tick positions.

            Returns:
                list: Tick labels with decimal precision based on each tick's order
                of magnitude; values of one or greater use no decimal places.
            """
            digits = np.floor(np.log10(ticks)).astype('int').clip(None, 0)
            return [f'{t:.{d}f}' for t, d in zip(ticks, -digits)]
        ax.set_xticklabels(nice_labels(xticks))
        ax.set_yticklabels(nice_labels(yticks))
        # Only label the tick positions explicitly selected above.
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.yaxis.set_minor_formatter(NullFormatter())
        ax.set_xlim(xmin * 0.99, xmax * 1.01)  # au
        ax.set_ylim(vmin * 0.99, vmax * 1.01)  # km/s
        ax.set_aspect('equal', adjustable='box')
        ax.set_xlabel('Offset along v-grad (au)')
        ax.set_ylabel(r'Velocity (km s$^{-1}$)')
        if title is not None:
            ax.set_title(title)
        fig.tight_layout()
        if save:
            fig.savefig(f'{filehead}.majvel.png', transparent=True)
            print(f'- Plotted in {filehead}.majvel.png')
        if show_figs:
            plt.show()
        plt.close()
