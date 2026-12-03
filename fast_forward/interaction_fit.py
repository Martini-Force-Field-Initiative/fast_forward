
'''
functions for fitting interaction distributions
'''

import numpy as np
from lmfit.models import GaussianModel
from lmfit import Parameters
from MDAnalysis.units import constants
import lmfit
from collections import defaultdict
from vermouth.molecule import Interaction

# fitted angle force constants (kJ/mol/rad^2) above this (or above the cap, if lower) raise a warning
ANGLE_FC_WARNING = 250
# a quartic (type 6) angle replaces the harmonic one only if its AIC is lower by more than this
QUARTIC_AIC_MARGIN = 10
# bins below this fraction of the peak are too poorly sampled to Boltzmann-invert
QUARTIC_MIN_REL_PROB = 1e-3
QUARTIC_MIN_BINS = 10


def _aic(y, model, n_params):
    """Akaike information criterion of a least-squares fit."""
    n = len(y)
    rss = max(np.sum((y - model) ** 2), np.finfo(float).tiny)
    return n * np.log(rss / n) + 2 * n_params


def _quartic_angle_potential(x_deg, theta0, coeffs):
    """GROMACS type 6 potential: sum_n C_n (theta - theta0)^n, theta - theta0 in rad."""
    d = np.deg2rad(x_deg - theta0)
    return sum(c * d ** n for n, c in enumerate(coeffs))


def _quartic_angle_distribution(x_deg, theta0, coeffs, kT, norm):
    """Angle distribution sin(theta) exp(-V/kT) of a type 6 potential, scaled to sum to norm."""
    v = _quartic_angle_potential(x_deg, theta0, coeffs)
    p = np.sin(np.deg2rad(x_deg)) * np.exp(-(v - v.min()) / kT)
    return p * norm / p.sum()


def _quartic_angle_stiffness(coeffs):
    """
    Curvature d2V/dtheta2 (kJ/mol/rad^2) of a type 6 potential at its stiffest
    local minimum: the force constant of the harmonic potential that matches it there.
    """
    c = np.asarray(coeffs, dtype=float)
    stationary = np.roots([4 * c[4], 3 * c[3], 2 * c[2], c[1]])
    stationary = stationary[np.isclose(stationary.imag, 0)].real
    curvature = 2 * c[2] + 6 * c[3] * stationary + 12 * c[4] * stationary ** 2
    minima = curvature[curvature > 0]
    return minima.max() if len(minima) else 0.0


def _quartic_angle_fitter(x, y, kT, precision):
    """
    Fit a GROMACS quartic angle (type 6) potential to an angle distribution
    by Boltzmann inversion, V = -kT ln(P / sin(theta)).

    Parameters
    ----------
    x: :class:`~numpy.ndarray`
        bin centres in degrees
    y: :class:`~numpy.ndarray`
        probability density of the angle
    kT: float
        thermal energy in kJ/mol
    precision: int
        number of decimals to round the parameters to

    Returns
    -------
    (theta0, coeffs, fitted) or (None, reason, None)
        theta0 in degrees, coeffs C0..C4 in kJ/mol/rad^n, fitted the model
        distribution on x. On failure, reason says why the fit was rejected.
    """
    mask = (y > QUARTIC_MIN_REL_PROB * y.max()) & (x > 0) & (x < 180)
    if mask.sum() < QUARTIC_MIN_BINS:
        return None, f"fewer than {QUARTIC_MIN_BINS} sampled bins", None
    xm, ym = x[mask], y[mask]

    theta0 = np.round(np.average(xm, weights=ym), precision)
    d = np.deg2rad(xm - theta0)
    v = -kT * np.log(ym / np.sin(np.deg2rad(xm)))
    weights = np.sqrt(ym)
    design = np.vander(d, 5, increasing=True)
    coeffs, *_ = np.linalg.lstsq(design * weights[:, None], v * weights, rcond=None)

    if coeffs[4] <= 0:
        return None, "C4 <= 0, the potential would be unbounded", None

    # global minimum among the stationary points of the quartic
    stationary = np.roots([4 * coeffs[4], 3 * coeffs[3], 2 * coeffs[2], coeffs[1]])
    stationary = stationary[np.isclose(stationary.imag, 0)].real
    v_stat = sum(c * stationary ** n for n, c in enumerate(coeffs))
    d_min = stationary[np.argmin(v_stat)]
    theta_min = theta0 + np.rad2deg(d_min)
    if not xm.min() <= theta_min <= xm.max():
        return None, f"potential minimum at {theta_min:.1f} deg lies outside the sampled range", None

    coeffs[0] -= v_stat.min()
    coeffs = np.round(coeffs, precision)
    fitted = _quartic_angle_distribution(x, theta0, coeffs, kT, y.sum())
    return theta0, coeffs, fitted


def _is_part_of_dihedral(angle_atoms, dihedrals):
    """
    Check if an angle is part of a dihedral

    Parameters
    ----------
    angle_atoms: list
        list of atom indices in the angle
    dihedrals: list
        list of dihedrals in the system

    Returns
    -------
    bool
        True if angle is part of a dihedral, False otherwise
    """
    for dih in dihedrals:
        if (
            np.array_equal(angle_atoms, dih[0:3]) or
            np.array_equal(angle_atoms, dih[1:4]) or
            np.array_equal(angle_atoms[::-1], dih[0:3]) or
            np.array_equal(angle_atoms[::-1], dih[1:4])
        ):
            return True
    return False

def _gaussian_fitter(x, y, initial_center, initial_sigma, initial_amplitude):
    """
    Fit a Gaussian function to an input distribution

    Parameters
    ----------
    x: :class:`~numpy.ndarray`
        x of data
    y: :class:`~numpy.ndarray`
        y of data
    initial_center: dict
        dictionary of values for lmfit to use as starting parameters
    initial_sigma: dict
        dictionary of values for lmfit to use as starting parameters
    initial_amplitude: dict
        dictionary of values for lmfit to use as starting parameters

    Returns
    -------
    gaussian_result: lmfit.ModelResult
        lmfit fit result
    """

    gaussian = GaussianModel()
    params = gaussian.make_params(center=initial_center,
                                  sigma=initial_sigma,
                                  amplitude=initial_amplitude
                                  )
    gaussian_result = gaussian.fit(y, params, x=x)

    return gaussian_result

def _gaussian_generator(x, params):
    """
    Generate a gaussian function from fitted parameters
    """
    mod = GaussianModel(x=x)
    pars = Parameters()
    pars.add("center", params['center'].value)
    pars.add("sigma", params['sigma'].value)
    pars.add("amplitude", params['amplitude'].value)
    fitted_distribution = mod.eval(pars, x=x)
    return fitted_distribution
def _periodic_gaussian_generator(x, c, s, a):
    """
    Generate a gaussian function from fitted parameters across x with periodicity
    """
    terms = 10
    period = 2*np.pi
    y = np.zeros_like(x)
    for k in range(-terms, terms+1):
        y += np.exp(-0.5 * ((x - c + k * period) / s)**2)
    return y * a
class InteractionFitter:
    """
    Class to fit interactions
    """

    interactions_dict: defaultdict  # <-- Add this line

    def __init__(self, precision, temperature, constraint_converter,
                 max_dihedrals, dihedral_scaling, max_angle_fc=600, angle_quartic='auto'):
        '''

        Parameters
        ----------
        precision: int
            precision to round values to for writing
        temperature: float
            temperature of interaction distribution in boltzmann inversion
        constraint_converter: int
            threshold above which to convert bonds to constraints
        max_dihedrals: int
            maximum number of dihedrals to fit proper dihedrals with
        max_angle_fc: float
            maximum force constant (kJ/mol/rad^2) written for angles; larger fitted values are capped
        angle_quartic: str
            'auto' to write an angle as quartic (type 6) when that fits its distribution
            clearly better than a harmonic potential, 'never' to keep only type 1/10
        '''
        if angle_quartic not in ('auto', 'never'):
            raise ValueError(f"angle_quartic must be 'auto' or 'never', not {angle_quartic!r}")
        self.__dihedrals = None
        self.precision = precision
        self.temperature = temperature
        self.kb = constants["Boltzmann_constant"]
        self.constraint_converter = constraint_converter
        self.max_dihedrals = max_dihedrals
        self.dihedral_scaling = dihedral_scaling
        self.max_angle_fc = max_angle_fc
        self.angle_quartic = angle_quartic
        # this will store the interactions
        self.interactions_dict = defaultdict(list)
        self.fit_parameters = defaultdict(dict)
        self.plot_parameters = defaultdict(dict)
        self._harmonic_angle_curves = {}

    def _bonds_fitter(self, data, group_name):
        """
        Fit bonds
        Parameters
        ----------
        data: :class:`~numpy.ndarray`
            histogram of bond data
        group_name: str
            names of the atoms involved in the interaction joined by a "_"

        """

        x, y = data.T
        gaussian_fit = _gaussian_fitter(x, y,
                                        initial_center=dict(value=x[y.argmax()]),
                                        initial_sigma=dict(value=x.std()),
                                        initial_amplitude=dict(value=y.max())
                                        )

        initial_center = gaussian_fit.params["center"].value
        initial_sigma = gaussian_fit.params["sigma"].value

        # need this here because mdanalysis read gromacs coords in angstroms but need in nm.
        center = np.round(initial_center / 10, self.precision)
        sigma = np.round((self.kb * self.temperature) / ((initial_sigma / 10) ** 2), self.precision)

        self.fit_parameters['bonds'][group_name] = [center, sigma]

        self.plot_parameters['bonds'][group_name] = {'x': x,
                                                     'Distribution': y,
                                                     'Fitted': _gaussian_generator(x,
                                                                                   gaussian_fit.params)}

    def _angles_fitter(self, data, group_name):
        """
        Fit angles
        Parameters
        ----------
        data: :class:`~numpy.ndarray`
            histogram of bond data
        group_name: str
            names of the atoms involved in the interaction joined by a "_"

        """
        x, y = data.T
        # spread of the distribution itself; x spans the whole histogram range
        # (0-180), so x.std() would be ~52 deg regardless of the data
        mean = np.average(x, weights=y)
        std = np.sqrt(np.average((x - mean) ** 2, weights=y))
        gaussian_fit = _gaussian_fitter(x, y,
                                        initial_center=dict(value=x[y.argmax()],
                                                            min=x[y.argmax()] - 20,
                                                            max=x[y.argmax()] + 20),
                                        initial_sigma=dict(value=std,
                                                           min=std / 4,
                                                           max=std * 1.5),
                                        initial_amplitude=dict(value=y.max(), min=0)
                                        )

        initial_center = gaussian_fit.params["center"].value
        initial_sigma = gaussian_fit.params["sigma"].value

        center = np.round(initial_center, self.precision)
        # Boltzmann inversion of a Gaussian in theta. Angles are written as
        # type 1 (harmonic) or type 10 (restricted bending); both reduce to
        # 1/2 k (theta - theta0)^2 near theta0, so k = RT / sigma^2.
        var = np.deg2rad(initial_sigma) ** 2
        sigma = np.round((self.kb * self.temperature) / var, self.precision)

        self.fit_parameters['angles'][group_name] = [center, sigma]
        fitted = _gaussian_generator(x, gaussian_fit.params)

        if self.angle_quartic == 'auto':
            fitted = self._quartic_angle_choice(x, y, fitted, group_name)

        self.plot_parameters['angles'][group_name] = {'x': x,
                                                     'Distribution': y,
                                                     'Fitted': fitted}

    def _warn_stiff_angle(self, group_name, fitted_fc, written_fc, quartic=False):
        """Warn above 250 kJ/mol/rad^2, or above the -max-angle-fc cap if that is lower."""
        warn_threshold = min(ANGLE_FC_WARNING, self.max_angle_fc)
        if fitted_fc <= warn_threshold:
            return
        capped = (f" Capped to {written_fc:g} (-max-angle-fc)." if written_fc < fitted_fc
                  else " Lower the cap with -max-angle-fc if needed.")
        what = ("a quartic (type 6) potential with a curvature at its minimum of" if quartic
                else "a fitted force constant of")
        print((f"WARNING: Angle {group_name} has {what} {fitted_fc:.0f} kJ/mol/rad^2, "
               f"above {warn_threshold:g} kJ/mol/rad^2. Such stiff angles may cause instabilities.{capped}"))

    def _quartic_angle_choice(self, x, y, gaussian_fitted, group_name):
        """
        Fit a quartic (type 6) potential to an angle distribution and keep it
        in fit_parameters['angles_quartic'] if it beats the harmonic fit by
        more than QUARTIC_AIC_MARGIN in AIC.

        Returns the distribution of the chosen model, for plotting.
        """
        kT = self.kb * self.temperature
        theta0, coeffs, quartic_fitted = _quartic_angle_fitter(x, y, kT, self.precision)
        if theta0 is None:
            print(f"WARNING: quartic fit failed for angle {group_name} ({coeffs}); using harmonic.")
            return gaussian_fitted

        aic_gauss = _aic(y, gaussian_fitted, 3)
        aic_quartic = _aic(y, quartic_fitted, 5)
        if aic_quartic < aic_gauss - QUARTIC_AIC_MARGIN:
            self.fit_parameters['angles_quartic'][group_name] = [theta0, *coeffs]
            # kept in case the angle turns out to be part of a dihedral and stays harmonic
            self._harmonic_angle_curves[group_name] = gaussian_fitted
            return quartic_fitted
        return gaussian_fitted

    # Fitting function for proper dihedrals
    def _proper_dihedral_model_function(self, params, x):
        """Computes the sum of cosines with the given parameters."""
        y = np.zeros_like(x)
        num_terms = len(params) // 3  # Each term has k, n, x0
        for i in range(1, num_terms):
            k = params[f'k{i}']
            n = int(params[f'n{i}'].value)  # Force n to be an integer
            x0 = params[f'x0_{i}']
            y += k * (1 + np.cos(n * x - x0))
        return y

    # Residual function for lmfit
    def _residuals(self, params, x, data):
        '''
        Residual function for fitting proper dihedrals
        Parameters
        ----------
        params: lmfit.Parameters
            Parameters object for fit
        x: :class:`~numpy.ndarray`
            x variable for dihedral data
        data: :class:`~numpy.ndarray`
            probability data for dihedral distribution

        Returns
        -------
        model - data: residuals for fitting function to optimise

        '''
        return self._proper_dihedral_model_function(params, x) - data

    def _dihedrals_fitter(self, data, group_name):
        '''
        Fitter for dihedrals.
        Will try to fit both proper and improper dihedrals, deciding which to return based on
        the Akaike information criterion of the two fits

        Parameters
        ----------
        data: :class:`~numpy.ndarray`
            histogram of bond data
        group_name: str
            names of the atoms involved in the interaction joined by a "_"
        '''

        x = np.linspace(-np.pi, np.pi, 360)
        y = data.T[1]

        # take care of periodic effects for improper dihedrals: lay out three
        # periods of the data on their own bin centers and fit within one
        # period around the peak, so a peak at the +-180 wrap stays whole.
        # The peak is the circular mean, which noisy, sparse data doesn't
        # throw off the way the highest bin can.
        x_bins = np.radians(data.T[0])
        peak = np.arctan2(np.sum(y * np.sin(x_bins)), np.sum(y * np.cos(x_bins)))
        x_gauss = np.concatenate([x_bins - 2*np.pi, x_bins, x_bins + 2*np.pi])
        y_gauss = np.tile(y, 3)
        window = np.abs(x_gauss - peak) <= np.pi

        # first try fitting a gaussian to the data in case we have an improper dihedral
        gaussian_result = _gaussian_fitter(x_gauss[window],
                                           y_gauss[window],
                                           initial_center=dict(value=peak,
                                                               min=peak - np.pi/2,
                                                               max=peak + np.pi/2),
                                           initial_sigma=dict(value=0.5,
                                                              min=0,
                                                              max=np.pi/3),
                                           initial_amplitude=dict(value=y.max())
                                           )

        # now do fitting for proper dihedrals
        # Iterate over different numbers of terms to find the optimal one
        best_aic = np.inf
        best_params = None
        single_params = None

        for num_terms in range(1, self.max_dihedrals + 1):
            params = lmfit.Parameters()
            for i in range(num_terms):
                params.add(f'k{i}', value=1.0)  # Initial guess
                params.add(f'n{i}', value=i, vary=False)  # Fixed integer frequency
                params.add(f'x0_{i}', value=0.0, min=-np.pi, max=np.pi)  # Phase shift

            # Perform fitting
            minimizer = lmfit.Minimizer(self._residuals, params, fcn_args=(x, y))
            result = minimizer.minimize()

            # Compute AIC (lower is better)
            aic = result.aic

            # Keep track of the best model
            if aic < best_aic:
                best_aic = aic
                best_params = result.params

            # Save the parameters for a single periodic function
            if num_terms == 2:
                single_params = result.params

        num_terms = len(best_params) // 3  # Each term has k, n, and x0

        condition0 = best_aic < gaussian_result.aic
        condition1 = np.isclose(gaussian_result.params['sigma'].value, gaussian_result.params['sigma'].max)

        # compare the aic values to determine which type of dihedral we have
        # also make sure we don't have a very wide gaussian, where a single periodic function will suffice
        if condition0 or condition1:
            if not condition0 and condition1:
                num_terms = 2
                best_params = single_params
            pars_out = []
            for i in range(1, num_terms):
                x0 = best_params[f'x0_{i}'].value
                n = int(best_params[f'n{i}'].value)  # Ensure n is integer
                pars_out.append([best_params[f'k{i}'].value, x0, n])
            self.fit_parameters['dihedrals'][group_name] = {i: j for i, j in enumerate(pars_out)}

            self.plot_parameters['dihedrals'][group_name] = {'x': np.degrees(x),
                                                             'Distribution': y,
                                                             'Fitted': self._proper_dihedral_model_function(best_params,
                                                                                                            x)}

        else:
            # bring the centre back into [-pi, pi)
            c0 = (gaussian_result.params['center'].value + np.pi) % (2*np.pi) - np.pi

            center = np.round(c0, self.precision)
            sigma = np.round((self.kb * self.temperature) / ((gaussian_result.params['sigma']) ** 2), self.precision)

            self.fit_parameters['dihedrals'][group_name] = [center, sigma]

            x_plot = np.degrees(((x+np.pi) % (2*np.pi)) - np.pi)
            fitted_improper_plot = _periodic_gaussian_generator(x,
                                                                c0,
                                                                gaussian_result.params['sigma'].value,
                                                                gaussian_result.params['amplitude'].value)
            self.plot_parameters['dihedrals'][group_name] = {'x': x_plot[np.argsort(x_plot)],
                                                             'Distribution': y,
                                                             'Fitted': fitted_improper_plot}

    def _virtual_sites2_handler(self, data, group_name):
        self.fit_parameters['virtual_sites2'][group_name] = {'params': [data[0][0]]}

    def _virtual_sites2fd_handler(self, data, group_name):
        self.fit_parameters['virtual_sites2fd'][group_name] = {'params': [data[0][0]]}

    def _virtual_sites3_handler(self, data, group_name):
        self.fit_parameters['virtual_sites3'][group_name] = {'params': [data[0][0], data[0][1]]}

    def _virtual_sites3out_handler(self, data, group_name):
        self.fit_parameters['virtual_sites3out'][group_name] = {'params': [data[0][0], data[0][1], data[0][2]]}

    def _virtual_sites3fd_handler(self, data, group_name):
        self.fit_parameters['virtual_sites3fd'][group_name] = {'params': [data[0][0], data[0][1]]}

    def _virtual_sitesn_handler(self, data, group_name):
        self.fit_parameters['virtual_sitesn'][group_name] = None

    @property
    def dihedrals(self):
        # self.__dihedrals, not getattr(self, "__dihedrals"): the attribute is
        # stored under its mangled name (_InteractionFitter__dihedrals), so a
        # string lookup always missed it and returned [], and no angle ever
        # counted as part of a dihedral (never written as type 10)
        return self.__dihedrals or []

    @dihedrals.setter
    def dihedrals(self, interaction_groups):
        self.__dihedrals = [dih for key in interaction_groups['dihedrals'] for dih in interaction_groups['dihedrals'][key]]

    def fit_to_gmx(self, inter_type, group_name, atoms, vs_constructors):

        if inter_type == 'bonds':
            parameters = self.fit_parameters['bonds'][group_name]
            center, sigma = parameters

            # bonds involving virtual site constructors cannot become
            # constraints, so cap their force constant at the threshold
            capped_fc = min(sigma, self.constraint_converter)
            if sigma >= self.constraint_converter and any(x in vs_constructors for ag in atoms for x in ag):
                print((f"WARNING: Bond {group_name} involves a virtual site constructor and cannot be "
                       f"converted to a constraint. Capping its force constant from {sigma:.0f} "
                       f"to {capped_fc}."))

            for ag in atoms:
                if any(x in vs_constructors for x in ag):
                    self.interactions_dict['bonds'].append(Interaction(atoms=list(ag),
                                                                       parameters=[1, center, capped_fc],
                                                                       meta={"comment": group_name}))
                else:
                    if sigma < self.constraint_converter:
                        self.interactions_dict['bonds'].append(Interaction(atoms=list(ag),
                                                                           parameters=[1, center, sigma],
                                                                           meta={"comment": group_name}))
                    else:
                        self.interactions_dict['bonds'].append(Interaction(atoms=list(ag),
                                                                           parameters=[1, center, self.constraint_converter],
                                                                           meta={"ifdef": "FLEXIBLE",
                                                                                 "comment": group_name}))
                        self.interactions_dict['constraints'].append(Interaction(atoms=list(ag),
                                                                             parameters=[1, center],
                                                                             meta={"ifndef": "FLEXIBLE",
                                                                                   "comment": group_name,
                                                                                   "fc": sigma}))
        elif inter_type == 'constraints':
            parameters = self.fit_parameters['bonds'][group_name]
            center, sigma = parameters

            for ag in atoms:
                self.interactions_dict['constraints'].append(Interaction(atoms=list(ag),
                                                                         parameters=[1, center],
                                                                         meta={"comment": group_name}))

        elif inter_type == 'angles':
            parameters = self.fit_parameters['angles'][group_name]
            center, sigma = parameters
            in_dihedral = _is_part_of_dihedral(atoms[0], self.dihedrals)

            quartic = self.fit_parameters['angles_quartic'].get(group_name)
            if quartic is not None:
                if not in_dihedral:
                    theta0, coeffs = quartic[0], np.array(quartic[1:])
                    # cap the curvature at the stiffest minimum, the quartic's
                    # equivalent of the harmonic force constant. Scaling all
                    # coefficients keeps the minima in place and lowers the barrier.
                    fitted_fc = _quartic_angle_stiffness(coeffs)
                    written_fc = min(fitted_fc, self.max_angle_fc)
                    if written_fc < fitted_fc:
                        coeffs = np.round(coeffs * written_fc / fitted_fc, self.precision)
                    self._warn_stiff_angle(group_name, fitted_fc, written_fc, quartic=True)
                    for ag in atoms:
                        self.interactions_dict['angles'].append(Interaction(atoms=list(ag),
                                                                            parameters=[6, theta0, *coeffs],
                                                                            meta={"comment": group_name}))
                    return
                # type 6 is finite at 180 deg, so it can't keep the dihedral defined like type 10 does
                print((f"WARNING: Angle {group_name} is better described by a quartic (type 6) potential, "
                       f"but it is part of a dihedral, so it is written as restricted bending (type 10)."))
                self.plot_parameters['angles'][group_name]['Fitted'] = self._harmonic_angle_curves[group_name]

            # stiff angles get unstable, so cap the force constant
            fitted_fc = sigma
            sigma = min(sigma, self.max_angle_fc)
            self._warn_stiff_angle(group_name, fitted_fc, sigma)

            if in_dihedral: # only assign type 10 if part of a dihedral and theta_0 < 160
                if float(center) < 160: # empirically derived. For theta_0 > 160, significant ptl energy for type 10 at equilibrium, so enforce type 1.
                    func_type_out = 10
                else:
                    print((f"WARNING: Angle {group_name} is part of a dihedral with equilibrium angle {center:.1f}°. "
                           f"For theta_0 > 160°, the system may have high potential even energy at equilibrium. "
                           f"This might cause instabilities."))
                    func_type_out = 10
            else:
                func_type_out = 1

            for ag in atoms:
                self.interactions_dict['angles'].append(Interaction(atoms=list(ag),
                                                                    parameters=[func_type_out, center, sigma],
                                                                    meta={"comment": group_name}))

        elif inter_type == 'dihedrals':

            parameters = self.fit_parameters['dihedrals'][group_name]
            if isinstance(parameters, list):
                center, sigma = parameters
                center = np.round(np.degrees(center), self.precision)

                for ag in atoms:
                    self.interactions_dict['dihedrals'].append(Interaction(atoms=list(ag),
                                                                           parameters=[2, center, sigma],
                                                                           meta={"comment": group_name}))
            else:
                for ag in atoms:
                    for i in parameters.values():
                        # factors derived from the fitting directly have negligible effects (~10^-3/4),
                        # scaling them helps increase the strength of dihedral in the final interaction
                        k = - i[0] * self.dihedral_scaling
                        x0_deg = np.degrees(i[1])
                        n = i[2]
                        self.interactions_dict['dihedrals'].append(Interaction(atoms=ag,
                                                                               parameters=[9,  # function type
                                                                                           np.round(x0_deg, self.precision), # center
                                                                                           np.round(k, self.precision), # force constant
                                                                                           int(n) # multiplicity
                                                                                           ],
                                                                               meta={"comment": group_name,
                                                                                     "group": group_name}))

        elif inter_type == 'virtual_sites2':
            parameters = self.fit_parameters['virtual_sites2'][group_name]['params']
            for ag in atoms:
                self.interactions_dict['virtual_sites2'].append(Interaction(atoms=ag,
                                                                            parameters=[1,
                                                                                        np.round(parameters[0],
                                                                                                 self.precision)
                                                                                        ],
                                                                            meta={"comment": group_name}
                                                                            ))
        elif inter_type == 'virtual_sites2fd':
            parameters = self.fit_parameters['virtual_sites2fd'][group_name]['params']
            for ag in atoms:
                self.interactions_dict['virtual_sites2'].append(Interaction(atoms=ag,
                                                                            parameters=[2,
                                                                                        np.round(parameters[0],
                                                                                                 self.precision),
                                                                                        ],
                                                                            meta={"comment": group_name}
                                                                            ))
        elif inter_type == 'virtual_sites3':
            parameters = self.fit_parameters['virtual_sites3'][group_name]['params']
            for ag in atoms:
                self.interactions_dict['virtual_sites3'].append(Interaction(atoms=ag,
                                                                            parameters=[1,
                                                                                        np.round(parameters[0],
                                                                                                 self.precision),
                                                                                        np.round(parameters[1],
                                                                                                 self.precision),
                                                                                        ],
                                                                            meta={"comment": group_name}
                                                                            ))
        elif inter_type == 'virtual_sites3fd':
            parameters = self.fit_parameters['virtual_sites3fd'][group_name]['params']
            for ag in atoms:
                self.interactions_dict['virtual_sites3'].append(Interaction(atoms=ag,
                                                                            parameters=[2,
                                                                                        np.round(parameters[0],
                                                                                                 self.precision),
                                                                                        np.round(parameters[1],
                                                                                                 self.precision),
                                                                                        ],
                                                                            meta={"comment": group_name}
                                                                            ))

        elif inter_type == 'virtual_sites3out':
            parameters = self.fit_parameters['virtual_sites3out'][group_name]['params']
            for ag in atoms:
                self.interactions_dict['virtual_sites3'].append(Interaction(atoms=ag,
                                                                    parameters=[4,
                                                                                np.round(parameters[0],
                                                                                         self.precision),
                                                                                np.round(parameters[1],
                                                                                         self.precision),
                                                                                np.round(parameters[2],
                                                                                         self.precision),
                                                                                ],
                                                                    meta={"comment": group_name}
                                                                    ))

        elif inter_type == 'virtual_sitesn':
            pars = [1] + [i+1 for i in atoms[0][1:]]
            self.interactions_dict['virtual_sitesn'].append(Interaction(atoms=[atoms[0][0]],
                                                                        parameters=pars,
                                                                        meta={"comment": group_name}))

    def fit_interaction(self, data, atoms, group_name, inter_type, vs_constructors=[]):
        """

        Fit an interaction for a group of atoms, and assign the fitted
        parameters to gromacs variables in self.interactions_dict

        Parameters
        ----------
        data: :class:`~numpy.ndarray`
            histogram of input data
        atoms: list
            (lists of) atom indices involved in the given interaction
        group_name: str
            name of interaction group
        inter_type: str
            name of interaction type being analysed
        vs_constructors: list
            indices of atoms which are virtual sites. Cannot construct constraints from
            virtual sites, so these will be overwritten if found.

        """
        func_dict = {'bonds': self._bonds_fitter,
                     'constraints': self._bonds_fitter,
                     'angles': self._angles_fitter,
                     'dihedrals': self._dihedrals_fitter,
                     'virtual_sites2': self._virtual_sites2_handler,
                     'virtual_sites2fd': self._virtual_sites2fd_handler,
                     'virtual_sites3': self._virtual_sites3_handler,
                     'virtual_sites3fd': self._virtual_sites3fd_handler,
                     'virtual_sites3out': self._virtual_sites3out_handler,
                     'virtual_sitesn': self._virtual_sitesn_handler
                     }
        func_dict[inter_type](data, group_name)
        self.fit_to_gmx(inter_type, group_name, atoms, vs_constructors)
