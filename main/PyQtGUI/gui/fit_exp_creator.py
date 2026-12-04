#!/usr/bin/env python

from fit_function import FitFunction, FitResult
import numpy as np
from scipy.optimize import minimize

class ExpFit(FitFunction):
    def __init__(self, a, b, c):
        params = np.array([a, b, c], dtype=np.float64)
        super().__init__(params)

    def model(self, x, params):
        """Simple exponential with constant offset"""
        return params[0] + params[1]*np.exp(params[2]*(x-x[0]))

    # Decay constants tried for the starting values, as c times the width of
    # the fit range: from almost flat to a fall (or rise) of e^-40 across it.
    _K_GRID = np.concatenate([-np.geomspace(40, 0.02, 60),
                              np.geomspace(0.02, 40, 60)])

    @staticmethod
    def _offset_and_amplitude(e, y, a, b):
        """Least-squares a and b of y = a + b*e, weighted by 1/y (Poisson
        variance), keeping a and/or b at the value given when not None."""
        w = 1.0 / np.maximum(y, 1.0)
        if a is not None and b is not None:
            return a, b
        if a is not None:
            return a, float(np.sum(w*e*(y - a)) / max(np.sum(w*e*e), 1e-300))
        if b is not None:
            return float(np.sum(w*(y - b*e)) / np.sum(w)), b
        sw, se, see = np.sum(w), np.sum(w*e), np.sum(w*e*e)
        sy, sey = np.sum(w*y), np.sum(w*e*y)
        det = sw*see - se*se
        if det <= 0 or not np.isfinite(det):
            return float(sy/sw), 0.0
        return float((see*sy - se*sey)/det), float((sw*sey - se*sy)/det)

    @staticmethod
    def _nll(pred, y):
        pred = np.maximum(pred, 1e-10)
        return float(-np.sum(y*np.log(pred) - pred))

    def set_initial_parameters(self, x, y, params):
        """Values typed in the fit panel are used as given. The rest come from
        the data: the decay constant from a scan over the fit range, a and b
        by a weighted least-squares line for each decay constant tried."""
        super().set_initial_parameters(x, y, params)
        x = np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=float)
        p = [params[i] if i < len(params) else None for i in range(3)]
        a = None if p[0] is None else float(p[0])
        b = None if p[1] is None else float(p[1])
        t = x - x[0]
        span = float(t[-1]) if len(t) > 1 and t[-1] > 0 else 1.0
        if p[2] is not None:
            ks = [float(p[2]) * span]
        else:
            ks = self._K_GRID
        best = None
        for k in ks:
            e = np.exp(np.clip(k * t / span, -700, 700))
            a_k, b_k = self._offset_and_amplitude(e, y, a, b)
            if a is None and a_k < 0:
                # a negative offset makes the model <= 0 in the tail, where
                # the likelihood is clipped and the optimiser cannot start
                a_k, b_k = self._offset_and_amplitude(e, y, 0.0, b)
            nll = self._nll(a_k + b_k*e, y)
            if np.isfinite(nll) and (best is None or nll < best[0]):
                best = (nll, a_k, b_k, k)
        if best is None:
            best = (None, a if a is not None else float(min(y[0], y[-1])),
                    b if b is not None else float(max(y)) - float(min(y[0], y[-1])),
                    ks[0])
        self.p_init = [best[1], best[2], best[3] / span]

    def _run(self, request):
        """Poisson MLE like FitFunction._run, but minimised in scaled
        parameters (a and b in units of the highest bin, c times the width of
        the fit range) with the exact gradient. On the raw parameters, whose
        sizes differ by many orders of magnitude, the first optimiser step
        could send c far off, where exp overflows and the fit ends in nan."""
        x = np.asarray(request.x, dtype=float)
        y = np.asarray(request.y, dtype=float)
        self.set_initial_parameters(x, y, request.params)
        t = x - x[0]
        span = float(t[-1]) if len(t) > 1 and t[-1] > 0 else 1.0
        ys = float(max(np.max(np.abs(y)), 1.0))
        scale = np.array([ys, ys, 1.0/span])
        tau = t / span

        def nll_and_grad(u):
            a, b, k = u[0]*ys, u[1]*ys, u[2]
            e = np.exp(np.clip(k*tau, -700, 700))
            pred = np.maximum(a + b*e, 1e-10)
            nll = -np.sum(y*np.log(pred) - pred)
            r = 1.0 - y/pred
            grad = np.array([np.sum(r)*ys, np.sum(r*e)*ys, np.sum(r*b*e*tau)])
            return nll, grad

        u0 = np.asarray(self.p_init, dtype=float) / scale
        result = minimize(nll_and_grad, x0=u0, jac=True, method='bfgs',
                          options={"gtol": 1e-6})
        if not result.success:
            print(f"WARNING: fit did not terminate successfully:\n{result}")
        params = result.x * scale
        self._last_params = params

        chi2 = redchi = float('nan')
        ndof = 0
        stats_line = None
        try:
            pred = np.maximum(self.model(x, params), 1e-10)
            resid = y - pred
            chi2 = float(np.sum(resid**2 / pred))
            ndof = int(len(x) - len(params))
            redchi = chi2 / max(ndof, 1)
            stats_line = (f'[stats] chi-square={chi2:.3f} ; '
                          f'reduced chi-square={redchi:.3f} ; ndof={ndof}')
        except Exception:
            stats_line = None

        curve = None
        param_lines = []
        try:
            x_fit = np.linspace(x[0], x[-1], 10000)
            curve = (x_fit, self.model(x_fit, params))
            # Errors from the Poisson Fisher information at the solution,
            # inverted in the scaled parameters: in the raw ones its entries
            # span so many orders of magnitude that the inverse is lost
            e = np.exp(params[2]*t)
            pred = np.maximum(params[0] + params[1]*e, 1e-10)
            J = np.column_stack([np.ones_like(t), e, params[1]*e*t]) * scale
            info = (J / pred[:, None]).T @ J
            try:
                cov_u = np.linalg.inv(info)
            except np.linalg.LinAlgError:
                cov_u = np.linalg.pinv(info)
            cov = cov_u * np.outer(scale, scale)
            for i in range(len(params)):
                param_lines.append(
                    'Par['+str(i)+']: '+str(round(params[i],6))+'+/-'
                    + str(round(np.sqrt(cov[i][i]),6)))
        except Exception:
            curve = None
            param_lines = []

        return FitResult(converged=bool(result.success), params=params,
                         chi2=chi2, redchi=redchi, ndof=ndof, curve=curve,
                         stats_line=stats_line, param_lines=param_lines)

class ExpFitBuilder:
    def __call__(self, a=1, b=5, c=-1):
        return ExpFit(a, b, c)
