"""Original-paper settings for the CSI 300 sensitivity comparison."""
import numpy as np
from scipy import integrate, special
from models import adjusted_theta, lasso


def paper_normalize(w, threshold=1e-4):
    w = np.asarray(w, dtype=float).copy()
    if not np.isfinite(w).all() or (w < -1e-12).any():
        raise ValueError("invalid_paper_coefficients")
    w[w <= threshold] = 0
    if w.sum() <= 1e-12:
        raise ValueError("paper_zero_solution_after_threshold")
    return w/w.sum()


def paper_target(R, sigma, ridge=1e-6, method="quad"):
    """Reproduce the paper's covariance ridge and optional literal quadrature."""
    R = np.asarray(R, dtype=float)
    t, n = R.shape
    if t <= n+2 or not np.isfinite(R).all() or sigma <= 0 or ridge < 0:
        raise ValueError("invalid_paper_target_input")
    mu = R.mean(axis=0)
    cov = np.atleast_2d(np.cov(R, rowvar=False, ddof=1)) + ridge*np.eye(n)
    s = float(mu @ np.linalg.inv(cov) @ mu)
    a, b, x = n/2, (t-n)/2, s/(1+s)
    beta_stable = float(np.exp(special.betaln(a,b))*special.betainc(a,b,x))
    if method == "quad":
        beta, error = integrate.quad(lambda z: z**(a-1)*(1-z)**(b-1), 0, x)
        if not beta > 0:
            raise ArithmeticError("paper_quadrature_underflow")
        theta = ((t-n-2)*s-n)/t + 2*s**a*(1+s)**(-(t-2)/2)/(t*beta)
    elif method == "stable":
        beta, error, theta = beta_stable, 0., adjusted_theta(s,t,n)
    else:
        raise ValueError("unknown_paper_beta_method")
    if not np.isfinite(theta) or theta <= 0:
        raise ArithmeticError("paper_invalid_theta")
    rc = float(sigma*(1+theta)/np.sqrt(theta))
    return np.full(t,rc), dict(theta_s=s,theta_a=float(theta),r_c=rc,ridge=float(ridge),
        beta_method=method,beta_value=float(beta),quad_absolute_error_estimate=float(error),
        beta_relative_error_vs_stable=float(abs(beta-beta_stable)/beta_stable))


def fit_paper_style(R, sigma=.04, ridge=1e-6, method="quad", seed=42, grid=None):
    """Post-hoc diagnostic: raw-risk shuffled CV, then original coefficient trim.

    Keeps the original zero-candidate scoring and tie rule; never chooses on OOS.
    This does not reconstruct the missing 278-stock original estimation matrix.
    """
    grid = np.linspace(0,10,100) if grid is None else np.asarray(grid,dtype=float)
    order = np.arange(len(R))
    np.random.RandomState(seed).shuffle(order)
    folds = []
    for fold, validation_ids in enumerate(np.array_split(order,10),1):
        validation_ids = np.sort(validation_ids)
        training_ids = np.setdiff1d(np.arange(len(R)),validation_ids)
        train, validation = R[training_ids], R[validation_ids]
        y, stats = paper_target(train,sigma,ridge,method)
        lambda_max = max(0.,float(2*max(train.T@y)))
        candidates = []
        for lam in grid:
            if lam >= lambda_max:
                w = np.zeros(R.shape[1])
            else:
                w, info = lasso(train,y,float(lam))
                if info["status"] not in {"optimal","zero_solution"}:
                    raise ArithmeticError("paper_candidate_failed_kkt")
            variance = float(np.var(validation@w,ddof=1))
            candidates.append((abs(variance-sigma**2),-float(lam),variance))
        error, negative_lambda, variance = min(candidates)
        folds.append(dict(fold=fold,selected_lambda=-negative_lambda,variance_error=error,
                          raw_variance=variance,target=stats))
    lam = float(np.mean([f["selected_lambda"] for f in folds]))
    y, stats = paper_target(R,sigma,ridge,method)
    raw, info = lasso(R,y,lam)
    if info["status"] != "optimal":
        raise ArithmeticError("paper_refit_not_investable")
    invested = paper_normalize(raw)
    return raw, invested, dict(lambda_value=lam,folds=folds,target=stats,
        coefficient_sum_before_trim=float(raw.sum()),removed_coefficient_mass=float(raw[raw<=1e-4].sum()),
        holdings=int((invested>1e-8).sum()),max_weight=float(max(invested)),status=info["status"])
