"""Certified execution of the upstream HYDRA dual LP and working-set fallback.

Adapted from dual_ds_hydra_self462_1m_20261105.py and
active_lp_hydra_self462_1m_20261105.py. No data subsampling or test selection.
See solver_sources.json for byte-identical archived sources and differences.
"""
import json
import time
from pathlib import Path

import numpy as np
from scipy import sparse
from scipy.optimize import linprog
from sklearn.linear_model import SGDClassifier


class Audit:
    def __init__(self, directory=None):
        self.directory = None if directory is None else Path(directory)
        self.events = []
        if self.directory is not None:
            self.directory.mkdir(parents=True, exist_ok=False)

    def emit(self, event, **values):
        row = dict(event=event, time_unix=time.time(), **values)
        self.events.append(row)
        print('HYDRA_SOLVER ' + json.dumps(row, allow_nan=False), flush=True)
        if self.directory is not None:
            with (self.directory / 'events.jsonl').open('a', encoding='utf8') as f:
                f.write(json.dumps(row, allow_nan=False) + '\n')
            self.save('progress.json', row)

    def save(self, name, value):
        if self.directory is not None:
            p = self.directory / name
            tmp = p.with_suffix(p.suffix + '.tmp')
            tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n', encoding='utf8')
            tmp.replace(p)


def primal_problem(x, sign, lam):
    n, d = x.shape
    a = sparse.csr_matrix(-sign[:, None] * x)
    matrix = sparse.hstack([a, -a, sparse.csr_matrix(-sign[:, None]), -sparse.eye(n)], format='csr')
    cost = np.r_[np.full(2*d, lam), 0., np.full(n, 1/n)]
    return cost, matrix


def certificate(x, sign, lam, cost, matrix, w, b, alpha):
    """Replay the ORIGINAL full-data problem, independently of a solver status."""
    n, d = x.shape
    if w.shape != (d,) or alpha.shape != (n,) or not all(
        np.isfinite(v).all() for v in (w, np.asarray(b), alpha)
    ):
        raise ValueError('Nonfinite or incorrectly shaped solver output')
    margin = sign * (x @ w + b)
    xi = np.maximum(1-margin, 0.)
    primal = np.r_[np.maximum(w, 0), np.maximum(-w, 0), b, xi]
    objective = float(lam*np.abs(w).sum() + xi.mean())
    replay_error = abs(objective-float(cost @ primal))
    dual = float(alpha.sum())
    gap = objective-dual
    slack = -np.ones(n)-matrix @ primal
    primal_violation = max(0., float(-slack.min()))
    equality = float(abs(sign @ alpha))
    feature_violation = max(0., float(np.abs(x.T @ (sign*alpha)).max()-lam))
    bound_violation = max(0., float(-alpha.min()), float(alpha.max()-1/n))
    accepted = (replay_error < 1e-6 and -1e-7 <= gap < 1e-6 and
                primal_violation < 1e-6 and
                max(equality, feature_violation, bound_violation) < 1e-7)
    return dict(status='optimal' if accepted else 'not_certified',
                objective=objective, dual_objective=dual, signed_duality_gap=gap,
                absolute_duality_gap=abs(gap), objective_replay_error=replay_error,
                max_constraint_violation=primal_violation,
                dual_equality_residual=equality, dual_feature_violation=feature_violation,
                dual_bound_violation=bound_violation,
                complementarity=float(np.abs(alpha*slack).max()),
                all_training_examples=n, feature_dimensions=d,
                model_objective_unchanged=True), margin


def dual_simplex(x, sign, lam, cost, matrix, limit, audit):
    n, d = x.shape
    a = matrix[:, :d]
    started = time.perf_counter()
    audit.emit('dual_start', samples=n, features=d, time_limit_seconds=limit)
    result = linprog(-np.ones(n), A_ub=sparse.vstack([-a.T, a.T], format='csc'),
                     b_ub=np.full(2*d, lam), A_eq=sparse.csr_matrix(sign[None, :]),
                     b_eq=[0.], bounds=(0, 1/n), method='highs-ds',
                     options=dict(time_limit=limit, primal_feasibility_tolerance=1e-8,
                                  dual_feasibility_tolerance=1e-8, disp=True))
    info = dict(method='highs-ds equivalent full dual', success=bool(result.success),
                scipy_status=int(result.status), message=result.message,
                iterations=int(result.nit), seconds=time.perf_counter()-started)
    if result.success:
        w = -result.ineqlin.marginals[:d]+result.ineqlin.marginals[d:]
        b = float(-result.eqlin.marginals[0])
        cert, _ = certificate(x, sign, lam, cost, matrix, w, b, result.x)
        info['certificate'] = cert
        if cert['status'] == 'optimal':
            audit.emit('dual_complete', **info)
            audit.save('dual_attempt.json', info)
            return w, b, result.x, dict(cert, **{k:v for k,v in info.items() if k!='certificate'})
    audit.emit('dual_not_certified', **info)
    audit.save('dual_attempt.json', info)
    return None


def working_set(x, sign, lam, cost, matrix, limit, audit, warmstart_seed=2):
    """Upstream active-LP release rule; fixed examples remain in rhs/objective."""
    n, d = x.shape
    started = time.perf_counter()
    audit.emit('working_set_start', samples=n, features=d, per_lp_time_limit_seconds=limit,
               warmstart_seed=warmstart_seed, warmstart_passes=30, max_working_set_iterations=24)
    warm = SGDClassifier(loss='hinge', penalty='l1', alpha=lam, fit_intercept=True,
                         max_iter=30, tol=None, shuffle=True, random_state=warmstart_seed, average=True)
    warm.fit(x, (sign > 0).astype(int))
    margin = sign*(x @ warm.coef_.ravel()+warm.intercept_[0])
    order = np.argsort(abs(margin-1))
    free = np.zeros(n, bool)
    free[order[:min(n, max(512, 2*d))]] = True
    fixed = np.where(margin < 1, 1., 0.)
    history = []
    for iteration in range(24):
        ids = np.flatnonzero(free)
        fixed[free] = 0
        constant = x.T @ (sign*fixed)
        rhs = np.r_[np.full(d, n*lam)-constant, np.full(d, n*lam)+constant]
        eq = -float(sign @ fixed)
        block = sparse.csc_matrix((x[ids]*sign[ids, None]).T)
        audit.emit('working_set_iteration', iteration=iteration, free=len(ids),
                   fixed_at_one=int(fixed.sum()), seconds=time.perf_counter()-started)
        result = linprog(-np.ones(len(ids)), A_ub=sparse.vstack([block, -block], format='csc'),
                         b_ub=rhs, A_eq=sparse.csr_matrix(sign[ids][None, :]), b_eq=[eq],
                         bounds=(0, 1), method='highs-ds',
                         options=dict(time_limit=limit, primal_feasibility_tolerance=1e-8,
                                      dual_feasibility_tolerance=1e-8, disp=True))
        if not result.success:
            row = dict(iteration=iteration, free=len(ids), status=result.message,
                       scipy_status=int(result.status), seconds=time.perf_counter()-started)
            history.append(row)
            audit.emit('working_set_lp_not_optimal', **row)
            audit.save('working_set_history.json', history)
            if len(ids) == n:
                raise RuntimeError('Full working-set LP failed: '+result.message)
            free[order[:min(n, max(len(ids)*2, len(ids)+1024))]] = True
            continue
        w = -result.ineqlin.marginals[:d]+result.ineqlin.marginals[d:]
        b = float(-result.eqlin.marginals[0])
        beta = fixed.copy()
        beta[ids] = result.x
        alpha = beta/n
        cert, margin = certificate(x, sign, lam, cost, matrix, w, b, alpha)
        row = dict(iteration=iteration, free=len(ids), seconds=time.perf_counter()-started, **cert)
        history.append(row)
        audit.emit('working_set_certificate', **row)
        audit.save('working_set_history.json', history)
        if cert['status'] == 'optimal':
            cert.update(method='highs-ds equivalent dual working set',
                        seconds=time.perf_counter()-started, iterations=int(result.nit),
                        working_set_iterations=iteration+1, free_variables=len(ids),
                        fixed_examples_accounted_in_constraints_and_objective=n-len(ids),
                        warmstart_seed=warmstart_seed, warmstart_only_not_final_classifier=True)
            return w, b, alpha, cert
        bad = (~free) & (((fixed == 0) & (margin < 1-1e-8)) |
                         ((fixed == 1) & (margin > 1+1e-8)))
        before = int(free.sum())
        free[bad] = True
        if free.sum() == before:
            free[order[:min(n, max(before*2, before+1024))]] = True
    raise RuntimeError('Working-set optimality not established; no result adopted')


def fit_certified(x, y, lambda_l1=.001, time_limit=1800, *,
                  working_time_limit=1800, audit_dir=None, strategy='dual_then_working_set', warmstart_seed=2):
    from arc_bench.runtime import server_only
    server_only()
    if strategy not in ('dual_then_working_set', 'dual', 'working_set'):
        raise ValueError('Unknown certified HYDRA solver strategy')
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y)
    if (x.ndim != 2 or y.shape != (len(x),) or set(np.unique(y)) != {0, 1}
            or not np.isfinite(x).all() or not np.isfinite(lambda_l1) or lambda_l1 <= 0):
        raise ValueError('Finite features and both binary classes required')
    sign = 2*y.astype(np.float64)-1
    audit = Audit(audit_dir)
    started = time.perf_counter()
    try:
        cost, matrix = primal_problem(x, sign, lambda_l1)
        result = None
        if strategy != 'working_set':
            result = dual_simplex(x, sign, lambda_l1, cost, matrix, time_limit, audit)
        if result is None:
            if strategy == 'dual':
                raise RuntimeError('Equivalent dual LP did not obtain a certified optimum')
            result = working_set(x, sign, lambda_l1, cost, matrix, working_time_limit, audit, warmstart_seed=warmstart_seed)
        w, b, alpha, cert = result
        cert.update(total_solver_seconds=time.perf_counter()-started,
                    nonzero_weights=int((abs(w)>1e-8).sum()),
                    selection='first full-training-data numerical certificate; no test scores',
                    strategy=strategy)
        if audit.directory is not None:
            np.savez(audit.directory/'optimality_witness.npz', weight=w, intercept=np.asarray(b), alpha=alpha)
        audit.save('certificate.json', cert)
        audit.emit('complete', **cert)
        return w, b, cert
    except Exception as error:
        audit.save('FAILED.json', dict(type=type(error).__name__, error=str(error),
                                      seconds=time.perf_counter()-started))
        raise
