"""Constant-growth stand references for the measured-tree task (Table 4).

Run from the repository root after the raw-inventory setup in REPRODUCING.md
(IFN_DATA_ROOT and the linked-tree caches from models/ifn3_ifn4_pairs.py).

Reruns the existing evaluation code unchanged except for capturing the full
uncut plot frame (fit + test provinces), then compares the full forecast with
two baselines fitted only in the fit provinces:
  abs: AGB4 = AGB3 + g*T,      g = mean over fit plots of (AGB4-AGB3)/T
  rel: AGB4 = AGB3*exp(r*T),   r = mean over fit plots of ln(AGB4/AGB3)/T
"""
import inspect
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "models"))
sys.path.insert(0, str(HERE))

CAPTURE = []


def patch(mod, func_name, anchor, inject):
    src = inspect.getsource(getattr(mod, func_name))
    assert src.count(anchor) == 1, (func_name, anchor)
    src = src.replace(anchor, anchor + "\n" + inject)
    mod.__dict__["_CAPTURE"] = CAPTURE
    exec(compile(src, mod.__file__, "exec"), mod.__dict__)


def stats(pred, obs):
    e = pred - obs
    return dict(bias=e.mean(), rmse=np.sqrt(np.mean(e**2)), mae=np.abs(e).mean())


def boot_gain(err_a, err_b, seed):
    """95% interval of RMSE(a) - RMSE(b) over plot resamples."""
    rng = np.random.default_rng(seed)
    s = rng.integers(0, len(err_a), size=(2000, len(err_a)))
    g = np.sqrt(np.mean(err_a[s]**2, 1)) - np.sqrt(np.mean(err_b[s]**2, 1))
    return np.percentile(g, [2.5, 97.5])


def compare(case, fit, test, seed):
    g = float(((fit.agb4 - fit.agb3) / fit.years).mean())
    ok = fit.agb3 > 0
    r = float((np.log(fit.agb4[ok] / fit.agb3[ok]) / fit.years[ok]).mean())
    obs = test.agb4.to_numpy()
    preds = {
        "no_change": test.agb3.to_numpy(),
        "const_abs": test.agb3.to_numpy() + g * test.years.to_numpy(),
        "const_rel": test.agb3.to_numpy() * np.exp(r * test.years.to_numpy()),
        "full": test.full.to_numpy(),
    }
    rows = []
    for name, p in preds.items():
        rows.append(dict(case=case, model=name, n=len(test), **stats(p, obs)))
    full_err = preds["full"] - obs
    for name in ("const_abs", "const_rel"):
        lo, hi = boot_gain(preds[name] - obs, full_err, seed)
        rows.append(dict(case=case, model=f"gain_full_vs_{name}", n=len(test), bias=np.nan,
                         rmse=np.nan, mae=np.nan, ci_lo=lo, ci_hi=hi))
    # per-province bias of the abs baseline vs full (provinces with >=10 plots)
    prov = test.assign(e_full=full_err, e_abs=preds["const_abs"] - obs).groupby("province")
    pb = prov.agg(n=("e_full", "size"), bias_full=("e_full", "mean"), bias_abs=("e_abs", "mean"))
    return rows, dict(case=case, g=g, r=r, n_fit=len(fit)), pb[pb.n >= 10]


def other_pines():
    import evaluate_other_pine_inventory_projection as mod
    patch(mod, "evaluate_species",
          'plots["old_observed"] = plots.agb4-plots.new_agb',
          '    _CAPTURE.append((species_code, plots.copy()))')
    out = []
    for code, name in mod.SPECIES.items():
        CAPTURE.clear()
        mod.evaluate_species(code, name)
        _, plots = CAPTURE[-1]
        f = plots.rename(columns={"initial_agb": "agb3", "total_pred": "full",
                                  "province_code": "province"})
        is_fit = f.province.isin(mod.FIT_CODES[code])
        out.append((name, f[is_fit], f[~is_fit], 20261023 + code))
    return out


def mediterranean():
    import evaluate_mediterranean_tree_biomass as mod
    patch(mod, "evaluate",
          '        + fit_annual_new_agb*held_source.years.to_numpy())',
          '    _CAPTURE.append((fit_source.copy(), held_source.copy(), plots.copy()))')
    CAPTURE.clear()
    mod.evaluate()
    fit_source, held_source, plots = CAPTURE[-1]
    ren = {"agb4_mg_ha": "agb4", "with_published_ingrowth": "full"}
    fit = fit_source.rename(columns=ren)
    test = held_source.rename(columns=ren)
    return [("Pinus pinaster (Mediterranean)", fit, test, 7)]


if __name__ == "__main__":
    rows, params, provs = [], [], []
    for case, fit, test, seed in mediterranean() + other_pines():
        r, p, pb = compare(case, fit, test, seed)
        rows += r
        params.append(p)
        provs.append(pb.assign(case=case))
    out = HERE / "results" / "constant_growth"
    out.mkdir(parents=True, exist_ok=True)
    res = pd.DataFrame(rows)
    res.to_csv(out / "metrics.csv", index=False)
    pd.DataFrame(params).to_csv(out / "params.csv", index=False)
    pd.concat(provs).to_csv(out / "province_bias.csv")
    pd.set_option("display.width", 200)
    print(pd.DataFrame(params).round(4).to_string(index=False))
    print(res.round(2).to_string(index=False))
    print(pd.concat(provs).round(1).to_string())
