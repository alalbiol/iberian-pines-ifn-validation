"""Measured-tree IFN3→IFN4 test for Atlantic Pinus pinaster (Galicia).

Applies the protocol already used for the four other pines
(fit_other_pine_tree_growth.py, evaluate_other_pine_cohort_agb.py,
evaluate_other_pine_inventory_projection.py) to maritime pine in Galicia.
Pre-specified choices, fixed before any test-province result was seen:
  * fit provinces A Coruña (15) and Lugo (27), as in the Atlantic age-only task;
    test provinces Ourense (32) and Pontevedra (36);
  * the size/density height model is the primary height component
    (constant height increment reported only as a sensitivity);
  * Ruiz-Peinado et al. (2011) P. pinaster allometry; same plot filters.
Also computes the constant-growth stand references used in Table 4.

Run from the repository root after the raw-inventory setup in REPRODUCING.md
(IFN_DATA_ROOT and the linked-tree caches from models/ifn3_ifn4_pairs.py).
"""
import inspect
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "models"))
sys.path.insert(0, str(HERE))

import fit_other_pine_tree_growth as fitmod  # noqa: E402
import evaluate_other_pine_inventory_projection as invmod  # noqa: E402
import other_pine_tree_growth as growth  # noqa: E402
import other_pine_inventory_forecast as forecast  # noqa: E402
from spain_biomass_equations import pinus_pinaster_biomass  # noqa: E402

CODE, NAME, KEY = 26, "Pinus pinaster", "pinus_pinaster"
GALICIA = ("15", "27", "32", "36")
FIT = ("15", "27")
OUT = HERE / "results" / "atlantic_pinaster_measured"
_ORIGINAL_SOURCE = inspect.getsource(invmod.evaluate_species)  # before any patching


def fit_rate(fit: pd.DataFrame, kind: str) -> tuple[np.ndarray, float]:
    """Identical estimator to fit_other_pine_tree_growth.fit_component."""
    annual = "annual_dbh_cm" if kind == "diameter" else "annual_height_m"
    flat = float(np.median(fit.groupby("plot_id")[annual].median()))
    weights = 1.0/np.sqrt(fit.groupby("plot_id").plot_id.transform("size").to_numpy())
    n = 3 if kind == "diameter" else 4
    res = least_squares(
        lambda b: (fitmod.predict_rate(fit, b, kind)-fit[annual].to_numpy())*weights,
        x0=np.array([np.log(max(flat, .01))]+[0.0]*(n-1)),
        bounds=([-5.0]+[-3.0]*(n-1), [1.0]+[3.0]*(n-1)),
        loss="soft_l1", f_scale=.1 if kind == "diameter" else .15)
    if not res.success:
        raise RuntimeError(res.message)
    return res.x, flat


def tree_level(pairs: pd.DataFrame) -> dict:
    fit = pairs[pairs.province_code.isin(FIT)].reset_index(drop=True)
    held = pairs[~pairs.province_code.isin(FIT)].reset_index(drop=True)
    bd, flat_d = fit_rate(fit, "diameter")
    bh, flat_h = fit_rate(fit, "height")
    out = {"fit_trees": len(fit), "fit_plots": int(fit.plot_id.nunique()),
           "heldout_trees": len(held), "heldout_plots": int(held.plot_id.nunique()),
           "dbh_parameters": bd.tolist(), "height_parameters": bh.tolist(),
           "flat_dbh_rate": flat_d, "flat_height_rate": flat_h}
    for kind, b, flat, init, target in (("diameter", bd, flat_d, "d3_cm", "d4_cm"),
                                         ("height", bh, flat_h, "h3_m", "h4_m")):
        preds = {"model": held[init] + held.years*fitmod.predict_rate(held, b, kind),
                 "constant_rate": held[init] + held.years*flat,
                 "no_growth": held[init]}
        out[kind] = {k: fitmod.metrics(held, v.to_numpy(), target) for k, v in preds.items()}
    return out, bd, bh, flat_h


def residual_moments(pairs: pd.DataFrame) -> tuple[float, float]:
    """As evaluate_other_pine_cohort_agb.py: fit-province DBH residuals."""
    fit = pairs[pairs.province_code.isin(FIT)]
    r = [t.d4_cm - growth.project_tree(KEY, t.d3_cm, t.h3_m, t.density_per_ha, t.years).diameter_cm
         for t in fit.itertuples()]
    return float(np.mean(r)), float(np.std(r))


def stand_level(res_mean: float, res_sd: float) -> tuple[pd.DataFrame, dict]:
    """Run evaluate_species unchanged except that the inventory parameters are
    registered from this fit instead of checked against frozen values."""
    src = _ORIGINAL_SOURCE
    start = src.index("    import json\n    cohort_file")
    end = src.index('raise RuntimeError(f"Frozen inventory parameters differ from fit for {species}")')
    end = src.index("\n", end) + 1
    src = (src[:start] +
           "    PARAMETERS[species] = InventoryParameters(hazard, annual_new_agb, _RES_MEAN, _RES_SD)\n" +
           src[end:])
    anchor = 'plots["old_observed"] = plots.agb4-plots.new_agb'
    src = src.replace(anchor, anchor + "\n    _CAPTURE.append(plots.copy())")
    captured = []
    invmod.__dict__.update(_RES_MEAN=res_mean, _RES_SD=res_sd, _CAPTURE=captured,
                           InventoryParameters=forecast.InventoryParameters,
                           IFN4_FILE={k: v for k, v in invmod.IFN4_FILE.items() if k in GALICIA},
                           FIT_CODES={CODE: FIT})
    exec(compile(src, invmod.__file__, "exec"), invmod.__dict__)
    summary = invmod.evaluate_species(CODE, NAME)
    return captured[-1], summary


def references(plots: pd.DataFrame) -> pd.DataFrame:
    f = plots.rename(columns={"initial_agb": "agb3", "total_pred": "full"})
    fit, test = f[f.province_code.isin(FIT)], f[~f.province_code.isin(FIT)].copy()
    g = float(((fit.agb4 - fit.agb3)/fit.years).mean())
    ok = fit.agb3 > 0
    r = float((np.log(fit.agb4[ok]/fit.agb3[ok])/fit.years[ok]).mean())
    test["const_abs"] = test.agb3 + g*test.years
    test["const_rel"] = test.agb3*np.exp(r*test.years)
    return test, {"g_mg_ha_year": g, "r_per_year": r, "fit_plots": len(fit)}


def stats(pred, obs):
    e = pred - obs
    return {"bias": float(e.mean()), "rmse": float(np.sqrt(np.mean(e**2))),
            "mae": float(np.abs(e).mean()), "median_ae": float(np.median(np.abs(e)))}


def boot(err_ref, err_model, seed=20261202):
    rng = np.random.default_rng(seed)
    s = rng.integers(0, len(err_ref), size=(2000, len(err_ref)))
    g = np.sqrt(np.mean(err_ref[s]**2, 1)) - np.sqrt(np.mean(err_model[s]**2, 1))
    return [float(x) for x in np.percentile(g, [2.5, 97.5])]


def run(flat_height: bool) -> dict:
    fitmod.SPECIES = {CODE: NAME}  # load_pairs keeps only codes listed here
    pairs = fitmod.load_pairs()
    pairs = pairs[(pairs.species_code == CODE) & pairs.province_code.isin(GALICIA)]
    trees, bd, bh, flat_h = tree_level(pairs)
    growth.PARAMETERS[KEY] = growth.PineGrowthParameters(*bd, *bh, flat_h, flat_height)
    growth.BIOMASS[KEY] = pinus_pinaster_biomass
    res_mean, res_sd = residual_moments(pairs)
    forecast.PARAMETERS[KEY] = forecast.InventoryParameters(0.0, 0.0, res_mean, res_sd)
    plots, summary = stand_level(res_mean, res_sd)
    test, ref_params = references(plots)
    obs = test.agb4.to_numpy()
    models = {k: test[c].to_numpy() for k, c in (("no_change", "agb3"), ("const_abs", "const_abs"),
                                                  ("const_rel", "const_rel"), ("no_entry", "old_pred"),
                                                  ("full", "full"))}
    err = {k: v - obs for k, v in models.items()}
    prov = test.assign(e_full=err["full"], e_abs=err["const_abs"]).groupby("province_code").agg(
        n=("e_full", "size"), bias_full=("e_full", "mean"), bias_const_abs=("e_abs", "mean"))
    return {"flat_height": flat_height, "tree_level": trees,
            "dbh_residual_mean_cm": res_mean, "dbh_residual_sd_cm": res_sd,
            "inventory_summary": summary, "references": ref_params,
            "stand": {k: stats(v, obs) for k, v in models.items()},
            "gain_full_over": {k: boot(err[k], err["full"]) for k in
                               ("no_change", "const_abs", "const_rel", "no_entry")},
            "province_bias": prov.round(2).to_dict(orient="index"),
            "_test": test}


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for flat in (False, True):
        r = run(flat)
        tag = "constant_height" if flat else "primary"
        r.pop("_test").to_csv(OUT / f"plots_{tag}.csv", index=False)
        (OUT / f"{tag}.json").write_text(json.dumps(r, indent=2, default=float) + "\n")
        print(tag, json.dumps({k: r[k] for k in ("stand", "gain_full_over", "province_bias")},
                              indent=1, default=float))
