from pathlib import Path

import pandas as pd
from lifelines import CoxPHFitter
from lifelines.statistics import proportional_hazard_test


ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / "results" / "survival_cox_ph_assumption"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def load_data() -> pd.DataFrame:
    data = pd.read_excel(ROOT / "data" / "survival_model_data.xlsx", index_col=0)
    for col in ["KPS", "Na", "Cl", "time", "status"]:
        data[col] = pd.to_numeric(data[col])
    data["KPS_ge70"] = (data["KPS"] >= 70).astype(int)
    data["Na_ge138_8"] = (data["Na"] >= 138.8).astype(int)
    data["Cl_ge99"] = (data["Cl"] >= 99).astype(int)
    return data


def fit_and_test(name: str, data: pd.DataFrame, cols: list[str], strata: list[str] | None = None) -> pd.Series:
    model_cols = list(dict.fromkeys(cols + (strata or []) + ["time", "status"]))
    model_data = data.loc[:, model_cols].copy()
    cph = CoxPHFitter()
    cph.fit(model_data, duration_col="time", event_col="status", strata=strata)
    ph = proportional_hazard_test(cph, model_data, time_transform="rank").summary
    row = {
        "model": name,
        "covariates": "; ".join(cols),
        "strata": "; ".join(strata or []),
        "c_index": cph.concordance_index_,
        "min_ph_p": ph["p"].min() if len(ph) else float("nan"),
        "all_ph_p_ge_0_05": bool((ph["p"] >= 0.05).all()) if len(ph) else True,
    }
    for variable in ["KPS", "Na", "Cl", "KPS_ge70", "Na_ge138_8", "Cl_ge99"]:
        if variable in ph.index:
            row[f"ph_p_{variable}"] = ph.loc[variable, "p"]
    return pd.Series(row)


def main() -> None:
    data = load_data()
    variants = [
        ("continuous_KPS_Na_Cl", ["KPS", "Na", "Cl"], None),
        ("binary_KPS_Na_Cl", ["KPS_ge70", "Na_ge138_8", "Cl_ge99"], None),
        ("continuous_Na_with_KPS_Cl_strata", ["Na"], ["KPS_ge70", "Cl_ge99"]),
        ("continuous_KPS_Na_with_Cl_strata", ["KPS", "Na"], ["Cl_ge99"]),
        ("continuous_Na_Cl_with_KPS_strata", ["Na", "Cl"], ["KPS_ge70"]),
        ("continuous_KPS_Cl_with_Na_strata", ["KPS", "Cl"], ["Na_ge138_8"]),
    ]
    rows = [fit_and_test(name, data, cols, strata) for name, cols, strata in variants]
    out = pd.DataFrame(rows)
    out.to_csv(OUTPUT_DIR / "cox_ph_variant_comparison.csv", index=False)
    out.to_excel(OUTPUT_DIR / "cox_ph_variant_comparison.xlsx", index=False)
    print(out.to_string(index=False))
    print(f"\nSaved to: {OUTPUT_DIR / 'cox_ph_variant_comparison.csv'}")


if __name__ == "__main__":
    main()
