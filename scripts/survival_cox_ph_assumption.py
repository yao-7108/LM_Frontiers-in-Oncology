from pathlib import Path

import pandas as pd
from lifelines import CoxPHFitter
from lifelines.statistics import proportional_hazard_test


ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / "results" / "survival_cox_ph_assumption"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

COLUMNS = [
    "Gender",
    "Age",
    "Smoking",
    "PFS",
    "Tumor, T",
    "Node, N",
    "Metastasis, M",
    "Prior Staging",
    "EGFR Mutation",
    "EGFR ex21 L858R",
    "19DEL",
    "Preoperative TKI Therapy",
    "1st-generation TKI",
    "3rd-generation TKIs",
    "1st/3rd-generation TKI",
    "Monoclonal Antibodies",
    "Bevacizumab",
    "Preoperative TKI Efficacy",
    "Preoperative cranial radiotherapy",
    "Preoperative cranial radiotherapy Efficacy",
    "Metastatic Organs",
    "Brain Metastases",
    "Dizziness",
    "Headache",
    "Seizures",
    "Epilepsy",
    "ALOCAAB",
    "Myelopathy",
    "KPS",
    "Chemotherapy after Suspected Diagnosis",
    "Radiotherapy after Suspected Diagnosis",
    "TP",
    "ALB",
    "GLB",
    "A/G",
    "TBIL",
    "DBIL",
    "IBIL",
    "ALT",
    "AST",
    "ALP",
    "UREA",
    "CREA",
    "URCA",
    "GLU",
    "K",
    "Na",
    "Cl",
    "Ca",
    "CO2",
]


def main() -> None:
    data = pd.read_excel(ROOT / "data" / "处理后数据.xlsx", index_col=0)
    data.columns = COLUMNS
    labels = pd.read_excel(ROOT / "data" / "金标准数据.xlsx", index_col=0).CSF金标准
    event = pd.read_excel(ROOT / "data" / "Event.xlsx").loc[:, ["Ending Event", "OS(month)"]]

    data = pd.concat([data, event, labels], axis=1)
    data["status"] = data["Ending Event"].apply(lambda x: 1 if x == "Death" else 0)
    data["time"] = data["OS(month)"].apply(lambda x: 0 if x == "-" else x)

    model_data = data.loc[:, ["KPS", "Na", "Cl", "time", "status"]].copy()
    for col in model_data.columns:
        model_data[col] = pd.to_numeric(model_data[col])

    cph = CoxPHFitter()
    cph.fit(model_data, duration_col="time", event_col="status")

    cph.summary.to_csv(OUTPUT_DIR / "cox_final_model_summary.csv")
    cph.summary.to_excel(OUTPUT_DIR / "cox_final_model_summary.xlsx")

    rank_result = proportional_hazard_test(cph, model_data, time_transform="rank")
    rank_summary = rank_result.summary
    rank_summary.to_csv(OUTPUT_DIR / "cox_ph_test_rank.csv")
    rank_summary.to_excel(OUTPUT_DIR / "cox_ph_test_rank.xlsx")

    all_results = []
    for transform in ["rank", "km", "identity", "log"]:
        result = proportional_hazard_test(cph, model_data, time_transform=transform)
        summary = result.summary.copy()
        summary.insert(0, "time_transform", transform)
        all_results.append(summary)
    all_summary = pd.concat(all_results)
    all_summary.to_csv(OUTPUT_DIR / "cox_ph_test_all_transforms.csv")
    all_summary.to_excel(OUTPUT_DIR / "cox_ph_test_all_transforms.xlsx")

    model_info = pd.Series(
        {
            "n": len(model_data),
            "events": int(model_data["status"].sum()),
            "censored": int((model_data["status"] == 0).sum()),
            "c_index": float(cph.concordance_index_),
            "min_ph_p_rank": float(rank_summary["p"].min()),
            "all_rank_p_ge_0.05": bool((rank_summary["p"] >= 0.05).all()),
        }
    )
    model_info.to_csv(OUTPUT_DIR / "cox_model_info.csv")

    print("Final Cox model")
    print(f"n = {len(model_data)}")
    print(f"events = {int(model_data['status'].sum())}")
    print(f"censored = {int((model_data['status'] == 0).sum())}")
    print(f"C-index = {cph.concordance_index_:.6f}")
    print("\nPH test, Schoenfeld residuals, time_transform='rank'")
    print(rank_summary)
    print(f"\nSaved outputs to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
