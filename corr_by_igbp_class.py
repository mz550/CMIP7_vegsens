#!/usr/bin/env python3
"""Weighted mean/std of evaporation correlations with soil moisture and radiation."""

import argparse
import warnings
from pathlib import Path

import numpy as np

from compute_eli import MODEL, collect_member_files, compute_member_eli_from_files, grid_cell_areas_km2

PERIODS = (
    ("esm-hist", "1850-1950", 1850, 1950),
    ("esm-hist", "1980-2020", 1980, 2020),
    ("esm-scen7-vl", "2060-2100", 2060, 2100),
    ("esm-scen7-m", "2060-2100", 2060, 2100),
    ("esm-scen7-h", "2060-2100", 2060, 2100),
)
# Order follows the consolidated IGBP class codes 1..9.
CLASS_NAMES = (
    "needleleaf forests", "evergreen broadleaf forests", "mixed forests",
    "non-boreal shrublands", "boreal shrublands", "non-boreal savannas",
    "boreal savannas", "grasslands", "croplands",
)
CLASS_ACRONYMS = ("NF", "EBF", "MF", "SHU_NB", "SHU_B", "SAV_NB", "SAV_B", "GRA", "CRO")
CLASS_COLORS = {
    "NF": "#e07b7b", "EBF": "#6f9fd8", "MF": "#8fc08f", "SHU_NB": "#b497c8", "SHU_B": "#f0b26f",
    "SAV_NB": "#ecec7a", "SAV_B": "#c99a78", "GRA": "#f2a9cf", "CRO": "#b5b5b5", "ALL": "#222222",
}


PERIOD_MARKERS = ("o", "s", "^", "D", "v")
STD_DIVISOR = 10.0


def pretty(acronym):
    if "_" in acronym:
        base, sub = acronym.split("_")
        return f"{base}$_{{{sub}}}$"
    return acronym


def weighted_mean_std(values, weights):
    ok = np.isfinite(values) & (weights > 0)
    if not ok.any():
        return np.nan, np.nan
    w, x = weights[ok], values[ok]
    mean = (w * x).sum() / w.sum()
    return mean, np.sqrt((w * (x - mean) ** 2).sum() / w.sum())


def main():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    import xarray as xr

    script_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=script_dir / "MIP-DRS7" / "CMIP7")
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--primary", choices=("evspsbl", "n-evapsbl", "n-gpp"), default="evspsbl")
    parser.add_argument("--model-data", type=Path, default=script_dir / "model_data")
    parser.add_argument("--model-plots", type=Path, default=script_dir / "model_plots")
    args = parser.parse_args()
    cmip_root = args.root.expanduser().resolve()
    igbp_path = args.model_data / args.model / f"{args.model}_g110_igbp_dominant_class.nc"

    with xr.open_dataset(igbp_path, engine="netcdf4", mask_and_scale=False) as igbp:
        class_fraction = np.nan_to_num(igbp["class_percent"].values, nan=0.0) / 100.0
        classified_fraction = np.nan_to_num(igbp["classified_fraction"].values, nan=0.0)
        igbp_lat, igbp_lon = igbp["lat"].values, igbp["lon"].values

    first_files, first_members = collect_member_files(cmip_root, args.model, PERIODS[0][0], primary=args.primary)
    area = grid_cell_areas_km2(first_files["mrso"][first_members[0]][0])
    # Weight = cell area x share of the whole cell covered by the class.
    group_names = ("ALL",) + CLASS_ACRONYMS
    weights = np.stack(
        [area * classified_fraction] + [area * classified_fraction * class_fraction[k] for k in range(9)]
    )

    labels = [f"{exp} {period}" for exp, period, _, _ in PERIODS]
    shape = (len(PERIODS), len(group_names))
    stats = {name: np.full(shape, np.nan) for name in (
        "mrso_mean", "mrso_std", "rsds_mean", "rsds_std", "mrso_member_std", "rsds_member_std",
    )}
    n_members = np.zeros(len(PERIODS), dtype=np.int32)

    for p, (experiment, period, start, end) in enumerate(PERIODS):
        files, members = collect_member_files(cmip_root, args.model, experiment, primary=args.primary)
        maps_mrso, maps_rsds = [], []
        for member in members:
            _, corr_mrso, corr_rsds, lat, lon = compute_member_eli_from_files(
                files, experiment, member, start, end, primary=args.primary
            )
            if not np.array_equal(lat, igbp_lat) or not np.array_equal(lon, igbp_lon):
                raise ValueError("model grid differs from the IGBP grid")
            maps_mrso.append(corr_mrso)
            maps_rsds.append(corr_rsds)
        maps_mrso, maps_rsds = np.stack(maps_mrso), np.stack(maps_rsds)
        n_members[p] = len(members)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            ensemble_mrso = np.nanmean(maps_mrso, axis=0)
            ensemble_rsds = np.nanmean(maps_rsds, axis=0)
        for g in range(len(group_names)):
            stats["mrso_mean"][p, g], stats["mrso_std"][p, g] = weighted_mean_std(ensemble_mrso, weights[g])
            stats["rsds_mean"][p, g], stats["rsds_std"][p, g] = weighted_mean_std(ensemble_rsds, weights[g])
            member_mrso = [weighted_mean_std(m, weights[g])[0] for m in maps_mrso]
            member_rsds = [weighted_mean_std(m, weights[g])[0] for m in maps_rsds]
            stats["mrso_member_std"][p, g] = np.nanstd(member_mrso)
            stats["rsds_member_std"][p, g] = np.nanstd(member_rsds)
        print(f"Computed {experiment} {period}: {len(members)} members")

    dataset = xr.Dataset(
        {
            f"corr_{args.primary}_mrso_mean": (("period", "group"), stats["mrso_mean"]),
            f"corr_{args.primary}_mrso_std": (("period", "group"), stats["mrso_std"]),
            f"corr_{args.primary}_rsds_mean": (("period", "group"), stats["rsds_mean"]),
            f"corr_{args.primary}_rsds_std": (("period", "group"), stats["rsds_std"]),
            f"corr_{args.primary}_mrso_member_std": (("period", "group"), stats["mrso_member_std"]),
            f"corr_{args.primary}_rsds_member_std": (("period", "group"), stats["rsds_member_std"]),
            "group_weight_area_km2": (("group",), weights.sum(axis=(1, 2))),
            "n_members": (("period",), n_members),
        },
        coords={"period": labels, "group": list(group_names)},
        attrs={
            "model": args.model,
            "primary_variable": args.primary,
            "evspsbl_mask": "Exclude monthly values where raw evspsbl is non-finite or below 1e-6 kg m-2 s-1 before calculating monthly climatologies and correlations.",
            "method": "Correlations of monthly anomalies (period climatology removed) are computed per member, averaged over members, then summarised over grid cells with weights = cell area x share of the whole cell covered by the class. 'ALL' uses the classified share of all classes.",
            "std_definition": "Weighted population standard deviation across grid cells (spatial spread); *_member_std is the ensemble spread of the weighted class mean.",
            "igbp_source": igbp_path.name,
        },
    )
    out_dir = args.model_data / args.model
    out_dir.mkdir(parents=True, exist_ok=True)
    suffix = "corr_by_igbp_class" if args.primary == "evspsbl" else f"{args.primary}_corr_by_igbp_class"
    out_file = out_dir / f"{args.model}_{suffix}.nc"
    dataset.to_netcdf(out_file, engine="netcdf4", format="NETCDF4")
    print(f"Wrote {out_file}")

    fig, ax = plt.subplots(figsize=(13, 8.5))
    fig.subplots_adjust(left=0.07, right=0.68, top=0.9, bottom=0.08)
    for p in range(len(PERIODS)):
        for g, name in enumerate(group_names):
            color = CLASS_COLORS[name]
            ax.errorbar(
                stats["mrso_mean"][p, g], stats["rsds_mean"][p, g],
                xerr=stats["mrso_std"][p, g] / STD_DIVISOR, yerr=stats["rsds_std"][p, g] / STD_DIVISOR,
                fmt=PERIOD_MARKERS[p], color=color, ecolor=color, markersize=9 if name == "ALL" else 8,
                markeredgecolor="black", markeredgewidth=0.7, elinewidth=1.3, capsize=2.5, alpha=0.95,
                zorder=3 if name == "ALL" else 2,
            )
    ax.axhline(0, color="gray", ls="--", lw=0.8, zorder=0)
    ax.axvline(0, color="gray", ls="--", lw=0.8, zorder=0)
    ax.set_xlabel(f"Cor({args.primary}, mrso)")
    ax.set_ylabel(f"Cor({args.primary}, rsds)")
    ax.grid(alpha=0.25)
    class_handles = [Line2D([], [], marker="o", ls="", color=CLASS_COLORS["ALL"], markeredgecolor="black", label="All land")]
    class_handles += [
        Line2D([], [], marker="o", ls="", color=CLASS_COLORS[a], markeredgecolor="black", label=f"{pretty(a)}: {n}")
        for a, n in zip(CLASS_ACRONYMS, CLASS_NAMES)
    ]
    period_handles = [
        Line2D([], [], marker=PERIOD_MARKERS[p], ls="", color="#888888", markeredgecolor="black",
               label=f"{labels[p]} ({n_members[p]})")
        for p in range(len(PERIODS))
    ]
    class_legend = ax.legend(handles=class_handles, loc="upper left", bbox_to_anchor=(1.01, 1.0),
                             frameon=False, fontsize=10, title="Vegetation class", alignment="left")
    ax.add_artist(class_legend)
    ax.legend(handles=period_handles, loc="lower left", bbox_to_anchor=(1.01, 0.0),
              frameon=False, fontsize=10, title="Period / scenario (members)", alignment="left")
    fig.suptitle(
        f"{args.model}: weighted mean of Cor({args.primary}, mrso) vs Cor({args.primary}, rsds) by IGBP class\n"
        f"Error bars: weighted spatial ±1σ / {STD_DIVISOR:g}; evspsbl >= 1e-6"
    )
    plot_dir = args.model_plots / args.model
    plot_dir.mkdir(parents=True, exist_ok=True)
    plot_file = plot_dir / f"{args.model}_{suffix}.png"
    fig.savefig(plot_file, dpi=160)
    plt.close(fig)
    print(f"Wrote {plot_file}")


if __name__ == "__main__":
    main()
