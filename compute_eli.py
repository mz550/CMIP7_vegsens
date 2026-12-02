#!/usr/bin/env python3
"""Compute ensemble-mean ELI maps for UKESM esm historical and scenario runs."""

import argparse
import re
import warnings
from pathlib import Path

import numpy as np


MODEL = "UKESM1-3-LL"
GRID = "g110"
EARTH_RADIUS_KM = 6371.0
EVSPSBL_MINIMUM = 1e-6
MEMBER_RE = re.compile(r"^r\d+i\d+p\d+f\d+$")
PERIOD_RE = re.compile(r"_(\d{6})-(\d{6})\.nc$")
EXPERIMENTS = (
    ("esm-hist", "1850-1950", 1850, 1950),
    ("esm-hist", "1980-2021", 1980, 2021),
    ("esm-scen7-h", "2060-2100", 2060, 2100),
    ("esm-scen7-m", "2060-2100", 2060, 2100),
    ("esm-scen7-vl", "2060-2100", 2060, 2100),
)
SCENARIO_EXPERIMENTS = ("esm-scen7-vl", "esm-scen7-m", "esm-scen7-h")
DECADES = tuple((start, start + 9) for start in range(1850, 2100, 10))
VARIABLES = {
    "evspsbl": "tavg-u-hxy-u",
    "mrso": "tavg-u-hxy-lnd",
    "rsds": "tavg-u-hxy-u",
}


def input_root(cmip_root, model, experiment):
    branch = "CMIP" if experiment == "esm-hist" else "ScenarioMIP"
    return cmip_root / branch / "UKNCSP" / model / experiment


def collect_member_files(cmip_root, model, experiment, primary="evspsbl"):
    if primary not in ("evspsbl", "n-evapsbl", "n-gpp"):
        raise ValueError(f"unsupported primary variable: {primary}")
    variables = {primary: "tavg-u-hxy-lnd" if primary != "evspsbl" else VARIABLES["evspsbl"],
                 "mrso": VARIABLES["mrso"], "rsds": VARIABLES["rsds"]}
    variables["evspsbl"] = VARIABLES["evspsbl"]
    files_by_variable = {}
    for variable, table in variables.items():
        root = input_root(cmip_root, model, experiment)
        files = [
            path
            for path in root.rglob("*.nc")
            if variable in path.parts and table in path.parts and GRID in path.parts
        ]
        member_files = {}
        for path in files:
            member = next((part for part in path.parts if MEMBER_RE.match(part)), None)
            if member:
                member_files.setdefault(member, []).append(path)
        for paths in member_files.values():
            paths.sort(key=lambda path: PERIOD_RE.search(path.name).group(1))
        files_by_variable[variable] = member_files

    common_members = set.intersection(*(set(files) for files in files_by_variable.values()))
    if not common_members:
        raise FileNotFoundError(f"no common {primary}/mrso/rsds members for {experiment}")
    return files_by_variable, sorted(common_members)


def load_period(files, variable, start_year, end_year):
    import xarray as xr

    chunks = []
    times = []
    lat = lon = None
    for path in files:
        with xr.open_dataset(path, engine="netcdf4", decode_times=False) as dataset:
            time = dataset["time"].values
            years = 1850 + np.floor(time / 360.0).astype(np.int32)
            selected = np.flatnonzero((years >= start_year) & (years <= end_year))
            if not selected.size:
                continue
            if dataset[variable].dims != ("time", "lat", "lon"):
                raise ValueError(f"unexpected dimensions for {variable} in {path}")
            chunk = dataset[variable].isel(time=selected).values.astype(np.float32)
            if lat is None:
                lat = dataset["lat"].values.copy()
                lon = dataset["lon"].values.copy()
            elif not np.array_equal(lat, dataset["lat"].values) or not np.array_equal(
                lon, dataset["lon"].values
            ):
                raise ValueError(f"grid coordinates differ in {path}")
            chunks.append(chunk)
            times.append(time[selected])

    if not chunks:
        raise ValueError(f"no {variable} data for {start_year}-{end_year}")
    time = np.concatenate(times)
    values = np.concatenate(chunks, axis=0)
    order = np.argsort(time)
    time = time[order]
    values = values[order]
    if np.unique(time).size != time.size:
        raise ValueError(f"duplicate monthly {variable} timestamps in {start_year}-{end_year}")
    expected_months = (end_year - start_year + 1) * 12
    if time.size != expected_months:
        raise ValueError(
            f"{variable} has {time.size} months for {start_year}-{end_year}; "
            f"expected {expected_months}"
        )
    return values, time, lat, lon


def monthly_anomalies(values):
    years, months, lat, lon = values.shape[0] // 12, 12, *values.shape[1:]
    by_year = values.reshape(years, months, lat, lon).astype(np.float64)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        climatology = np.nanmean(by_year, axis=0)
    return (by_year - climatology[None, ...]).reshape(values.shape)


def correlation_map(first, second, common_valid):
    valid = common_valid & np.isfinite(first) & np.isfinite(second)
    count = valid.sum(axis=0)
    first_valid = np.where(valid, first, 0.0)
    second_valid = np.where(valid, second, 0.0)
    safe_count = np.maximum(count, 1)
    first_mean = first_valid.sum(axis=0) / safe_count
    second_mean = second_valid.sum(axis=0) / safe_count
    first_delta = np.where(valid, first - first_mean, 0.0)
    second_delta = np.where(valid, second - second_mean, 0.0)
    covariance = (first_delta * second_delta).sum(axis=0)
    variance_first = (first_delta**2).sum(axis=0)
    variance_second = (second_delta**2).sum(axis=0)
    denominator = np.sqrt(variance_first * variance_second)
    with np.errstate(invalid="ignore", divide="ignore"):
        result = covariance / denominator
    result[(count < 3) | (denominator == 0)] = np.nan
    return np.clip(result, -1.0, 1.0).astype(np.float32)


def compute_member_eli(cmip_root, model, experiment, member, start_year, end_year):
    variable_files, _ = collect_member_files(cmip_root, model, experiment)
    return compute_member_eli_from_files(
        variable_files, experiment, member, start_year, end_year
    )


def compute_member_eli_from_files(variable_files, experiment, member, start_year, end_year, primary="evspsbl"):
    loaded = {}
    reference_time = reference_lat = reference_lon = None
    variables = tuple(dict.fromkeys(("evspsbl", primary, "mrso", "rsds")))
    for variable in variables:
        values, time, lat, lon = load_period(
            variable_files[variable][member], variable, start_year, end_year
        )
        if reference_time is None:
            reference_time, reference_lat, reference_lon = time, lat, lon
        elif not np.array_equal(time, reference_time):
            raise ValueError(f"monthly time coordinates differ for {member}, {experiment}, {variable}")
        elif not np.array_equal(lat, reference_lat) or not np.array_equal(lon, reference_lon):
            raise ValueError(f"grid coordinates differ for {member}, {experiment}, {variable}")
        loaded[variable] = values

    evaporation = loaded["evspsbl"]
    evaporation_valid = np.isfinite(evaporation) & (evaporation >= EVSPSBL_MINIMUM)
    anomalies = {
        variable: monthly_anomalies(np.where(evaporation_valid, loaded[variable], np.nan))
        for variable in dict.fromkeys((primary, "mrso", "rsds"))
    }
    common_valid = np.logical_and.reduce([np.isfinite(values) for values in anomalies.values()])
    corr_evap_mrso = correlation_map(anomalies[primary], anomalies["mrso"], common_valid)
    corr_evap_rsds = correlation_map(anomalies[primary], anomalies["rsds"], common_valid)
    return corr_evap_mrso - corr_evap_rsds, corr_evap_mrso, corr_evap_rsds, reference_lat, reference_lon


def grid_cell_areas_km2(mrso_path):
    import xarray as xr

    with xr.open_dataset(mrso_path, engine="netcdf4", decode_times=False) as dataset:
        latitude_bounds = np.deg2rad(dataset["lat_bnds"].values)
        longitude_bounds = np.deg2rad(dataset["lon_bnds"].values)
    lat_band = np.abs(
        np.sin(latitude_bounds[:, 1]) - np.sin(latitude_bounds[:, 0])
    )
    lon_width = np.abs(longitude_bounds[:, 1] - longitude_bounds[:, 0])
    return EARTH_RADIUS_KM**2 * lat_band[:, None] * lon_width[None, :]


def main():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import cartopy.crs as ccrs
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
    indicator = {"evspsbl": "ELI", "n-evapsbl": "n-ELI", "n-gpp": "np-ELI"}[args.primary]
    suffix = "eli" if args.primary == "evspsbl" else indicator

    labels = [f"{experiment} {period}" for experiment, period, _, _ in EXPERIMENTS]
    experiment_inputs = [
        collect_member_files(cmip_root, args.model, experiment, primary=args.primary)
        for experiment, _, _, _ in EXPERIMENTS
    ]
    experiment_members = [members for _, members in experiment_inputs]
    all_members = sorted({member for members in experiment_members for member in members})
    shape = (len(EXPERIMENTS), len(all_members))
    eli_members = corr_mrso_members = corr_rsds_members = None
    available = np.zeros(shape, dtype=np.int8)
    latitude = longitude = None

    for panel_index, ((experiment, period, start_year, end_year), (variable_files, members)) in enumerate(
        zip(EXPERIMENTS, experiment_inputs)
    ):
        panel_eli = []
        for member in members:
            eli, corr_mrso, corr_rsds, lat, lon = compute_member_eli_from_files(
                variable_files, experiment, member, start_year, end_year, primary=args.primary
            )
            if latitude is None:
                latitude, longitude = lat, lon
                spatial_shape = eli.shape
                eli_members = np.full((*shape, *spatial_shape), np.nan, dtype=np.float32)
                corr_mrso_members = np.full_like(eli_members, np.nan)
                corr_rsds_members = np.full_like(eli_members, np.nan)
            elif not np.array_equal(lat, latitude) or not np.array_equal(lon, longitude):
                raise ValueError(f"grid differs for {member} in {experiment}")
            member_index = all_members.index(member)
            eli_members[panel_index, member_index] = eli
            corr_mrso_members[panel_index, member_index] = corr_mrso
            corr_rsds_members[panel_index, member_index] = corr_rsds
            available[panel_index, member_index] = 1
            panel_eli.append(eli)
        print(f"Computed {experiment} {period}: {len(panel_eli)} ensemble members")

    historical_files, historical_members = collect_member_files(
        cmip_root, args.model, "esm-hist", primary=args.primary
    )
    scenario_inputs = {
        scenario: collect_member_files(cmip_root, args.model, scenario, primary=args.primary)
        for scenario in SCENARIO_EXPERIMENTS
    }
    first_mrso_path = historical_files["mrso"][historical_members[0]][0]
    cell_areas = grid_cell_areas_km2(first_mrso_path)
    series_members = sorted(
        set(historical_members).union(
            *(set(members) for _, members in scenario_inputs.values())
        )
    )
    series_member_indices = {member: index for index, member in enumerate(series_members)}
    scenario_area_members = np.full(
        (len(SCENARIO_EXPERIMENTS), len(DECADES), len(series_members)),
        np.nan,
        dtype=np.float64,
    )
    scenario_area_available = np.zeros(scenario_area_members.shape, dtype=np.int8)
    historical_decade_areas = {}

    def positive_area_for_member(variable_files, experiment, member, start, end):
        eli, _, _, lat, lon = compute_member_eli_from_files(
            variable_files, experiment, member, start, end, primary=args.primary
        )
        if not np.array_equal(lat, latitude) or not np.array_equal(lon, longitude):
            raise ValueError(f"grid differs for {member} in {experiment}")
        valid_eli = np.isfinite(eli)
        return np.where(valid_eli & (eli > 0), cell_areas, 0.0).sum()

    for decade_index, (decade_start, decade_end) in enumerate(DECADES):
        if decade_end < 2020:
            for member in historical_members:
                historical_decade_areas[member] = positive_area_for_member(
                    historical_files, "esm-hist", member, decade_start, decade_end
                )
            for scenario_index in range(len(SCENARIO_EXPERIMENTS)):
                for member in historical_members:
                    member_index = series_member_indices[member]
                    scenario_area_members[scenario_index, decade_index, member_index] = (
                        historical_decade_areas[member]
                    )
                    scenario_area_available[scenario_index, decade_index, member_index] = 1
        else:
            for scenario_index, scenario in enumerate(SCENARIO_EXPERIMENTS):
                scenario_files, scenario_members = scenario_inputs[scenario]
                if decade_start == 2020:
                    members = sorted(set(historical_members).intersection(scenario_members))
                    period_files = {
                        variable: {
                            member: historical_files[variable][member]
                            + scenario_files[variable][member]
                            for member in members
                        }
                        for variable in dict.fromkeys((args.primary, "mrso", "rsds", "evspsbl"))
                    }
                    period_experiment = f"esm-hist+{scenario}"
                else:
                    members = scenario_members
                    period_files = scenario_files
                    period_experiment = scenario
                for member in members:
                    area = positive_area_for_member(
                        period_files, period_experiment, member, decade_start, decade_end
                    )
                    member_index = series_member_indices[member]
                    scenario_area_members[scenario_index, decade_index, member_index] = area
                    scenario_area_available[scenario_index, decade_index, member_index] = 1
        print(
            f"Computed ELI-positive area for {decade_start}-{decade_end}: "
            f"{scenario_area_available[:, decade_index, :].sum()} scenario/member values"
        )

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        decade_area_mean = np.nanmean(scenario_area_members, axis=2)
        decade_area_std = np.nanstd(scenario_area_members, axis=2)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        eli_mean = np.nanmean(eli_members, axis=1)
        eli_std = np.nanstd(eli_members, axis=1)
        corr_mrso_mean = np.nanmean(corr_mrso_members, axis=1)
        corr_rsds_mean = np.nanmean(corr_rsds_members, axis=1)
    eli_difference = eli_mean - eli_mean[0]

    dataset = xr.Dataset(
        {
            "eli_member": (("period", "member", "lat", "lon"), eli_members),
            "eli_ensemble_mean": (("period", "lat", "lon"), eli_mean),
            "eli_difference_from_reference": (("period", "lat", "lon"), eli_difference),
            "eli_ensemble_std": (("period", "lat", "lon"), eli_std),
            "eli_positive_area_member": (("scenario", "decade", "series_member"), scenario_area_members),
            "eli_positive_area_member_available": (("scenario", "decade", "series_member"), scenario_area_available),
            "eli_positive_area_ensemble_mean": (("scenario", "decade"), decade_area_mean),
            "eli_positive_area_ensemble_std": (("scenario", "decade"), decade_area_std),
            f"corr_{args.primary}_mrso_member": (("period", "member", "lat", "lon"), corr_mrso_members),
            f"corr_{args.primary}_rsds_member": (("period", "member", "lat", "lon"), corr_rsds_members),
            f"corr_{args.primary}_mrso_ensemble_mean": (("period", "lat", "lon"), corr_mrso_mean),
            f"corr_{args.primary}_rsds_ensemble_mean": (("period", "lat", "lon"), corr_rsds_mean),
            "member_available": (("period", "member"), available),
        },
        coords={
            "period": labels,
            "member": all_members,
            "scenario": list(SCENARIO_EXPERIMENTS),
            "decade": [f"{start}-{end}" for start, end in DECADES],
            "series_member": series_members,
            "lat": latitude,
            "lon": longitude,
        },
        attrs={
            "model": args.model,
            "primary_variable": args.primary,
            "indicator_name": indicator,
            "eli_definition": f"corr({args.primary} monthly anomalies, mrso monthly anomalies) - corr({args.primary} monthly anomalies, rsds monthly anomalies)",
            "evspsbl_mask": "Exclude monthly values where raw evspsbl is non-finite or below 1e-6 kg m-2 s-1 before calculating monthly climatologies and correlations.",
            "anomaly_method": "Remove each calendar month's mean within the selected period, separately for each member and variable.",
            "ensemble_method": "Compute ELI for each member, then take the arithmetic ensemble mean and population standard deviation at each grid cell.",
            "reference_period": labels[0],
            "difference_method": "For each non-reference period, subtract the 1850-1950 esm-hist ensemble-mean ELI map. The reference period difference is zero.",
            "positive_area_method": "For each scenario and decade, compute member ELI maps from that decade's monthly anomalies and sum spherical grid-cell areas where ELI > 0; report ensemble mean and population standard deviation across available members. Historical decades use esm-hist; 2020-2029 combines 2020-2021 esm-hist with 2022-2029 of each scenario for members available in both; later decades use the respective scenario.",
            "calendar": "360_day",
            "grid": GRID,
        },
    )
    dataset["eli_member"].attrs = {"long_name": "Ensemble-member ELI", "units": "1"}
    dataset["eli_ensemble_mean"].attrs = {"long_name": "Ensemble-mean ELI", "units": "1"}
    dataset["eli_difference_from_reference"].attrs = {
        "long_name": "ELI ensemble-mean difference from 1850-1950 esm-hist reference",
        "units": "1",
    }
    dataset["eli_ensemble_std"].attrs = {"long_name": "Ensemble standard deviation of ELI", "units": "1"}
    dataset["eli_positive_area_member"].attrs = {
        "long_name": "Grid-cell area where member ELI is positive by scenario and decade",
        "units": "km2",
    }
    dataset["eli_positive_area_member_available"].attrs = {
        "long_name": "Whether the ensemble member is available for the scenario and decade",
        "units": "1",
    }
    dataset["eli_positive_area_ensemble_mean"].attrs = {
        "long_name": "Ensemble-mean area where ELI is positive by scenario and decade",
        "units": "km2",
    }
    dataset["eli_positive_area_ensemble_std"].attrs = {
        "long_name": "Ensemble standard deviation of area where ELI is positive by scenario and decade",
        "units": "km2",
    }
    dataset[f"corr_{args.primary}_mrso_member"].attrs = {"long_name": f"Member correlation of {args.primary} with mrso anomalies", "units": "1"}
    dataset[f"corr_{args.primary}_rsds_member"].attrs = {"long_name": f"Member correlation of {args.primary} with rsds anomalies", "units": "1"}

    output_dir = args.model_data / args.model
    output_dir.mkdir(parents=True, exist_ok=True)
    output_file = output_dir / f"{args.model}_{suffix}_ensemble_mean.nc"
    dataset.to_netcdf(output_file, engine="netcdf4", format="NETCDF4")
    print(f"Wrote {output_file}")

    reference_values = eli_mean[0][np.isfinite(eli_mean[0])]
    reference_limit = np.nanpercentile(np.abs(reference_values), 98)
    difference_values = eli_difference[1:][np.isfinite(eli_difference[1:])]
    difference_limit = np.nanpercentile(np.abs(difference_values), 98)
    if not np.isfinite(reference_limit) or reference_limit == 0:
        reference_limit = 1.0
    if not np.isfinite(difference_limit) or difference_limit == 0:
        difference_limit = 1.0
    plot_longitude = (longitude + 180.0) % 360.0 - 180.0
    longitude_order = np.argsort(plot_longitude)
    plot_longitude = plot_longitude[longitude_order]
    plot_eli_mean = eli_mean[..., longitude_order]
    plot_eli_difference = eli_difference[..., longitude_order]
    figure = plt.figure(figsize=(16, 9.0))
    grid = figure.add_gridspec(
        3,
        3,
        width_ratios=(1.0, 1.0, 1.0),
        height_ratios=(1.0, 1.0, 1.0),
        left=0.045,
        right=0.91,
        bottom=0.08,
        top=0.9,
        wspace=0.06,
        hspace=0.11,
    )
    reference_ax = figure.add_subplot(grid[0, 0], projection=ccrs.PlateCarree())
    recent_ax = figure.add_subplot(grid[0, 1], projection=ccrs.PlateCarree())
    high_ax = figure.add_subplot(grid[0, 2], projection=ccrs.PlateCarree())
    medium_ax = figure.add_subplot(grid[1, 2], projection=ccrs.PlateCarree())
    low_ax = figure.add_subplot(grid[2, 2], projection=ccrs.PlateCarree())
    series_ax = figure.add_subplot(grid[1:, :2])

    def draw_map(axis, values, title, vmin, vmax):
        image = axis.pcolormesh(
            plot_longitude,
            latitude,
            values[..., longitude_order],
            shading="auto",
            cmap="RdBu_r",
            vmin=vmin,
            vmax=vmax,
            transform=ccrs.PlateCarree(),
        )
        axis.set_global()
        axis.coastlines(resolution="110m", linewidth=0.45, color="#333333")
        gridlines = axis.gridlines(
            crs=ccrs.PlateCarree(), draw_labels=True, linewidth=0.35,
            color="#555555", alpha=0.45, linestyle=":",
        )
        gridlines.top_labels = False
        gridlines.right_labels = False
        gridlines.left_labels = axis is reference_ax
        gridlines.bottom_labels = axis is low_ax
        gridlines.xlabel_style = {"size": 7}
        gridlines.ylabel_style = {"size": 7}
        axis.set_title(title, fontsize=9, pad=2)
        return image

    reference_image = draw_map(
        reference_ax, eli_mean[0],
        f"Reference: {labels[0]} ({int(available[0].sum())} members)",
        -reference_limit, reference_limit,
    )
    difference_image = draw_map(
        recent_ax, eli_difference[1],
        f"{labels[1]} minus reference ({int(available[1].sum())} members)",
        -difference_limit, difference_limit,
    )
    scenario_axes = {
        "esm-scen7-h": high_ax,
        "esm-scen7-m": medium_ax,
        "esm-scen7-vl": low_ax,
    }
    for experiment, axis in scenario_axes.items():
        panel_index = next(i for i, item in enumerate(EXPERIMENTS) if item[0] == experiment)
        draw_map(
            axis, eli_difference[panel_index],
            f"{experiment} minus reference ({int(available[panel_index].sum())} members)",
            -difference_limit, difference_limit,
        )

    decade_centers = np.array([start + 4.5 for start, _ in DECADES])
    scenario_colors = ("#2a9d8f", "#e9a23b", "#d45b5b")
    scenario_labels = ("esm-scen7-vl", "esm-scen7-m", "esm-scen7-h")
    historical_mask = np.array([end < 2020 for _, end in DECADES])
    future_mask = np.array([start >= 2020 for start, _ in DECADES])
    historical_counts = scenario_area_available[0, historical_mask].sum(axis=1)
    if np.any(historical_counts == 0):
        raise ValueError("missing historical decadal ELI-positive area values")
    series_ax.errorbar(
        decade_centers[historical_mask], decade_area_mean[0, historical_mask] / 1e6,
        yerr=decade_area_std[0, historical_mask] / 1e6, color="#3d4852", marker="o",
        markersize=3.5, linewidth=1.5, capsize=2.5, elinewidth=1.0, label="esm-hist",
    )
    for scenario_index, (scenario, color) in enumerate(zip(SCENARIO_EXPERIMENTS, scenario_colors)):
        counts = scenario_area_available[scenario_index, future_mask].sum(axis=1)
        if np.any(counts == 0):
            raise ValueError(f"missing future decadal ELI area values for {scenario}")
        series_ax.errorbar(
            decade_centers[future_mask], decade_area_mean[scenario_index, future_mask] / 1e6,
            yerr=decade_area_std[scenario_index, future_mask] / 1e6, color=color, marker="o",
            markersize=3.5, linewidth=1.5, capsize=2.5, elinewidth=1.0,
            label=scenario_labels[scenario_index],
        )
    series_ax.set_title(f"Decadal area with {indicator} > 0 (1850-2100)")
    series_ax.set_xlim(1847, 2103)
    tick_indices = np.arange(0, len(DECADES), 2)
    series_ax.set_xticks(decade_centers[tick_indices], [f"{DECADES[i][0]}s" for i in tick_indices])
    series_ax.set_xlabel("Decade")
    series_ax.set_ylabel("Area (10$^6$ km$^2$)")
    series_ax.grid(axis="y", alpha=0.3)
    series_ax.legend(frameon=False, fontsize=9, loc="upper left", ncol=2)

    reference_cax = figure.add_axes((0.94, 0.72, 0.014, 0.18))
    difference_cax = figure.add_axes((0.94, 0.25, 0.014, 0.4))
    figure.colorbar(reference_image, cax=reference_cax, label=indicator)
    figure.colorbar(difference_image, cax=difference_cax, label=f"{indicator} difference")
    figure.suptitle(f"{args.model}: {indicator} reference, scenario differences, and {indicator}-positive area by decade (evspsbl >= 1e-6)")
    plot_dir = args.model_plots / args.model
    plot_dir.mkdir(parents=True, exist_ok=True)
    plot_file = plot_dir / f"{args.model}_{suffix}_ensemble_mean.png"
    figure.savefig(plot_file, dpi=160)
    plt.close(figure)
    print(f"Wrote {plot_file}")


if __name__ == "__main__":
    main()