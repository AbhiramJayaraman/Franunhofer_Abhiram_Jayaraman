import os
import re

import pandas as pd
import xarray as xr

# --------- DEFAULT SETTINGS ----------
MAX_POINTS_TO_PRINT = 3  # number of lat/lon time series to preview
# ------------------------------------

VAR_TYPEOFLEVEL = {
    # Surface variables
    "rsn": "surface",
    "sst": "surface",
    "sp": "surface",
    "sd": "surface",
    "msl": "surface",
    "bln": "surface",
    "tcc": "surface",
    "u10": "surface",
    "v10": "surface",
    "t2m": "surface",
    "d2m": "surface",
    "lcc": "surface",
    "mcc": "surface",
    "hcc": "surface",
    "ishf": "surface",
    "fal": "surface",
    "u100": "surface",
    "v100": "surface",
    # Isobaric level variables
    "z": "isobaricInhPa",
    "t": "isobaricInhPa",
    "q": "isobaricInhPa",
    "r": "isobaricInhPa",
    # Hybrid level variables
    "lnsp": "hybrid",
}


def extract_time_from_filename(fname):
    pattern = r".*_(\d{4})(\d{2})(\d{2})(\d{2})(\d{2})(\d{2})\.grib1$"
    m = re.match(pattern, fname)
    if not m:
        raise ValueError(f"Filename {fname} does not match expected pattern")
    y, mo, d, h, mi, s = m.groups()
    return pd.to_datetime(f"{y}-{mo}-{d} {h}:{mi}:{s}")


def load_single_file(filepath, short_name, level=None):
    if short_name not in VAR_TYPEOFLEVEL:
        raise ValueError(f"Unknown variable '{short_name}'.")

    level_type = VAR_TYPEOFLEVEL[short_name]

    filter_keys = {"typeOfLevel": level_type, "shortName": short_name}
    if level_type == "isobaricInhPa":
        if level is None:
            raise ValueError(f"Variable '{short_name}' requires a pressure level (in hPa) for isobaricInhPa data.")
        filter_keys["level"] = level

    try:
        ds = xr.open_dataset(
            filepath,
            engine="cfgrib",
            decode_times=True,
            decode_timedelta=True,
            backend_kwargs={"indexpath": "", "filter_by_keys": filter_keys},
        )
    except Exception as e:
        raise ValueError(
            f"Could not extract variable '{short_name}' from '{filepath}' "
            f"(typeOfLevel='{level_type}', level={level}).\nOriginal error: {e}"
        )
    return ds


def list_all_grib_files(folder):
    grib_files = []
    for root, _, files in os.walk(folder):
        for f in files:
            if f.endswith(".grib1"):
                grib_files.append(os.path.join(root, f))
    return sorted(grib_files)


def process_tcc_grib_files(lat_min, lat_max, lon_min, lon_max, short_name, level=None, input_dir=None, output_dir=None):
    """
    Process ERA5 TCC GRIB1 files and extract ordered time series
    for the given latitude/longitude bounding box.

    Parameters
    ----------
    lat_min, lat_max, lon_min, lon_max : float
        Geographic bounding box for data extraction.
    """
    # Hardcoded directories
    data_folder = input_dir or "/mnt/data_grib/data01/ECMWF/ERA5"
    save_folder = output_dir or "/mnt/users/Projekte/grib_data/LongCast/ERA5_extracted"

    print(f"Extracting region: {lat_min}–{lat_max}°N, {lon_min}–{lon_max}°E")
    print(f"Data source: {data_folder}")
    print(f"Output folder: {save_folder}")

    # Step 1: List GRIB files
    files = list_all_grib_files(data_folder)
    total_files = len(files)
    print(f"Found {total_files} GRIB1 files.")

    if total_files == 0:
        print("No files found in the given folder.")
        return

    # Step 2: Load datasets
    datasets = []
    for i, f in enumerate(files, 1):
        try:
            ds = load_single_file(f, short_name, level)
            datasets.append(ds)
            print(f"[{i}/{total_files}] Loaded {os.path.basename(f)}")
        except Exception as e:
            print(f"[{i}/{total_files}] Skipped {os.path.basename(f)}: {e}")

    if not datasets:
        print("No valid datasets loaded.")
        return

    # Step 3: Combine and spatially filter
    combined = xr.concat(datasets, dim="time").reset_coords(drop=True)
    combined = combined.sel(latitude=slice(lat_max, lat_min), longitude=slice(lon_min, lon_max))

    # Step 4: Convert to DataFrame
    df = combined["tcc"].to_dataframe().reset_index()
    grouped = df.groupby(["latitude", "longitude"])
    print(f"\nTotal unique grid points in region: {len(grouped)}\n")

    ordered_dfs = []
    for i, ((lat, lon), group_df) in enumerate(sorted(grouped, key=lambda x: (x[0][0], x[0][1]))):
        group_df_sorted = group_df.sort_values("time")
        ordered_dfs.append(group_df_sorted)

        if i < MAX_POINTS_TO_PRINT:
            print(f"Time series for Lat: {lat}, Lon: {lon}")
            print(group_df_sorted[["time", "tcc"]].to_string(index=False))
            print("-" * 50)

    # Step 5: Combine and export
    final_df = pd.concat(ordered_dfs, axis=0)
    final_df = final_df.rename(columns={"time": "valid_time"})[["valid_time", "latitude", "longitude", "tcc"]]

    ds_out = final_df.set_index(["valid_time", "latitude", "longitude"]).to_xarray()

    os.makedirs(save_folder, exist_ok=True)
    output_file = os.path.join(save_folder, "tcc_ordered_timeseries.nc")
    ds_out.to_netcdf(output_file)

    print(f"\n Saved ordered TCC time series for all grid points to:\n  {output_file}\n")


# Example usage:
# process_tcc_grib_files(lat_min=47.0, lat_max=55.0, lon_min=5.0, lon_max=16.0)
