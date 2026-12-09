import yaml
import paramiko
import xarray as xr
import multiprocessing as mp
from collections import defaultdict
import re
import os
import gc
import pandas as pd
from pathlib import Path
import h5netcdf
import pvlib
from pvlib.location import Location
import json
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
import warnings
warnings.filterwarnings("ignore")

# Fixed reporting window. Prediction generation is intentionally NOT clipped:
# leads 2-6 may retain their 2024 spillover for NDJ/DJF seasonal windows.
EVAL_START = "2023-01-01"
EVAL_END = "2023-12-31"

def _date_window_mask(time_values, start=EVAL_START, end=EVAL_END):
    times = pd.to_datetime(time_values)
    return np.asarray(
        (times >= pd.Timestamp(start)) & (times <= pd.Timestamp(end)),
        dtype=bool,
    )
import joblib
import lightgbm as lgb
import plotly.express as px
import plotly.graph_objects as go
from dataclasses import dataclass, field
from typing import List, Optional, Dict, Tuple
from sklearn.model_selection import RandomizedSearchCV, TimeSeriesSplit
from sklearn.feature_selection import SelectFromModel
import plotly.colors as pc
from plotly.subplots import make_subplots
from concurrent.futures import ThreadPoolExecutor
import dask
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tools.sm_exceptions import ConvergenceWarning

def list_all_grib_files(start_month, remotedir="/datastorage/users/Projekte/grib_data/LongCast/esgf"):
    files = []
    for year in os.listdir(remotedir):
        if 2010 <= int(year) <= 2023:
            years_dir = os.path.join(remotedir, year)
            years_dir = years_dir + '/'
            for month in os.listdir(years_dir):
                if month == start_month:
                    months_dir = os.path.join(years_dir, month)
                    months_dir = months_dir + '/'
                    for file in os.listdir(months_dir):
                        if file.startswith(('tas_day', 'rsds_day')):
                            remote_filepath = os.path.join(months_dir, file)
                            files.append(remote_filepath)
    return sorted(files)

def list_files_all_months(remotedir="/datastorage/users/Projekte/grib_data/LongCast/esgf"):
    all_files = []
    for m in range(1, 13):
        start_month = f"{m:02d}"
        all_files.extend(list_all_grib_files(start_month, remotedir))
    return sorted(all_files)

def extract_member_id_from_path(file_path):
    file_basename = os.path.basename(file_path)
    match = re.search(r"r(\d+)i\d+p\d+", file_basename)
    if match:
        return int(match.group(1))
    raise ValueError(f"Ensemble member ID not found in filename: {file_basename}")

def restructure_time_dim_era5(ds, lead_start_day=0, lead_end_day=30) -> xr.Dataset:
    if "time" not in ds.dims:
        raise ValueError("Dataset must contain a 'time' dimension.")
    start_time_val = pd.Timestamp(ds.time.values[0])
    slice_start = start_time_val + pd.Timedelta(days=lead_start_day)
    slice_end = start_time_val + pd.Timedelta(days=lead_end_day - 1)
    ds_sel = ds.sel(time=slice(slice_start, slice_end))
    start64 = start_time_val.to_datetime64()
    lead_times = ds_sel["time"].values - start64
    ds_sel = ds_sel.assign_coords(lead_time=("time", lead_times))
    ds_sel = ds_sel.swap_dims({"time": "lead_time"})
    ds_sel = ds_sel.expand_dims(start_time=[start64])
    return ds_sel

def restructure_time_dim_lead_month(ds, lead_month=1, keep_lead_dims=True) -> Optional[xr.Dataset]:
    if "time" not in ds.dims:
        raise ValueError("Dataset must contain a 'time' dimension.")
    start_time_val = pd.Timestamp(ds.time.values[0])
    month_start = start_time_val.replace(day=1) + pd.DateOffset(months=lead_month - 1)
    month_end = month_start + pd.offsets.MonthEnd(0)
    ds_sel = ds.sel(time=slice(month_start, month_end))
    if ds_sel.sizes.get("time", 0) == 0:
        return None
    if not keep_lead_dims:
        return ds_sel
    start64 = start_time_val.to_datetime64()
    lead_times = ds_sel["time"].values - start64
    ds_sel = ds_sel.assign_coords(lead_time=("time", lead_times))
    ds_sel = ds_sel.swap_dims({"time": "lead_time"})
    ds_sel = ds_sel.expand_dims(start_time=[start64])
    return ds_sel

def restructure_time_dim_start_month(ds) -> xr.Dataset:
    return restructure_time_dim_lead_month(ds, lead_month=1)

def rename_variable_by_filename(ds, file_path):
    fname = os.path.basename(file_path)
    data_vars = list(ds.data_vars)
    if len(data_vars) == 0:
        raise ValueError(f"No data variables found in {fname}")
    if fname.startswith("tas_day"):
        return ds.rename({"tas": "temp"})
    if fname.startswith("rsds_day"):
        return ds.rename({"rsds": "irrad"})
    return ds

def drop_time_height_bounds(ds):
    ds = ds.drop_vars("time_bnds", errors="ignore")
    ds = ds.drop_vars("height", errors="ignore")
    return ds

def destructure_time_dim(ds):
    time = (ds["start_time"] + ds["lead_time"]).values.ravel()
    ds_with_time = (ds.stack(time=("start_time", "lead_time")).assign_coords(time=time))
    ds_with_time = ds_with_time.groupby("time").mean()
    return ds_with_time

def _subset_lat_lon(ds, lat_bounds, lon_bounds):
    if lat_bounds is not None and "lat" in ds.dims:
        lo, hi = min(lat_bounds), max(lat_bounds)
        if ds["lat"].values[0] > ds["lat"].values[-1]:
            ds = ds.sel(lat=slice(hi, lo))
        else:
            ds = ds.sel(lat=slice(lo, hi))
    if lon_bounds is not None and "lon" in ds.dims:
        lo, hi = min(lon_bounds), max(lon_bounds)
        ds = ds.sel(lon=slice(lo, hi))
    return ds

def process_one_file(args):
    (path, engine, lead_start_day, lead_end_day, use_start_month_only, lead_months,
     lat_bounds, lon_bounds) = args
    member_id = extract_member_id_from_path(path)
    ds = xr.open_dataset(path, engine=engine)
    ds = rename_variable_by_filename(ds, path)
    ds = drop_time_height_bounds(ds)
    ds = _subset_lat_lon(ds, lat_bounds, lon_bounds)
    results = []
    if use_start_month_only:
        start_time = pd.Timestamp(ds.time.values[0])
        for m in range(1, lead_months + 1):
            ds_m = restructure_time_dim_lead_month(ds, lead_month=m, keep_lead_dims=False)
            if ds_m is None:
                continue
            ds_m = ds_m.astype("float32", keep_attrs=True)
            ds_m = ds_m.expand_dims(ensemble=[member_id]).load()
            results.append(((start_time, member_id, m), ds_m))
    else:
        ds_e = restructure_time_dim_era5(ds, lead_start_day=lead_start_day, lead_end_day=lead_end_day)
        ds_e = ds_e.astype("float32", keep_attrs=True)
        ds_e = ds_e.expand_dims(ensemble=[member_id]).load()
        start_time = pd.Timestamp(ds_e.start_time.values[0])
        results.append(((start_time, member_id, 0), ds_e))
    ds.close()
    return results

def ensemble_mean(ds_all):
    ds_all = ds_all.sel(ensemble=slice(1, 30))
    return ds_all.mean(dim="ensemble")

def add_ensemble_mean_member(ds_all):
    members = ds_all.sel(ensemble=slice(1, 30))
    mean = members.mean(dim="ensemble").expand_dims(ensemble=[0])
    out = xr.concat([mean, members], dim="ensemble")
    return out.sortby("ensemble")

def build_forecast_dataset_parallel(file_paths, engine="netcdf4", workers=None, lead_start_day=0,
                                    lead_end_day=30, use_start_month_only=6, keep_members=True,
                                    lat_bounds=(46.0, 56.0), lon_bounds=(4.5, 16.5)):
    """Build the merged forecast dataset.

    use_start_month_only:
        False       -> legacy ERA5-style behaviour (lead_start_day..lead_end_day,
                       ensemble dimension kept, start_time/lead_time dims kept).
        True or 1   -> only the first month of each file (old thesis behaviour).
        int 2..6    -> extract lead months 1..N from every file; variables are
                       renamed to irrad_01..irrad_0N / temp_01..temp_0N.

    keep_members=True (default):
        every variable gets an ensemble dimension with coordinates 0..30 where
        ensemble=0 is the MEAN over members 1-30 and 1..30 are the raw members.
        Final dims: (ensemble, time, lat, lon).
    keep_members=False:
        ensemble mean only, ensemble dimension dropped -> (time, lat, lon).

    lat_bounds / lon_bounds:
        spatial subset applied inside every worker BEFORE loading into memory
        (default: Germany + margin).
    """
    if isinstance(use_start_month_only, bool):
        lead_months = 1 if use_start_month_only else 0
    else:
        lead_months = int(use_start_month_only)
        use_start_month_only = True
    if use_start_month_only and not 1 <= lead_months <= 6:
        raise ValueError("use_start_month_only must be False, True, or an int from 1 to 6.")
    args = [(path, engine, lead_start_day, lead_end_day, use_start_month_only, lead_months,
             lat_bounds, lon_bounds) for path in file_paths]
    if workers is None:
        workers = int(os.environ.get("SLURM_CPUS_PER_TASK", 1))
    grouped = defaultdict(list)  
    with mp.Pool(processes=workers, maxtasksperchild=8) as pool:
        for entries in pool.imap_unordered(process_one_file, args, chunksize=1):
            for key, ds in entries:
                grouped[key].append(ds)
    by_lead = defaultdict(list)
    for key in list(grouped.keys()):
        (start_time, member, m), ds_list = key, grouped.pop(key)
        merged = xr.merge(ds_list, compat="override")
        del ds_list
        by_lead[m].append(merged)
    gc.collect()
    lead_datasets = []
    for m in sorted(by_lead.keys()):
        if m == 0:
            ds_m = xr.combine_by_coords(by_lead[m], combine_attrs="override")
            ds_m = ds_m.sortby("start_time").sortby("ensemble")
            return ds_m
        ds_m = xr.combine_by_coords(by_lead.pop(m), combine_attrs="override")
        gc.collect()
        ds_m = ds_m.sortby("time").sortby("ensemble")
        if keep_members:
            ds_m = add_ensemble_mean_member(ds_m)   # ensemble = 0..30, 0 = mean
        else:
            ds_m = ensemble_mean(ds_m)              # members removed here
        suffix = f"_{m:02d}"
        ds_m = ds_m.rename({v: f"{v}{suffix}" for v in ds_m.data_vars})
        lead_datasets.append(ds_m)
        print(f"[BUILD] lead month {m:02d}: "
              f"{pd.Timestamp(ds_m.time.values.min()).date()} .. {pd.Timestamp(ds_m.time.values.max()).date()}, "
              f"{ds_m.sizes['time']} days")
    ds_all = xr.merge(lead_datasets, join="outer")
    ds_all = ds_all.sortby("time")
    return ds_all

def sid_bounds_from_stammdata(stammdata: pd.DataFrame, sid, pad_deg: float = 1.0,
                              sid_col_idx: int = 9, lat_col_idx: int = 7, lon_col_idx: int = 8):
    match = stammdata[stammdata.iloc[:, sid_col_idx] == sid]
    if match.empty:
        raise ValueError(f"SID {sid} not found in stammdata.")
    row = match.iloc[0]
    lat = float(row.iloc[lat_col_idx])
    lon = float(row.iloc[lon_col_idx])
    if pd.isna(lat) or pd.isna(lon):
        raise ValueError(f"SID {sid}: lat/lon is NaN in stammdata.")
    return (lat - pad_deg, lat + pad_deg), (lon - pad_deg, lon + pad_deg), lat, lon

def add_power_to_grid_dataset(ds: xr.Dataset, stammdata: pd.DataFrame, power_folder: str,
                              one_loc=False, sid=None, var_name="irrad_01"):
    sid_col_idx: int = 9
    lat_col_idx: int = 7
    lon_col_idx: int = 8
    ds = ds.sortby("time").copy()
    records = []
    if one_loc:
        sids = [sid]
    else:
        sids = stammdata.iloc[:, sid_col_idx].dropna().unique()
    if sids is None:
        raise ValueError("Sid is empty for power")
    for sid in sids:
        row = stammdata[stammdata.iloc[:, sid_col_idx] == sid].iloc[0]
        lat = float(row.iloc[lat_col_idx])
        lon = float(row.iloc[lon_col_idx])
        if pd.isna(lat) or pd.isna(lon):
            continue
        power_path = Path(power_folder) / f"daily_power_data_{sid}.csv"
        if not power_path.exists():
            print(f"[SKIP] SID {sid}: missing power file")
            continue
        df = pd.read_csv(power_path, parse_dates=["time"])
        df = df[["time", "normalized_power", "power"]].dropna(subset=["normalized_power", "power"]).copy()
        if df.empty:
            continue
        df["time"] = pd.to_datetime(df["time"]).dt.tz_localize(None)
        nearest_lat = ds["lat"].sel(lat=lat, method="nearest").item()
        nearest_lon = ds["lon"].sel(lon=lon, method="nearest").item()
        df["lat"] = nearest_lat
        df["lon"] = nearest_lon
        df["sid"] = sid
        records.append(df)
    if not records:
        raise ValueError("No valid power data found.")
    df_power_all = pd.concat(records, ignore_index=True)
    df_power_all["time"] = pd.to_datetime(df_power_all["time"]).dt.normalize()
    ds = ds.assign_coords(time=pd.to_datetime(ds["time"].values).normalize())
    ds_times = pd.to_datetime(ds["time"].values)
    df_power_all = df_power_all[df_power_all["time"].isin(ds_times)]
    if df_power_all.empty:
        raise ValueError("Power data exists, but no times match ds['time'].")
    if "ensemble" in ds[var_name].dims:
        template = ds[var_name].isel(ensemble=0, drop=True)
    else:
        template = ds[var_name]
    normalized_power_grid = xr.full_like(template, np.nan)
    normalized_power_grid.name = "normalized_power"
    power_grid = xr.full_like(template, np.nan)
    power_grid.name = "power"
    for _, row in df_power_all.iterrows():
        loc = dict(time=row["time"], lat=row["lat"], lon=row["lon"])
        normalized_power_grid.loc[loc] = row["normalized_power"]
        power_grid.loc[loc] = row["power"]
    ds["normalized_power"] = normalized_power_grid
    ds["power"] = power_grid
    return ds

def calculate_solar_parameters(lat, lon, time, ghi):
    location = Location(latitude=lat, longitude=lon)
    solar_position = location.get_solarposition(time)
    solar_position["dni_extra"] = pvlib.irradiance.get_extra_radiation(time)
    erbs_model = pvlib.irradiance.erbs(ghi=ghi, zenith=solar_position['apparent_zenith'], datetime_or_doy=time)
    solar_position['dhi'] = erbs_model['dhi']
    solar_position['dni'] = erbs_model['dni']
    return solar_position

def compute_module_irrad_temp(system, solar_pos, ghi, temperature):
    poa_irradiance = pvlib.irradiance.get_total_irradiance(surface_tilt=system['tilt'], surface_azimuth=system['azimuth'], dni=solar_pos['dni'], ghi=ghi,
        dhi=solar_pos['dhi'], dni_extra=solar_pos["dni_extra"], solar_zenith=solar_pos['apparent_zenith'], solar_azimuth=solar_pos['azimuth'], model='haydavies')
    cell_temperature = pvlib.temperature.pvsyst_cell(poa_global=poa_irradiance["poa_global"], temp_air=temperature, wind_speed=1.0)
    return poa_irradiance, cell_temperature

def make_3month_rolling_monthly(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["time"] = pd.to_datetime(df["time"])
    df = df.sort_values("time")
    result = []
    for sid, g in df.groupby("sid", sort=False):
        g = g.sort_values("time").copy()
        monthly = (g.set_index("time")[["power", "normalized_power", "temp", "irrad"]].resample("MS").mean())
        monthly["sid"] = sid
        monthly["power"] = monthly["power"].rolling(window=3, min_periods=3).mean()
        monthly["normalized_power"] = monthly["normalized_power"].rolling(window=3, min_periods=3).mean()
        monthly["temp"] = monthly["temp"].rolling(window=3, min_periods=3).mean()
        monthly["irrad"] = monthly["irrad"].rolling(window=3, min_periods=3).mean()
        monthly = monthly.dropna(subset=["power", "normalized_power", "temp", "irrad"]).reset_index()
        month_labels = np.array(["NDJ", "DJF", "JFM", "FMA", "MAM", "AMJ", "MJJ", "JJA", "JAS", "ASO", "SON", "OND"])
        monthly["season_3m"] = monthly["time"].dt.month.map(lambda m: month_labels[m - 1])
        monthly["window_start"] = monthly["time"] - pd.DateOffset(months=2)
        monthly["window_end"] = monthly["time"]
        monthly["season_3m_years"] = np.where(
            monthly["window_start"].dt.year == monthly["window_end"].dt.year,
            monthly["window_end"].dt.year.astype(str),
            monthly["window_start"].dt.year.astype(str) + "-" + monthly["window_end"].dt.year.astype(str))
        monthly["season_3m_label"] = (monthly["season_3m"] + " " + monthly["season_3m_years"])
        result.append(monthly)
    if not result:
        raise ValueError("df is empty")
    out = pd.concat(result, ignore_index=True)
    return out

@dataclass
class FeatureConfig:
    process_all_sids: bool = False
    sid: str = 1098
    sid_col_idx: int = 9
    azimuth_col_idx: int = 4
    tilt_col_idx: int = 5
    shade_col_idx: int = 6
    lat_col_idx: int = 7
    lon_col_idx: int = 8
    rolling_3month = False
    daily: bool = True
    hourly: bool = False
    monthly: bool = False
    lead_month: Optional[int] = 1      
    ensemble: int = 0                  
    time: bool = True
    square: bool = False
    POA_CellTemp: bool = True
    azimuth_tilt_shade: bool = True
    diff: bool = True
    quantile: bool = False

def build_feature_df_from_grid_ds(ds: xr.Dataset, stammdata: pd.DataFrame, config: FeatureConfig,) -> pd.DataFrame:
    ds = ds.sortby("time")
    if getattr(config, "lead_month", None):
        suffix = f"_{int(config.lead_month):02d}"
        temp_var = f"temp{suffix}"
        irrad_var = f"irrad{suffix}"
    else:
        temp_var = "temp"
        irrad_var = "irrad"
    required_vars = [temp_var, irrad_var, "normalized_power"]
    missing = [v for v in required_vars if v not in ds.data_vars]
    if missing:
        raise ValueError(f"Missing variables in ds: {missing}")
    if config.process_all_sids:
        sids = (stammdata.iloc[:, config.sid_col_idx].dropna().unique().tolist())
    else:
        if config.sid is None:
            raise ValueError("If process_all_sids=False, provide config.sid.")
        sids = [config.sid]
    all_rows = []
    for current_sid in sids:
        match = stammdata[stammdata.iloc[:, config.sid_col_idx] == current_sid]
        if match.empty:
            print(f"[SKIP] SID {current_sid}: not found in stammdata")
            continue
        row = match.iloc[0]
        latitude = float(row.iloc[config.lat_col_idx])
        longitude = float(row.iloc[config.lon_col_idx])
        if pd.isna(latitude) or pd.isna(longitude):
            print(f"[SKIP] SID {current_sid}: lat/lon is NaN")
            continue
        nearest_lat = ds["lat"].sel(lat=latitude, method="nearest").item()
        nearest_lon = ds["lon"].sel(lon=longitude, method="nearest").item()
        temp_da = ds[temp_var].sel(lat=nearest_lat, lon=nearest_lon)
        irrad_da = ds[irrad_var].sel(lat=nearest_lat, lon=nearest_lon)
        if "ensemble" in temp_da.dims:
            temp_da = temp_da.sel(ensemble=getattr(config, "ensemble", 0))
        if "ensemble" in irrad_da.dims:
            irrad_da = irrad_da.sel(ensemble=getattr(config, "ensemble", 0))
        normalized_power_da = ds["normalized_power"].sel(lat=nearest_lat, lon=nearest_lon)
        power_da = ds["power"].sel(lat=nearest_lat, lon=nearest_lon)
        df_sid = pd.DataFrame({"time": pd.to_datetime(ds["time"].values), "sid": current_sid, "Latitude": latitude, "Longitude": longitude, "grid_lat": nearest_lat,
            "grid_lon": nearest_lon, "temp": temp_da.values, "irrad": irrad_da.values, "normalized_power": normalized_power_da.values, "power": power_da.values})
        all_rows.append(df_sid)
    if not all_rows:
        raise ValueError("No valid SID data found.")
    df = pd.concat(all_rows, ignore_index=True)
    df = df.dropna(subset=["temp", "irrad", "normalized_power"]).reset_index(drop=True)
    df["temp"] = df["temp"] - 273.15
    if config.rolling_3month:
        df = make_3month_rolling_monthly(df)
    temp_mean = df["temp"].mean()
    temp_std = df["temp"].std()
    df["temp_scaled"] = (df["temp"] - temp_mean) / temp_std
    df["irrad_scaled"] = df["irrad"] / df["irrad"].max()
    master_df = df
    if config.time:
        if config.hourly:
            master_df['hour'] = master_df['time'].dt.hour
            master_df['sin_hour'] = np.sin(2*np.pi*master_df['hour']/24)
            master_df['cos_hour'] = np.cos(2*np.pi*master_df['hour']/24)
        if config.daily:
            master_df['day_of_year'] = master_df['time'].dt.dayofyear
            master_df['sin_day'] = np.sin(2*np.pi*master_df['day_of_year']/365)
            master_df['cos_day'] = np.cos(2*np.pi*master_df['day_of_year']/365)
    if config.square:
        master_df["temp_square"] = master_df["temp"] ** 2
        master_df["irrad_square"] = master_df["irrad"] ** 2
        tempsqr_mean = master_df["temp_square"].mean()
        tempsqr_std = master_df["temp_square"].std()
        master_df["tempsqr_scaled"] = (master_df["temp_square"] - tempsqr_mean) / tempsqr_std
        master_df["irradsqr_scaled"] = master_df["irrad_square"] / (1002.0 ** 2)

    if config.azimuth_tilt_shade:
        sid_col = stammdata.columns[9]
        azimuth_col = stammdata.columns[4]
        tilt_col = stammdata.columns[5]
        shade_col = stammdata.columns[6]
        stamm_subset = stammdata[[sid_col, azimuth_col, tilt_col, shade_col]]
        stamm_subset.columns = ["sid", "azimuth", "tilt", "shade"]
        master_df = master_df.merge(stamm_subset, on="sid", how="left")
        master_df["tilt"] = master_df["tilt"].fillna(45)  # default tilt if missing
        azimuth_map = {"N": 0, "NE": 45, "E": 90, "SE": 135, "S": 180, "SW": 225, "W": 270, "NW": 315}
        shade_map = {"No": 0, "Low": 0.25, "Medium": 0.5, "High": 0.75,}
        master_df["azimuth_deg"] = master_df["azimuth"].map(azimuth_map)
        master_df["azimuth_rad"] = np.deg2rad(master_df["azimuth_deg"])
        master_df["sin_azimuth"] = np.sin(master_df["azimuth_rad"])
        master_df["cos_azimuth"] = np.cos(master_df["azimuth_rad"])
        master_df["tilt_rad"] = np.deg2rad(master_df["tilt"])
        master_df["sin_tilt"] = np.sin(master_df["tilt_rad"])
        master_df["cos_tilt"] = np.cos(master_df["tilt_rad"])
        master_df["shade_numeric"] = master_df["shade"].map(shade_map)

    if config.azimuth_tilt_shade:
        if config.POA_CellTemp:
            master_df["poa_global"] = np.nan
            master_df["cell_temperature"] = np.nan
            for sid, g in master_df.groupby("sid", sort=False):
                time_idx = pd.DatetimeIndex(g["time"])
                if time_idx.tz is None:
                    time_idx = time_idx.tz_localize("UTC")
                else:
                    time_idx = time_idx.tz_convert("UTC")
                lat = g["Latitude"].iloc[0]
                lon = g["Longitude"].iloc[0]
                tilt = g["tilt"].iloc[0]
                panel_az = g["azimuth_deg"].iloc[0]
                if pd.isna(lat) or pd.isna(lon) or pd.isna(tilt) or pd.isna(panel_az):
                    continue
                ghi_arr = g["irrad"].to_numpy(dtype=float)
                temp_arr = g["temp"].to_numpy(dtype=float)
                location = Location(latitude=lat, longitude=lon, tz="UTC",)
                solar_noon = location.get_sun_rise_set_transit(time_idx)["transit"]
                solar_noon = pd.DatetimeIndex(solar_noon)
                solar_pos = calculate_solar_parameters(lat=lat, lon=lon, time=solar_noon, ghi=ghi_arr,)
                system = {"tilt": float(tilt), "azimuth": float(panel_az)}
                poa, tcell = compute_module_irrad_temp(system=system, solar_pos=solar_pos, ghi=ghi_arr, temperature=temp_arr)
                master_df.loc[g.index, "poa_global"] = poa["poa_global"].to_numpy()
                master_df.loc[g.index, "cell_temperature"] = tcell.to_numpy()
                cell_temperature_mean = master_df["cell_temperature"].mean()
                cell_temperature_std = master_df["cell_temperature"].std()
                master_df["cell_temperature_scaled"] = (master_df["cell_temperature"] - cell_temperature_mean) / cell_temperature_std
                master_df["poa_global_scaled"] = master_df["poa_global"] / master_df["poa_global"].max()
    else:
        raise ValueError("POA_CellTemp must be True if azimuth_tilt_shade is True")

    if config.diff:
        for i in range(1, 6):
            master_df[f"irrad_diff_lag{i}"] = (master_df.groupby("sid")["irrad"].diff(i))
            master_df[f"irrad_diff_lead{i}"] = (master_df.groupby("sid")["irrad"].diff(-i))
        diff_cols = [col for col in master_df.columns if "irrad_diff_" in col]
        master_df[diff_cols] = master_df[diff_cols].fillna(0)
        max_diff = master_df[diff_cols].abs().max().max()
        master_df[[col + "_scaled" for col in diff_cols]] = master_df[diff_cols] / max_diff

    if config.quantile:
        gamma = -0.004
        temp_factor = 1 + gamma * (master_df["cell_temperature"] - 25.0)
        master_df["ratio"] = master_df["power"] / (master_df["poa_global"] * temp_factor + 1e-6)
        nonzero_ratio = master_df.loc[master_df["ratio"] != 0, "ratio"]
        low_limit = nonzero_ratio.quantile(0.1)
        high_limit = nonzero_ratio.quantile(0.9)
        master_df = master_df[(master_df["ratio"] == 0) | ((master_df["ratio"] >= low_limit) & (master_df["ratio"] <= high_limit))].reset_index(drop=True)
    return master_df

class LinearRegressionPipeline:
    def __init__(self, features, target="normalized_power", time_col="time", split_date="2023-01-01", base_output_dir=r"C:\Users\ajayaraman\Desktop\THESIS\Models", freq="daily", title_note="", eval_start=EVAL_START, eval_end=EVAL_END):
        self.features = features
        self.target = target
        self.time_col = time_col
        self.split_date = split_date
        self.empty_split = False
        timestamp = datetime.now().strftime("%m%d%H%M")
        folder_name = f"LR_{freq}_{timestamp}"
        self.output_dir = Path(base_output_dir) / folder_name
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.LR_predict = None
        self.model = LinearRegression()
        self.metrics = {}
        self.train_df = None
        self.test_df = None
        self.freq = freq
        self.title_note = title_note
        self.eval_start = eval_start
        self.eval_end = eval_end

    def _evaluation_arrays(self):
        """Return only the fixed reporting window; keep full test predictions elsewhere."""
        y_pred_all = np.asarray(self.predict(), dtype=float)
        times = pd.to_datetime(self.test_df[self.time_col])
        mask = _date_window_mask(times, self.eval_start, self.eval_end)
        if not mask.any():
            raise ValueError(
                f"No LR evaluation rows in {self.eval_start}..{self.eval_end}."
            )
        return (
            times.to_numpy()[mask],
            self.y_test.to_numpy(dtype=float)[mask],
            y_pred_all[mask],
        )

    def load_data(self, data: pd.DataFrame):
        self.df = data.copy()
        self.df[self.time_col] = pd.to_datetime(self.df[self.time_col])
        print("Dataset loaded.")
        print(self.df.shape)

    def split_data(self):
        self.empty_split = False
        split_date = pd.to_datetime(self.split_date)
        self.train_df = self.df[self.df[self.time_col] < split_date].copy()
        self.test_df = self.df[self.df[self.time_col] >= split_date].copy()
        if self.train_df.empty:
            print("Skipping model: training dataset is empty.")
            self.empty_split = True
            return
        if self.test_df.empty:
            print("Skipping model: test dataset is empty.")
            self.empty_split = True
            return
        self.X_train = self.train_df[self.features]
        self.y_train = self.train_df[self.target]
        self.X_test = self.test_df[self.features]
        self.y_test = self.test_df[self.target]

    def train(self):
        self.model.fit(self.X_train, self.y_train)

    def predict(self, X=None):
        if X is None:
            X = self.X_test
        if X is None or len(X) == 0:
            print("Skipping prediction: empty X_test")
            return np.array([])
        return self.model.predict(X)

    def evaluate(self):
        _, y_true, y_pred = self._evaluation_arrays()
        rmse = np.sqrt(mean_squared_error(y_true, y_pred))
        mae = mean_absolute_error(y_true, y_pred)
        mse = mean_squared_error(y_true, y_pred)
        r2 = r2_score(y_true, y_pred)
        bias = np.mean(y_true - y_pred)
        self.metrics = {"R2": r2, "RMSE": rmse, "MSE": mse, "MAE": mae,
                        "Bias": bias, "N_days": int(len(y_true))}
        with open(self.output_dir / "metrics.json", "w") as f:
            json.dump(self.metrics, f, indent=4)
        return self.metrics

    def save_model(self, filename="linear_model.pkl"):
        model_path = self.output_dir / f"{self.freq}_{filename}"
        joblib.dump({"model": self.model, "features": self.features, "target": self.target, "split_date": self.split_date}, model_path)
        return model_path

    def save_predictions(self):
        y_pred = self.predict()
        self.LR_predict = self.test_df[[self.time_col]].copy()
        self.LR_predict["actual"] = self.y_test.values
        self.LR_predict["predicted"] = y_pred
        self.LR_predict["residual"] = self.LR_predict["actual"] - self.LR_predict["predicted"]
        path = self.output_dir / "test_predictions.csv"
        self.LR_predict.to_csv(path, index=False)
        return self.LR_predict

    def plot_actual_vs_predicted(self):
        _, y_true, y_pred = self._evaluation_arrays()
        plt.figure(figsize=(6, 6))
        plt.scatter(y_true, y_pred, alpha=0.5)
        plt.plot([y_true.min(), y_true.max()], [y_true.min(), y_true.max()], "r--")
        plt.xlabel("Actual")
        plt.ylabel("Predicted")
        plt.title("Actual vs Predicted")
        plt.grid()
        plt.savefig(self.output_dir / "actual_vs_predicted.png", dpi=300)
        plt.close()

    def plot_residuals(self):
        _, y_true, y_pred = self._evaluation_arrays()
        residuals = y_true - y_pred
        plt.figure(figsize=(6, 4))
        plt.scatter(y_pred, residuals, alpha=0.5)
        plt.axhline(y=0, color="r", linestyle="--")
        plt.xlabel("Predicted Values")
        plt.ylabel("Residuals")
        plt.title("Residuals Plot")
        plt.grid()
        plt.savefig(self.output_dir / "residuals.png", dpi=300)
        plt.close()

    def plot_residual_histogram(self):
        _, y_true, y_pred = self._evaluation_arrays()
        residuals = y_true - y_pred
        plt.figure(figsize=(6, 4))
        plt.hist(residuals, bins=40)
        plt.xlabel("Residual")
        plt.ylabel("Frequency")
        plt.title("Residual Distribution")
        plt.grid()
        plt.savefig(self.output_dir / "residual_histogram.png", dpi=300)
        plt.close()

    def plot_time_series_predictions(self) -> None:
        if self.test_df is None or not self.metrics:
            print("Run split_data()/evaluate() before plotting the time series.")
            return
        ts_values, y_true, preds = self._evaluation_arrays()
        rmse = self.metrics["RMSE"]
        mae = self.metrics["MAE"]
        mean_bias = self.metrics["Bias"]
        note = f", {self.title_note}" if getattr(self, "title_note", "") else ""
        summary_text = (
            f"<b>Actual − Predicted_LR</b><br>"
            f"RMSE: {rmse:.4f}<br>"
            f"MAE: {mae:.4f}<br>"
            f"Mean bias: {mean_bias:+.4f}")
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=ts_values, y=preds, name="Predicted_LR", mode="lines", line=dict(color="#9467BD", width=2.2)))
        fig.add_trace(go.Scatter(x=ts_values, y=y_true, name="Actual", mode="lines", line=dict(color="#D62728", width=2.4)))
        fig.update_layout(
            title=f"Actual vs Predicted_LR (Daily{note})",
            height=520, hovermode="x unified", plot_bgcolor="#EEF3FA", paper_bgcolor="white",
            margin=dict(t=80, r=220, b=60, l=70),
            legend=dict(orientation="h", x=0.0, y=1.0, xanchor="left", yanchor="bottom",
                        bgcolor="rgba(0,0,0,0)", borderwidth=0, font=dict(size=12), traceorder="normal"),
            xaxis=dict(title="Time", type="date", showgrid=True, gridcolor="white"),
            yaxis=dict(title="Power (normalized)", showgrid=True, gridcolor="white"),
            annotations=[dict(text=summary_text, xref="paper", yref="paper", x=1.02, y=1.0,
                              xanchor="left", yanchor="top", showarrow=False, align="left",
                              bgcolor="rgba(255,255,255,0.95)", bordercolor="#9467BD", borderwidth=1,
                              font=dict(size=11))])
        fig.write_image(str(self.output_dir / "time_series_predictions.pdf"), format="pdf")
        fig.write_html(str(self.output_dir / "time_series_predictions.html"), include_plotlyjs="cdn")

    def coefficients(self):
        coef_df = pd.DataFrame({"feature": self.features, "coefficient": self.model.coef_})
        coef_df["abs_coefficient"] = coef_df["coefficient"].abs()
        coef_df = coef_df.sort_values("abs_coefficient", ascending=False)
        coef_df.to_csv(self.output_dir / "linear_coefficients.csv", index=False)
        return coef_df

    def run(self, df):
        self.load_data(df)
        self.split_data()
        if getattr(self, "empty_split", False):
            return
        self.train()
        self.evaluate()
        self.save_predictions()
        self.coefficients()
        self.plot_actual_vs_predicted()
        self.plot_residuals()
        self.plot_residual_histogram()
        self.plot_time_series_predictions()

@dataclass
class PVLightGBMConfig:
    target_col: str = "normalized_power"
    timestamp_col: Optional[str] = "time"
    rolling_3month: str = "time"
    base_features: List[str] = field(default_factory=lambda: ["poa_global_scaled", "cell_temperature_scaled", "temp_scaled", "irrad_scaled", "sin_day", "cos_day",
    "irrad_diff_lag1_scaled", "irrad_diff_lag2_scaled", "irrad_diff_lag3_scaled", "irrad_diff_lead1_scaled", "irrad_diff_lead2_scaled", "irrad_diff_lead3_scaled",])
    train_ratio: float = 0.70
    valid_ratio: float = 0.15
    test_ratio: float = 0.15
    split_mode: str = "date"
    train_end_date: Optional[str] = "2019-12-31"
    valid_end_date: Optional[str] = "2022-12-31"
    # None keeps the complete post-validation prediction span, including 2024 tails.
    test_end_date: Optional[str] = None
    eval_start_date: str = EVAL_START
    eval_end_date: str = EVAL_END
    train_end_year: Optional[int] = 2016
    valid_end_year: Optional[int] = 2017
    test_end_year: Optional[int] = 2018
    create_missing_indicators: bool = True
    correlation_method: str = "pearson"
    importance_threshold: str = 0
    model_params: Dict = field(default_factory=lambda: {"objective": "regression", "n_estimators": 3000, "learning_rate": 0.03, "num_leaves": 2, "max_depth": -1,
                          "colsample_bytree": 1, "reg_alpha": 0, "min_child_samples": 170,  "reg_lambda": 1.0, "importance_type": "gain", "random_state": 42, "n_jobs": 1, "verbosity": -1})
    early_stopping_rounds: int = 100
    eval_metric: str = "l2"
    use_randomized_search: bool = False
    random_search_iter: int = 25
    cv_splits: int = 3
    random_search_params: Dict = field(default_factory=lambda: {
        "n_estimators": [100, 500, 1000, 1500, 2000],
        "learning_rate": [0.01, 0.02, 0.03, 0.05, 0.07],
        "num_leaves": [15, 31, 50, 63, 80, 100],
        "subsample": [0.7, 0.8, 0.9, 1.0],
        "colsample_bytree": [0.7, 0.8, 0.9, 1.0],
        "reg_alpha": [0.0, 0.01, 0.1, 0.5, 1.0],
        "reg_lambda": [0.0, 0.1, 1.0, 2.0, 5.0]
    })
    clip_predictions: bool = True
    prediction_min: float = 0
    prediction_max: float = 1.1
    title_note: str = ""
    freq = "daily"
    base_output_dir: str = "/mnt/users/Projekte/grib_data/LongCast/PV_Forecasting_Data/04_Data/09_LightGBM"


class PVLightGBMPipeline:
    def __init__(self, config: PVLightGBMConfig):
        self.config = config
        self.df = None
        self.feature_cols = None
        self.selected_features = None
        timestamp = datetime.now().strftime("%m%d%H%M")
        folder_name = f"lgb_{self.config.freq}_{timestamp}"
        self.output_dir = Path(self.config.base_output_dir) / folder_name
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.X_train = None
        self.X_valid = None
        self.X_test = None
        self.y_train = None
        self.y_valid = None
        self.y_test = None
        self.empty_split = False
        self.lgm_predict = None
        self.best_model = None
        self.correlation_df = None
        self.feature_importance_df = None
        self.metrics = {}
        self.evals_result = {}

    def load_data(self, data: pd.DataFrame):
        self.df = data.copy()
        self.df[self.config.timestamp_col] = pd.to_datetime(self.df[self.config.timestamp_col])

    def inspect_data(self) -> None:
        if self.df is None:
            raise ValueError("Data not loaded.")
        print("\n========== DATA INSPECTION ==========")
        print("Shape:", self.df.shape)
        print("\nDtypes:")
        print(self.df.dtypes)
        print("\nMissing values:")
        print(self.df.isnull().sum())

    def validate_columns(self) -> None:
        required = [self.config.target_col] + self.config.base_features
        missing = [c for c in required if c not in self.df.columns]
        if missing:
            raise ValueError(f"Missing required columns: {missing}")

    def sort_by_time(self) -> None:
        ts = self.config.timestamp_col
        if ts is not None and ts in self.df.columns:
            self.df[ts] = pd.to_datetime(self.df[ts])
            self.df = self.df.sort_values(ts).reset_index(drop=True)

    def build_feature_list(self) -> None:
        features = []
        for col in self.config.base_features:
            if col in self.df.columns and col != self.config.target_col:
                features.append(col)
        ts = self.config.timestamp_col
        if ts in features:
            features.remove(ts)
        self.feature_cols = features

    def feature_correlation(self) -> pd.DataFrame:
        corr_list = []
        y = self.df[self.config.target_col]
        for col in self.feature_cols:
            try:
                x = self.df[col]
                corr = x.corr(y, method=self.config.correlation_method)
                corr_list.append([col, corr])
            except Exception:
                corr_list.append([col, np.nan])
        corr_df = pd.DataFrame(corr_list, columns=["feature", "correlation"])
        corr_df["abs_correlation"] = corr_df["correlation"].abs()
        corr_df = corr_df.sort_values("abs_correlation", ascending=False).reset_index(drop=True)
        corr_df["rank"] = np.arange(1, len(corr_df) + 1)
        self.correlation_df = corr_df
        corr_path = os.path.join(self.output_dir, "feature_correlation.csv")
        corr_df.to_csv(corr_path, index=False)
        return corr_df

    def split_data(self) -> None:
        X = self.df[self.feature_cols].copy()
        y = self.df[self.config.target_col].copy()
        ts = self.config.timestamp_col
        self.train_idx = None
        self.valid_idx = None
        self.test_idx = None
        if self.config.split_mode == "date":
            if ts is None or ts not in self.df.columns:
                raise ValueError("Date-based split requires a valid timestamp column.")
            required_dates = ["train_end_date", "valid_end_date"]
            for attr in required_dates:
                if not hasattr(self.config, attr) or getattr(self.config, attr) is None:
                    raise ValueError(f"For split_mode='date', config.{attr} must be set.")
            ts_series = pd.to_datetime(self.df[ts])
            train_end = pd.to_datetime(self.config.train_end_date) + pd.Timedelta(days=1) - pd.Timedelta(seconds=1)
            valid_end = pd.to_datetime(self.config.valid_end_date) + pd.Timedelta(days=1) - pd.Timedelta(seconds=1)
            test_end = None
            if hasattr(self.config, "test_end_date") and self.config.test_end_date is not None:
                test_end = pd.to_datetime(self.config.test_end_date) + pd.Timedelta(days=1) - pd.Timedelta(seconds=1)
            train_mask = ts_series <= train_end
            valid_mask = (ts_series > train_end) & (ts_series <= valid_end)
            if test_end is not None:
                test_mask = (ts_series > valid_end) & (ts_series <= test_end)
            else:
                test_mask = ts_series > valid_end
        elif self.config.split_mode == "year":
            if ts is None or ts not in self.df.columns:
                raise ValueError("Year-based split requires a valid timestamp column.")
            if self.config.train_end_year is None or self.config.valid_end_year is None:
                raise ValueError("For split_mode='year', train_end_year and valid_end_year must be set.")
            years = self.df[ts].dt.year
            train_mask = years <= self.config.train_end_year
            valid_mask = ((years > self.config.train_end_year) & (years <= self.config.valid_end_year))
            if self.config.test_end_year is not None:
                test_mask = ((years > self.config.valid_end_year) & (years <= self.config.test_end_year))
            else:
                test_mask = years > self.config.valid_end_year
        elif self.config.split_mode == "ratio":
            n = len(self.df)
            train_end = int(n * self.config.train_ratio)
            valid_end = int(n * (self.config.train_ratio + self.config.valid_ratio))
            train_mask = self.df.index < train_end
            valid_mask = (self.df.index >= train_end) & (self.df.index < valid_end)
            test_mask = self.df.index >= valid_end
        else:
            raise ValueError("Invalid split_mode. Use one of: 'date', 'year', or 'ratio'.")
        self.train_idx = self.df.index[train_mask]
        self.valid_idx = self.df.index[valid_mask]
        self.test_idx = self.df.index[test_mask]
        self.X_train = X.loc[train_mask].copy()
        self.y_train = y.loc[train_mask].copy()
        self.X_valid = X.loc[valid_mask].copy()
        self.y_valid = y.loc[valid_mask].copy()
        self.X_test = X.loc[test_mask].copy()
        self.y_test = y.loc[test_mask].copy()
        if len(self.X_train) == 0 or len(self.X_valid) == 0 or len(self.X_test) == 0:
            print("Skipping model: empty split " f"(train={len(self.X_train)}, " f"valid={len(self.X_valid)}, " f"test={len(self.X_test)})")
            self.empty_split = True
            return
        self.empty_split = False

    def hyperparameter_tuning(self) -> Dict:
        if not self.config.use_randomized_search:
            self.best_model = lgb.LGBMRegressor(**self.config.model_params)
            return self.config.model_params
        estimator = lgb.LGBMRegressor(objective="regression", random_state=self.config.model_params.get("random_state", 42), n_jobs=1, verbosity=-1)
        tscv = TimeSeriesSplit(n_splits=self.config.cv_splits)
        random_search = RandomizedSearchCV(estimator=estimator, param_distributions=self.config.random_search_params, n_iter=self.config.random_search_iter,
            scoring="neg_mean_squared_error", cv=tscv, verbose=1, random_state=42, n_jobs=1)
        random_search.fit(self.X_train, self.y_train)
        best_params = random_search.best_params_
        best_path = os.path.join(self.output_dir, "best_params.json")
        with open(best_path, "w") as f:
            json.dump(best_params, f, indent=2)
        merged_params = self.config.model_params.copy()
        merged_params.update(best_params)
        self.best_model = lgb.LGBMRegressor(**merged_params)
        return merged_params

    def fit_model_for_ranking(self) -> None:
        self.best_model.fit(self.X_train, self.y_train, eval_set=[(self.X_valid, self.y_valid)], eval_metric=self.config.eval_metric,
            callbacks=[lgb.early_stopping(self.config.early_stopping_rounds), lgb.log_evaluation(period=0)])

    def feature_ranking(self, importance_type: str = "gain") -> pd.DataFrame:
        booster = self.best_model.booster_
        importance_dict = booster.feature_importance(importance_type=importance_type)
        feat_names = booster.feature_name()
        imp_df = pd.DataFrame({"feature": feat_names, "importance": importance_dict}).sort_values("importance", ascending=False).reset_index(drop=True)
        imp_df["rank"] = np.arange(1, len(imp_df) + 1)
        self.feature_importance_df = imp_df
        print(imp_df.head(20))
        imp_path = os.path.join(self.output_dir, f"feature_importance_{importance_type}.csv")
        imp_df.to_csv(imp_path, index=False)
        return imp_df

    def feature_selection(self) -> List[str]:
        selector = SelectFromModel(estimator=self.best_model, threshold=self.config.importance_threshold, prefit=True)
        support_mask = selector.get_support()
        selected = self.X_train.columns[support_mask].tolist()
        if len(selected) == 0:
            print("No features selected by threshold. Using all features.")
            selected = self.feature_cols.copy()
        self.selected_features = selected
        self.X_train = self.X_train[self.selected_features].copy()
        self.X_valid = self.X_valid[self.selected_features].copy()
        self.X_test = self.X_test[self.selected_features].copy()
        sel_path = os.path.join(self.output_dir, "selected_features.json")
        with open(sel_path, "w") as f:
            json.dump(self.selected_features, f, indent=2)
        return self.selected_features

    def train_final_model(self) -> None:
        self.evals_result = {}
        self.best_model.fit(self.X_train, self.y_train, eval_set=[(self.X_valid, self.y_valid)], eval_metric=self.config.eval_metric,
            callbacks=[lgb.early_stopping(self.config.early_stopping_rounds), lgb.log_evaluation(period=0), lgb.record_evaluation(self.evals_result)])

    def predict(self, X: pd.DataFrame, model_path: str = None) -> np.ndarray:
        if X is None or len(X) == 0:
            print("Skipping prediction: empty input X")
            return np.array([])
        if model_path is not None:
            loaded = joblib.load(model_path)
            if isinstance(loaded, dict):
                model = loaded["model"]
                saved_features = loaded.get("selected_features") or loaded.get("feature_cols")
                if saved_features is not None:
                    missing = [c for c in saved_features if c not in X.columns]
                    if missing:
                        raise ValueError(f"Missing columns for prediction: {missing}")
                    X = X[saved_features].copy()
            else:
                model = loaded
        else:
            if self.best_model is None:
                raise ValueError("No model found. Train model or provide model_path.")
            model = self.best_model
        best_iter = getattr(model, "best_iteration_", None)
        preds = model.predict(X, num_iteration=best_iter)
        if self.config.clip_predictions:
            preds = np.clip(preds, self.config.prediction_min, self.config.prediction_max)
        return preds

    def _evaluation_arrays(self, model_path: str = None):
        """Predict and return only the fixed reporting window."""
        ts = self.config.timestamp_col
        times = pd.to_datetime(self.df.loc[self.test_idx, ts])
        mask = _date_window_mask(
            times, self.config.eval_start_date, self.config.eval_end_date
        )
        if not mask.any():
            raise ValueError(
                f"No LightGBM evaluation rows in "
                f"{self.config.eval_start_date}..{self.config.eval_end_date}."
            )
        eval_idx = self.test_idx[mask]
        X_eval = self.X_test.loc[eval_idx]
        y_eval = self.y_test.loc[eval_idx].to_numpy(dtype=float)
        pred_eval = np.asarray(
            self.predict(X_eval, model_path=model_path), dtype=float
        )
        return times.to_numpy()[mask], y_eval, pred_eval

    @staticmethod
    def compute_metrics(y_true, y_pred) -> Dict[str, float]:
        mae = mean_absolute_error(y_true, y_pred)
        mse = mean_squared_error(y_true, y_pred)
        rmse = np.sqrt(mse)
        r2 = r2_score(y_true, y_pred)
        bias = np.mean(y_true - y_pred)
        return {"MAE": mae, "MSE": mse, "RMSE": rmse, "R2": r2, "Bias": bias}

    def evaluate(self, model_path: str = None) -> Dict[str, Dict[str, float]]:
        if model_path is None:
            train_pred = self.predict(self.X_train)
            valid_pred = self.predict(self.X_valid)
            self.metrics["train"] = self.compute_metrics(self.y_train.values, train_pred)
            self.metrics["valid"] = self.compute_metrics(self.y_valid.values, valid_pred)

        _, y_test_eval, test_pred_eval = self._evaluation_arrays(model_path=model_path)
        self.metrics["test"] = self.compute_metrics(y_test_eval, test_pred_eval)
        self.metrics["test"]["N_days"] = int(len(y_test_eval))
        for split_name, vals in self.metrics.items():
            print(f"\n{split_name.upper()} METRICS")
            for k, v in vals.items():
                print(f"{k}: {v:.6f}")
        metrics_path = os.path.join(self.output_dir, "metrics.json")
        with open(metrics_path, "w") as f:
            json.dump(self.metrics, f, indent=2)
        return self.metrics

    def save_predictions(self, model_path: str = None) -> pd.DataFrame:
        preds = self.predict(self.X_test, model_path=model_path)
        self.lgm_predict = self.X_test.copy()
        self.lgm_predict["actual"] = self.y_test.values
        self.lgm_predict["predicted"] = preds
        self.lgm_predict["residual"] = self.lgm_predict["actual"] - self.lgm_predict["predicted"]
        ts = self.config.rolling_3month
        if ts is not None and ts in self.df.columns:
            self.lgm_predict[ts] = self.df.loc[self.test_idx, ts].values
        pred_path = os.path.join(self.output_dir, "test_predictions.csv")
        self.lgm_predict.to_csv(pred_path, index=False)
        print("Predictions saved to:", pred_path)
        return self.lgm_predict

    def _save_plotly_html(self, fig, file_name: str) -> None:
        html_path = os.path.join(self.output_dir, file_name)
        fig.write_html(html_path, include_plotlyjs="cdn")

    def plot_feature_importance(self, top_n: int = 20) -> None:
        if self.feature_importance_df is None:
            raise ValueError("Run feature_ranking() first.")
        plot_df_2_1 = self.feature_importance_df.head(top_n).iloc[::-1]
        fig = px.bar(plot_df_2_1, x="importance", y="feature", orientation="h", title=f"Top {top_n} Feature Importances")
        fig.update_layout(xaxis_title="Importance", yaxis_title="Feature", template="plotly_white")
        self._save_plotly_html(fig, file_name=f"feature_importance_top_{top_n}.html")
        fig.write_image(os.path.join(self.output_dir, f"feature_importance_top_{top_n}.pdf"), format="pdf")

    def plot_actual_vs_predicted(self, model_path: str = None) -> None:
        _, y_true, preds = self._evaluation_arrays(model_path=model_path)
        fig = px.scatter(x=y_true, y=preds, labels={"x": "Actual PV Power", "y": "Predicted PV Power"}, title="Actual vs Predicted")
        fig.update_layout(template="plotly_white")
        self._save_plotly_html(fig, file_name="actual_vs_predicted.html")
        fig.write_image(os.path.join(self.output_dir, "actual_vs_predicted.pdf"), format="pdf")

    def plot_time_series_predictions(self, model_path: str = None) -> None:
        ts = self.config.timestamp_col
        if ts is None or ts not in self.df.columns:
            print("No timestamp available for time series plot.")
            return
        ts_values, y_true, preds = self._evaluation_arrays(model_path=model_path)
        m = self.metrics.get("test", {})
        rmse = m.get("RMSE", float("nan"))
        mae = m.get("MAE", float("nan"))
        mean_bias = m.get("Bias", float("nan"))
        note = f", {self.config.title_note}" if getattr(self.config, "title_note", "") else ""
        summary_text = (
            f"<b>Actual − Predicted_lgbm</b><br>"
            f"RMSE: {rmse:.4f}<br>"
            f"MAE: {mae:.4f}<br>"
            f"Mean bias: {mean_bias:+.4f}"
        )
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=ts_values, y=preds, name="Predicted_lgbm", mode="lines", line=dict(color="#2CA02C", width=2.2)))
        fig.add_trace(go.Scatter(x=ts_values, y=y_true, name="Actual", mode="lines", line=dict(color="#D62728", width=2.4)))
        fig.update_layout(
            title=f"Actual vs Predicted_lgbm (Daily{note})",
            height=520, hovermode="x unified", plot_bgcolor="#EEF3FA", paper_bgcolor="white",
            margin=dict(t=80, r=220, b=60, l=70),
            legend=dict(orientation="h", x=0.0, y=1.0, xanchor="left", yanchor="bottom",
                        bgcolor="rgba(0,0,0,0)", borderwidth=0, font=dict(size=12), traceorder="normal"),
            xaxis=dict(title="Time", type="date", showgrid=True, gridcolor="white"),
            yaxis=dict(title="Power (normalized)", showgrid=True, gridcolor="white"),
            annotations=[dict(text=summary_text, xref="paper", yref="paper", x=1.02, y=1.0,
                              xanchor="left", yanchor="top", showarrow=False, align="left",
                              bgcolor="rgba(255,255,255,0.95)", bordercolor="#228B22", borderwidth=1,
                              font=dict(size=11))])
        fig.write_image(os.path.join(self.output_dir, "time_series_predictions.pdf"), format="pdf")
        self._save_plotly_html(fig, file_name="time_series_predictions.html")

    def plot_loss_curve(self) -> None:
        if not self.evals_result:
            print("No evaluation results found. Run train_final_model() first.")
            return
        metric = list(self.evals_result.get("valid_0", {}).keys())
        if not metric:
            print("No metric data in evals_result.")
            return
        metric = metric[0]  # e.g. "l2"
        val_scores = self.evals_result["valid_0"][metric]
        rounds = list(range(1, len(val_scores) + 1))
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=rounds, y=val_scores, mode="lines", name="Validation", line=dict(color="#D62728", width=2)))
        best_iter = getattr(self.best_model, "best_iteration_", None)
        if best_iter:
            fig.add_vline(x=best_iter, line_dash="dash", line_color="gray",
                          annotation_text=f"Best: {best_iter}", annotation_position="top right")
        fig.update_layout(title=f"Loss Curve ({metric.upper()}) — Early Stopping at round {best_iter}",
                          xaxis_title="Boosting Round", yaxis_title=metric.upper(),
                          template="plotly_white", height=450)
        self._save_plotly_html(fig, "loss_curve.html")
        fig.write_image(os.path.join(self.output_dir, "loss_curve.pdf"), format="pdf")

    def plot_residual_histogram(self, model_path: str = None) -> None:
        _, y_true, preds = self._evaluation_arrays(model_path=model_path)
        residuals = y_true - preds
        fig = px.histogram(x=residuals, nbins=40, title="Residual Distribution", labels={"x": "Residual", "y": "Frequency"})
        fig.update_layout(template="plotly_white")
        self._save_plotly_html(fig, file_name="residual_histogram.html")

    def save_model(self, file_name: str = "lightgbm_pv_model.pkl") -> None:
        model_path = os.path.join(self.output_dir, file_name)
        joblib.dump({"model": self.best_model, "selected_features": self.selected_features, "feature_cols": self.feature_cols, "config": self.config}, model_path)
        return model_path

    def run(self, data: pd.DataFrame) -> None:
        self.load_data(data)
        self.validate_columns()
        self.sort_by_time()
        self.build_feature_list()
        self.feature_correlation()
        self.split_data()
        if getattr(self, "empty_split", False):
            return
        self.hyperparameter_tuning()
        self.fit_model_for_ranking()
        self.feature_ranking(importance_type="gain")
        self.feature_selection()
        self.train_final_model()
        self.plot_loss_curve()
        self.evaluate()
        self.save_predictions()
        self.plot_feature_importance(top_n=20)
        self.plot_actual_vs_predicted()
        self.plot_time_series_predictions()
        self.plot_residual_histogram()

# =====================================================================
#  SARIMAX
#  ---------------------------------------------------------------
#  CHANGE (vs. earlier version): the day-of-year climatology fill has been
#  REMOVED. The DWD GCFS initializations are missing roughly 2021-01 .. 2022-08,
#  and the old code patched that hole with climatological exogenous features so
#  the daily series stayed calendar-contiguous. Those rows were synthetic, i.e.
#  SARIMAX was partly fitted on invented predictors and the "forecast" for that
#  window was really a climatology replay.
#
#  New behaviour: the whole gap window (default 2021-01-01 .. 2022-12-31) is
#  DELETED from the SARIMAX sample. Training therefore runs
#      2011-01-01 ... 2020-12-31   |   [gap removed]   |   test 2023-01-01 ...
#  SARIMAX is fitted on plain numpy arrays (no DatetimeIndex), so the two
#  segments are positionally adjacent: the model sees one continuous series with
#  a single splice point, and the AR/MA/seasonal recursions carry straight over
#  from Dec-2020 into Jan-2023.
# =====================================================================

# ---- global switches for the SARIMAX gap handling (read by process_one_sid) ----
SARIMAX_DROP_GAP = True            # False -> keep every available row (no removal, no fill)
SARIMAX_GAP_START = "2021-01-01"   # first removed day
SARIMAX_GAP_END = "2022-12-31"     # last removed day -> train ends 2020-12-31, test starts 2023-01-01
SARIMAX_ALIGN_WEEKDAY = False      # True -> trim <=6 days to keep the weekly (s=7) phase


@dataclass
class PVSarimaxConfig:
    target_col: str = "normalized_power"
    timestamp_col: str = "time"
    feature_cols: List[str] = field(default_factory=lambda: ["poa_global_scaled", "cell_temperature_scaled", "temp_scaled", "irrad_scaled", "sin_day", "cos_day",
    "irrad_diff_lag1_scaled", "irrad_diff_lag2_scaled", "irrad_diff_lag3_scaled", "irrad_diff_lead1_scaled", "irrad_diff_lead2_scaled", "irrad_diff_lead3_scaled",])
    split_date: str = "2023-01-01"
    eval_start_date: str = EVAL_START
    eval_end_date: str = EVAL_END
    order: Tuple[int, int, int] = (2, 1, 2)
    seasonal_order: Tuple[int, int, int, int] = (1, 1, 1, 7)
    enforce_stationarity: bool = True
    enforce_invertibility: bool = True
    clip_predictions: bool = True
    prediction_min: float = 0.0
    prediction_max: float = 1.1
    freq: str = "daily"
    title_note: str = ""
    base_output_dir: str = "/mnt/users/Projekte/grib_data/LongCast/PV_Forecasting_Data/04_Data/10_SARIMAX"
    # ---------------- gap handling (replaces the climatology fill) ----------------
    drop_gap_years: bool = True          # delete the data-gap window instead of filling it
    gap_start: str = "2021-01-01"        # first day removed  (climatology fill started here)
    gap_end: str = "2022-12-31"          # last day removed   -> training jumps Dec-2020 -> Jan-2023
    align_weekday_at_splice: bool = False  # True: trim <=6 days so the weekly (s=7) cycle stays aligned
    lead_month: int = 1                  # bookkeeping only (recorded in gap_info / training_window.json)


class PVSarimaxPipeline:
    def __init__(self, config: PVSarimaxConfig):
        self.config = config
        self.df = None
        self.train_df = None
        self.test_df = None
        self.X_train = None
        self.y_train = None
        self.X_test = None
        self.y_test = None
        self.empty_split = False
        self.fit_result = None
        self.sarimax_predict = None
        self.metrics = {}
        self.gap_info = {}
        self.continuity = {}
        timestamp = datetime.now().strftime("%m%d%H%M")
        folder_name = f"sarimax_{self.config.freq}_{timestamp}"
        self.output_dir = Path(self.config.base_output_dir) / folder_name
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def load_data(self, data: pd.DataFrame):
        self.df = data.copy()
        self.df[self.config.timestamp_col] = pd.to_datetime(self.df[self.config.timestamp_col])
        self.df = self.df.sort_values(self.config.timestamp_col).reset_index(drop=True)
        print("SARIMAX dataset loaded.", self.df.shape)

    def _drop_gap_period(self):
        """Delete the data-gap window instead of filling it with climatology.

        Everything between `gap_start` and `gap_end` is removed from the SARIMAX
        sample (clipped so the test period is never touched). What is left is a
        two-segment series - pre-gap and post-gap - which SARIMAX sees as one
        continuous array because it is fitted on numpy arrays, not on a
        DatetimeIndex. No synthetic rows enter the likelihood.
        """
        ts = self.config.timestamp_col
        df = self.df.copy()
        df[ts] = pd.to_datetime(df[ts]).dt.normalize()
        df = (df.sort_values(ts)
                .drop_duplicates(subset=ts, keep="first")
                .reset_index(drop=True))
        split_date = pd.to_datetime(self.config.split_date)
        n_before = len(df)
        self.gap_info = {"dropped": False, "n_rows_removed": 0,
                         "gap_start": None, "gap_end": None,
                         "weekday_offset_at_splice": None, "n_weekday_trim": 0}
        if not self.config.drop_gap_years:
            self.df = df
            print("[SARIMAX] gap removal disabled (drop_gap_years=False).")
            self._report_time_continuity(self.df, label="no gap removal")
            return
        # Fixed calendar window, identical for every lead month: all six models then share
        # exactly the same training span, so RMSE differences across leads are attributable
        # to lead time alone and not to a different training sample.
        gstart = pd.to_datetime(self.config.gap_start)
        gend = pd.to_datetime(self.config.gap_end)
        gend = min(gend, split_date - pd.Timedelta(days=1))   # never delete test rows
        if gend < gstart:
            print(f"[SARIMAX] gap window empty after clipping at split_date "
                  f"({self.config.split_date}); nothing removed.")
            self.df = df
            self._report_time_continuity(self.df, label="empty gap window")
            return
        mask = (df[ts] >= gstart) & (df[ts] <= gend)
        n_in_window = int(mask.sum())
        df = df.loc[~mask].reset_index(drop=True)
        n_weekday_trim = 0
        weekday_offset = None
        before = df.loc[df[ts] < gstart, ts]
        after = df.loc[df[ts] > gend, ts]
        if not before.empty and not after.empty:
            last_before = before.iloc[-1]
            first_after = after.iloc[0]
            s = int(self.config.seasonal_order[3]) if len(self.config.seasonal_order) == 4 else 7
            s = s if s and s > 1 else 7
            weekday_offset = int((last_before.dayofweek + 1 - first_after.dayofweek) % s)
            if self.config.align_weekday_at_splice and weekday_offset > 0:
                cut = last_before - pd.Timedelta(days=weekday_offset - 1)
                trim_mask = (df[ts] >= cut) & (df[ts] < gstart)
                n_weekday_trim = int(trim_mask.sum())
                df = df.loc[~trim_mask].reset_index(drop=True)
                before = df.loc[df[ts] < gstart, ts]
                last_before = before.iloc[-1] if not before.empty else last_before
                print(f"[SARIMAX] weekday alignment: trimmed {n_weekday_trim} day(s); "
                      f"pre-gap segment now ends {last_before.date()}")
            elif weekday_offset > 0:
                print(f"[SARIMAX] note: weekly (s={s}) phase offset of {weekday_offset} day(s) "
                      f"across the splice; set align_weekday_at_splice=True to remove it.")
        self.df = df
        self.gap_info = {"dropped": True, "lead_month": int(self.config.lead_month),
                         "n_rows_removed": n_in_window + n_weekday_trim,
                         "gap_start": str(gstart.date()), "gap_end": str(gend.date()),
                         "weekday_offset_at_splice": weekday_offset,
                         "n_weekday_trim": n_weekday_trim,
                         "last_day_before_gap": (str(before.iloc[-1].date()) if not before.empty else None),
                         "first_day_after_gap": (str(after.iloc[0].date()) if not after.empty else None)}
        print(f"[SARIMAX] gap removed: {gstart.date()} .. {gend.date()} "
              f"({n_in_window} rows found in window) | rows {n_before} -> {len(df)}")
        print(f"[SARIMAX] series splices {self.gap_info['last_day_before_gap']} -> "
              f"{self.gap_info['first_day_after_gap']} (no climatology fill)")
        self._report_time_continuity(self.df, label="after gap removal")

    def _report_time_continuity(self, df, label="", max_show=5):
        """Diagnostics on the training segment: span, row count and calendar breaks."""
        ts = self.config.timestamp_col
        split_date = pd.to_datetime(self.config.split_date)
        t = pd.to_datetime(df.loc[df[ts] < split_date, ts]).sort_values().reset_index(drop=True)
        if t.empty:
            print(f"[SARIMAX] continuity ({label}): no training rows.")
            self.continuity = {}
            return self.continuity
        gaps = t.diff().dt.days
        break_pos = np.where(gaps.values > 1)[0]
        breaks = [{"from": str(t.iloc[i - 1].date()), "to": str(t.iloc[i].date()),
                   "missing_days": int(gaps.iloc[i] - 1)} for i in break_pos]
        breaks = sorted(breaks, key=lambda b: -b["missing_days"])
        self.continuity = {"label": label, "n_train_rows": int(len(t)),
                           "train_start": str(t.iloc[0].date()), "train_end": str(t.iloc[-1].date()),
                           "n_calendar_breaks": int(len(breaks)), "largest_breaks": breaks[:max_show],
                           "gap_info": self.gap_info}
        print(f"[SARIMAX] training window: {self.continuity['train_start']} .. "
              f"{self.continuity['train_end']} | {self.continuity['n_train_rows']} rows | "
              f"{self.continuity['n_calendar_breaks']} calendar break(s)")
        for b in breaks[:max_show]:
            print(f"           break {b['from']} -> {b['to']} ({b['missing_days']} missing days)")
        with open(self.output_dir / "training_window.json", "w") as f:
            json.dump(self.continuity, f, indent=2)
        return self.continuity

    def split_data(self):
        self.empty_split = False
        ts = self.config.timestamp_col
        cols = list(self.config.feature_cols) + [self.config.target_col]
        df = self.df.dropna(subset=cols).copy()
        split_date = pd.to_datetime(self.config.split_date)
        self.train_df = df[df[ts] < split_date].copy()
        self.test_df = df[df[ts] >= split_date].copy()
        if self.train_df.empty:
            print("Skipping SARIMAX: training dataset is empty.")
            self.empty_split = True
            return
        if self.test_df.empty:
            print("Skipping SARIMAX: test dataset is empty.")
            self.empty_split = True
            return
        self.X_train = self.train_df[self.config.feature_cols]
        self.y_train = self.train_df[self.config.target_col]
        self.X_test = self.test_df[self.config.feature_cols]
        self.y_test = self.test_df[self.config.target_col]
        print(f"[SARIMAX] split: train {len(self.train_df)} rows "
              f"({self.train_df[ts].min().date()} .. {self.train_df[ts].max().date()}), "
              f"test {len(self.test_df)} rows "
              f"({self.test_df[ts].min().date()} .. {self.test_df[ts].max().date()})")

    def train(self):
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", ConvergenceWarning)
                # endog/exog are passed as arrays -> the pre-gap and post-gap segments are
                # treated as consecutive observations (single splice, no synthetic rows).
                model = SARIMAX(endog=self.y_train.to_numpy(dtype=float),
                                exog=self.X_train.to_numpy(dtype=float),
                                order=self.config.order,
                                seasonal_order=self.config.seasonal_order,
                                enforce_stationarity=self.config.enforce_stationarity,
                                enforce_invertibility=self.config.enforce_invertibility)
                self.fit_result = model.fit(disp=False)
        except Exception as exc:
            print(f"[SARIMAX] fit failed ({type(exc).__name__}: {exc}); predictions will be NaN.")
            self.fit_result = None

    def predict(self, X=None):
        if X is None:
            X = self.X_test
        if X is None or len(X) == 0:
            return np.array([])
        n = len(X)
        if self.fit_result is None:
            return np.full(n, np.nan)
        try:
            preds = np.asarray(self.fit_result.forecast(steps=n, exog=X.to_numpy(dtype=float)), dtype=float)
        except Exception as exc:
            print(f"[SARIMAX] forecast failed ({type(exc).__name__}: {exc}); predictions will be NaN.")
            return np.full(n, np.nan)
        if self.config.clip_predictions:
            finite = np.isfinite(preds)
            preds[finite] = np.clip(preds[finite], self.config.prediction_min, self.config.prediction_max)
        return preds

    def _evaluation_arrays(self):
        """Return the fixed reporting window while leaving full forecasts intact."""
        y_pred_all = np.asarray(self.predict(), dtype=float)
        y_true_all = self.y_test.to_numpy(dtype=float)
        times = pd.to_datetime(self.test_df[self.config.timestamp_col])
        date_mask = _date_window_mask(
            times, self.config.eval_start_date, self.config.eval_end_date
        )
        if not date_mask.any():
            raise ValueError(
                f"No SARIMAX evaluation rows in "
                f"{self.config.eval_start_date}..{self.config.eval_end_date}."
            )
        return (
            times.to_numpy()[date_mask],
            y_true_all[date_mask],
            y_pred_all[date_mask],
        )

    def evaluate(self):
        _, y_true, y_pred = self._evaluation_arrays()
        mask = np.isfinite(y_true) & np.isfinite(y_pred)
        if mask.sum() == 0:
            print("[SARIMAX] no finite predictions; metrics skipped.")
            self.metrics = {}
            return self.metrics
        o, p = y_true[mask], y_pred[mask]
        self.metrics = {"R2": float(r2_score(o, p)) if mask.sum() > 1 else np.nan,
                        "RMSE": float(np.sqrt(mean_squared_error(o, p))),
                        "MSE": float(mean_squared_error(o, p)),
                        "MAE": float(mean_absolute_error(o, p)),
                        "Bias": float(np.mean(o - p)),
                        "N_days": int(mask.sum())}
        with open(self.output_dir / "metrics.json", "w") as f:
            json.dump(self.metrics, f, indent=4)
        return self.metrics

    def save_predictions(self):
        y_pred = self.predict()
        self.sarimax_predict = self.test_df[[self.config.timestamp_col]].copy()
        self.sarimax_predict["actual"] = self.y_test.values
        self.sarimax_predict["predicted"] = y_pred
        self.sarimax_predict["residual"] = self.sarimax_predict["actual"] - self.sarimax_predict["predicted"]
        path = self.output_dir / "test_predictions.csv"
        self.sarimax_predict.to_csv(path, index=False)
        return self.sarimax_predict

    def save_model(self, filename="sarimax_model.pkl"):
        model_path = self.output_dir / f"{self.config.freq}_{filename}"
        joblib.dump({"order": self.config.order, "seasonal_order": self.config.seasonal_order,
                     "feature_cols": self.config.feature_cols, "target": self.config.target_col,
                     "split_date": self.config.split_date,
                     "gap_info": self.gap_info, "training_window": self.continuity,
                     "params": (self.fit_result.params.tolist() if self.fit_result is not None else None)},
                    model_path)
        return model_path

    def _training_window_subtitle(self):
        if not self.continuity:
            return ""
        base = (f"trained {self.continuity.get('train_start')} .. {self.continuity.get('train_end')} "
                f"({self.continuity.get('n_train_rows')} days)")
        if self.gap_info.get("dropped"):
            base += (f"; gap {self.gap_info['gap_start']} .. {self.gap_info['gap_end']} removed "
                     f"(no climatology fill)")
        return f"<br><sup>{base}</sup>"

    def plot_actual_vs_predicted(self):
        if not self.metrics:
            return
        _, y_true, y_pred = self._evaluation_arrays()
        mask = np.isfinite(y_true) & np.isfinite(y_pred)
        if mask.sum() == 0:
            return
        plt.figure(figsize=(6, 6))
        plt.scatter(y_true[mask], y_pred[mask], alpha=0.5)
        lims = [float(np.nanmin(y_true[mask])), float(np.nanmax(y_true[mask]))]
        plt.plot(lims, lims, "r--")
        plt.xlabel("Actual")
        plt.ylabel("Predicted")
        plt.title("SARIMAX Actual vs Predicted")
        plt.grid()
        plt.savefig(self.output_dir / "actual_vs_predicted.png", dpi=300)
        plt.close()

    def plot_residual_histogram(self):
        if not self.metrics:
            return
        _, y_true, y_pred = self._evaluation_arrays()
        residuals = y_true - y_pred
        residuals = residuals[np.isfinite(residuals)]
        if residuals.size == 0:
            return
        plt.figure(figsize=(6, 4))
        plt.hist(residuals, bins=40)
        plt.xlabel("Residual")
        plt.ylabel("Frequency")
        plt.title("SARIMAX Residual Distribution")
        plt.grid()
        plt.savefig(self.output_dir / "residual_histogram.png", dpi=300)
        plt.close()

    def plot_training_series(self, file_name="training_series_after_gap_removal.pdf"):
        """Target used for fitting, plotted against the real calendar (gap visible)
        and against the position index the model actually sees (continuous)."""
        if self.train_df is None or self.train_df.empty:
            return
        ts = self.config.timestamp_col
        t = pd.to_datetime(self.train_df[ts])
        y = self.train_df[self.config.target_col].to_numpy(dtype=float)
        fig = make_subplots(rows=2, cols=1, vertical_spacing=0.16,
                            subplot_titles=("Calendar time (gap visible)",
                                            "Model index (what SARIMAX sees)"))
        fig.add_trace(go.Scatter(x=t.values, y=y, mode="lines", name="Training target",
                                 line=dict(color="#FF7F0E", width=1.2)), row=1, col=1)
        fig.add_trace(go.Scatter(x=np.arange(len(y)), y=y, mode="lines", name="Training target (index)",
                                 line=dict(color="#1F77B4", width=1.2), showlegend=False), row=2, col=1)
        if self.gap_info.get("dropped") and self.gap_info.get("last_day_before_gap"):
            splice_idx = int((t < pd.to_datetime(self.gap_info["gap_start"])).sum())
            fig.add_vline(x=splice_idx, line_dash="dash", line_color="gray",
                          annotation_text="splice", annotation_position="top right", row=2, col=1)
        fig.update_layout(title=dict(text="SARIMAX training series after gap removal"
                                          + self._training_window_subtitle(), x=0.5, xanchor="center"),
                          height=680, plot_bgcolor="#EEF3FA", paper_bgcolor="white",
                          margin=dict(t=110, r=60, b=60, l=70), showlegend=False)
        fig.update_yaxes(title_text="Power (normalized)", gridcolor="white")
        fig.update_xaxes(gridcolor="white")
        fig.write_image(str(self.output_dir / file_name), format="pdf")
        fig.write_html(str(self.output_dir / file_name.replace(".pdf", ".html")), include_plotlyjs="cdn")

    def plot_time_series_predictions(self) -> None:
        """Daily test-period time series (plotly): predicted vs actual + metric box."""
        if self.test_df is None or not self.metrics:
            print("Run split_data()/evaluate() before plotting the SARIMAX time series.")
            return
        ts_values, y_true, preds = self._evaluation_arrays()
        rmse = self.metrics["RMSE"]
        mae = self.metrics["MAE"]
        mean_bias = self.metrics["Bias"]
        note = f", {self.config.title_note}" if getattr(self.config, "title_note", "") else ""
        summary_text = (
            f"<b>Actual − Predicted_SARIMAX</b><br>"
            f"RMSE: {rmse:.4f}<br>"
            f"MAE: {mae:.4f}<br>"
            f"Mean bias: {mean_bias:+.4f}"
        )
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=ts_values, y=preds, name="Predicted_SARIMAX", mode="lines", line=dict(color="#FF7F0E", width=2.2)))
        fig.add_trace(go.Scatter(x=ts_values, y=y_true, name="Actual", mode="lines", line=dict(color="#D62728", width=2.4)))
        fig.update_layout(
            title=f"Actual vs Predicted_SARIMAX (Daily{note})",
            height=560, hovermode="x unified", plot_bgcolor="#EEF3FA", paper_bgcolor="white",
            margin=dict(t=110, r=220, b=60, l=70),
            legend=dict(orientation="h", x=0.0, y=1.0, xanchor="left", yanchor="bottom",
                        bgcolor="rgba(0,0,0,0)", borderwidth=0, font=dict(size=12), traceorder="normal"),
            xaxis=dict(title="Time", type="date", showgrid=True, gridcolor="white"),
            yaxis=dict(title="Power (normalized)", showgrid=True, gridcolor="white"),
            annotations=[dict(text=summary_text, xref="paper", yref="paper", x=1.02, y=1.0,
                              xanchor="left", yanchor="top", showarrow=False, align="left",
                              bgcolor="rgba(255,255,255,0.95)", bordercolor="#FF7F0E", borderwidth=1,
                              font=dict(size=11))])
        fig.write_image(str(self.output_dir / "time_series_predictions.pdf"), format="pdf")
        fig.write_html(str(self.output_dir / "time_series_predictions.html"), include_plotlyjs="cdn")

    def run(self, df):
        self.load_data(df)
        self._drop_gap_period()          # <-- replaces _fill_missing_by_climatology()
        self.split_data()
        if getattr(self, "empty_split", False):
            return
        self.train()
        self.evaluate()
        self.save_predictions()
        self.plot_actual_vs_predicted()
        self.plot_residual_histogram()
        self.plot_training_series()
        self.plot_time_series_predictions()


def add_predicted_power(ds, df, power_col, new_var_name, lat_value, lon_value, time_col="time", template_var="temp_01"):
    df = df.copy()
    df[time_col] = pd.to_datetime(df[time_col])
    lat_value = ds["lat"].sel(lat=lat_value, method="nearest").item()
    lon_value = ds["lon"].sel(lon=lon_value, method="nearest").item()
    if new_var_name not in ds:
        template = ds[template_var]
        if "ensemble" in template.dims:
            # predictions are made from the ensemble mean -> no ensemble dim
            template = template.isel(ensemble=0, drop=True)
        ds[new_var_name] = xr.full_like(template, np.nan)
    ds[new_var_name].loc[dict(lat=lat_value, lon=lon_value, time=df[time_col].values)] = df[power_col].values
    return ds

def process_one_sid(args):
    sid, lead_dfs, features, power_folder = args   # lead_dfs: {lead_month m -> feature df of this SID}
    # power_folder is kept in the task tuple for interface compatibility; SARIMAX no longer
    # needs it (the climatology / CSV gap fill was removed).
    lead_dfs = {m: df.reset_index(drop=True) for m, df in sorted(lead_dfs.items()) if df is not None and not df.empty}
    if not lead_dfs:
        print(f"Skipping {sid}: no data after filtering")
        return None
    first_df = next(iter(lead_dfs.values()))
    lat = first_df["grid_lat"].iloc[0]
    lon = first_df["grid_lon"].iloc[0]
    out = {"sid": sid, "lat": lat, "lon": lon, "metrics": [], "predictions": {}}
    split_date = EVAL_START
    # ---------- one specialised model per lead month ----------
    for m, sid_df in lead_dfs.items():
        LR = LinearRegressionPipeline(features=features, target="normalized_power", time_col="time", split_date=split_date,
            base_output_dir=(f"/datastorage/users/Projekte/grib_data/LongCast/omnia_PV_Forecasting_Data/04_Data/08_Linear_Regression/lead_{m:02d}/sid_{sid}"),
            title_note=f"lead month {m:02d}")
        LR.run(sid_df)
        if LR.metrics:
            LR.save_model(filename=f"linear_model_lead{m:02d}.pkl")
            out["metrics"].append({"Model": "Linear Regression", "lead_month": m, "sid": sid,
                "RMSE": LR.metrics["RMSE"], "MSE": LR.metrics["MSE"], "MAE": LR.metrics["MAE"],
                "R2": LR.metrics["R2"], "Bias": LR.metrics["Bias"], "N_days": LR.metrics["N_days"]})
            out["predictions"][(m, f"lr_predict_{m:02d}")] = LR.LR_predict.copy()
        else:
            print(f"[SKIP] LR failed or empty split: lead_month={m}, sid={sid}")
        config = PVLightGBMConfig(
            base_output_dir=(
                f"/datastorage/users/Projekte/grib_data/LongCast/omnia_PV_Forecasting_Data/04_Data/09_LightGBM/lead_{m:02d}/sid_{sid}"),
            title_note=f"lead month {m:02d}")
        LGM = PVLightGBMPipeline(config)
        LGM.run(sid_df)
        if "test" in LGM.metrics:
            LGM.save_model(file_name=f"lightgbm_pv_model_lead{m:02d}.pkl")
            out["metrics"].append({"Model": "LightGBM", "lead_month": m, "sid": sid,
                "RMSE": LGM.metrics["test"]["RMSE"], "MSE": LGM.metrics["test"]["MSE"],
                "MAE": LGM.metrics["test"]["MAE"], "R2": LGM.metrics["test"]["R2"], "Bias": LGM.metrics["test"]["Bias"], "N_days": LGM.metrics["test"]["N_days"]})
            out["predictions"][(m, f"lgbm_predict_{m:02d}")] = LGM.lgm_predict.copy()
        else:
            print(f"[SKIP] LightGBM failed or empty split: lead_month={m}, sid={sid}")
        sar_cfg = PVSarimaxConfig(
            feature_cols=features, split_date=split_date,
            base_output_dir=(
                f"/datastorage/users/Projekte/grib_data/LongCast/omnia_PV_Forecasting_Data/04_Data/10_SARIMAX/lead_{m:02d}/sid_{sid}"),
            title_note=f"lead month {m:02d}",
            lead_month=m,
            drop_gap_years=SARIMAX_DROP_GAP,
            gap_start=SARIMAX_GAP_START,
            gap_end=SARIMAX_GAP_END,
            align_weekday_at_splice=SARIMAX_ALIGN_WEEKDAY)
        SAR = PVSarimaxPipeline(sar_cfg)
        SAR.run(sid_df)
        if SAR.sarimax_predict is not None:
            out["predictions"][(m, f"sarimax_predict_{m:02d}")] = SAR.sarimax_predict.copy()
        if SAR.metrics:
            SAR.save_model(filename=f"sarimax_model_lead{m:02d}.pkl")
            out["metrics"].append({"Model": "SARIMAX", "lead_month": m, "sid": sid,
                "RMSE": SAR.metrics["RMSE"], "MSE": SAR.metrics["MSE"], "MAE": SAR.metrics["MAE"],
                "R2": SAR.metrics["R2"], "Bias": SAR.metrics["Bias"], "N_days": SAR.metrics["N_days"]})
        else:
            print(f"[SKIP] SARIMAX failed or empty split: lead_month={m}, sid={sid}")
    return out

def make_season_labels(window: int) -> List[Tuple[int, str]]:
    initials = "JFMAMJJASOND"
    labels = []
    for s in range(1, 13):
        labels.append((s, "".join(initials[(s - 1 + k) % 12] for k in range(window))))
    return labels

def _to_lead_day(da: xr.DataArray, season_start: pd.Timestamp, lead_days: np.ndarray) -> xr.DataArray:
    days = (pd.DatetimeIndex(da["time"].values).normalize() - season_start.normalize()).days
    da = da.assign_coords(lead_day=("time", np.asarray(days)))
    da = da.swap_dims({"time": "lead_day"}).rename({"time": "valid_time"})
    da = da.reindex(lead_day=lead_days)
    return da

def create_seasonal_lead_ds(ds: xr.Dataset, base_vars=("irrad", "temp", "lr_predict", "lgbm_predict"),
                            year: int = 2023, window: int = 3, first_lead: int = 4,
                            use_season_dim: bool = True,
                            truth_var: str = "normalized_power") -> xr.Dataset:
    """Build the seasonal evaluation dataset for `year`.

    window     : consecutive months per season (1..6). window=3 -> JFM, FMA, ..., OND.
    first_lead : forecast lead month used for the FIRST month of every season.
                 Month j of the season (j=0..window-1) is taken from lead month
                 `first_lead + j`, i.e. `{var}_{first_lead+j:02d}`.
                 first_lead=1 -> near-range window (leads 1..window).
                 first_lead=4, window=3 -> JFM from leads 4/5/6, i.e. one
                 initialization 3 months before season start (Oct init -> JFM).
    """
    if not 1 <= window <= 6:
        raise ValueError("window must be between 1 and 6")
    last_lead = first_lead + window - 1
    if first_lead < 1 or last_lead > 6:
        raise ValueError(f"leads {first_lead}..{last_lead} out of range 1..6 "
                         f"(first_lead={first_lead}, window={window}).")
    season_defs = make_season_labels(window)
    for v in base_vars:
        for lead in range(first_lead, last_lead + 1):
            if f"{v}_{lead:02d}" not in ds.data_vars:
                raise KeyError(f"Variable {v}_{lead:02d} not found in ds. Build ds_all with "
                               f"use_start_month_only >= {last_lead} and generate predictions "
                               f"up to lead {last_lead} first.")
    max_days = max(int(((pd.Timestamp(year, s, 1) + pd.DateOffset(months=window)) - pd.Timestamp(year, s, 1)).days)
                   for s, _ in season_defs)
    lead_days = np.arange(max_days)
    season_names = [label for _, label in season_defs]

    def season_pieces(varname_fmt, s):
        pieces = []
        for j in range(window):
            lead = first_lead + j
            mstart = pd.Timestamp(year, s, 1) + pd.DateOffset(months=j)
            mend = mstart + pd.offsets.MonthEnd(0)
            pieces.append(ds[varname_fmt.format(lead=lead)].sel(time=slice(mstart, mend)))
        return xr.concat(pieces, dim="time").sortby("time")

    if use_season_dim:
        out = xr.Dataset()
        for v in base_vars:
            per_season = []
            for s, label in season_defs:
                da = season_pieces(v + "_{lead:02d}", s)
                per_season.append(_to_lead_day(da, pd.Timestamp(year, s, 1), lead_days))
            out[f"seasonal_{v}"] = xr.concat(per_season, dim=pd.Index(season_names, name="season"))
        truth_season = []
        for s, label in season_defs:
            t0 = pd.Timestamp(year, s, 1)
            t1 = t0 + pd.DateOffset(months=window) - pd.Timedelta(days=1)
            da = ds[truth_var].sel(time=slice(t0, t1))
            truth_season.append(_to_lead_day(da, t0, lead_days))
        out[f"seasonal_{truth_var}"] = xr.concat(truth_season, dim=pd.Index(season_names, name="season"))
        out.attrs["description"] = (f"Seasonal ({window}-month) windows for {year}; each season is a single "
                                    f"initialization verified at leads {first_lead}..{last_lead} "
                                    f"(month j from lead {first_lead}+j).")
        return out
    else:
        out = xr.Dataset()
        for s, label in season_defs:
            for v in base_vars:
                out[f"{label}_{v}"] = season_pieces(v + "_{lead:02d}", s)
            t0 = pd.Timestamp(year, s, 1)
            t1 = t0 + pd.DateOffset(months=window) - pd.Timedelta(days=1)
            out[f"{label}_{truth_var}"] = ds[truth_var].sel(time=slice(t0, t1))
        return out

def compute_seasonal_metrics(ds_seasonal: xr.Dataset, lat: float, lon: float,
                             model_map: Dict[str, str] = None,
                             truth_var: str = "seasonal_normalized_power") -> pd.DataFrame:
    if model_map is None:
        model_map = {"Linear Regression": "seasonal_lr_predict", "LightGBM": "seasonal_lgbm_predict"}
    point = ds_seasonal.sel(lat=lat, lon=lon, method="nearest")
    rows = []
    for season in [str(s) for s in point["season"].values]:
        obs = point[truth_var].sel(season=season).values
        for model_name, var in model_map.items():
            pred = point[var].sel(season=season).values
            mask = np.isfinite(obs) & np.isfinite(pred)
            if mask.sum() == 0:
                continue
            o, p = obs[mask], pred[mask]
            rows.append({"season": season, "Model": model_name, "n_days": int(mask.sum()),
                "mean_obs": float(o.mean()), "mean_pred": float(p.mean()),
                "seasonal_mean_bias": float(o.mean() - p.mean()),
                "daily_RMSE": float(np.sqrt(mean_squared_error(o, p))),
                "daily_MAE": float(mean_absolute_error(o, p)),
                "daily_R2": float(r2_score(o, p)) if mask.sum() > 1 else np.nan})
    return pd.DataFrame(rows)

def plot_seasonal_mean_comparison(ds_seasonal: xr.Dataset, lat: float, lon: float, output_dir,
                                  model_map: Dict[str, str] = None,
                                  truth_var: str = "seasonal_normalized_power",
                                  file_name: str = "seasonal_mean_lr_lgbm_vs_observed.pdf",
                                  year: int = 2023) -> None:
    """Season-mean predictions (LR + LightGBM) vs observation, JFM..OND."""
    if model_map is None:
        model_map = {"Linear Regression": "seasonal_lr_predict", "LightGBM": "seasonal_lgbm_predict"}
    point = ds_seasonal.sel(lat=lat, lon=lon, method="nearest")
    seasons = [str(s) for s in point["season"].values]
    obs_means = point[truth_var].mean(dim="lead_day", skipna=True).values
    x = np.arange(len(seasons))
    n_series = len(model_map) + 1
    width = 0.8 / n_series
    fig, ax = plt.subplots(figsize=(14, 7))
    ax.bar(x - 0.4 + width / 2, obs_means, width, label="Observed", color="#444444")
    for j, (model_name, var) in enumerate(model_map.items(), start=1):
        means = point[var].mean(dim="lead_day", skipna=True).values
        ax.bar(x - 0.4 + width / 2 + j * width, means, width, label=model_name)
    ax.set_title(f"Season-Mean Normalized PV Power {year} — Forecast (lead 0–{int(point.sizes['lead_day'])} d) vs Observed",
                 fontsize=16, fontweight="bold")
    ax.set_xlabel(f"Season ({len(seasons)} consecutive {point.sizes['lead_day']//30}-month windows, single initialization each)", fontsize=12)
    ax.set_ylabel("Mean normalized power", fontsize=12)
    ax.set_xticks(x)
    ax.set_xticklabels(seasons, rotation=45, ha="right")
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    ax.legend(loc="upper right", ncol=3)
    fig.tight_layout()
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_dir / file_name, format="pdf", bbox_inches="tight", dpi=300)
    plt.close(fig)

def plot_seasonal_daily_timeseries(ds_seasonal: xr.Dataset, lat: float, lon: float, output_dir,
                                   model_map: Dict[str, str] = None,
                                   truth_var: str = "seasonal_normalized_power",
                                   file_name: str = "seasonal_daily_timeseries.pdf") -> None:
    """Daily forecast vs observation inside every seasonal window (lead 0-90 d)."""
    if model_map is None:
        model_map = {"Linear Regression": "seasonal_lr_predict", "LightGBM": "seasonal_lgbm_predict"}
    point = ds_seasonal.sel(lat=lat, lon=lon, method="nearest")
    seasons = [str(s) for s in point["season"].values]
    NCOLS = 3
    NROWS = int(np.ceil(len(seasons) / NCOLS))
    fig, axes = plt.subplots(NROWS, NCOLS, figsize=(4.2 * NCOLS, 3.2 * NROWS), sharey=True)
    axes = np.atleast_2d(axes)
    for idx, season in enumerate(seasons):
        ax = axes[idx // NCOLS, idx % NCOLS]
        sub = point.sel(season=season)
        lead = sub["lead_day"].values
        ax.plot(lead, sub[truth_var].values, color="black", lw=1.2, label="Observed")
        for model_name, var in model_map.items():
            ax.plot(lead, sub[var].values, lw=1.0, alpha=0.9, label=model_name)
        ax.set_title(season, fontsize=11, fontweight="bold")
        ax.grid(linestyle="--", alpha=0.4)
        if idx % NCOLS == 0:
            ax.set_ylabel("Norm. power")
        ax.set_xlabel("Lead time [days]")
    for j in range(len(seasons), NROWS * NCOLS):
        axes[j // NCOLS, j % NCOLS].axis("off")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, fontsize=11, bbox_to_anchor=(0.5, 0.965))
    fig.suptitle("Seasonal forecast windows (single initialization, lead 0–90 d)", y=0.995, fontsize=15, fontweight="bold")
    fig.tight_layout(rect=[0.02, 0.02, 0.98, 0.91])
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_dir / file_name, format="pdf", bbox_inches="tight", dpi=300)
    plt.close(fig)

def plot_lead_month_skill(results_df: pd.DataFrame, output_dir, file_name: str = "skill_vs_lead_month.pdf") -> None:
    df = results_df.copy()
    agg = (df.groupby(["Model", "lead_month"])[["RMSE", "MAE", "Bias"]].mean().reset_index())
    fig, ax = plt.subplots(figsize=(9, 6))
    for model_name, g in agg.groupby("Model"):
        g = g.sort_values("lead_month")
        ax.plot(g["lead_month"], g["RMSE"], marker="o", label=model_name)
    ax.set_title("RMSE vs. lead month (test year 2023, mean over SIDs)", fontsize=14, fontweight="bold")
    ax.set_xlabel("Lead month")
    ax.set_ylabel("RMSE (normalized power)")
    ax.set_xticks(sorted(df["lead_month"].unique()))
    ax.grid(linestyle="--", alpha=0.5)
    ax.legend()
    fig.tight_layout()
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_dir / file_name, format="pdf", bbox_inches="tight", dpi=300)
    plt.close(fig)

def make_season_month_labels(window: int) -> List[Tuple[int, str]]:
    names = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    return [(s, "-".join(names[(s - 1 + k) % 12] for k in range(window))) for s in range(1, 13)]

def run_lr_loyo_per_lead(lead_dfs, features, sid, years=range(2011, 2024),
                         target="normalized_power", time_col="time"):
    pred_by_lead = {}
    metric_rows = []
    for m, sid_df in sorted(lead_dfs.items()):
        df = sid_df.dropna(subset=list(features) + [target]).copy()
        df[time_col] = pd.to_datetime(df[time_col])
        valid_year = df[time_col].dt.year                      # <-- Jan..Dec of the eval year
        yearly_frames = []
        for year in years:
            test_mask = valid_year == year                     # hold out one calendar year
            train_df = df.loc[~test_mask]
            test_df = df.loc[test_mask]
            if train_df.empty or test_df.empty:
                print(f"[SKIP] LOYO lead {m:02d}, year {year}: empty train/test")
                continue
            model = LinearRegression().fit(train_df[features], train_df[target])
            fold = test_df[[time_col]].copy()
            fold["actual"] = test_df[target].values
            fold["predicted"] = model.predict(test_df[features])
            yearly_frames.append(fold)
            metric_rows.append({
                "Model": "Linear Regression (LOYO)", "lead_month": m, "test_year": year, "sid": sid,
                "RMSE": float(np.sqrt(mean_squared_error(fold["actual"], fold["predicted"]))),
                "MSE": float(mean_squared_error(fold["actual"], fold["predicted"])),
                "MAE": float(mean_absolute_error(fold["actual"], fold["predicted"])),
                "R2": float(r2_score(fold["actual"], fold["predicted"])) if len(fold) > 1 else np.nan,
                "Bias": float(np.mean(fold["actual"] - fold["predicted"])),
                "N_days": int(len(fold))})
        if yearly_frames:
            pred_by_lead[m] = (pd.concat(yearly_frames, ignore_index=True)
                               .sort_values(time_col).reset_index(drop=True))
    return pred_by_lead, pd.DataFrame(metric_rows)


def build_loyo_seasonal_df(ds: xr.Dataset, lat: float, lon: float, years=range(2011, 2024),
                           window: int = 3, pred_prefix: str = "loyo_lr_predict",
                           truth_var: str = "normalized_power") -> pd.DataFrame:
    for k in range(1, window + 1):
        if f"{pred_prefix}_{k:02d}" not in ds.data_vars:
            raise KeyError(f"{pred_prefix}_{k:02d} not in ds - run run_lr_loyo_per_lead "
                           f"and store the predictions with add_predicted_power first.")
    point = ds.sel(lat=lat, lon=lon, method="nearest")
    season_defs = make_season_month_labels(window)
    rows = []
    for year in years:
        for s, label in season_defs:
            pred_pieces = []
            for k in range(1, window + 1):
                mstart = pd.Timestamp(year, s, 1) + pd.DateOffset(months=k - 1)
                mend = mstart + pd.offsets.MonthEnd(0)
                pred_pieces.append(point[f"{pred_prefix}_{k:02d}"].sel(time=slice(mstart, mend)).to_series())
            pred = pd.concat(pred_pieces).dropna()
            if pred.empty:
                continue
            t0 = pd.Timestamp(year, s, 1)
            t1 = t0 + pd.DateOffset(months=window) - pd.Timedelta(days=1)
            obs = point[truth_var].sel(time=slice(t0, t1)).to_series().dropna()
            rows.append({"year": int(year), "season_start_month": s, "season": label,
                         "predicted": float(pred.mean()),
                         "observed": float(obs.mean()) if not obs.empty else np.nan,
                         "n_days_pred": int(len(pred))})
    out = pd.DataFrame(rows)
    order = [label for _, label in season_defs]
    out["season"] = pd.Categorical(out["season"], categories=order, ordered=True)
    return out.sort_values(["season", "year"]).reset_index(drop=True)


def plot_loyo_seasonal_boxplot(seasonal_df: pd.DataFrame, out_dir, window: int = 3,
                               file_name: str = "lr_loyo_seasonal_boxplot.pdf"):
    if isinstance(seasonal_df["season"].dtype, pd.CategoricalDtype):
        seasons = [s for s in seasonal_df["season"].cat.categories
                   if (seasonal_df["season"] == s).any()]
    else:
        seasons = list(pd.unique(seasonal_df["season"]))
    years = sorted(seasonal_df["year"].unique())
    base_colors = (px.colors.qualitative.Alphabet + px.colors.qualitative.Dark24 + px.colors.qualitative.Light24)
    year_color = {yr: base_colors[i % len(base_colors)] for i, yr in enumerate(years)}
    NCOLS = 4
    NROWS = int(np.ceil(len(seasons) / NCOLS))
    fig = make_subplots(rows=NROWS, cols=NCOLS, subplot_titles=seasons,
                        vertical_spacing=0.11, horizontal_spacing=0.09)
    rng = np.random.default_rng(42)
    legend_added = set()
    for idx, season in enumerate(seasons):
        row = idx // NCOLS + 1
        col = idx % NCOLS + 1
        sub = seasonal_df[seasonal_df["season"] == season]
        fig.add_trace(go.Box(x=[0] * len(sub), y=sub["predicted"].values, boxpoints=False,
                             line=dict(color="#1F4E2C", width=1.5), fillcolor="rgba(44,160,44,0.18)",
                             whiskerwidth=0.5, width=0.40, name="All years", showlegend=False),
                      row=row, col=col)
        for yr in years:
            yr_sub = sub[sub["year"] == yr]
            if yr_sub.empty:
                continue
            jitter = rng.uniform(-0.20, 0.20, len(yr_sub))
            fig.add_trace(go.Scatter(x=jitter, y=yr_sub["predicted"].values, mode="markers",
                                     marker=dict(color=year_color[yr], size=14, opacity=0.85,
                                                 line=dict(width=0.4, color="rgba(0,0,0,0.25)")),
                                     name=str(yr), legendgroup=str(yr), legendrank=yr,
                                     showlegend=(yr not in legend_added)),
                          row=row, col=col)
            legend_added.add(yr)
    fig.update_layout(
        title=dict(text=("<b>LOYO LR Forecast Spread by Year — per Season "
                         "(month k of each season from lead month k)</b>"),
                   x=0.5, xanchor="center", font=dict(size=24)),
        height=300 * NROWS + 160, width=1500, plot_bgcolor="#EEF3FA", paper_bgcolor="white",
        margin=dict(t=120, r=170, b=60, l=90),
        legend=dict(title=dict(text="Test year"), orientation="v", x=1.01, y=1,
                    font=dict(size=15), itemsizing="constant", tracegroupgap=2))
    fig.update_annotations(font=dict(size=16))
    fig.update_xaxes(visible=False, range=[-0.55, 0.55])
    fig.update_yaxes(showgrid=True, gridcolor="white", title_text="",
                     title_font=dict(size=14), tickfont=dict(size=12))
    fig.update_yaxes(title_text="Predicted norm. power", col=1)
    for idx in range(len(seasons), NROWS * NCOLS):
        r, c = idx // NCOLS + 1, idx % NCOLS + 1
        fig.update_xaxes(visible=False, row=r, col=c)
        fig.update_yaxes(visible=False, row=r, col=c)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.write_html(out_dir / file_name.replace(".pdf", ".html"), include_plotlyjs="cdn")
    fig.write_image(out_dir / file_name, width=1500, height=300 * NROWS + 160, scale=3)
    return fig


def _metric_summary_text(actual, predicted, label):
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    mask = np.isfinite(actual) & np.isfinite(predicted)
    rmse = float(np.sqrt(mean_squared_error(actual[mask], predicted[mask])))
    mae = float(mean_absolute_error(actual[mask], predicted[mask]))
    mean_bias = float(np.mean(actual[mask] - predicted[mask]))
    return (f"<b>{label}</b><br>RMSE: {rmse:.4f}<br>MAE: {mae:.4f}<br>Mean bias: {mean_bias:+.4f}")


def plot_seasonal_timeseries_per_model(ds_seasonal, lat, lon, output_dir, year=2023,
                                       truth_var="seasonal_normalized_power",
                                       models=None, file_suffix=""):
    if models is None:
        models = {"Linear Regression": ("seasonal_lr_predict", "#9467BD", "lr"),
                  "LightGBM": ("seasonal_lgbm_predict", "#2CA02C", "lgbm")}
    point = ds_seasonal.sel(lat=lat, lon=lon, method="nearest")
    seasons = [str(s) for s in point["season"].values]
    labels = [f"{s} {year}" for s in seasons]
    obs = point[truth_var].mean(dim="lead_day", skipna=True).values
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    for model_name, (var, color, slug) in models.items():
        if var not in ds_seasonal.data_vars:
            print(f"[SKIP] {var} not in ds_seasonal")
            continue
        pred = point[var].mean(dim="lead_day", skipna=True).values
        summary_text = _metric_summary_text(obs, pred, f"Actual − {model_name}")
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=labels, y=pred, name=f"Predicted_{slug}", mode="lines+markers",
                                 line=dict(color=color, width=2.6), marker=dict(size=8)))
        fig.add_trace(go.Scatter(x=labels, y=obs, name="Actual", mode="lines+markers",
                                 line=dict(color="#D62728", width=2.6), marker=dict(size=8)))
        fig.update_layout(
            title=dict(text=(f"Actual vs {model_name} — Season-Mean PV Power {year}"
                             f"<br><sup>single-initialization 3-month windows</sup>"),
                       x=0.5, xanchor="center", font=dict(size=18)),
            width=1150, height=560, hovermode="x unified", plot_bgcolor="#EEF3FA", paper_bgcolor="white",
            margin=dict(t=110, r=300, b=90, l=80),
            legend=dict(orientation="h", x=0.01, y=0.99, xanchor="left", yanchor="top",
                        bgcolor="rgba(255,255,255,0.6)", borderwidth=0, font=dict(size=12), traceorder="normal"),
            xaxis=dict(title="Season (3-month window)", type="category", showgrid=True,
                       gridcolor="white", tickangle=-35),
            yaxis=dict(title="Power (normalized)", showgrid=True, gridcolor="white"),
            annotations=[dict(text=summary_text, xref="paper", yref="paper", x=1.02, y=1.0,
                              xanchor="left", yanchor="top", showarrow=False, align="left",
                              bgcolor="rgba(255,255,255,0.95)", bordercolor=color, borderwidth=1,
                              font=dict(size=12))])
        fig.write_image(str(output_dir / f"seasonal_timeseries_{slug}{file_suffix}.pdf"), format="pdf", width=1150, height=560)
        fig.write_html(str(output_dir / f"seasonal_timeseries_{slug}{file_suffix}.html"), include_plotlyjs="cdn")


def compute_seasonal_climatology_series(ds, lat, lon, year=2023, window=3,
                                        clim_years=None, truth_var="normalized_power"):
    if clim_years is None:
        clim_years = range(2011, year)
    point = ds.sel(lat=lat, lon=lon, method="nearest")
    season_defs = make_season_labels(window)
    labels, vals = [], []
    for s, label in season_defs:
        pieces = []
        for cy in clim_years:
            t0 = pd.Timestamp(cy, s, 1)
            t1 = t0 + pd.DateOffset(months=window) - pd.Timedelta(days=1)
            pieces.append(point[truth_var].sel(time=slice(t0, t1)).to_series())
        allv = pd.concat(pieces).dropna()
        labels.append(label)
        vals.append(float(allv.mean()) if not allv.empty else np.nan)
    return labels, np.asarray(vals)

def compute_monthly_climatology_series(ds, lat, lon, year=2023, clim_years=None,
                                       truth_var="normalized_power"):
    """Per-calendar-month climatological mean of the truth over clim_years (Jan..Dec)."""
    if clim_years is None:
        clim_years = range(2011, year)
    clim_years = list(clim_years)
    point = ds.sel(lat=lat, lon=lon, method="nearest")
    ser = point[truth_var].to_series().dropna()
    ser.index = pd.to_datetime(ser.index)
    sub = ser[ser.index.year.isin(clim_years)]
    by_month = sub.groupby(sub.index.month).mean()
    return np.array([by_month.get(m, np.nan) for m in range(1, 13)], dtype=float)


def _monthly_series_for_year(point, var, year):
    """Monthly mean of var for calendar year, length-12 aligned Jan..Dec."""
    if var not in point.data_vars:
        return np.full(12, np.nan)
    ser = point[var].to_series()
    ser.index = pd.to_datetime(ser.index)
    ser = ser[ser.index.year == year].dropna()
    if ser.empty:
        return np.full(12, np.nan)
    by_month = ser.groupby(ser.index.month).mean()
    return np.array([by_month.get(m, np.nan) for m in range(1, 13)], dtype=float)


def _rmse_nan(a, b):
    a = np.asarray(a, dtype=float); b = np.asarray(b, dtype=float)
    mask = np.isfinite(a) & np.isfinite(b)
    if mask.sum() == 0:
        return np.nan
    return float(np.sqrt(np.mean((a[mask] - b[mask]) ** 2)))


def plot_monthly_forecast_by_lead(ds, lat, lon, output_dir, pred_prefix, model_name,
                                  leads=range(1, 7), year=2023, clim_years=None,
                                  truth_var="normalized_power", slug=None, file_name=None):
    """Monthly-resolution seasonality per individual lead.

    For eval `year`, plots each lead's daily forecast aggregated to monthly means
    (`{pred_prefix}_{lead:02d}`) on ONE figure with the observed truth and the
    monthly climatology. Side panel reports, per lead, the monthly-mean RMSE and
    the RMSE skill score  skill = 1 - RMSE(lead)/RMSE(climatology)  (>0 beats clim).
    """
    leads = list(leads)
    if slug is None:
        slug = pred_prefix
    if file_name is None:
        file_name = f"monthly_forecast_by_lead_{slug}_{year}.pdf"
    point = ds.sel(lat=lat, lon=lon, method="nearest")
    months = np.arange(1, 13)
    labels = [pd.Timestamp(year, int(m), 1).strftime("%b %Y") for m in months]

    actual = _monthly_series_for_year(point, truth_var, year)
    clim = compute_monthly_climatology_series(ds, lat, lon, year=year,
                                              clim_years=clim_years, truth_var=truth_var)
    rmse_clim = _rmse_nan(clim, actual)

    lead_series, lead_rmse, lead_skill = {}, {}, {}
    for L in leads:
        s = _monthly_series_for_year(point, f"{pred_prefix}_{L:02d}", year)
        r = _rmse_nan(s, actual)
        lead_series[L] = s
        lead_rmse[L] = r
        lead_skill[L] = (1.0 - r / rmse_clim) if (rmse_clim and np.isfinite(rmse_clim)
                                                  and rmse_clim > 0 and np.isfinite(r)) else np.nan

    lead_colors = (pc.sample_colorscale("Turbo", [i / (len(leads) - 1) for i in range(len(leads))])
                   if len(leads) > 1 else ["#2CA02C"])

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=labels, y=clim, name="Climatology", mode="lines+markers",
                             line=dict(color="#1F77B4", width=4, dash="dash"), marker=dict(size=8)))
    fig.add_trace(go.Scatter(x=labels, y=actual, name="Actual", mode="lines+markers",
                             line=dict(color="#D62728", width=4), marker=dict(size=9)))
    for L, col in zip(leads, lead_colors):
        fig.add_trace(go.Scatter(x=labels, y=lead_series[L], name=f"Lead {L}", mode="lines+markers",
                                 line=dict(color=col, width=2.2), marker=dict(size=6)))

    lines = ["<b>Monthly RMSE &amp; skill</b>", "skill = 1 − RMSE(lead)/RMSE(clim)",
             f"RMSE climatology: {rmse_clim:.4f}" if np.isfinite(rmse_clim) else "RMSE climatology: n/a", ""]
    for L in leads:
        r, sk = lead_rmse[L], lead_skill[L]
        r_txt = f"{r:.4f}" if np.isfinite(r) else "n/a"
        sk_txt = f"{sk:+.3f}" if np.isfinite(sk) else "n/a"
        lines.append(f"Lead {L}: RMSE {r_txt}  skill {sk_txt}")
    summary_text = "<br>".join(lines)

    fig.update_layout(
        title=dict(text=(f"<b>Monthly PV Power by Lead — {model_name}, {year}</b>"
                         f"<br><sup>each lead's daily forecast aggregated to monthly means; "
                         f"observed truth and monthly climatology overlaid</sup>"),
                   x=0.5, xanchor="center", font=dict(size=22)),
        width=1500, height=720, hovermode="x unified", plot_bgcolor="#EEF3FA", paper_bgcolor="white",
        margin=dict(t=110, r=340, b=110, l=90),
        legend=dict(orientation="h", x=0.5, y=-0.18, xanchor="center", yanchor="top",
                    bgcolor="rgba(0,0,0,0)", borderwidth=0, font=dict(size=15), traceorder="normal"),
        xaxis=dict(title=dict(text="Month", font=dict(size=18)), type="category",
                   showgrid=True, gridcolor="white", tickfont=dict(size=14), tickangle=-35),
        yaxis=dict(title=dict(text="Power (normalized)", font=dict(size=18)),
                   showgrid=True, gridcolor="white", tickfont=dict(size=14)),
        annotations=[dict(text=summary_text, xref="paper", yref="paper", x=1.015, y=1.0,
                          xanchor="left", yanchor="top", showarrow=False, align="left",
                          bgcolor="rgba(255,255,255,0.96)", bordercolor="#333333", borderwidth=1.2,
                          font=dict(size=14))])
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    fig.write_image(str(output_dir / file_name), width=1500, height=720, scale=2)
    fig.write_html(str(output_dir / file_name.replace(".pdf", ".html")), include_plotlyjs="cdn")
    skill_df = pd.DataFrame({"lead_month": leads,
                             "RMSE": [lead_rmse[L] for L in leads],
                             "RMSE_climatology": rmse_clim,
                             "skill": [lead_skill[L] for L in leads]})
    skill_df.to_csv(output_dir / file_name.replace(".pdf", "_skill.csv"), index=False)
    return fig, skill_df


def plot_seasonal_forecast_vs_climatology(ds_seasonal, ds_all, lat, lon, output_dir, year=2023,
                                          window=3, clim_years=None,
                                          truth_var="seasonal_normalized_power",
                                          lr_var="seasonal_lr_predict", lgbm_var="seasonal_lgbm_predict",
                                          lr_name="Linear Regression", lgbm_name="LightGBM",
                                          file_name="seasonal_model_comparison_climatology.pdf",
                                          extra_models=None):
    point = ds_seasonal.sel(lat=lat, lon=lon, method="nearest")
    seasons = [str(s) for s in point["season"].values]
    labels = [f"{s} {year}" for s in seasons]
    obs = point[truth_var].mean(dim="lead_day", skipna=True).values
    lr = point[lr_var].mean(dim="lead_day", skipna=True).values
    lgbm = point[lgbm_var].mean(dim="lead_day", skipna=True).values
    clim_labels, clim = compute_seasonal_climatology_series(ds_all, lat, lon, year=year,
                                                            window=window, clim_years=clim_years)

    # ---- climatology RMSE + per-model skill:  skill = 1 - RMSE(model)/RMSE(clim) ----
    # RMSE is over the season-mean series (one value per season), matching the
    # monthly-mean skill in plot_monthly_forecast_by_lead. skill > 0 beats climatology.
    rmse_clim = _rmse_nan(clim, obs)

    def _rmse_and_skill(pred):
        r = _rmse_nan(pred, obs)
        sk = ((1.0 - r / rmse_clim)
              if (rmse_clim and np.isfinite(rmse_clim) and rmse_clim > 0 and np.isfinite(r))
              else np.nan)
        return r, sk

    def _skill_line(pred):
        _, sk = _rmse_and_skill(pred)
        return f"<br>Skill vs clim: {sk:+.3f}" if np.isfinite(sk) else "<br>Skill vs clim: n/a"

    extra_series = []
    if extra_models:
        for _name, (_var, _color) in extra_models.items():
            if _var not in ds_seasonal.data_vars:
                print(f"[SKIP] {_var} not in ds_seasonal")
                continue
            extra_series.append((_name, point[_var].mean(dim="lead_day", skipna=True).values, _color))
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=labels, y=clim, name="Climatology", mode="lines+markers",
                             line=dict(color="#1F77B4", width=4), marker=dict(size=8)))
    fig.add_trace(go.Scatter(x=labels, y=lr, name=lr_name, mode="lines+markers",
                             line=dict(color="#9467BD", width=4), marker=dict(size=8)))
    fig.add_trace(go.Scatter(x=labels, y=lgbm, name=lgbm_name, mode="lines+markers",
                             line=dict(color="#2CA02C", width=4), marker=dict(size=8)))
    for _name, _series, _color in extra_series:
        fig.add_trace(go.Scatter(x=labels, y=_series, name=_name, mode="lines+markers",
                                 line=dict(color=_color, width=4), marker=dict(size=8)))
    fig.add_trace(go.Scatter(x=labels, y=obs, name="Actual", mode="lines+markers",
                             line=dict(color="#D62728", width=4), marker=dict(size=8)))
    annotations = [
        dict(text=_metric_summary_text(obs, lgbm, f"Actual − {lgbm_name}") + _skill_line(lgbm),
             xref="paper", yref="paper",
             x=1.02, y=1.00, xanchor="left", yanchor="top", showarrow=False, align="left",
             bgcolor="rgba(255,255,255,0.95)", bordercolor="#2CA02C", borderwidth=1.5, font=dict(size=15)),
        dict(text=_metric_summary_text(obs, lr, f"Actual − {lr_name}") + _skill_line(lr),
             xref="paper", yref="paper",
             x=1.02, y=0.68, xanchor="left", yanchor="top", showarrow=False, align="left",
             bgcolor="rgba(255,255,255,0.95)", bordercolor="#9467BD", borderwidth=1.5, font=dict(size=15)),
        dict(text=_metric_summary_text(obs, clim, "Actual − Climatology (reference)"),
             xref="paper", yref="paper",
             x=1.02, y=0.36, xanchor="left", yanchor="top", showarrow=False, align="left",
             bgcolor="rgba(255,255,255,0.95)", bordercolor="#1F77B4", borderwidth=1.5, font=dict(size=15)),
    ]
    _y_extra = 0.04
    for _name, _series, _color in extra_series:
        annotations.append(dict(text=_metric_summary_text(obs, _series, f"Actual − {_name}") + _skill_line(_series),
                                xref="paper", yref="paper", x=1.02, y=_y_extra, xanchor="left", yanchor="top",
                                showarrow=False, align="left", bgcolor="rgba(255,255,255,0.95)",
                                bordercolor=_color, borderwidth=1.5, font=dict(size=15)))
        _y_extra -= 0.30
    fig.update_layout(
        title=dict(text=f"<b>Seasonal PV Power Forecast Comparison — {year}</b>", x=0.5, y=0.98,
                   xanchor="center", yanchor="top", font=dict(size=30)),
        width=1820, height=1000, hovermode="x unified",
        plot_bgcolor="#EEF3FA", paper_bgcolor="white",
        margin=dict(t=120, r=470, b=170, l=100),
        legend=dict(orientation="h", x=0.5, y=-0.20, xanchor="center", yanchor="top",
                    bgcolor="rgba(0,0,0,0)", borderwidth=0, font=dict(size=22), traceorder="normal"),
        xaxis=dict(title=dict(text="Season (single-initialization 3-month window)", font=dict(size=26)),
                   type="category", showgrid=True, gridcolor="white",
                   tickfont=dict(size=20), tickangle=-35),
        yaxis=dict(title=dict(text="Power (normalized)", font=dict(size=26)),
                   showgrid=True, gridcolor="white", tickfont=dict(size=20)),
        annotations=annotations)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    fig.write_image(str(output_dir / file_name), width=1820, height=1000)
    fig.write_html(str(output_dir / file_name.replace(".pdf", ".html")), include_plotlyjs="cdn")

    # ---- persist the skill scores next to the figure (mirrors *_skill.csv from the monthly plot) ----
    skill_rows = []
    for _mname, _series in ([(lgbm_name, lgbm), (lr_name, lr)]
                            + [(n, s) for n, s, _ in extra_series]):
        r, sk = _rmse_and_skill(_series)
        skill_rows.append({"model": _mname, "RMSE": r, "skill": sk})
    skill_df = pd.DataFrame(skill_rows)
    skill_df["RMSE_climatology"] = rmse_clim
    skill_df.to_csv(output_dir / file_name.replace(".pdf", "_skill.csv"), index=False)

    return fig, skill_df


REANALYSIS_TEMP_NC = "/datastorage/users/Projekte/grib_data/LongCast/PV_Forecasting_Data/04_Data/01_reformattedSARAH3_ERA5/era5_DEU_1990_2023_t2m.nc"
REANALYSIS_IRRAD_NC = "/datastorage/users/Projekte/grib_data/LongCast/PV_Forecasting_Data/04_Data/01_reformattedSARAH3_ERA5/sarah3_1990_2023_SIS.nc"


def _normalize_latlon_names(ds):
    ren = {a: b for a, b in (("latitude", "lat"), ("longitude", "lon"))
           if a in ds.dims or a in ds.coords}
    return ds.rename(ren) if ren else ds


def _load_one_reanalysis_var(args):
    var_name, path, ds_all_lat, ds_all_lon, ds_all_time = args
    ds_re = xr.open_dataset(path, chunks={})     # dask-backed, lazy — no data read yet
    ds_re = _normalize_latlon_names(ds_re)
    src_da = ds_re[list(ds_re.data_vars)[0]].squeeze(drop=True)
    src_da = src_da.sortby("lat").sortby("lon")
    src_da = src_da.sel(lat=ds_all_lat, lon=ds_all_lon, method="nearest")   # narrows before loading
    src_da = src_da.assign_coords(lat=ds_all_lat, lon=ds_all_lon)
    src_da = src_da.assign_coords(time=pd.to_datetime(src_da["time"].values).normalize())
    src_da = src_da.groupby("time").mean()
    src_da = src_da.reindex(time=ds_all_time)
    src_da = src_da.compute()          # actual disk read happens here, dask-parallel across chunks
    ds_re.close()
    return var_name, src_da.astype("float32")

def add_reanalysis_to_ds(ds_all, temp_path=REANALYSIS_TEMP_NC, irrad_path=REANALYSIS_IRRAD_NC):
    ds_all_lat = ds_all["lat"].values
    ds_all_lon = ds_all["lon"].values
    ds_all_time = pd.to_datetime(ds_all["time"].values)
    for var_name, path in (("temp_re", temp_path), ("irrad_re", irrad_path)):
        var_name_out, src_da = _load_one_reanalysis_var((var_name, path, ds_all_lat, ds_all_lon, ds_all_time))
        ds_all[var_name_out] = src_da
        print(f"[REANALYSIS] attached {var_name_out}")
    return ds_all


def build_reanalysis_feature_df(ds_all, stammdata, sid=None, process_all_sids=False):
    needed = ["temp_re", "irrad_re", "normalized_power", "power"]
    missing = [v for v in needed if v not in ds_all.data_vars]
    if missing:
        raise KeyError(f"Missing {missing} in ds_all - call add_reanalysis_to_ds first.")
    ds_re = ds_all[needed].rename({"temp_re": "temp", "irrad_re": "irrad"})
    cfg = FeatureConfig(lead_month=None, process_all_sids=process_all_sids, sid=sid)
    return build_feature_df_from_grid_ds(ds_re, stammdata, cfg)


def rescale_features_like(ref_df: pd.DataFrame, target_df: pd.DataFrame) -> pd.DataFrame:
    out = target_df.copy()
    out["temp_scaled"] = (out["temp"] - ref_df["temp"].mean()) / ref_df["temp"].std()
    out["irrad_scaled"] = out["irrad"] / ref_df["irrad"].max()
    if "cell_temperature" in out.columns and "cell_temperature" in ref_df.columns:
        out["cell_temperature_scaled"] = ((out["cell_temperature"] - ref_df["cell_temperature"].mean())
                                          / ref_df["cell_temperature"].std())
    if "poa_global" in out.columns and "poa_global" in ref_df.columns:
        out["poa_global_scaled"] = out["poa_global"] / ref_df["poa_global"].max()
    tgt_diff = [c for c in out.columns if "irrad_diff_" in c and not c.endswith("_scaled")]
    ref_diff = [c for c in ref_df.columns if "irrad_diff_" in c and not c.endswith("_scaled")]
    if tgt_diff and ref_diff:
        max_diff = ref_df[ref_diff].abs().max().max()
        for c in tgt_diff:
            out[c + "_scaled"] = out[c] / max_diff
    return out


def run_reanalysis_experiment(ds_all, stammdata, feature_dfs, features, sid, out_root,
                              split_date="2023-01-01", n_leads=6):
    re_df = build_reanalysis_feature_df(ds_all, stammdata, sid=sid)
    print(f"[REANALYSIS] feature rows for sid {sid}: {len(re_df)}")
    LRp = LinearRegressionPipeline(features=features, target="normalized_power", time_col="time",
                                   split_date=split_date,
                                   base_output_dir=f"{out_root}/reanalysis/08_Linear_Regression/sid_{sid}",
                                   title_note="reanalysis (SARAH-3/ERA5)")
    LRp.run(re_df)
    if LRp.metrics:
        LRp.save_model(filename="linear_model_reanalysis.pkl")
    cfg = PVLightGBMConfig(base_output_dir=f"{out_root}/reanalysis/09_LightGBM/sid_{sid}",
                           title_note="reanalysis (SARAH-3/ERA5)")
    LGM = PVLightGBMPipeline(cfg)
    LGM.run(re_df)
    if "test" in LGM.metrics:
        LGM.save_model(file_name="lightgbm_model_reanalysis.pkl")
    lat = re_df["grid_lat"].iloc[0]
    lon = re_df["grid_lon"].iloc[0]
    split = pd.Timestamp(split_date)
    for m in range(1, n_leads + 1):
        lead_df = feature_dfs[m]
        lead_df = lead_df[lead_df["sid"] == sid]
        test_df = lead_df[pd.to_datetime(lead_df["time"]) >= split].copy()
        test_df = test_df.dropna(subset=["temp", "irrad"])
        if test_df.empty:
            print(f"[SKIP] reanalysis seasonal: no lead {m:02d} test rows")
            continue
        test_df = rescale_features_like(re_df, test_df)     # align scaling with the training data
        Xm = test_df[features]
        pred_lr = pd.DataFrame({"time": test_df["time"].values, "predicted": LRp.predict(Xm)})
        pred_lgbm = pd.DataFrame({"time": test_df["time"].values, "predicted": LGM.predict(Xm)})
        ds_all = add_predicted_power(ds_all, pred_lr, power_col="predicted",
                                     new_var_name=f"lr_re_predict_{m:02d}",
                                     lat_value=lat, lon_value=lon, template_var=f"temp_{m:02d}")
        ds_all = add_predicted_power(ds_all, pred_lgbm, power_col="predicted",
                                     new_var_name=f"lgbm_re_predict_{m:02d}",
                                     lat_value=lat, lon_value=lon, template_var=f"temp_{m:02d}")
        print(f"[REANALYSIS] stored lead {m:02d} predictions ({len(test_df)} days)")
    return ds_all

def filter_stammdata_by_bounds(stammdata, lat_bounds, lon_bounds,
                               lat_col_idx: int = 7, lon_col_idx: int = 8):
    lat = pd.to_numeric(stammdata.iloc[:, lat_col_idx], errors="coerce")
    lon = pd.to_numeric(stammdata.iloc[:, lon_col_idx], errors="coerce")
    m = (lat.between(min(lat_bounds), max(lat_bounds))
         & lon.between(min(lon_bounds), max(lon_bounds)))
    out = stammdata[m].copy()
    print(f"[LOSO] {int(m.sum())} SIDs inside the spatial box")
    return out

def run_spatial_loso(feature_dfs, features, target_sid, split_date="2023-01-01",
                     target="normalized_power", valid_start="2020-01-01", lgbm_params=None):
    preds, rows = {}, []
    tgt_lat = tgt_lon = None
    split = pd.Timestamp(split_date)
    for m, df_m in sorted(feature_dfs.items()):
        df_m = df_m.dropna(subset=list(features) + [target]).copy()
        df_m["time"] = pd.to_datetime(df_m["time"])
        train = df_m[(df_m["sid"] != target_sid) & (df_m["time"] < split)]
        test = df_m[(df_m["sid"] == target_sid) & (df_m["time"] >= split)]
        if train.empty or test.empty:
            print(f"[SKIP] LOSO lead {m:02d}: empty train ({len(train)}) or test ({len(test)})")
            continue
        if tgt_lat is None:
            tgt_lat = test["grid_lat"].iloc[0]
            tgt_lon = test["grid_lon"].iloc[0]

        lr = LinearRegression().fit(train[features], train[target])
        p_lr = lr.predict(test[features])

        vmask = train["time"] >= pd.Timestamp(valid_start)
        tr, va = train[~vmask], train[vmask]
        params = dict(lgbm_params or PVLightGBMConfig().model_params)
        gbm = lgb.LGBMRegressor(**params)
        if len(tr) > 0 and len(va) > 0:
            gbm.fit(tr[features], tr[target], eval_set=[(va[features], va[target])],
                    eval_metric="l2",
                    callbacks=[lgb.early_stopping(100), lgb.log_evaluation(period=0)])
        else:
            gbm.fit(train[features], train[target])
        p_gbm = np.clip(gbm.predict(test[features],
                                    num_iteration=getattr(gbm, "best_iteration_", None)), 0, 1.1)
        for name, p in (("Linear Regression (LOSO)", p_lr), ("LightGBM (LOSO)", p_gbm)):
            rows.append({"Model": name, "lead_month": m, "sid": target_sid,
                         "n_train_sids": int(train["sid"].nunique()),
                         "RMSE": float(np.sqrt(mean_squared_error(test[target], p))),
                         "MSE": float(mean_squared_error(test[target], p)),
                         "MAE": float(mean_absolute_error(test[target], p)),
                         "R2": float(r2_score(test[target], p)) if len(test) > 1 else np.nan,
                         "Bias": float(np.mean(test[target] - p))})
        preds[(m, f"lr_loso_predict_{m:02d}")] = pd.DataFrame({"time": test["time"].values, "predicted": p_lr})
        preds[(m, f"lgbm_loso_predict_{m:02d}")] = pd.DataFrame({"time": test["time"].values, "predicted": p_gbm})
        print(f"[LOSO] lead {m:02d}: {train['sid'].nunique()} training sids, "
              f"{len(train)} rows, {len(test)} test days")
    return preds, pd.DataFrame(rows), (tgt_lat, tgt_lon)


def build_seasonal_mean_training_df(feature_dfs, features, sid, years=range(2011, 2024),
                                    window: int = 3, target="normalized_power",
                                    min_days_factor: int = 20) -> pd.DataFrame:
    season_defs = make_season_labels(window)
    cols = list(features) + [target]
    rows = []
    for year in years:
        for s, label in season_defs:
            pieces = []
            for k in range(1, window + 1):
                df_k = feature_dfs[k]
                df_k = df_k[df_k["sid"] == sid]
                t = pd.to_datetime(df_k["time"])
                mstart = pd.Timestamp(year, s, 1) + pd.DateOffset(months=k - 1)
                mend = mstart + pd.offsets.MonthEnd(0)
                pieces.append(df_k.loc[(t >= mstart) & (t <= mend), cols])
            win = pd.concat(pieces).dropna()
            if len(win) < window * min_days_factor:     # require reasonably complete windows
                continue
            row = win.mean().to_dict()
            row.update({"time": pd.Timestamp(year, s, 1), "year": int(year),
                        "season": label, "n_days": int(len(win))})
            rows.append(row)
    out = pd.DataFrame(rows).sort_values("time").reset_index(drop=True)
    print(f"[SEASONAL-MEAN] built {len(out)} season samples "
          f"({out['year'].min() if len(out) else '-'}..{out['year'].max() if len(out) else '-'})")
    return out


def run_seasonal_mean_models(seasonal_df, features, out_dir, eval_year=2023,
                             target="normalized_power"):
    train = seasonal_df[seasonal_df["year"] < eval_year]
    test = seasonal_df[seasonal_df["year"] == eval_year]
    if train.empty or test.empty:
        print(f"[SKIP] seasonal-mean mode: train={len(train)}, test={len(test)}")
        return None
    lr = LinearRegression().fit(train[features], train[target])
    p_lr = lr.predict(test[features])
    gbm = lgb.LGBMRegressor(objective="regression", n_estimators=800, learning_rate=0.03,
                            num_leaves=7, min_child_samples=5, reg_lambda=1.0,
                            random_state=42, n_jobs=1, verbosity=-1)
    gbm.fit(train[features], train[target])
    p_gbm = np.clip(gbm.predict(test[features]), 0, 1.1)
    res = test[["time", "year", "season", "n_days", target]].copy().rename(columns={target: "actual"})
    res["lr_pred"] = p_lr
    res["lgbm_pred"] = np.asarray(p_gbm)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    res.to_csv(out_dir / f"seasonal_mean_direct_predictions_{eval_year}.csv", index=False)
    plot_seasonal_direct_predictions(res, out_dir, year=eval_year)
    for name, col in (("LR (direct seasonal)", "lr_pred"), ("LightGBM (direct seasonal)", "lgbm_pred")):
        rmse = float(np.sqrt(mean_squared_error(res["actual"], res[col])))
        print(f"[SEASONAL-MEAN] {name}: RMSE={rmse:.4f} over {len(res)} seasons")
    return res


def plot_seasonal_direct_predictions(res, out_dir, year=2023,
                                     file_name="seasonal_mean_direct_prediction.pdf"):
    labels = [f"{s} {year}" for s in res["season"]]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=labels, y=res["lr_pred"], name="Predicted_LR", mode="lines+markers",
                             line=dict(color="#9467BD", width=2.8), marker=dict(size=8)))
    fig.add_trace(go.Scatter(x=labels, y=res["lgbm_pred"], name="Predicted_lgbm", mode="lines+markers",
                             line=dict(color="#2CA02C", width=2.8), marker=dict(size=8)))
    fig.add_trace(go.Scatter(x=labels, y=res["actual"], name="Actual", mode="lines+markers",
                             line=dict(color="#D62728", width=2.8), marker=dict(size=8)))
    fig.update_layout(
        title=f"Directly Trained on 3-Month Means — Season Prediction {year}",
        height=560, hovermode="x unified", plot_bgcolor="#EEF3FA", paper_bgcolor="white",
        margin=dict(t=80, r=260, b=80, l=70),
        legend=dict(orientation="h", x=0.0, y=1.0, xanchor="left", yanchor="bottom",
                    bgcolor="rgba(0,0,0,0)", borderwidth=0, font=dict(size=12), traceorder="normal"),
        xaxis=dict(title="Season (single-initialization 3-month window)", type="category",
                   showgrid=True, gridcolor="white", tickangle=-35),
        yaxis=dict(title="Power (normalized)", showgrid=True, gridcolor="white"),
        annotations=[
            dict(text=_metric_summary_text(res["actual"], res["lr_pred"], "Actual − LR"),
                 xref="paper", yref="paper", x=1.02, y=1.0, xanchor="left", yanchor="top",
                 showarrow=False, align="left", bgcolor="rgba(255,255,255,0.95)",
                 bordercolor="#9467BD", borderwidth=1, font=dict(size=11)),
            dict(text=_metric_summary_text(res["actual"], res["lgbm_pred"], "Actual − LightGBM"),
                 xref="paper", yref="paper", x=1.02, y=0.55, xanchor="left", yanchor="top",
                 showarrow=False, align="left", bgcolor="rgba(255,255,255,0.95)",
                 bordercolor="#2CA02C", borderwidth=1, font=dict(size=11)),
        ])
    fig.write_image(str(Path(out_dir) / file_name), format="pdf")
    fig.write_html(str(Path(out_dir) / file_name.replace(".pdf", ".html")), include_plotlyjs="cdn")


# =====================================================================
# 13) MAIN
# =====================================================================
if __name__ == "__main__":
    LEAD_MONTHS = 6          
    SEASON_WINDOW = 3        
    EVAL_YEAR = pd.Timestamp(EVAL_START).year
    ONE_SID = True           
    SID = 1098    
    FIRST_LEAD = 1           
    SID_PAD_DEG = 1.0        
    if FIRST_LEAD + SEASON_WINDOW - 1 > LEAD_MONTHS:
            raise ValueError(f"need leads up to {FIRST_LEAD + SEASON_WINDOW - 1}, have {LEAD_MONTHS}.")
    USE_REANALYSIS = True    
    SPATIAL_LOSO = False      
    SEASONAL_MEAN_MODE = False 
    SPATIAL_PAD_DEG = 2.0       
    assert USE_REANALYSIS + SPATIAL_LOSO + SEASONAL_MEAN_MODE <= 1, "enable at most one experiment mode"
    # ---- SARIMAX gap handling (no climatology fill any more) ----
    SARIMAX_DROP_GAP = True
    SARIMAX_GAP_START = "2021-01-01"
    SARIMAX_GAP_END = "2022-12-31"
    SARIMAX_ALIGN_WEEKDAY = False
    print(f"[SARIMAX] gap handling: drop={SARIMAX_DROP_GAP}, "
          f"window {SARIMAX_GAP_START}..{SARIMAX_GAP_END} (same window for every lead), "
          f"align_weekday={SARIMAX_ALIGN_WEEKDAY}")
    OUT_ROOT = "/datastorage/users/Projekte/grib_data/LongCast/omnia_PV_Forecasting_Data/test_3"
    os.makedirs(OUT_ROOT, exist_ok=True)
    PLOT_DIR = f"{OUT_ROOT}/plot"
    if SEASON_WINDOW > LEAD_MONTHS:
        raise ValueError("SEASON_WINDOW cannot exceed LEAD_MONTHS.")

 
    stammdata_df = pd.read_csv("/datastorage/users/Projekte/grib_data/LongCast/PV_Forecasting_Data/04_Data/00_exportCSV/stammdata.csv")
    if ONE_SID:
        pad = SPATIAL_PAD_DEG if SPATIAL_LOSO else SID_PAD_DEG
        LAT_BOUNDS, LON_BOUNDS, REF_LAT, REF_LON = sid_bounds_from_stammdata(stammdata_df, SID, pad_deg=pad)
        print(f"[SUBSET] SID {SID}: lat {LAT_BOUNDS}, lon {LON_BOUNDS} (pad={pad})")
    else:
        LAT_BOUNDS, LON_BOUNDS = (46.0, 56.0), (4.5, 16.5)        
        REF_LAT, REF_LON = 50.975657, 11.022978                   

    files = list_files_all_months(remotedir="/datastorage/users/Projekte/grib_data/LongCast/esgf")
    print("all month is listed")
    ds_all = build_forecast_dataset_parallel(files, use_start_month_only=LEAD_MONTHS, keep_members=True,
                                             lat_bounds=LAT_BOUNDS, lon_bounds=LON_BOUNDS)

    print("builded_forecast_dataset")                                         
    stamm_used = filter_stammdata_by_bounds(stammdata_df, LAT_BOUNDS, LON_BOUNDS) if SPATIAL_LOSO else stammdata_df
    print("filtered")
    power_folder = "/datastorage/users/Projekte/grib_data/LongCast/PV_Forecasting_Data/04_Data/06_resample_power_applied_nan_pylorin/daily"
    ds_all = add_power_to_grid_dataset(ds_all, stamm_used, power_folder,
                                       one_loc=(ONE_SID and not SPATIAL_LOSO),
                                       sid=(SID if (ONE_SID and not SPATIAL_LOSO) else None), var_name="irrad_01")
    
    print("All power is added to the grid")
    if USE_REANALYSIS:
        with dask.config.set(scheduler="threads", num_workers=int(os.environ.get("SLURM_CPUS_PER_TASK", 4))):
            ds_all = add_reanalysis_to_ds(ds_all)

    feature_dfs = {}
    for m in range(1, LEAD_MONTHS + 1):
        cfg = FeatureConfig(lead_month=m, ensemble=0,                     # ensemble=0 == the mean
                            process_all_sids=(SPATIAL_LOSO or not ONE_SID), sid=SID)
        feature_dfs[m] = build_feature_df_from_grid_ds(ds_all, stamm_used, cfg)
        print(f"[FEATURES] lead month {m:02d}: {feature_dfs[m].shape[0]} rows")
    features = ["poa_global_scaled", "cell_temperature_scaled", "temp_scaled", "irrad_scaled", "sin_day", "cos_day", "irrad_diff_lag1_scaled", "irrad_diff_lag2_scaled",
                "irrad_diff_lag3_scaled", "irrad_diff_lead1_scaled", "irrad_diff_lead2_scaled", "irrad_diff_lead3_scaled"]

    if USE_REANALYSIS:
        print("Started using USE_REANALYSIS")
        ds_all = run_reanalysis_experiment(ds_all, stamm_used, feature_dfs, features, sid=SID,
                                           out_root=OUT_ROOT, split_date="2023-01-01",
                                           n_leads=LEAD_MONTHS)
        ds_all['time'] = ds_all['time'].astype('datetime64[ms]')
        ds_all.to_netcdf(f"{OUT_ROOT}/ds_all_reanalysis.nc", engine="h5netcdf")
        ds_seasonal = create_seasonal_lead_ds(ds_all,
                                                    base_vars=("irrad", "temp", "lr_re_predict", "lgbm_re_predict"),
                                                    year=EVAL_YEAR, window=SEASON_WINDOW,
                                                    first_lead=FIRST_LEAD, use_season_dim=True)
        MODEL_MAP = {"Linear Regression (reanalysis)": "seasonal_lr_re_predict",
                     "LightGBM (reanalysis)": "seasonal_lgbm_re_predict"}
        seasonal_metrics = compute_seasonal_metrics(ds_seasonal, lat=REF_LAT, lon=REF_LON, model_map=MODEL_MAP)
        seasonal_metrics.to_csv(f"{OUT_ROOT}/seasonal_metrics_reanalysis_{EVAL_YEAR}.csv", index=False)
        print(seasonal_metrics)
        plot_seasonal_mean_comparison(ds_seasonal, lat=REF_LAT, lon=REF_LON, output_dir=PLOT_DIR, year=EVAL_YEAR,
                                      model_map=MODEL_MAP, file_name="seasonal_mean_reanalysis_vs_observed.pdf")
        plot_seasonal_daily_timeseries(ds_seasonal, lat=REF_LAT, lon=REF_LON, output_dir=PLOT_DIR,
                                       model_map=MODEL_MAP, file_name="seasonal_daily_timeseries_reanalysis.pdf")
        plot_seasonal_timeseries_per_model(ds_seasonal, lat=REF_LAT, lon=REF_LON, output_dir=PLOT_DIR, year=EVAL_YEAR,
                                           models={"Linear Regression (reanalysis)": ("seasonal_lr_re_predict", "#9467BD", "lr"),
                                                   "LightGBM (reanalysis)": ("seasonal_lgbm_re_predict", "#2CA02C", "lgbm")},
                                           file_suffix="_reanalysis")
        plot_seasonal_forecast_vs_climatology(ds_seasonal, ds_all, lat=REF_LAT, lon=REF_LON, output_dir=PLOT_DIR,
                                              year=EVAL_YEAR, window=SEASON_WINDOW, clim_years=range(2011, EVAL_YEAR),
                                              lr_var="seasonal_lr_re_predict", lgbm_var="seasonal_lgbm_re_predict",
                                              lr_name="Linear Regression (reanalysis)", lgbm_name="LightGBM (reanalysis)",
                                              file_name="seasonal_model_comparison_climatology_reanalysis.pdf")                                              
        for _name, _prefix, _slug in [("Linear Regression (reanalysis)", "lr_re_predict", "lr"), ("LightGBM (reanalysis)", "lgbm_re_predict", "lgbm")]:
            plot_monthly_forecast_by_lead(ds_all, lat=REF_LAT, lon=REF_LON, output_dir=PLOT_DIR,
                                        pred_prefix=_prefix, model_name=_name, slug=_slug,
                                        leads=range(1, LEAD_MONTHS + 1), year=EVAL_YEAR,
                                        clim_years=range(2011, EVAL_YEAR),
                                        file_name=f"monthly_forecast_by_lead_{_slug}_reanalysis_{EVAL_YEAR}.pdf")                                         
        print("Pipeline finished (reanalysis mode).")

    elif SPATIAL_LOSO:
        loso_preds, loso_metrics_df, (tlat, tlon) = run_spatial_loso(feature_dfs, features, target_sid=SID)
        loso_metrics_df.to_csv(f"{OUT_ROOT}/results_df_spatial_loso.csv", index=False)
        print(loso_metrics_df)
        if not loso_metrics_df.empty:
            plot_lead_month_skill(loso_metrics_df, PLOT_DIR, file_name="skill_vs_lead_month_loso.pdf")
        for (m, var_name), pred_df in loso_preds.items():
            ds_all = add_predicted_power(ds_all, pred_df, power_col="predicted", new_var_name=var_name,
                                         lat_value=tlat, lon_value=tlon, template_var=f"temp_{m:02d}")
        ds_all['time'] = ds_all['time'].astype('datetime64[ms]')
        ds_all.to_netcdf(f"{OUT_ROOT}/ds_all_spatial_loso.nc", engine="h5netcdf")
        ds_seasonal = create_seasonal_lead_ds(ds_all,
                                                    base_vars=("irrad", "temp", "lr_loso_predict", "lgbm_loso_predict"),
                                                    year=EVAL_YEAR, window=SEASON_WINDOW,
                                                    first_lead=FIRST_LEAD, use_season_dim=True)
        MODEL_MAP = {"Linear Regression (LOSO)": "seasonal_lr_loso_predict",
                     "LightGBM (LOSO)": "seasonal_lgbm_loso_predict"}
        seasonal_metrics = compute_seasonal_metrics(ds_seasonal, lat=REF_LAT, lon=REF_LON, model_map=MODEL_MAP)
        seasonal_metrics.to_csv(f"{OUT_ROOT}/seasonal_metrics_loso_{EVAL_YEAR}.csv", index=False)
        print(seasonal_metrics)
        plot_seasonal_mean_comparison(ds_seasonal, lat=REF_LAT, lon=REF_LON, output_dir=PLOT_DIR, year=EVAL_YEAR,
                                      model_map=MODEL_MAP, file_name="seasonal_mean_loso_vs_observed.pdf")
        plot_seasonal_daily_timeseries(ds_seasonal, lat=REF_LAT, lon=REF_LON, output_dir=PLOT_DIR,
                                       model_map=MODEL_MAP, file_name="seasonal_daily_timeseries_loso.pdf")
        plot_seasonal_timeseries_per_model(ds_seasonal, lat=REF_LAT, lon=REF_LON, output_dir=PLOT_DIR, year=EVAL_YEAR,
                                           models={"Linear Regression (LOSO)": ("seasonal_lr_loso_predict", "#9467BD", "lr"),
                                                   "LightGBM (LOSO)": ("seasonal_lgbm_loso_predict", "#2CA02C", "lgbm")}, file_suffix="_loso")
        plot_seasonal_forecast_vs_climatology(ds_seasonal, ds_all, lat=REF_LAT, lon=REF_LON, output_dir=PLOT_DIR,
                                              year=EVAL_YEAR, window=SEASON_WINDOW, clim_years=range(2011, EVAL_YEAR),
                                              lr_var="seasonal_lr_loso_predict", lgbm_var="seasonal_lgbm_loso_predict",
                                              lr_name="Linear Regression (LOSO)", lgbm_name="LightGBM (LOSO)",
                                              file_name="seasonal_model_comparison_climatology_loso.pdf")
        for _name, _prefix, _slug in [("Linear Regression (LOSO)", "lr_loso_predict", "lr"), ("LightGBM (LOSO)", "lgbm_loso_predict", "lgbm"),]:
            plot_monthly_forecast_by_lead(ds_all, lat=REF_LAT, lon=REF_LON, output_dir=PLOT_DIR, pred_prefix=_prefix, model_name=_name,
                slug=_slug, leads=range(1, LEAD_MONTHS + 1), year=EVAL_YEAR, clim_years=range(2011, EVAL_YEAR),
                file_name=(f"monthly_forecast_by_lead_{_slug}_loso_{EVAL_YEAR}.pdf"),)                                            
        print("Pipeline finished (spatial LOSO mode).")

    elif SEASONAL_MEAN_MODE:
        seasonal_train_df = build_seasonal_mean_training_df(feature_dfs, features, sid=SID,
                                                            years=range(2011, EVAL_YEAR + 1),
                                                            window=SEASON_WINDOW)
        seasonal_train_df.to_csv(f"{OUT_ROOT}/seasonal_mean_training_df.csv", index=False)
        run_seasonal_mean_models(seasonal_train_df, features, out_dir=PLOT_DIR, eval_year=EVAL_YEAR)
        print("Pipeline finished (seasonal-mean mode).")

    else:
        # group per SID with ALL lead months
        per_sid = defaultdict(dict)              
        for m, df in feature_dfs.items():
            if df is None or df.empty:
                continue
            for sid, sid_df in df.groupby("sid"):
                per_sid[sid][m] = sid_df.copy()
        tasks = [(sid, lead_dfs, features, power_folder) for sid, lead_dfs in per_sid.items()]

        all_metrics = []
        workers = int(os.environ.get("SLURM_CPUS_PER_TASK", 1))
        with mp.Pool(processes=workers, maxtasksperchild=4) as pool:
            for out in pool.imap_unordered(process_one_sid, tasks):
                if out is None:
                    continue
                sid = out["sid"]
                lat = out["lat"]
                lon = out["lon"]
                all_metrics.extend(out["metrics"])
                for (m, var_name), pred_df in out["predictions"].items():
                    ds_all = add_predicted_power(ds_all, pred_df, power_col="predicted", new_var_name=var_name,
                                                 lat_value=lat, lon_value=lon, template_var=f"temp_{m:02d}")
        results_df = pd.DataFrame(all_metrics)
        results_df.to_csv(f"{OUT_ROOT}/results_df_per_lead_month.csv", index=False)
        if not results_df.empty:
            plot_lead_month_skill(results_df, PLOT_DIR)

        LOYO_YEARS = range(2011, 2024)
        if SID in per_sid and per_sid[SID]:
            loyo_preds, loyo_metrics_df = run_lr_loyo_per_lead(per_sid[SID], features, sid=SID, years=LOYO_YEARS)
            loyo_metrics_df.to_csv(f"{OUT_ROOT}/lr_loyo_metrics_per_lead.csv", index=False)
            any_df = next(iter(per_sid[SID].values()))
            loyo_lat = any_df["grid_lat"].iloc[0]
            loyo_lon = any_df["grid_lon"].iloc[0]
            for m, pred_df in loyo_preds.items():
                ds_all = add_predicted_power(ds_all, pred_df, power_col="predicted",
                                             new_var_name=f"loyo_lr_predict_{m:02d}",
                                             lat_value=loyo_lat, lon_value=loyo_lon,
                                             template_var=f"temp_{m:02d}")

            loyo_seasonal_df = build_loyo_seasonal_df(ds_all, lat=REF_LAT, lon=REF_LON,
                                                      years=LOYO_YEARS, window=SEASON_WINDOW)
            loyo_seasonal_df.to_csv(f"{OUT_ROOT}/lr_loyo_seasonal_means.csv", index=False)
            plot_loyo_seasonal_boxplot(loyo_seasonal_df, PLOT_DIR, window=SEASON_WINDOW)
        else:
            print(f"[SKIP] LOYO: SID {SID} not found in per-SID feature data")

        ds_all['time'] = ds_all['time'].astype('datetime64[ms]')
        ds_all.to_netcdf(f"{OUT_ROOT}/ds_all_lead_months.nc", engine="h5netcdf")
        ds_seasonal = create_seasonal_lead_ds(ds_all,
                                              base_vars=("irrad", "temp", "lr_predict", "lgbm_predict", "sarimax_predict"),
                                              year=EVAL_YEAR, window=SEASON_WINDOW, first_lead=FIRST_LEAD, use_season_dim=True)
        ds_seasonal_out = ds_seasonal.copy()
        season_values = np.asarray(ds_seasonal_out["season"].values, dtype="U3")
        ds_seasonal_out = ds_seasonal_out.assign_coords(season=("season", season_values))
        ds_seasonal_out.to_netcdf(f"{OUT_ROOT}/ds_seasonal_{EVAL_YEAR}.nc", engine="h5netcdf")

        MODEL_MAP = {"Linear Regression": "seasonal_lr_predict",
                     "LightGBM": "seasonal_lgbm_predict",
                     "SARIMAX": "seasonal_sarimax_predict"}
        seasonal_metrics = compute_seasonal_metrics(ds_seasonal, lat=REF_LAT, lon=REF_LON, model_map=MODEL_MAP)
        seasonal_metrics.to_csv(f"{OUT_ROOT}/seasonal_metrics_{EVAL_YEAR}.csv", index=False)
        print(seasonal_metrics)
        plot_seasonal_mean_comparison(ds_seasonal, lat=REF_LAT, lon=REF_LON, output_dir=PLOT_DIR, year=EVAL_YEAR,
                                      model_map=MODEL_MAP)
        plot_seasonal_daily_timeseries(ds_seasonal, lat=REF_LAT, lon=REF_LON, output_dir=PLOT_DIR,
                                       model_map=MODEL_MAP)

        plot_seasonal_timeseries_per_model(ds_seasonal, lat=REF_LAT, lon=REF_LON,
                                           output_dir=PLOT_DIR, year=EVAL_YEAR,
                                           models={"Linear Regression": ("seasonal_lr_predict", "#9467BD", "lr"),
                                                   "LightGBM": ("seasonal_lgbm_predict", "#2CA02C", "lgbm"),
                                                   "SARIMAX": ("seasonal_sarimax_predict", "#FF7F0E", "sarimax")})

        plot_seasonal_forecast_vs_climatology(ds_seasonal, ds_all, lat=REF_LAT, lon=REF_LON,
                                              output_dir=PLOT_DIR, year=EVAL_YEAR, window=SEASON_WINDOW,
                                              clim_years=range(2011, EVAL_YEAR),
                                              extra_models={"SARIMAX": ("seasonal_sarimax_predict", "#FF7F0E")})

        for _name, _prefix, _slug in [("Linear Regression", "lr_predict", "lr"), ("LightGBM", "lgbm_predict", "lgbm"), ("SARIMAX", "sarimax_predict", "sarimax"),]:
            plot_monthly_forecast_by_lead(ds_all, lat=REF_LAT, lon=REF_LON, output_dir=PLOT_DIR, pred_prefix=_prefix,
                model_name=_name, slug=_slug, leads=range(1, LEAD_MONTHS + 1), year=EVAL_YEAR, clim_years=range(2011, EVAL_YEAR),
                file_name=(
                    f"monthly_forecast_by_lead_"
                    f"{_slug}_{EVAL_YEAR}.pdf"),)                                      
        print("Pipeline finished.")