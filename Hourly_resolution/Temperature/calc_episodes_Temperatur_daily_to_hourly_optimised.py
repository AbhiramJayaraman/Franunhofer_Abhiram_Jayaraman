# In this code it clear the memory after processing each month to avoid memory overflow.

################################################################################################
# Script to calculate hourly hindcast data for temperature
# Script needs hindcast data for tasmin and tasmax as input
# The script contains a main driver function(generate_hourly_temp) to generate hourly temperature
# Written by Jan Wandel (DWD) 
# Edited by Abhiram Jayaraman 
# last update: August 2025
################################################################################################

import numpy as np
import xarray as xr
import pandas as pd
from datetime import timedelta
from pathlib import Path
import calendar
from netCDF4 import Dataset
from multiprocessing import Pool
import datetime
from dateutil.relativedelta import relativedelta
import logging
import sys

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout)
    ]
)

logger = logging.getLogger(__name__)

# Sunrise, Sunset, and Peak Temperature Times by Month (Local Time)
MONTHLY_TIMES_LOCAL = {
    1: {'sunrise': 7.5, 'sunset': 16, 'peak_temp': 13, 'utc_offset': 1},  # January (CET)
    2: {'sunrise': 7, 'sunset': 17, 'peak_temp': 14, 'utc_offset': 1},   # February (CET)
    3: {'sunrise': 6, 'sunset': 18, 'peak_temp': 15, 'utc_offset': 1},   # March (CET)
    4: {'sunrise': 5.5, 'sunset': 20, 'peak_temp': 16, 'utc_offset': 2}, # April (CEST)
    5: {'sunrise': 5, 'sunset': 21, 'peak_temp': 17, 'utc_offset': 2},   # May (CEST)
    6: {'sunrise': 4.5, 'sunset': 21.5, 'peak_temp': 18, 'utc_offset': 2}, # June (CEST)
    7: {'sunrise': 5, 'sunset': 21, 'peak_temp': 17.5, 'utc_offset': 2}, # July (CEST)
    8: {'sunrise': 5.5, 'sunset': 20.5, 'peak_temp': 17, 'utc_offset': 2}, # August (CEST)
    9: {'sunrise': 6.5, 'sunset': 19, 'peak_temp': 16, 'utc_offset': 2}, # September (CEST)
    10: {'sunrise': 7, 'sunset': 18, 'peak_temp': 15, 'utc_offset': 1},  # October (CET)
    11: {'sunrise': 7.5, 'sunset': 16.5, 'peak_temp': 14, 'utc_offset': 1}, # November (CET)
    12: {'sunrise': 8, 'sunset': 16, 'peak_temp': 13, 'utc_offset': 1},  # December (CET)
}

# Function to calculate the start time in days since the reference date
def calculate_start_time(year, month, reference_date):
    current_date = datetime.datetime(year, month, 1)
    delta = current_date - reference_date
    return delta.days * 24  

# Function to calculate the end time exactly 6 months after the start date
def calculate_end_time(start_year, start_month, reference_date):
    start_date = datetime.datetime(start_year, start_month, 1)
    
    # Calculate the date 6 months later using relativedelta
    six_months_later = start_date + relativedelta(months=+6)
    
    # Compute the end time in days since the reference date (subtracting 0.5 for mid-day)
    delta_end = six_months_later - reference_date
    return delta_end.days * 24
    
def generate_hourly_profile(tasmin, tasmax, tasmin_next, tasmin_prev, month, utc_offset, is_first_day, prev_day_peak_temp=None):
    """
    Generate a smooth 24-hour diurnal temperature profile with proper handling for the first day
    and continuity to the next day's minimum.
    """
    hours = np.arange(0, 24)  # UTC hours
    local_times = MONTHLY_TIMES_LOCAL[month]

    # Convert local times to UTC
    sunrise = (local_times['sunrise'] - utc_offset) % 24
    sunset = (local_times['sunset'] - utc_offset) % 24
    peak_temp = (local_times['peak_temp'] - utc_offset) % 24

    # Adjust for day wrapping
    if sunset < sunrise:
        sunset += 24
    if peak_temp < sunrise:
        peak_temp += 24

    # Define key temperature values
    amplitude = (tasmax - tasmin) / 2.0
    mean_temp = (tasmax + tasmin) / 2.0

    temp_hourly = np.zeros_like(hours, dtype=np.float32)

    # 1. Pre-Sunrise: Handle first day separately
    if is_first_day:
        # For the first day, use tasmin directly for pre-sunrise hours
        pre_sunrise = hours < sunrise
        temp_hourly[pre_sunrise] = tasmin  # Correctly use tasmin for the first day
    else:
        # For subsequent days, interpolate from the previous day's peak temp to the current day's tasmin
        pre_sunrise = hours < sunrise
        time_since_midnight = hours[pre_sunrise]
        pre_sunrise_duration = sunrise
        if is_first_day or prev_day_peak_temp is None:
            # Use tasmin directly for the first day or if prev_day_peak_temp is unavailable
            temp_hourly[pre_sunrise] = tasmin
        else:
            # Pre-sunrise interpolation using previous day's peak temp
            temp_hourly[pre_sunrise] = prev_day_peak_temp + (tasmin - prev_day_peak_temp) * (time_since_midnight / pre_sunrise_duration)


    # Warming Phase: Sunrise to Peak Temperature
    warming_phase = (hours >= sunrise) & (hours < peak_temp % 24)
    time_since_sunrise = hours[warming_phase] - sunrise
    duration_warming = peak_temp - sunrise

    # Linear increase from sunrise minimum to peak temperature
    temp_hourly[warming_phase] = tasmin + (tasmax - tasmin) * (time_since_sunrise / duration_warming)
    
    # 3. Cooling Phase: Peak Temperature to Next Day's Minimum
    cooling_phase1 = (hours < sunrise)
    total_cooling_duration1 = (24 - peak_temp + sunrise) % 24
    time_since_peak1 = (hours[cooling_phase1] - peak_temp) % 24
    temp_hourly[cooling_phase1] = (
        tasmax
        + (tasmin - tasmax) * np.sin((time_since_peak1 * np.pi) / (2 * total_cooling_duration1))
    )
    # Cooling Phase: Peak Temperature to Next Day's Minimum
    cooling_phase2 = (hours >= peak_temp) 
    total_cooling_duration2 = (24 - peak_temp + sunrise) % 24
    time_since_peak2 = (hours[cooling_phase2] - peak_temp) % 24
    temp_hourly[cooling_phase2] = tasmax + (tasmin_next - tasmax) * np.sin((time_since_peak2 * np.pi) / (2 * total_cooling_duration2))

    # Ensure we don't overshoot values
    return np.clip(temp_hourly, min(tasmin_prev, tasmin, tasmin_next), tasmax)


def process_day(args):
    # Unpack arguments
    (t_idx, tasmin_day, tasmax_day, tasmin_next_day, tasmin_prev_day, month, utc_offset, lat_size, lon_size, time, prev_day_peak_temp) = args

    # Initialize the 3D array to hold the hourly temperature for this day
    hourly_temp = np.zeros((24, lat_size, lon_size))

    # Placeholder for peak temperature (used for adjusting the next day's cooling phase)
    current_day_peak_temp = None

    for i in range(lat_size):
        for j in range(lon_size):
            # Get tasmin and tasmax for each grid point
            grid_tasmin = tasmin_day[i, j]
            grid_tasmax = tasmax_day[i, j]
            grid_tasmin_next = tasmin_next_day[i, j]
            grid_tasmin_prev = tasmin_prev_day[i, j]

            # Skip grid points with NaN data
            if np.isnan(grid_tasmin) or np.isnan(grid_tasmax) or np.isnan(grid_tasmin_next):
                hourly_temp[:, i, j] = np.nan
                continue
            
            is_first_day = (t_idx == 0)

            # Generate hourly profile for this grid point
            hourly_profile = generate_hourly_profile(
                grid_tasmin, grid_tasmax, grid_tasmin_next, grid_tasmin_prev,
                month, utc_offset, is_first_day
            )
            
            # Store the hourly profile
            hourly_temp[:, i, j] = hourly_profile

            # Record the peak temperature (this assumes peak is tasmax, adjust if needed)
            if current_day_peak_temp is None:
                current_day_peak_temp = grid_tasmax

    # Return the computed hourly temperature and the peak temperature
    return hourly_temp, current_day_peak_temp



def process_to_hourly(tasmin_file, tasmax_file, start_year, start_month):
    # Load tasmin and tasmax data
    GERMANY_BOUNDS = {
        "lat_min": 47.2,
        "lat_max": 55.1,
        "lon_min": 5.9,
        "lon_max": 15.0,
    }
    ds_min = xr.open_dataset(tasmin_file)
    ds_max = xr.open_dataset(tasmax_file)

    # Subset to Germany
    ds_min = ds_min.sel(
        lat=slice(GERMANY_BOUNDS["lat_min"], GERMANY_BOUNDS["lat_max"]),
        lon=slice(GERMANY_BOUNDS["lon_min"], GERMANY_BOUNDS["lon_max"]),
    )

    ds_max = ds_max.sel(
        lat=slice(GERMANY_BOUNDS["lat_min"], GERMANY_BOUNDS["lat_max"]),
        lon=slice(GERMANY_BOUNDS["lon_min"], GERMANY_BOUNDS["lon_max"]),
    )

    # Extract numpy arrays AFTER subsetting
    tasmin = ds_min['tasmin'].values
    tasmax = ds_max['tasmax'].values
    time = ds_min['time'].values
    lat = ds_min['lat'].values
    lon = ds_min['lon'].values

    lat_size = len(lat)
    lon_size = len(lon)
    hourly_steps = len(time) * 24
    temp_hourly = np.zeros((hourly_steps, lat_size, lon_size))

    hourly_times = []
    idx = 0

    # Prepare arguments for multiprocessing
    tasks = []
    prev_day_peak_temp = None  # Initial value for the first day's peak temperature
    for t_idx in range(len(time)):
        date = pd.to_datetime(time[t_idx])  # Get date
        month = date.month
        utc_offset = MONTHLY_TIMES_LOCAL[month]['utc_offset']
        
        # Define tasmin_prev and tasmin_next for the current day
        if t_idx > 0:
            tasmin_prev = tasmin[t_idx - 1]  # tasmin of the previous day
        else:
            tasmin_prev = tasmin[t_idx]  # For the first day, use the current day's tasmin as previous
        
        if t_idx < len(time) - 1:
            tasmin_next = tasmin[t_idx + 1]  # tasmin of the next day
        else:
            tasmin_next = tasmin[t_idx]  # For the last day, use the current day's tasmin as next
        
        # Prepare arguments for processing
        tasks.append((t_idx, tasmin[t_idx], tasmax[t_idx], tasmin_next, tasmin_prev, month, utc_offset, lat_size, lon_size, time, prev_day_peak_temp))

    # Use multiprocessing Pool to parallelize the computation
    with Pool() as pool:
        results = pool.map(process_day, tasks)
    
    # Collect results and create hourly timestamps
    for t_idx, (temp_day, current_day_peak_temp) in enumerate(results):
        temp_hourly[idx:idx + 24, :, :] = temp_day
        day_start = pd.to_datetime(time[t_idx])  # Get start of the day
        for h in range(24):
            hourly_times.append(day_start + timedelta(hours=h))
        idx += 24
    
        # Update prev_day_peak_temp for the next iteration
        prev_day_peak_temp = current_day_peak_temp

        
    # Check for data consistency
    if len(hourly_times) != temp_hourly.shape[0]:
        raise ValueError("Mismatch between hourly times and temp_hourly steps")
    
    # --------------------------
    # Force time axis to 00:00 start and 23:00 end using start/end time functions
    # --------------------------
    reference_date = datetime.datetime(1949, 12, 1)
    start_time = calculate_start_time(start_year, start_month, reference_date)
    end_time = calculate_end_time(start_year, start_month, reference_date)
    total_hours = int(end_time - start_time)

    hourly_times = pd.date_range(
        start=datetime.datetime(start_year, start_month, 1),
        periods=total_hours,
        freq="h"
    )

    return temp_hourly, hourly_times, lat, lon



dataset_list = []

################################################################################################
## MAIN FUNCTION: Generation of hourly near-surface air temperature
##
## This function is the main driver routine of the script for generating hourly
## temperature hindcast data from daily minimum (tasmin) and maximum (tasmax)
## EPISODES input data.
#################################################################################################
def generate_hourly_temp(base_dir, years, ensemble, starting_month=None, all_month=False,SAVE_NC=False):
    """
    Process temperature data into hourly format.

    Parameters:
    - base_dir: Path to base directory.
    - starting_months: List of months to process (e.g. [1, 4, 7]).
    - all_month: If True, processes all 12 months (1-12).
    - years: Range of years to process (e.g. range(1990, 1992)).
    - ensemble_count: Number of ensembles (e.g. 4 → r1i1p1 to r4i1p1).

    Output:
    - A list of xarray.Dataset objects containing hourly temperature data
    - Optionally, NetCDF files stored on disk

    Notes
    -----
    - Each starting month produces a continuous 6-month hourly time series.
    - Diurnal temperature profiles are generated based on monthly sunrise,
      sunset, and peak temperature times.
    - Temporal continuity between consecutive days is enforced.
    - Data are processed and released ensemble-wise and month-wise to
      prevent memory overflow.
    - Optional NetCDF output is supported.
    - IMPORTANT: When calling this function from another script, wrap the
      execution in a `if __name__ == "__main__":` block if multiprocessing
      is used.

    Example
    -------
    from hourly_generator import generate_hourly_temp

    if __name__ == "__main__":
        base_dir = "/path/to/data"
        years = range(1990, 1992)
        ensemble_count = 30

        generate_hourly_temp(
            base_dir,
            years,
            ensemble_count,
            starting_month=[1],
            all_month=False
        )
    """
     
    base_dir = Path(base_dir)
    output_dir = Path("/datastorage/users/Projekte/grib_data/LongCast/HourlyTempResults")
    #output_dir.mkdir(parents=True, exist_ok=True)


    if all_month:
        months = range(1, 13)
    else:
        if starting_month is None:
            raise ValueError("Provide starting_month if all_month=False")
        months = starting_month

    # ensembles = [f"r{i}i1p1" for i in range(1, ensemble_count + 1)]

    for year in years:  # starting month
        for m in months:
            start_month = f"{m:02d}"
            start_month_path = base_dir / f"{year}" / start_month
            if not start_month_path.exists():
                continue
            
            # Calculate 6-month range
            end_date = datetime.date(year, m, 1) + relativedelta(months=5)
            end_month = f"{end_date.month:02d}"
            end_day = str(calendar.monthrange(end_date.year, end_date.month)[1])
            next_year = end_date.year
            # SKipping logic
            month_str = f"{int(start_month):02d}"
            out_dir = Path(output_dir) / f"{year}" / f"{month_str}"
            nc_filename = f"temperature_{ensemble}_{year}_month_{month_str}.nc"
            nc_path = out_dir / nc_filename
            if nc_path.exists():
                logger.info(f"File {nc_path} already exists. Skipping processing for Year={year}, Month={m:02d}, Ensemble={ensemble}")
                continue # Return the existing dataset if the file already exists
            
            logger.info(f"\nProcessing {ensemble} for {year}-{start_month}...")
                # Process only this ensemble
            
            ensemble_data = process_single_ensemble(
                start_month_path, year, next_year, start_month, end_month, end_day, ensemble
            )
            if not ensemble_data:
                logger.info(f"No data for {ensemble} {year}-{start_month}, skipping.")
                continue

            # Save or get DataFrame
            ds_1 = save_single_ensemble_to_nc_or_ds(year, start_month, ensemble, ensemble_data, output_dir, save_nc=SAVE_NC)
            dataset_list.append(ds_1)
            logger.info(f"Finished ensemble {ensemble} for {year}-{start_month}...", )
            
    return dataset_list


def process_single_ensemble(start_month_path, year, next_year, start_month, end_month, end_day, ensemble):
    """
    Process one ensemble for a given month and year.
    Returns a list of tuples: (temp_hourly, hourly_times, lat, lon)
    """
    start_date = f"{year}{start_month}01"
    end_date_str = f"{next_year}{end_month}{end_day}"

    tasmin_file = start_month_path / f"tasmin_day_GCFS21--DWD-EPISODES2022--DE-0075x005_shc{start_date}_{ensemble}_{start_date}-{end_date_str}.nc"
    tasmax_file = start_month_path / f"tasmax_day_GCFS21--DWD-EPISODES2022--DE-0075x005_shc{start_date}_{ensemble}_{start_date}-{end_date_str}.nc"

    if not tasmin_file.exists() or not tasmax_file.exists():
        print(f" Missing input files for {ensemble} in {year}-{start_month}")
        return None

    print(f"Processing {tasmin_file.name}")
    temp_hourly, hourly_times, lat, lon = process_to_hourly(str(tasmin_file), str(tasmax_file), int(year), int(start_month))
    return [(temp_hourly, hourly_times, lat, lon)]


def save_single_ensemble_to_nc_or_ds(year, month, ensemble, ensemble_data, output_dir, save_nc=False):
    """
    Convert one ensemble's processed data into a DataFrame and optionally save as nc.
    Returns the DataFrame if save_nc=False.
    """
    all_data, all_times = [], []
    for temp_hourly, hourly_times, lat, lon in ensemble_data:
        all_data.append(temp_hourly)
        all_times.extend(hourly_times)

    data_array = np.concatenate(all_data, axis=0)
    combined_times = pd.to_datetime(all_times)

    ds = xr.Dataset(
        data_vars={"temperature": (['time', 'lat', 'lon'], data_array)},
        coords={"time": combined_times, "lat": lat, "lon": lon}
    )
    print("Dataset is created")

    if save_nc:
        month_str = f"{int(month):02d}"
        out_dir = Path(output_dir) / f"{year}" / f"{month_str}"
        out_dir.mkdir(parents=True,exist_ok=True)
        nc_filename = f"temperature_{ensemble}_{year}_month_{month_str}.nc"
        nc_path = out_dir / nc_filename
        ds.to_netcdf(nc_path)
        logger.info(f" Saved {ensemble} → {nc_path}")
        
    return ds #if not save_nc else None


# def run_generate_hourly_temp(base_dir, years, ensemble_count, starting_month=None, all_month=False, SAVE_NC=True):
#     from multiprocessing import freeze_support, set_start_method
#     freeze_support()
#     try:
#         set_start_method("spawn", force=True)
#     except RuntimeError:
#         pass  # method already set
#     generate_hourly_temp(base_dir, years, ensemble_count, starting_month, all_month, SAVE_NC)


if __name__ == "__main__":
    import sys
    ensemble_id = int(sys.argv[1])  # from SLURM array
    
    ensemble = f"r{ensemble_id}i1p1"
    
    base_dir = r"/datastorage/users/Projekte/grib_data/LongCast/esgf/"
    years = range(1990, 2025)
    all_month = True
    generate_hourly_temp(base_dir, years, ensemble, all_month=all_month, SAVE_NC=True)