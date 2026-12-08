################################################################################################
# Script to calculate hourly hindcast data for solar radiation (with information about hourly cloud cover)
# Script needs datelist from EPISODES, daily hindcast data for solar radiaition 
#     and hourly hindcast data for total cloud cover data as input
# The script contains a main driver function(generate_hourly_irrad) to generate hourly irradiance
# Written by Jan Wandel (DWD)
# Edited by Abhiram Jayaraman
# last update: Feb 2026
################################################################################################

import sys
import datetime
from netCDF4 import Dataset
import numpy as np
import math
import multiprocessing as mp
import time  # Import the time module
from dateutil.relativedelta import relativedelta
import pandas as pd
from sklearn.calibration import Parallel, delayed
import xarray as xr
from pathlib import Path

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

# Function to calculate the start time in days since the reference date
def calculate_start_time(year, month, reference_date):
    current_date = datetime.datetime(year, month, 1)
    delta = current_date - reference_date
    return delta.days *24  

# Function to calculate the end time exactly 6 months after the start date
def calculate_end_time(start_year, start_month, reference_date):
    start_date = datetime.datetime(start_year, start_month, 1)
    
    # Calculate the date 6 months later using relativedelta
    six_months_later = start_date + relativedelta(months=+6)
    
    # Compute the end time in days since the reference date (subtracting 0.5 for mid-day)
    delta_end = six_months_later - reference_date
    return delta_end.days *24-1


#Empirical equations to calculate hourly values from daily mean
def B(day_of_year):
    B1 = 360/365*(day_of_year-81)
    return B1

def EOT(B2):
    EOT1=(9.87*math.sin(math.radians(2*B2))-7.53*math.cos(math.radians(B2))-1.5*math.sin(math.radians(B2)))/60
    return EOT1

def delta(day_of_year):
    delta1 = 23.45 * math.sin(math.radians(360 * (284 + day_of_year) / 365))
    return delta1

def omega(hour):
    omega1 = 15 * (hour - 12)
    return omega1

def omega_s(lat, delta):
    cos_omega_s = -math.tan(math.radians(lat)) * math.tan(math.radians(delta))
    arccos_omega_s = np.degrees(math.acos(cos_omega_s))
    return arccos_omega_s

def G_hourly(G_daily, omega, omega_s):
    G_hourly = (math.pi / 24 * (math.cos(math.radians(omega)) - math.cos(math.radians(omega_s))) /
               (math.sin(math.radians(omega_s)) - (2 * math.pi * omega_s / 360 * math.cos(math.radians(omega_s)))) *
               G_daily * 24)
    return G_hourly
    

def process_day(day_data):
    day, N, lats, lons, variab, variab_cloud, lat_threshold = day_data
    #array to save the hourly data
    G_h_grid_day = np.zeros((24, lats.shape[0], lons.shape[0]))
    G_h_grid_day_clouds = np.zeros((24, lats.shape[0], lons.shape[0]))
    G_h_grid_day_clouds1 = np.zeros((24, lats.shape[0], lons.shape[0]))
    for j in range(lats.shape[0]):
      for k in range(lons.shape[0]):
        # Retrieve variables for this grid point
        variab1 = variab[day, j, k]
        variab_cloud1 = variab_cloud[day*24:(day+1)*24, j, k]
        latsi = lats[j]
        lonsi = lons[k]
        # Latitude threshold check (move outside the hourly loop)
        if latsi >= lat_threshold:  
            latsi = lat_threshold
            
        delta1 = delta(day + N)
        B1 = B(day + N)
        EOT1 = EOT(B1)
        RAST1 = 4 / 60 * lonsi  # Calculate RAST only once
        #Calculate the hourly values
        for i in range(24):
            AST1 = i + EOT1 + RAST1
            omega1 = omega(AST1)
            omega_s1 = omega_s(latsi, delta1)
            G_h_grid_day[i, j, k] = G_hourly(variab1, omega1, omega_s1)  
            if G_h_grid_day[i, j, k] >= 0 and G_h_grid_day[i, j, k] < 100000: 
              G_h_grid_day_clouds[i, j, k] = G_h_grid_day[i, j, k] * (1 - 0.5 * variab_cloud1[i])  #include cloud cover data
            elif G_h_grid_day[i, j, k] < 0 and G_h_grid_day[i, j, k] >= -100000:
              G_h_grid_day_clouds[i, j, k] = 0
            else: 
              G_h_grid_day_clouds[i, j, k] = 1e+20

        # Calculate daily mean adjustment
        G_h_grid_daymean = variab1 / np.mean(G_h_grid_day_clouds[0:23, j, k])  if np.mean(G_h_grid_day_clouds[0:23, j, k]) > 0 or np.mean(G_h_grid_day_clouds[0:23, j, k]) < 0  else 0

        # Apply the adjustment factor
        for i in range(24):
            G_h_grid_day_clouds1[i, j, k] = G_h_grid_day_clouds[i, j, k] * G_h_grid_daymean

    G_h_grid_day_clouds1[G_h_grid_day_clouds1 > 100000] = 1e+20    #set high values to 1e20 
    G_h_grid_day_clouds1[G_h_grid_day_clouds1 < -100000] = 1e+20   #set low values to 1e20
    G_h_grid_day_clouds1[G_h_grid_day_clouds1 < 0] = 0   #set negative values to zero
    return day, G_h_grid_day_clouds1

def process_combination(Jahre, month, ensemble, episodes_dir, episodes_dir_cloud_hourly, output_dir, var, var_cloud, save_nc=False):

    #Calculate different date variables
    datedata = []
    date1 = datetime.date(Jahre, month, 1)
    date2 = date1 + relativedelta(months=+6) - datetime.timedelta(days=1)
    delta_days = (date2 - date1).days + 1
    for dd in range(delta_days):
        datedata.append(str(date1 + datetime.timedelta(days=dd))[:4] +
                        str(date1 + datetime.timedelta(days=dd))[5:7] +
                        str(date1 + datetime.timedelta(days=dd))[8:10])
    start_date_str = f"{Jahre}{month:02d}01"
    end_month = (month + 5 - 1) % 12 + 1  # Correctly calculate the end month
    end_year = Jahre + (month + 5 - 1) // 12  # Adjust for year overflow
    end_day = (date1 + relativedelta(months=+6) - datetime.timedelta(days=1)).day  # Get the correct last day
    end_date_str = f"{end_year}{end_month:02d}{end_day:02d}"
    
    ###########################################################################################################################
    ## Create a new NetCDF file to save the modified data (adjust file name if wanted)
    ###########################################################################################################################
    out_dir = Path(output_dir) / f"{Jahre}" / f"{month:02d}"
    out_dir.mkdir(parents=True, exist_ok=True)
    ofile_path = out_dir/f"rsds_hour_GCFS21--epi2022--0075x005_shc{start_date_str}_{ensemble}_{start_date_str}-{end_date_str}.nc"
    
    if ofile_path.exists():
        logger.info(f"File {ofile_path} already exists. Skipping processing for Year={Jahre}, Month={month:02d}, Ensemble={ensemble}")
        return None # Return the existing dataset if the file already exists
    
    ###############################################################################################################################################
    ### read the hindcast data (update file path and properties of file (if they changed)
    ################################################################################################################################################
    file_path = f"{episodes_dir}/{Jahre}/{month:02d}/{var}_day_GCFS21--DWD-EPISODES2022--DE-0075x005_shc{start_date_str}_{ensemble}_{start_date_str}-{end_date_str}.nc"
    ncu = Dataset(file_path, 'r')
    variab = np.array(ncu[var][:, :, :])
    lats = np.linspace(47.025, 55.475, 170)
    lons = np.linspace(5.0375, 15.987499999999999, 147)
    
    ###################################################################################################################################################
    ### Read cloud forecast data
    ####################################################################################################################################################
    file_path = f"{episodes_dir_cloud_hourly}/{Jahre}/{month:02d}/total_cloud_cover_hourly_GCFS21--epi2022--DE-0075x005_shc{start_date_str}_{ensemble}_{start_date_str}-{end_date_str}.nc"
    ncu = Dataset(file_path, 'r')
    variab_cloud = np.array(ncu['tcc'][:, :, :])
    
    #Prepare output data by setting up an empty array
    G_h_grid = np.zeros((24 * len(datedata), lats.shape[0], lons.shape[0]))
    N_values_months = [1, 32, 60, 91, 121, 152, 182, 213, 244, 274, 305, 335]
    N = N_values_months[month-1]  #elpased days in the year. starts with 1. Selects the start value for a given start month
    lat_threshold = 66.0 #cut off latitude for the empiral quations. Only important if the script is applied to data >66N
    print(N)
    print(datedata)
    
    # Prepare data for multiprocessing
    day_data_list = [(day, N, lats, lons, variab, variab_cloud, lat_threshold) for day in range(len(datedata))]

    for day_data in day_data_list:
        day, G_h_grid_day = process_day(day_data)
        G_h_grid[day * 24:(day + 1) * 24, :, :] = G_h_grid_day

    print(G_h_grid.mean())

    reference_date = datetime.datetime(1949, 12, 1)
    # Calculate start time for the current year and month
    start_time = calculate_start_time(Jahre, month, reference_date)
    # Calculate end time exactly 6 months later
    end_time = calculate_end_time(Jahre, month, reference_date) 
    # Calculate the number of time steps (days) between start and end time
    #length_col_2 = int(end_time - start_time)+1  # Length of the six-month period   
    total_hours = int(end_time - start_time) + 1
    # Create a time array for the six-month period
    time_values = pd.date_range(
    start=reference_date + datetime.timedelta(hours=start_time),
    periods=total_hours,
    freq="h"
    )
    
    ds = xr.Dataset(
        {'rsds': (('time', 'Lat', 'Lon'), G_h_grid)},
        coords={
            'time': time_values,
            'Lat': lats,
            'Lon': lons
        }
    )
    
    if save_nc:
        ofile = Dataset(ofile_path, 'w', format='NETCDF4')
        ############################################################################################################################

        # Create dimensions
        ofile.createDimension('time', len(datedata) * 24)
        ofile.createDimension('lat', lats.shape[0])
        ofile.createDimension('lon', lons.shape[0])
        ofile.createDimension('nv4', 4)

        # Create coordinate variables
        latitudes = ofile.createVariable('lat', 'f8', ('lat',))
        longitudes = ofile.createVariable('lon', 'f8', ('lon',))
        times = ofile.createVariable('time', 'f8', ('time',))

        # Define coordinate variable values
        latitudes[:] = lats
        longitudes[:] = lons
        latitudes.units = 'degrees_north'
        longitudes.units = 'degrees_east'
        # Define the reference date (start of calendar)
        reference_date = datetime.datetime(1949, 12, 1)
        # Calculate start time for the current year and month
        start_time = calculate_start_time(Jahre, month, reference_date)
        # Calculate end time exactly 6 months later
        end_time = calculate_end_time(Jahre, month, reference_date) 
        # Calculate the number of time steps (days) between start and end time
        #length_col_2 = int(end_time - start_time)+1  # Length of the six-month period   
        total_hours = int(end_time - start_time) + 1
        # Create a time array for the six-month period
        times[:] = np.arange(start_time, start_time + total_hours, 1)
        # Assign units and calendar attributes
        times.units = f'hours since 1949-12-01T00:00:00Z' #1949-12-01 00:00:00.0'
        times.calendar = 'proleptic_gregorian' #'gregorian'

        # Create data variable
        rsds = ofile.createVariable('rsds', 'f4', ('time', 'lat', 'lon'))
        rsds.setncattr('standard_name', 'surface_downwelling_shortwave_flux_in_air')
        rsds.setncattr('long_name', 'Surface Downwelling Shortwave Radiation')
        rsds.setncattr('units', 'W m-2')
        rsds.setncattr('missing_value', 1.e+20)
        rsds.setncattr('CoordinateSystems', "LatLonCoordinateSystem ProjectionCoordinateSystem")
        rsds[:] = G_h_grid[:]
        
        # Set global attributes
        ofile.setncattr('CDI', "Climate Data Interface version 2.3.0 (https://mpimet.mpg.de/cdi)")
        ofile.setncattr('Conventions', "CF-1.4")
        ofile.setncattr('source', "DWD-EPISODES2022")
        ofile.setncattr('institution', "Deutscher Wetterdienst")
        ofile.setncattr('contact', "klima.Offenbach@dwd.de")
        ofile.setncattr('references', "https://www.dwd.de/klimavorhersagen; https://www.dwd.de/episodes")
        ofile.setncattr('further_info_url', "https://www.dwd.de/klimavorhersagen; https://www.dwd.de/episodes")
        ofile.setncattr('institute_id', "DWD")
        ofile.setncattr('model_id', "DWD-EPISODES2022")
        ofile.setncattr('initialization_method', "1")
        ofile.setncattr('physics_version', "1")
        ofile.setncattr('rcm_version_id', "v1-r1")
        ofile.setncattr('predictor_data', "NCARv1")
        ofile.setncattr('predictor_spatial_resolution', "0.75deg")
        ofile.setncattr('predictor_typical_domain_size', "10W30E/40N60N")
        ofile.setncattr('predictor_lonrange', "10degW30degE")
        ofile.setncattr('predictor_latrange', "40degN60degN")
        ofile.setncattr('predictor_number_eofs', "NA")
        ofile.setncattr('predictor_temporal_resolution', "hourly")
        ofile.setncattr('predictor_names', "zg1000, zg850, zg700, ta1000, ta850, ta700, hur1000, hur850, hur700")
        ofile.setncattr('observation_version', "HYRAS-v4.0")
        ofile.setncattr('project_id', "preop_seasonal")
        ofile.setncattr('domain', "DE-5")
        ofile.setncattr('licence', "The Deutscher Wetterdienst (DWD) is the producer of the data. The General Terms and Conditions of Business and Delivery apply for services provided by DWD (http://www.dwd.de/EN/service/terms/terms.html).")
        ofile.setncattr('realization', "1")
        ofile.setncattr('product', "output")
        ofile.setncattr('frequency', "hourly")
        ofile.setncattr('cmor_version', "2.9.1")
        ofile.setncattr('terms_of_use', "https://www.dwd.de/EN/service/terms/terms_node.html")
        ofile.setncattr('creation_date', "2022-08-03T16:01:35Z")
        ofile.setncattr('tracking_id', "eeaf01c6-b58b-48a7-bcc6-9c7af2504fbd")
        ofile.setncattr('CDO', "Climate Data Operators version 2.3.0 (https://mpimet.mpg.de/cdo)")
        ofile.setncattr('NCO', "netCDF Operators version 5.1.9 (Homepage = http://nco.sf.net, Code = http://github.com/nco/nco, Citation = 10.1016/j.envsoft.2008.03.004)")
        # Close the new NetCDF file
        ofile.close()
        # Close the original dataset
    ncu.close()

    return ds

data_set_irrad = []

###################################################################################################
## MAIN FUNCTION: Generation of hourly surface downwelling shortwave radiation (RSDS)
###################################################################################################
## This function serves as the main driver routine of the script. It controls the generation
## of hourly solar irradiance hindcast data from daily EPISODES RSDS input and hourly total
## cloud cover information.
def generate_hourly_irrad(base_dir, years, ensemble_count, ensemble, starting_month=None, all_month=False, SAVE_NC=False):
    """
        Parameters
        ----------
        base_dir : str or pathlib.Path
            Base directory containing all required input and output subdirectories.
            Expected subfolders include:
            - `esgf/` for daily EPISODES hindcast RSDS data
            - `ERA5_extracted/interpolated_hourly_tcc/` for hourly cloud cover data
            - `ERA5_extracted/generated_hourly_irrad/` for output files

        years : iterable of int
            Years to be processed (e.g., `range(1990, 1995)`).

        ensemble_count : int
            Number of ensemble members to process.
            Ensemble names are generated automatically as `r1i1p1` to `rNi1p1`.

        starting_month : iterable of int, optional
            List or range of starting months (1-12) for which a 6-month hindcast period
            will be generated. Required if `all_month=False`.

        all_month : bool, default False
            If True, all months (January-December) are processed automatically.
            If False, `starting_month` must be provided.

        SAVE_NC : bool, default False
            If True, the generated hourly irradiance data are saved as NetCDF files
            to disk. If False, results are returned as xarray Datasets only.

        Returns
        -------
        data_set_irrad : list of xarray.Dataset
            A list of xarray Datasets containing hourly RSDS data with dimensions:
            - `time` : hourly time steps covering a 6-month period
            - `Lat`  : latitude grid
            - `Lon`  : longitude grid

            Each dataset corresponds to one combination of year, starting month,
            and ensemble member.

        Notes
        -----
        - Each starting month produces a continuous 6-month hourly time series.
        - Solar geometry calculations include equation of time, solar declination,
          hour angle, and latitude-dependent sunset hour angle.
        - Hourly irradiance values are adjusted using ERA5-based total cloud cover.
        - Daily mean consistency is enforced by rescaling hourly values to match
          the original daily RSDS input.
        """
    xr.Dataset()  # Ensure xarray is imported and available
    if all_month:
        months = range(1, 13)
    else:
        if starting_month is None:
            raise ValueError("Provide starting_month if all_month=False")
        months = starting_month

    ensembles = [f"r{i}i1p1" for i in range(1, ensemble_count + 1)] # Dynamically generate ensembles r1i1p1 to r30i1p1
    episodes_dir = Path(base_dir) / "esgf"
    episodes_dir_cloud_hourly = Path(base_dir) / "ERA5_extracted" / "interpolated_hourly_tcc"
    output_dir = Path(base_dir) / "HourlyIrradResults"
    var = 'rsds'
    var_cloud = 'tcc'
    ###################################################################################################################################
    for Jahre in years:
        for month in months:
            logger.info(
            f"Processing Year={Jahre}, Month={month:02d}, Ensemble={ensemble}"
            )
            irrad = process_combination(Jahre, month, ensemble, episodes_dir, episodes_dir_cloud_hourly, output_dir, var, var_cloud, save_nc=SAVE_NC)
            if irrad is not None:
                data_set_irrad.append(irrad)
    return data_set_irrad



base_dir = "/datastorage/users/Projekte/grib_data/LongCast"
years = range(1990, 2020) 
ensemble_count = 30
all_month = True
SAVE_NC = True

ensemble_id = int(sys.argv[1])
ensemble_name = f"r{ensemble_id}i1p1"

logger.info(f"Starting processing for ensemble {ensemble_name}")

datasets = generate_hourly_irrad(
    base_dir=base_dir,
    years=years,
    ensemble_count=ensemble_count,
    ensemble=ensemble_name,
    all_month=all_month,
    SAVE_NC=SAVE_NC
)
