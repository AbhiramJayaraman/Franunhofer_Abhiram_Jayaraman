#!/usr/bin/env python3
# -*- coding: utf-8 -*-

################################################################################################
# Script to calculate hourly hindcast data for total cloud cover
# Script needs datelist from EPIOSEDES and total cloud cover data from ERA5 as input
# Written by Jan Wandel (DWD) 
# last update: March 2025
################################################################################################

import netCDF4 as nc
from netCDF4 import Dataset
import datetime
import numpy as np
import pandas as pd
import os
import time
import calendar
from multiprocessing import Pool
from dateutil.relativedelta import relativedelta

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

################################################################################################
### Define dependend on input data from reanalysis
################################################################################################
# Cloud cover
lats_tcc = np.linspace(47.2, 55.1, 28)  # 28 latitude points
lons_tcc = np.linspace(5.9, 15.0, 39)   # 39 longitude points
var_tcc = 'tcc'
Rea_dir_tcc = '/mnt/users/Projekte/grib_data/LongCast/ERA5_extracted/Total_Cloud_Cover'
#################################################################################################

# Define the function to be executed in parallel. The function is run for each forecast year and ensemble member (forecast initial month needs to be set below)
def process_member(args):
    Jahre, member, start_month = args

    print(args)
    
    ##################################################################################################
    ######## Write data for specific forecast month (renalysis data) and specify paths for output and episodes input
    ##################################################################################################
    # Configuration for months
    month = start_month  # Start month as integer
    month1 = f"{month:02d}" # Start month as string (two digits)
    month2_int = month + 5 
    if month2_int > 12:
        month2_int -= 12
        Jahre1 = Jahre + 1
    else:
        Jahre1 = Jahre    
    month2 = f"{month2_int:02d}" # End month as string (two digits)
    day_month2 = str(calendar.monthrange(Jahre1, month2_int)[1])  # Last day of the end month (28,29,30, or 31)
    start_year_reanalysis = 1979
    end_year_reanalysis = 2018
    # Create directory if it doesn't exist
    output_dir_tcc = f'/mnt/users/Projekte/grib_data/LongCast/ERA5_extracted/calculated_episodes_tcc/{Jahre}/{month1}/'
    if not os.path.exists(output_dir_tcc):
        os.makedirs(output_dir_tcc, exist_ok=True)
    #Read Episodes file
    Episodes_dat = f'/mnt/users/Projekte/grib_data/LongCast/DWD_Dateien_etc/EPISODES_Umsortierdatei/svh2020{month1}01/WG/GCFS21-r{member}i1p1-shc{Jahre}{month1}01/v01/'
    dat = 'LeadSeries.dat'
    df = pd.read_csv(f'{Episodes_dat}/{dat}', delim_whitespace=True, header=None)
    ######################################################################################################

    #Create empty array where wind speed forecast data will be saved later
    length_col_1 = len(df[0])
    tcc = np.zeros((length_col_1*24, lats_tcc.shape[0], lons_tcc.shape[0])) 

    #Loop over all years of ERA5 reanalysis data to check if a day in a given year is used for a date in the forecast file
    for years in range(start_year_reanalysis, end_year_reanalysis + 1):
        datedata = []
        for yyyy in range(years, years + 1):
            date1 = datetime.date(yyyy, 1, 1)
            date2 = datetime.date(yyyy, 12, 31)
            delta_1 = date2 - date1
            for dd in range(delta_1.days + 1):
                current_date = date1 + datetime.timedelta(days=dd)
                formatted_date = current_date.strftime('%d.%m.%Y')
                datedata.append(formatted_date)

        lendatedata = len(datedata)
        #save all dates for a given year that contribute to the final forecast file (i.e. if 1999 is analysed, 19.11.99 and 29.11.99 could make up the days 04.11.90 and 19.11.90 in the final forecast file)
        dates_ending = df[df[3].str.endswith(str(years))]
        #get the index of the day in the final forecast file (i.e. if 04.11.90 and 19.11.90 are filled, then the index would be 3 and 18, respectively)
        indices_ending = df.index[df[3].str.endswith(str(years))].tolist()
        #match the index together with the date from the given year (i.e. 3 and 19.11.99; 18 and 29.11.99)
        entries = df[3].iloc[indices_ending]

        #Save the index of the dates in the given year (i.e. 322 for 19.11.99 and 332 for 29.11.99 -> 0 to 364 or 0 to 365 for a leap year)
        positions = []
        for date in entries:  #Loop over all the dates in the given year (i.e. 19.11.99, 29.11.99 etc.)
            if date in datedata:  #Datedata contains all dates for a year from 1.1.-31.12.
                position = datedata.index(date)
                positions.append(position)   
        
        #######################################################################################################
        ### Read data from reanalysis. adjust path and calculation for a different input
        #########################################################################################################
        #########################################################################################################
        # Open the cloud data file for the current year
        ncu = Dataset(f'{Rea_dir_tcc}/total_cloud_cover_{years}.nc', 'r')
        # Read the u100 and v100 components
        cloud = np.array(ncu[var_tcc][:, :, :])
        ncu.close()
        #########################################################################################################
        
        #Save dates in the given year in the final forecast file. Use indices to determine the position in the final forecast file (i.e. 3 and 18 for 04.11.90 and 19.11.90) and the position index to determine the position in the file of the given year (i.e. 322 and 332 for 19.11.99 and 29.11.99)
        t2 = 0
        for posi in positions:
            tcc[indices_ending[t2]*24:(indices_ending[t2]+1)*24, :, :] = cloud[posi*24:(posi+1)*24, :, :]
            t2 += 1
        del cloud
        
       
    # Create output NetCDF file
    ofile_path = f'{output_dir_tcc}/total_cloud_cover_hourly_GCFS21--epi2022--DE-025x025_shc{Jahre}{month1}01_r{member}i1p1_{Jahre}{month1}01-{Jahre1}{month2}{day_month2}.nc'
    ofile = Dataset(ofile_path, 'w', format='NETCDF4')
     # Create dimensions
    ofile.createDimension('time', length_col_1*24)
    ofile.createDimension('lat', lats_tcc.shape[0])
    ofile.createDimension('lon', lons_tcc.shape[0])
    ofile.createDimension('nv4', 4)
    # Create coordinate variables
    latitudes = ofile.createVariable('lat', 'f8', ('lat',))
    longitudes = ofile.createVariable('lon', 'f8', ('lon',))
    latitudes[:] = lats_tcc  # Assigning predefined lat values
    longitudes[:] = lons_tcc  # Assigning predefined lon values
    tcc_var = ofile.createVariable('tcc', 'f4', ('time', 'lat', 'lon'))
    tcc_var.setncattr('standard_name', 'total cloud cover')
    tcc_var.setncattr('long_name', 'total cloud cover')
    tcc_var.setncattr('units', '')
    tcc_var.setncattr('missing_value', 1.e+20)
    tcc_var[:] = tcc[:]

    times = ofile.createVariable('time', 'f8', ('time',))
    
    # Define the reference date (start of calendar)
    reference_date = datetime.datetime(1949, 12, 1)
    # Calculate start time for the current year and month
    start_time = calculate_start_time(Jahre, start_month, reference_date)
    # Calculate end time exactly 6 months later
    end_time = calculate_end_time(Jahre, start_month, reference_date) 
    # Calculate the number of time steps (days) between start and end time
    #length_col_2 = int(end_time - start_time)+1  # Length of the six-month period   
    total_hours = int(end_time - start_time) + 1
    # Create a time array for the six-month period
    times[:] = np.arange(start_time, start_time + total_hours, 1)
    # Assign units and calendar attributes
    times.units = f'hours since 1949-12-01T00:00:00Z' #1949-12-01 00:00:00.0'
    times.calendar = 'proleptic_gregorian' #'gregorian'
    latitudes.units = 'degrees_north'
    longitudes.units = 'degrees_east'

    # Global attributes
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
    ofile.setncattr('predictor_data', "ERA5")
    ofile.setncattr('predictor_spatial_resolution', "0.25deg")
    ofile.setncattr('predictor_number_eofs', "NA")
    ofile.setncattr('predictor_temporal_resolution', "hourly")
    ofile.setncattr('observation_version', "ERA5")
    ofile.setncattr('project_id', "preop_seasonal")
    ofile.setncattr('domain', "DE-5")
    ofile.setncattr('licence', "The Deutscher Wetterdienst (DWD) is the producer of the data. The General Terms and Conditions of Business and Delivery apply for services provided by DWD (http://www.dwd.de/EN/service/terms/terms.html).")
    ofile.setncattr('realization', "1")
    ofile.setncattr('product', "output")
    ofile.setncattr('frequency', "hour")
    ofile.setncattr('cmor_version', "2.9.1")
    ofile.setncattr('terms_of_use', "https://www.dwd.de/EN/service/terms/terms_node.html")
    ofile.setncattr('CDO', "Climate Data Operators version 2.3.0 (https://mpimet.mpg.de/cdo)")
    ofile.setncattr('NCO', "netCDF Operators version 5.1.9 (Homepage = http://nco.sf.net, Code = http://github.com/nco/nco, Citation = 10.1016/j.envsoft.2008.03.004)")

    ofile.close()
    print("Saving NetCDF to:", ofile_path)
# Prepare the pool of workers
if __name__ == '__main__':
    ##################################################################################
    #### Select the years and ensemble members that need to be calculated
    ###################################################################################
    # Define ranges for Jahre and members
    Jahre_range = range(1990, 1991)  
    members_range = range(1, 31)  
    ###################################################################################
    
    # Create a list of all (Jahre, member) combinations
    args_list = [(Jahre, member, start_month) for Jahre in Jahre_range for member in members_range for start_month in range(1, 13)]

    # Create a pool of workers and parallelize the execution
    with Pool() as pool:
        pool.map(process_member, args_list)