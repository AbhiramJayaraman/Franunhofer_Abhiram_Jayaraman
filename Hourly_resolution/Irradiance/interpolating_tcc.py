import sys
import os
import numpy as np
from sklearn import preprocessing
import xarray as xr

# ------------------------------------------------------------------
# Import your regrid function
# ------------------------------------------------------------------
sys.path.append("/")
current_path = os.path.dirname(os.path.abspath(sys.argv[0]))
weather_preprocessing = os.path.abspath(
    os.path.join(current_path, "..", "..","..", "weather-preprocessing")
)
sys.path.append(weather_preprocessing)


from src.weather_preprocessing.models.resolution import regrid_dataset  


# ------------------------------------------------------------------
# Paths
# ------------------------------------------------------------------
INPUT_ROOT = "/mnt/users/Projekte/grib_data/LongCast/ERA5_extracted/calculated_episodes_tcc"
OUTPUT_ROOT = "/mnt/users/Projekte/grib_data/LongCast/ERA5_extracted/interpolated_hourly_tcc"


# ------------------------------------------------------------------
# Target grid
# ------------------------------------------------------------------
target_lats = np.linspace(47.025, 55.475, 170)
target_lons = np.linspace(5.0375, 15.987499999999999, 147)


# ------------------------------------------------------------------
# Loop over year / month / nc files
# ------------------------------------------------------------------
for year in sorted(os.listdir(INPUT_ROOT)):
    year_path = os.path.join(INPUT_ROOT, year)
    if not os.path.isdir(year_path):
        continue

    for month in sorted(os.listdir(year_path)):
        month_path = os.path.join(year_path, month)
        if not os.path.isdir(month_path):
            continue

        print(f"\n Processing: {year}/{month}")

        # Create output directory (same structure)
        out_dir = os.path.join(OUTPUT_ROOT, year, month)
        os.makedirs(out_dir, exist_ok=True)

        for fname in os.listdir(month_path):
            if not fname.endswith(".nc"):
                continue

            input_file = os.path.join(month_path, fname)
            print(f"   ➜ Interpolating: {fname}")

            try:
                # ------------------------------------------------------
                # Open dataset
                # ------------------------------------------------------
                ds = xr.open_dataset(input_file)

                # ------------------------------------------------------
                # Interpolate
                # ------------------------------------------------------
                ds_interp = regrid_dataset(
                    ds,
                    target_lats,
                    target_lons,
                    method="target"
                )

                # ------------------------------------------------------
                # Rename file
                # Example:
                # 025x025 → 0075x005
                # ------------------------------------------------------
                new_fname = fname.replace("025x025", "0075x005")

                output_file = os.path.join(out_dir, new_fname)

                # ------------------------------------------------------
                # Save
                # ------------------------------------------------------
                ds_interp.to_netcdf(output_file)

                # Close datasets to free memory
                ds.close()
                ds_interp.close()

                print(f"Saved → {output_file}")

            except Exception as e:
                print(f"Failed on {fname}: {e}")