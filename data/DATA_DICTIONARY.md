# Controlled-tank CTD record

`ctd_tank_stability_357d.csv` is a processed 8,575-row controlled-tank CTD time series containing one sample in each nominal hourly bin from 2025-03-26 through 2026-03-18. The archived timestamps have no time-zone offset. The recorded first and last values are `2025-03-26T00:00:04` and `2026-03-18T06:00:00`. The seconds field is 0 in 7,214 rows, 1 in 1,360 rows, and 4 in the first row. Original instrument export settings and clock convention are unavailable in this archive.

| Column | Meaning |
| --- | --- |
| `timestamp_iso` | Timestamp as archived, in ISO 8601 notation without an offset. |
| `temperature_degC` | Recorded temperature in °C. The instrument temperature scale is unverified. |
| `pressure_dBar` | Recorded pressure in dbar. The absolute versus sea-pressure datum is unverified. |
| `conductivity_mS_cm` | Recorded conductivity in mS/cm. |
| `salinity_permil` | Recorded dimensionless practical salinity on PSS-78. The suffix is the legacy export label. |
| `salinity_pss78_check` | Rounded archived salinity recomputation from conductivity and the displayed temperature and pressure. |
| `sound_speed_mackenzie_m_s` | Rounded derived local sound speed in m/s from the archived Mackenzie calculation. |

Run `python simulation/generate_ctd_figure.py` from the repository root to regenerate the summary figure and statistics. To evaluate the ITS-90 temperature-conversion sensitivity, use `--temperature-scale its90 --figure PATH` with a separate figure path. Both calculations preserve the reported pressure convention for the reference figure. The script also reports how the derived speed would change if the recorded pressure were absolute and one standard atmosphere were subtracted with reported salinity held fixed.

The records support internal consistency checks and description of the derived series. An absolute calibration or vertical sound-speed profile requires the instrument records and independent reference observations.
