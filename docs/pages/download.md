# Downloading C3S SM data via API

This package provides command line tools to download C3S Satellite Soil
Moisture data from the CDS and to keep a local copy up-to-date. They use the
[CDS python API](https://pypi.org/project/cdsapi/) for the download and the
public CDS metadata (available request fields, versions and data availability)
to decide what to download. New data versions on the CDS can therefore be used
without updating this package.

The tools are available after running ``pip install c3s_sm``:
1) ``c3s_sm download`` takes a time range, product, version etc. and downloads
the respective C3S Satellite Soil Moisture images from the CDS.
2) ``c3s_sm update_img`` synchronises a local record with the CDS. It detects
the product, frequency and CDR version of the local files, and downloads new
images and images that were replaced by a newer sub-version (e.g. in a cron
job).
3) ``c3s_sm cds_info`` shows the available versions and request options on the
CDS.

Before the download tools can be used, you must provide your CDS API key.
Follow this guide: https://cds.climate.copernicus.eu/how-to-api

Make sure that 
- On Linux: You have your credentials stored in `$HOME/.cdsapirc`
- On Windows: You have your credentials stored in `%USERPROFILE%\.cdsapirc`,
%USERPROFILE% is usually located at C:\Users\Username folder
- On MacOS: You have your credentials stored in `/Users/<USERNAME>/.cdsapirc`

Alternatively you can pass your API Key (that you get from your CDS
profile page) directly with the download command (but the .cdsapirc option
is safer).

## Versions and sub-versions

C3S SM is published as CDR versions (e.g. `v202312`, `v202505`). For a CDR
version, sub-versions can be released later that replace and continue the data
for some products and periods (e.g. `v202505_1` for RZSM from 2025-11,
`v202505_2` for all products from 2026-09). The files of a sub-version have
the same version in their name, but a different subversion number
(e.g. `...-ICDR-v202505.2.0.nc` for `v202505_2`).

The `--version` option of the download tools accepts:
- `latest` (default for `c3s_sm download`): The latest CDR version on the CDS.
- A CDR version, e.g. `v202505`: For each date the latest available
  sub-version of this CDR is downloaded. Use this to synchronise a CDR, a
  download command for `v202505` keeps working when new sub-versions are
  released.
- An exact CDS version, e.g. `v202505_1`: Only data from this version is
  downloaded.

To see the available versions (and notes about sub-versions) run
```console
c3s_sm cds_info
```

## c3s_sm download

Type ``c3s_sm download --help`` to see the full help page. A path is
always required (where the downloaded data is stored), all other arguments are 
optional.

Example command to download the daily passive product of CDR v202505 in the
period from 2019-05-01 to 2019-05-10 (change the target path accordingly).

E.g.
```console
c3s_sm download /target/path -s 2019-05-01 -e 2019-05-10 --product passive --freq daily -v v202505
```

`--product` can be one of `combined`, `active`, `passive`, `rzsm` or `ft`.
`--freq` is either `daily`, `monthly` or `dekadal` (10-daily). For more details
see the --help page. Use `--dry-run True` to only show the planned requests.

This will create a subfolder for each year in the target directory and store 
downloaded images there. Images that already exist in the target directory
(with the same or a newer sub-version) are not downloaded again.

Note: You don't have to provide your token if you have set up a .cdsapirc file.

```
/target/path/
├── 2019/
│   ├── C3S-SOILMOISTURE-L3S-SSMV-PASSIVE-DAILY-20190501000000-TCDR-v202505.0.0.nc
│   ├── C3S-SOILMOISTURE-L3S-SSMV-PASSIVE-DAILY-20190502000000-TCDR-v202505.0.0.nc
│   ├── ...
├── .../
```

## c3s_sm update_img

This command synchronises an existing data archive with the CDS. The program
infers the product, sampling and CDR version from the existing files and
downloads
- all new images after the last local image, and
- images that were replaced on the CDS by a newer sub-version of the same CDR
  (e.g. `v202505_2` replaces `v202505` from 2026-09-01). The replaced files are
  kept, the newest sub-version is used when reading / converting the data.

E.g.
```console
c3s_sm update_img /target/path
```

requires that some (previously downloaded) files are available in /target/path.
It will then check for matching new data online and download those.
Use `--version` to synchronise a different version than the one of the local
files (e.g. `--version v202605` to switch to a new CDR).

A typical setup to keep image and time series data up-to-date is a cron job
that runs once per day:
```console
c3s_sm update_img /data/c3s_sm/img
c3s_sm update_ts /data/c3s_sm/img /data/c3s_sm/ts
```
`update_ts` replaces values in the time series where a newer sub-version
of an image is available, and appends new images. The time series variable
`subversion` contains the sub-version of the image that each value was taken
from (X.Y encoded as X*100+Y, e.g. v202505.2.0 -> 200).

## Renamed fields on the CDS

The names of request fields and values are taken from the CDS metadata. If a
field or value is renamed on the CDS, the tools try to find the new name
automatically (a warning is shown). If this fails, an error lists the
available options, and you can set the names in a yaml file that is passed
with `--config` (or via the environment variable `C3S_SM_CDS_CONFIG`), e.g.

```yaml
fields:
  sensor: sensor_type            # CDS field for active/passive/combined
products:
  active:
    variable: surface_soil_moisture_percent_of_saturation
freqs:
  monthly: monthly_mean
extra:                           # additional, fixed request fields
  data_format: netcdf
```
See `c3s_sm.cds.DEFAULT_CONFIG` for all names.
