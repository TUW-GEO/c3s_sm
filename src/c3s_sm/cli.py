import os
from datetime import datetime
import pandas as pd
import click
from c3s_sm.download import download_and_extract, first_missing_date
from c3s_sm.misc import (
    get_first_image_date, get_last_image_date, img_infer_file_props,
    img_inventory
)
from c3s_sm.reshuffle import img2ts, extend_ts
from c3s_sm.const import fntempl as _default_template
from c3s_sm.cds import (CDSDataset, load_config, check_api_read,
                        DEFAULT_CONFIG)
from c3s_sm.versions import split_version

_fntempl_help = (
    "In case image files don't follow the usual naming convention, a custom "
    "template can be given here. Must contain the fields {product}, {freq}, "
    "{datetime} and {version} (optionally {record}, {subversion}).")

_version_help = (
    "The C3S SM product version to download. One of: "
    "1) `latest`: The latest CDR version on the CDS. "
    "2) A CDR version, e.g. `v202505`: For each date the latest available "
    "sub-version of this CDR is downloaded (e.g. v202505_2 replaces v202505 "
    "where available). Use this to keep a record up-to-date. "
    "3) An exact CDS version, e.g. `v202505_1`: Only this version is "
    "downloaded. Use `c3s_sm cds_info` to list the versions on the CDS.")

_config_help = (
    "Path to a yaml file to override the mapping between this package and "
    "the CDS request (field names and values). Only needed if fields / "
    "values were renamed on the CDS and the automatic matching fails. "
    "See c3s_sm.cds.load_config. Can also be set via the environment "
    "variable C3S_SM_CDS_CONFIG.")


@click.command(
    "download",
    context_settings={'show_default': True},
    short_help="Download C3S SM data from Climate Data Store.")
@click.argument("path", type=click.Path(writable=True))
@click.option(
    '--startdate',
    '-s',
    type=click.STRING,
    default='1978-11-01',
    help="Startdate in format YYYY-MM-DD. If not given, "
    "then the first available date of the product is used.")
@click.option(
    '--enddate',
    '-e',
    type=click.STRING,
    default=None,
    help="Enddate in format YYYY-MM-DD. If not given, "
    "then the current date is used.")
@click.option(
    "-p",
    "--product",
    type=click.STRING,
    default='combined',
    help="The C3S SM sensor product to download. Choose one of "
    f"{', '.join(DEFAULT_CONFIG['products'])} (or a product added in the "
    "config file).")
@click.option(
    "-f",
    "--freq",
    type=click.STRING,
    default="daily",
    help="The C3S SM sensor product temporal sampling frequency to download. "
    f"Choose one of: {', '.join(DEFAULT_CONFIG['freqs'])}.")
@click.option(
    "-v",
    '--version',
    type=click.STRING,
    default="latest",
    help=_version_help)
@click.option(
    "-k",
    "--keep",
    type=click.BOOL,
    default=False,
    help="Also keep the original, temporarily downloaded image stack "
    "instead of deleting it after extracting individual images.")
@click.option(
    "--skip_existing",
    type=click.BOOL,
    default=True,
    help="Do not download images that already exist in PATH (with the same "
         "or a newer sub-version).")
@click.option(
    "--config",
    type=click.Path(exists=True, dir_okay=False),
    default=None,
    help=_config_help)
@click.option(
    "--cds_token",
    type=click.STRING,
    default=None,
    help="To identify with the CDS. Required if no .cdsapirc file exists in "
         "the home directory (see documentation). You can find your token/key "
         "on your CDS user profile page.")
@click.option("--dry-run", type=click.BOOL, default=False,
              help="Do not actually download the images, only print the "
                   "planned requests.")
def cli_download(path,
                 startdate,
                 enddate,
                 product,
                 freq,
                 version,
                 keep,
                 skip_existing=True,
                 config=None,
                 cds_token=None,
                 dry_run=False):
    """
    Download C3S SM data within a chosen period. NOTE: Before using this
    program, create a CDS account and set up a `.cdsapirc` file as described
    here: https://cds.climate.copernicus.eu/how-to-api

    \b
    Required Parameters
    -------------------
    PATH: string (required)
        Path where the downloaded C3S SM images are stored.
        Make sure to set up the CDS API for your account as described in
        https://cds.climate.copernicus.eu/how-to-api
    """
    # The docstring above is slightly different to the normal python one to
    # display it properly on the command line.

    if cds_token is not None:
        os.environ["CDSAPI_KEY"] = cds_token
    if not dry_run:
        check_api_read()

    startdate = pd.to_datetime(startdate)
    enddate = pd.to_datetime(enddate or str(datetime.now().date()))

    cds = CDSDataset.from_cds(config=load_config(config))
    versions = cds.resolve_versions(version)

    print(f"Downloading C3S SM CDR/ICDR {freq} {product} {version} "
          f"({', '.join(versions)}) "
          f"from {startdate.isoformat()} to {enddate.isoformat()} "
          f"into {path}.")

    jobs = download_and_extract(
        path,
        startdate=startdate,
        enddate=enddate,
        product=product,
        freq=freq,
        version=version,
        keep_original=keep,
        skip_existing=skip_existing,
        dry_run=dry_run,
        cds=cds)

    _print_jobs(jobs, dry_run)


def _print_jobs(jobs, dry_run=False):
    if len(jobs) == 0:
        print("Nothing to download.")
        return
    word = "Planned" if dry_run else "Submitted"
    print(f"{word} {len(jobs)} request(s):")
    for j in jobs:
        print(f"  {j['version']} {j['record']}: {min(j['dates']).date()} to "
              f"{max(j['dates']).date()} ({len(j['dates'])} images)")


@click.command(
    "update_img",
    context_settings={'show_default': True},
    short_help="Extend an existing record by downloading new files.")
@click.argument("path", type=click.Path(writable=True))
@click.option(
    "--fntempl",
    type=click.STRING,
    default=None,
    help=_fntempl_help)
@click.option(
    "-v",
    '--version',
    type=click.STRING,
    default=None,
    help="Version to synchronise. By default, the CDR version of the local "
         "files is used (e.g. v202505) and for each date the latest available "
         "sub-version (v202505, v202505_1, ...) is downloaded. Other options "
         "as for `c3s_sm download --version`.")
@click.option(
    "--config",
    type=click.Path(exists=True, dir_okay=False),
    default=None,
    help=_config_help)
@click.option(
    "--cds_token",
    type=click.STRING,
    default=None,
    help="To identify with the CDS. Required if no .cdsapirc file exists in "
         "the home directory (see documentation). You can find your token/key "
         "on your CDS user profile page.")
@click.option("--dry-run", type=click.BOOL, default=False,
              help="Do not actually download the images. Returns the "
                   "chosen options instead: path, start date, frequency, "
                   "version, product. Can be grabbed with e.g. "
                   "`read p s f v pr <<< $(c3s_sm update_img ...)`")
def cli_update_img(path, fntempl, version=None, config=None, cds_token=None,
                   dry_run=False):
    """
    Synchronise a locally existing C3S SM record with the CDS. Downloads
    1) all new images after the last local image, and 2) images that
    were replaced on the CDS by a newer sub-version of the same CDR version
    (e.g. v202505_2 replaces v202505 for some dates). For each date, the latest
    available sub-version is used.
    Product, frequency and CDR version are taken from the local files.
    NOTE: Use the `c3s_sm download` program first to create a local record
    to update with this function.

    \b
    Required Parameters
    -------------------
    PATH: string
        Path where previously downloaded C3S SM images are stored.
        Make sure to set up the CDS API for your account as described in
        https://cds.climate.copernicus.eu/how-to-api
    """
    # The docstring above is slightly different to the normal python one to
    # display it properly on the command line.

    if cds_token is not None:
        os.environ["CDSAPI_KEY"] = cds_token
    if not dry_run:
        check_api_read()

    if fntempl is None:
        fntempl = _default_template

    props = img_infer_file_props(path, fntempl=fntempl, start_from='last')

    freq = props['freq'].lower()
    product = props['product'].lower()
    if version is None:
        # The CDR version of the local files, includes all sub-versions
        version = split_version(props['version'])[0]

    # Check the whole local period for replaced images. This only uses
    # metadata, data is downloaded only for new / replaced images.
    inv = img_inventory(path, fntempl=fntempl)
    first_local = inv.index[0].to_pydatetime()
    next_missing = first_missing_date(props['datetime'], freq=freq)

    cds = CDSDataset.from_cds(config=load_config(config))

    if not dry_run:
        print(
            f"Update C3S SM images: "
            f"Fetching latest data for C3S SM CDR/ICDR {freq} {product} "
            f"{version} ({', '.join(cds.resolve_versions(version))}) "
            f"into {path}.")

    jobs = download_and_extract(
        path,
        startdate=first_local,
        enddate=datetime.now(),
        freq=freq,
        version=version,
        product=product,
        keep_original=False,
        skip_existing=True,
        dry_run=dry_run,
        cds=cds)

    if dry_run:
        # First date that would be downloaded (new or replaced image)
        if len(jobs) > 0:
            startdate = min(min(j['dates']) for j in jobs)
        else:
            startdate = next_missing
        print(path, str(pd.to_datetime(startdate)).replace(' ', 'T'), freq,
              version, product)
    else:
        _print_jobs(jobs)

@click.command(
    "reshuffle",
    context_settings={'show_default': True},
    short_help="Convert C3S SM images into time series.")
@click.argument("img_path", type=click.Path(readable=True))
@click.argument("ts_path", type=click.Path(writable=True))
@click.option(
    '--startdate',
    '-s',
    type=click.STRING,
    default=None,
    help="Format YYYY-MM-DD | First image time stamp to include in the "
    "time series. [default: Date of the first available image]")
@click.option(
    '--enddate',
    '-e',
    type=click.STRING,
    default=None,
    help="Format YYYY-MM-DD | Last image time stamp to include in the "
    "time series. [default: Date of the last available image]")
@click.option(
    '--parameters',
    '-p',
    multiple=True,
    type=click.STRING,
    default=None,
    help="STRING | Data variable in images to include "
    "in time series. If not specified, then all variables are "
    "included. You can pass this option multiple times, "
    "e.g. `... -p sm -p flag ...`! "
    "[default: ALL parameters are included]")
@click.option(
    '--land',
    type=click.BOOL,
    default=True,
    help="True or False | Only convert grid cells over land to time "
    "series. "
    "Leads to faster processing and smaller files, but a varying "
    "number of time series in each file.")
@click.option(
    '--bbox',
    nargs=4,
    type=click.FLOAT,
    help="4 NUMBERS | min_lon min_lat max_lon max_lat. "
    "Set Bounding Box (lower left and upper right corner) "
    "of area to reshuffle (WGS84). [default: -180 -90 180 90]")
@click.option(
    '--ignore_meta',
    type=click.BOOL,
    default=False,
    help="True or False | Activate to NOT transfer netcdf attributes"
    " from images into time series files. Attributes are taken from the "
    "latest image file.")
@click.option(
    "--fntempl",
    type=click.STRING,
    default=None,
    help=_fntempl_help)
@click.option(
    "--overwrite",
    type=click.BOOL,
    default=False,
    help="True or False | If this is True, then any files that already"
    " exist in TS_PATH, will be replaced by the newly "
    "created ones. If this is False, we try to append data to "
    "existing files.")
@click.option(
    '--imgbuffer',
    '-b',
    type=click.INT,
    default=250,
    help="NUMBER | Number of images to read into memory at once before "
    "conversion to time series. A larger buffer means faster"
    " processing but requires more memory.")
@click.option(
    '--n_proc',
    '-n',
    type=click.INT,
    default=1,
    help="NUMBER | Number of parallel processes for reading and "
    "writing data.")
@click.option(
    '--subversion',
    type=click.BOOL,
    default=True,
    help="True or False | Add the variable `subversion` to the time series. "
    "It contains the subversion of the image file that each value is taken "
    "from (X.Y encoded as X*100+Y, e.g. v202505.2.0 -> 200). If multiple "
    "subversions of an image exist, the latest one is always used.")
def cli_reshuffle(img_path, ts_path, startdate, enddate, parameters, land,
                  bbox, ignore_meta, fntempl, overwrite, imgbuffer, n_proc,
                  subversion=True):
    """
    Convert C3S SM image data into a (5x5 degrees chunked) time series format
    following CF conventions for 'Orthogonal multidimensional array representation'
    This format is preferred for performant location-based reading of SM data
    over the full period. To read the generated time series data, you can then
    use the `c3s_sm.interface.C3STs` or `pynetcf.time_series.GriddedNcOrthoMultiTs`
    class.

    \b
    Required Parameters
    -------------------
    IMG_PATH: string
        Path where previously downloaded C3S SM images are stored. Use the
        `c3s_sm download` command to retrieve image data.
    TS_PATH: string
        Path where the newly created time series files should be stored.
    """
    # The docstring above is slightly different to the normal python one to
    # display it properly on the command line.
    if len(parameters) == 0:
        parameters = None

    if fntempl is None:
        fntempl = _default_template

    if startdate is None:
        startdate = get_first_image_date(img_path, fntempl)
    if enddate is None:
        enddate = get_last_image_date(img_path, fntempl)

    startdate = pd.to_datetime(startdate)
    enddate = pd.to_datetime(enddate)

    print(f"Creating time series for image data from {img_path}.")
    print(f"Parameters: {parameters} (`None` means all)")
    print(f"From: {startdate.isoformat()}, To: {enddate.isoformat()}")
    print(f"Into target directory: {ts_path}")

    img2ts(
        img_path,
        ts_path,
        startdate=startdate,
        enddate=enddate,
        parameters=parameters,
        land_points=land,
        bbox=bbox,
        ignore_meta=ignore_meta,
        fntempl=fntempl,
        overwrite=overwrite,
        imgbuffer=imgbuffer,
        n_proc=n_proc,
        subversion=subversion)


@click.command(
    "update_ts",
    context_settings={'show_default': True},
    short_help="Extend an existing time series record with "
    "available image data.")
@click.argument("img_path", type=click.Path(readable=True))
@click.argument("ts_path", type=click.Path(writable=True))
@click.option(
    "--freq",
    type=click.STRING,
    default=None,
    help="Deprecated, not needed anymore (new images are detected from "
    "the image files). Only printed in --dry-run mode.")
@click.option(
    "--fntempl",
    type=click.STRING,
    default=None,
    help=_fntempl_help)
@click.option(
    "--patch",
    type=click.BOOL,
    default=True,
    help="True or False | Replace values in the time series for which a "
    "newer subversion of the image file is available.")
@click.option("--dry-run", type=click.BOOL, default=False,
              help="Do not actually reshuffle the images. Returns the "
                   "chosen options instead: image path, time series path, "
                   "freq. Can be grabbed with e.g. "
                   "`read p1 p2 freq <<< $(c3s_sm update_ts ...)`")
def cli_update_ts(img_path, ts_path, freq, fntempl, patch=True,
                  dry_run=False):
    """
    Update a locally existing C3S SM time series record with the image data.
    1) Values for which a newer subversion of the image is available (e.g.
    v202505.2.0 replaces v202505.0.0) are replaced.
    2) New data after the end of the time series is appended.
    NOTE: Use the `c3s_sm reshuffle` program first to create a time series
    record to update with this function.

    \b
    Required Parameters
    -------------------
    IMG_PATH: string
        Path where previously downloaded C3S SM images are stored.
    TS_PATH: string
        Path where the time series to update are stored
    """
    # The docstring above is slightly different to the normal python one to
    # display it properly on the command line.

    if fntempl is None:
        fntempl = _default_template

    if dry_run:
        print(img_path, ts_path, freq)
        return

    print(f"Update time series in {ts_path} with image data from {img_path}")

    extend_ts(img_path, ts_path, fntempl=fntempl, patch=patch)


@click.command(
    "cds_info",
    context_settings={'show_default': True},
    short_help="Show the C3S SM versions and request options on the CDS.")
@click.option(
    "--config",
    type=click.Path(exists=True, dir_okay=False),
    default=None,
    help=_config_help)
def cli_cds_info(config=None):
    """
    Show the latest version, all CDR versions with their sub-versions and the
    available request fields of the C3S SM dataset on the CDS.
    This only reads public metadata, no data is downloaded.
    """
    cds = CDSDataset.from_cds(config=load_config(config))

    print(f"Dataset: {cds.dataset}")
    print(f"Latest CDR version: {cds.latest_cdr()}")
    print("CDR versions (sub-versions):")
    for cdr in cds.cdr_versions():
        print(f"  {cdr}: {', '.join(cds.subversions(cdr))}")
    deprecated = [v for v in cds.versions(include_deprecated=True)
                  if split_version(v)[2]]
    if len(deprecated) > 0:
        print(f"Deprecated: {', '.join(deprecated)}")
    vhelp = cds.help(cds.field('version'))
    if vhelp:
        print(f"Version notes: {vhelp}")
    print("Request fields and options:")
    for f in cds.fields:
        opts = cds.options(f)
        if len(opts) > 12:
            opts = opts[:3] + ['...'] + opts[-3:]
        print(f"  {f}: {', '.join(opts)}")

@click.group(short_help="C3S SM Command Line Programs.")
def c3s_sm():
    pass


c3s_sm.add_command(cli_download)
c3s_sm.add_command(cli_update_img)
c3s_sm.add_command(cli_reshuffle)
c3s_sm.add_command(cli_update_ts)
c3s_sm.add_command(cli_cds_info)
