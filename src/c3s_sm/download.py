# -*- coding: utf-8 -*-
"""
Module to download c3s soil moisture data from the CDS.

The download is planned based on the public CDS metadata (see
:mod:`c3s_sm.cds`): For each date, the latest available sub-version of the
selected CDR version (e.g. v202505, v202505_1, v202505_2, ...) is downloaded.
Requests are only submitted for data that exists on the CDS.
"""
import sys
import os
import shutil
import tempfile
import zipfile
from datetime import datetime
from collections import defaultdict
from typing import Optional, Union, List
import logging
import traceback

import pandas as pd
from dateutil.relativedelta import relativedelta
from cadati.dekad import day2dekad
from repurpose.process import parallel_process

from c3s_sm.const import fntempl as _default_template
from c3s_sm.cds import CDSDataset, load_config, check_api_read
from c3s_sm.versions import best_version, split_version
from c3s_sm.misc import (
    update_image_summary_file,
    delete_empty_directories,
    img_inventory,
)

DEFAULT_VERSION = 'latest'


def logger(fname, level=logging.DEBUG, verbose=False):
    for handler in logging.root.handlers[:]:
        logging.root.removeHandler(handler)

    logging.basicConfig(
        filename=fname,
        level=level,
        format='%(levelname)s %(asctime)s %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S')
    logger = logging.getLogger()
    # third party debug messages (one per parsed file name / http request)
    for name in ('parse', 'urllib3'):
        logging.getLogger(name).setLevel(logging.WARNING)
    if verbose:
        logger.addHandler(logging.StreamHandler(sys.stdout))
    logging.captureWarnings(True)

    assert os.path.exists(fname)

    return logger


def _close_logger(lg):
    handlers = lg.handlers[:]
    for handler in handlers:
        lg.removeHandler(handler)
        handler.close()


def plan_download(cds: CDSDataset,
                  target_path: str,
                  startdate: datetime,
                  enddate: datetime,
                  product: str = 'combined',
                  freq: str = 'daily',
                  version: str = DEFAULT_VERSION,
                  skip_existing: bool = True,
                  fntempl: Union[str, List[str]] = _default_template
                  ) -> List[dict]:
    """
    Decide which data to download. For each date in the period, the latest
    available sub-version (of the selected CDR version) is chosen. Dates that
    are already available locally in the same (or a newer) sub-version are
    skipped (if `skip_existing` is True).

    Parameters
    ----------
    cds: CDSDataset
        CDS metadata, e.g. from :func:`c3s_sm.cds.CDSDataset.from_cds`
    target_path: str
        Local root directory of the image files
    startdate: datetime
        First date to download
    enddate: datetime
        Last date to download
    product: str, optional (default: 'combined')
        combined, passive, active, rzsm or ft
    freq: str, optional (default: 'daily')
        daily, dekadal or monthly
    version: str, optional (default: 'latest')
        - 'latest': the latest CDR version (and its sub-versions) on the CDS
        - CDR version, e.g. 'v202505': this version and its sub-versions
          (v202505_1, v202505_2, ...), for each date the latest available
          sub-version is used.
        - Exact version, e.g. 'v202505_1': only this version is used.
    skip_existing: bool, optional (default: True)
        Do not download dates that already exist locally with the same or a
        newer sub-version.
    fntempl: str or list, optional
        Templates to parse local file names

    Returns
    -------
    jobs: list[dict]
        Each job contains the CDS `request`, the `target_dir`, a name for the
        temporary file (`temp_filename`), the `dates` and the `version`
        and `record` that are downloaded.
    """
    product, freq = product.lower(), freq.lower()
    startdate = pd.to_datetime(startdate).to_pydatetime()
    enddate = pd.to_datetime(enddate).to_pydatetime()

    selection = cds.product_selection(product, freq)
    versions = cds.resolve_versions(version)
    avail = cds.availability(selection, versions)

    if skip_existing and os.path.isdir(target_path):
        local = img_inventory(target_path, fntempl=fntempl)
        local_major = {d.to_pydatetime(): m for d, m in local['major'].items()}
    else:
        local_major = {}

    plan = {}  # date -> (version, record)
    for dt, options in avail.items():
        if dt < startdate or dt > enddate:
            continue
        v, r = best_version(options)
        if dt in local_major and local_major[dt] >= split_version(v)[1]:
            continue  # already have this or a newer subversion
        plan[dt] = (v, r)

    f_vers, f_rec = cds.field('version'), cds.field('record')
    f_y, f_m, f_d = cds.field('year'), cds.field('month'), cds.field('day')

    # Group dates into requests. Daily data: 1 request per month,
    # dekadal / monthly data: 1 request per year
    groups = defaultdict(list)
    for dt, (v, r) in plan.items():
        if freq == 'daily':
            key = (v, r, dt.year, dt.month)
        else:
            key = (v, r, dt.year)
        groups[key].append(dt)

    jobs = []
    for key in sorted(groups.keys(), key=lambda k: (min(groups[k]), k)):
        v, r = key[0], key[1]
        dates = sorted(groups[key])
        # cross product of months and days must not include dates of
        # other groups -> split by day pattern per month
        by_days = defaultdict(list)
        months = sorted(set(d.month for d in dates))
        for m in months:
            days = tuple(sorted(d.day for d in dates if d.month == m))
            by_days[days].append(m)

        for days, ms in by_days.items():
            sub_dates = [d for d in dates if d.month in ms]
            request = dict(selection)
            request.update({
                f_y: [str(dates[0].year)],
                f_m: [str(m).zfill(2) for m in ms],
                f_d: [str(d).zfill(2) for d in days],
                f_rec: cds.record_value(r),
                f_vers: v,
            })
            fname = (f"{v}_{r}_{min(sub_dates).strftime('%Y%m%d')}_"
                     f"{max(sub_dates).strftime('%Y%m%d')}.zip")
            jobs.append(dict(
                dataset=cds.dataset,
                request=request,
                target_dir=os.path.join(target_path, str(dates[0].year)),
                temp_filename=fname,
                dates=sub_dates,
                version=v,
                record=r))

    return jobs


def _extract(dl_file: str, target_dir: str, location: Optional[str] = None):
    """Extract a downloaded zip archive, or move a single netcdf file"""
    if zipfile.is_zipfile(dl_file):
        with zipfile.ZipFile(dl_file, 'r') as zip_file:
            zip_file.extractall(target_dir)
        return
    name = None
    if location is not None:
        name = str(location).split('?')[0].split('/')[-1]
    if name is None or not name.endswith('.nc'):
        raise IOError(f"Downloaded file {dl_file} is neither a zip archive "
                      f"nor a netcdf file with known name.")
    shutil.copy(dl_file, os.path.join(target_dir, name))


def download_job(c,
                 job: dict,
                 keep_original: bool = False,
                 max_retries: int = 3,
                 dry_run: bool = False):
    """
    Submit a single request (from :func:`plan_download`) to the CDS and
    extract the downloaded files.

    Parameters
    ----------
    c : cdsapi.Client
        Client to pass the request to
    job: dict
        A job as returned by :func:`plan_download`
    keep_original: bool, optional (default: False)
        Keep the downloaded zip archive.
    max_retries: int, optional (default: 3)
        When a download fails, try again up to max_retries times
    dry_run : bool, optional (default: False)
        Does not download anything

    Returns
    -------
    success : bool
        Indicates whether the download was successful, False for dry_run=True
    job: dict
        The passed job
    """
    logger = logging.getLogger('dl_logger')

    if dry_run:
        return False, job

    target_dir = job['target_dir']
    os.makedirs(target_dir, exist_ok=True)

    success = False
    i = 0
    while not success and i <= max_retries:
        with tempfile.TemporaryDirectory(dir=target_dir) as tmpdir:
            dl_file = os.path.join(tmpdir, job['temp_filename'])
            try:
                result = c.retrieve(job['dataset'], job['request'])
                location = getattr(result, 'location', None)
                result.download(dl_file)
                _extract(dl_file, target_dir, location)
                if keep_original:
                    shutil.copy(dl_file,
                                os.path.join(target_dir, job['temp_filename']))
                success = True
                logger.info(f"Downloaded {job['version']} {job['record']}: "
                            f"{min(job['dates']).date()} to "
                            f"{max(job['dates']).date()}")
            except Exception as e:
                logger.error(f"Error downloading {job['temp_filename']} "
                             f"(attempt {i + 1}/{max_retries + 1}): {e}")
            finally:
                i += 1

    return success, job


def download_and_extract(target_path: str,
                         startdate: datetime = datetime(1978, 1, 1),
                         enddate: Optional[datetime] = None,
                         product: str = 'combined',
                         freq: str = 'daily',
                         version: str = DEFAULT_VERSION,
                         keep_original: bool = False,
                         skip_existing: bool = True,
                         dry_run: bool = False,
                         cds: Optional[CDSDataset] = None,
                         config: Optional[str] = None) -> List[dict]:
    """
    Downloads the data from the CDS servers and moves them to the target path.
    The files are extracted into yearly folders under the target_path.
    For each date the latest sub-version of the chosen version is used,
    see :func:`plan_download`.

    Parameters
    ----------
    target_path : str
        Path where the files are stored to
    startdate: datetime, optional (default: datetime(1978,1,1))
        first day to download data for (if available)
    enddate: datetime, optional (default: None)
        last day to download data for (if available). None means today.
    product : str, optional (default: 'combined')
        Product (combined, active, passive, rzsm, ft) to download
    freq : str, optional (default: 'daily')
        'daily', 'dekadal' or 'monthly' averaged data to download.
    version : str, optional (default: 'latest')
        'latest', a CDR version (e.g. 'v202505', includes all its
        sub-versions), or an exact CDS version (e.g. 'v202505_1').
    keep_original: bool, optional (default: False)
        Keep the original downloaded data in zip format together with the
        unzipped files.
    skip_existing: bool, optional (default: True)
        Don't download images that already exist locally (in the same or a
        newer sub-version).
    dry_run : bool, optional (default: False)
        Does not download anything, returns the planned jobs.
    cds: CDSDataset, optional (default: None)
        CDS metadata. If None is passed, it is fetched from the CDS.
    config: str, optional (default: None)
        Path to a yaml file with name mappings, see
        :func:`c3s_sm.cds.load_config`. Ignored if `cds` is passed.

    Returns
    -------
    jobs: list
        List[dict]: All planned/submitted jobs (with requests)
    """
    enddate = datetime.now() if enddate is None else enddate

    if cds is None:
        cds = CDSDataset.from_cds(config=load_config(config))

    jobs = plan_download(
        cds, target_path, startdate, enddate, product=product, freq=freq,
        version=version, skip_existing=skip_existing)

    if dry_run or len(jobs) == 0:
        return jobs

    if not check_api_read():
        raise ValueError(
            "Cannot establish connection to CDS. Please set up"
            "your CDS API key as described at "
            "https://cds.climate.copernicus.eu/how-to-api")

    import cdsapi

    os.makedirs(os.path.join(target_path, '000_log'), exist_ok=True)

    dl_logger = logger(
        os.path.join(
            target_path, '000_log',
            f"download_{'{:%Y%m%d%H%M%S.%f}'.format(datetime.now())}.log"))

    c = cdsapi.Client(
        quiet=True,
        url=os.environ.get('CDSAPI_URL'),
        key=os.environ.get('CDSAPI_KEY'),
        warning_callback=dl_logger.warning,
        error_callback=dl_logger.error)

    results = parallel_process(
        download_job,
        STATIC_KWARGS={'c': c, 'keep_original': keep_original,
                       'max_retries': 3},
        ITER_KWARGS={'job': jobs},
        n_proc=1,
        log_path=os.path.join(target_path, '000_log'),
        loglevel='INFO',
        backend='threading',
        logger_name='dl_logger',
        show_progress_bars=True)

    failed = [job for success, job in results if not success]
    for job in failed:
        dl_logger.error(f"Download failed: {job['request']}")

    delete_empty_directories(target_path)

    try:
        update_image_summary_file(target_path)
    except ValueError as _:
        dl_logger.error(f"Could not update image summary. "
                        f"Error traceback: {traceback.format_exc()}")

    _close_logger(dl_logger)

    if len(failed) > 0:
        raise IOError(f"{len(failed)} of {len(jobs)} downloads failed. See "
                      f"log files in {os.path.join(target_path, '000_log')}")

    return jobs


def first_missing_date(last_date: str, freq: str = 'daily') -> datetime:
    """
    For a product, based on the last available date, find the next
    expected one.
    """
    last_date = pd.to_datetime(last_date).to_pydatetime()
    freq = freq.lower()
    if freq == 'daily':
        next_date = last_date + relativedelta(days=1)
    elif freq == 'monthly':
        next_date = last_date + relativedelta(months=1)
    elif freq == 'dekadal':
        this_dekad = day2dekad(last_date.day)
        if last_date.day not in [1, 11, 21]:
            raise ValueError("Dekad day must be 1, 11 or 21")
        if (this_dekad == 1) or (this_dekad == 2):
            next_date = last_date + relativedelta(days=10)
        else:
            next_date = last_date + relativedelta(months=1)
            next_date = datetime(next_date.year, next_date.month, 1)
    else:
        raise ValueError(f"Unknown frequency: {freq}. Expected daily, "
                         f"dekadal or monthly.")

    return next_date
