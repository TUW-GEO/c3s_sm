# -*- coding: utf-8 -*-
"""
Convert C3S SM images into time series (using the repurpose package) and
update existing time series with new images / newer image sub-versions.
"""

import os
import shutil
import warnings
from datetime import datetime
import pandas as pd
import pygeogrids
from smecv_grid.grid import SMECV_Grid_v052
from netCDF4 import Dataset, date2num
import numpy as np
from glob import glob
import logging
from pygeogrids.netcdf import load_grid
from dateutil.relativedelta import relativedelta
from pathlib import Path

from repurpose.img2ts import Img2Ts
from repurpose.process import ImageBaseConnection

from c3s_sm.interface import (
    C3S_Nc_Img_Stack, SUBVERSION_VAR, SUBVERSION_ATTRS
)
from c3s_sm.const import fntempl as _default_template
from c3s_sm.misc import (
    update_ts_summary_file,
    read_summary_yml,
    update_image_summary_file,
    img_inventory,
    subversion_periods,
    expand_subversion_periods,
    read_image_attrs,
    write_ts_attrs,
    _parse
)

_fillval = {'sm': np.nan, 'flag': 2**8, SUBVERSION_VAR: -1}


def reshuffle(*args, **kwargs):
    warnings.warn(
        "`c3s_sm.reshuffle.reshuffle` is deprecated, "
        "use `c3s_sm.reshuffle.img2ts`",
        category=DeprecationWarning)
    return img2ts(*args, **kwargs)


def parse_filename(data_dir, fntempl=_default_template):
    """
    Take the first file in the passed directory and use its file name to
    retrieve the product type, version number and variables in the file.

    Parameters
    ----------
    inroot : str
        Input root directory
    fntempl: List[str], optional (default: :const:`c3s_sm.const.fntempl`)
        Filename template

    Returns
    -------
    file_args : dict
        Parsed arguments from file name
    file_vars : list
        Names of parameters in the first detected file
    t: str
        The template that was finally used
    """

    for curr, subdirs, files in os.walk(data_dir):
        file_args, t, f = _parse(files, fntempl)
        if file_args is not None:
            file_args['datetime'] = '{datetime}'
            with Dataset(os.path.join(curr, f)) as ds:
                file_vars = list(ds.variables.keys())
            return file_args, file_vars, t

    raise IOError('No file name in passed directory fits to template')


def _imgstack(img_path, parameters, grid, fntempl, startdate=None):
    subpath_templ = None
    if startdate is not None and os.path.isdir(
            os.path.join(img_path, str(pd.to_datetime(startdate).year))):
        subpath_templ = ('%Y',)
    elif startdate is None and any(
            os.path.isdir(os.path.join(img_path, d)) and d.isdigit()
            for d in os.listdir(img_path)):
        subpath_templ = ('%Y',)

    return C3S_Nc_Img_Stack(
        data_path=img_path,
        parameters=parameters,
        subgrid=grid,
        flatten=True,
        fillval=dict(_fillval),
        fntempl=fntempl,
        subpath_templ=subpath_templ)


def patch_ts(img_path,
             ts_path,
             dates,
             parameters=None,
             fntempl=_default_template,
             imgbuffer=100,
             ignore_meta=False):
    """
    Overwrite the values of existing time stamps in time series files with
    data from the image files, e.g. when a new subversion of some images
    was released that replaces previous data. Only time stamps that already
    exist in the time series files can be patched (to append new time stamps
    use :func:`extend_ts`).

    Parameters
    ----------
    img_path: str
        Path where the image files are stored
    ts_path: str
        Path where the time series files (and grid.nc) are stored
    dates: list[datetime]
        Time stamps to patch
    parameters: list[str], optional (default: None)
        Parameters to patch. If None, all image variables that are also in
        the time series files are patched.
    fntempl: str or list[str], optional
        Image file name templates
    imgbuffer: int, optional (default: 100)
        Number of images to read into memory at once.
    ignore_meta: bool, optional (default: False)
        Do not update the time series attributes (e.g. flag meanings) with
        the attributes of the patched images.

    Returns
    -------
    not_patched: list[datetime]
        Time stamps that could not be patched (no image or time stamp not
        in time series files)
    """
    logger = logging.getLogger('img2ts')
    dates = [pd.to_datetime(d).to_pydatetime() for d in dates]
    if len(dates) == 0:
        return []

    grid = load_grid(os.path.join(ts_path, 'grid.nc'))
    cell_files = sorted(glob(os.path.join(ts_path, '[0-9][0-9][0-9][0-9].nc')))
    if len(cell_files) == 0:
        raise ValueError(f"No time series files found in {ts_path}")

    with Dataset(cell_files[0]) as ds:
        ts_vars = [v for v in ds.variables if
                   ds.variables[v].dimensions == ('locations', 'time')]
    if parameters is None:
        parameters = ts_vars
    parameters = [p for p in parameters if p in ts_vars]

    stack = _imgstack(img_path, parameters, grid, fntempl, startdate=dates[0])

    gpis = np.asarray(grid.activegpis)
    order = np.argsort(gpis)
    sorted_gpis = gpis[order]

    not_patched = set()

    for i in range(0, len(dates), imgbuffer):
        chunk = dates[i:i + imgbuffer]
        imgs = {}
        for d in chunk:
            try:
                imgs[d] = stack.read(d).data
            except IOError:
                not_patched.add(d)
        if len(imgs) == 0:
            continue

        found = {d: False for d in imgs.keys()}

        for f in cell_files:
            with Dataset(f, 'a') as ds:
                time = ds.variables['time']
                times = time[:]
                locs = np.ma.filled(ds.variables['location_id'][:], -1)
                pos = np.searchsorted(sorted_gpis, locs)
                pos[pos >= len(sorted_gpis)] = 0
                valid = (sorted_gpis[pos] == locs) & (locs >= 0)
                img_idx = order[pos[valid]]
                rows = np.where(valid)[0]
                if len(rows) == 0:
                    continue

                for d, data in imgs.items():
                    t = date2num(d, time.units,
                                 getattr(time, 'calendar', 'standard'))
                    tidx = np.where(np.isclose(times, t, atol=1e-6))[0]
                    if len(tidx) == 0:
                        continue
                    found[d] = True
                    for p in parameters:
                        if p not in data:
                            continue
                        var = ds.variables[p]
                        vals = np.ma.filled(
                            np.asarray(data[p])[img_idx],
                            getattr(var, '_FillValue', np.nan))
                        var[rows, tidx[0]] = vals.astype(var.dtype)

        for d, ok in found.items():
            if not ok:
                not_patched.add(d)

    not_patched = sorted(not_patched)

    if not ignore_meta:
        inv = img_inventory(img_path, fntempl=fntempl)
        files = [inv.loc[d, 'file'] for d in dates
                 if d not in set(not_patched) and d in inv.index]
        if len(files) > 0:  # attributes of the latest patched image
            ts_vars = [p for p in parameters if p != SUBVERSION_VAR]
            write_ts_attrs(ts_path, *read_image_attrs(files[-1], ts_vars))

    if len(not_patched) > 0:
        msg = (f"Could not patch {len(not_patched)} time stamps (no image or "
               f"time stamp missing in time series): {not_patched[:10]} ...")
        logger.warning(msg)
        warnings.warn(msg)

    return not_patched


def _last_ts_date(ts_path):
    """
    Last time stamp in the time series files (None if not readable).
    """
    from netCDF4 import num2date
    cell_files = sorted(glob(os.path.join(ts_path, '[0-9][0-9][0-9][0-9].nc')))
    if len(cell_files) == 0:
        return None
    with Dataset(cell_files[0]) as ds:
        t = ds.variables['time']
        if t.size == 0:
            return None
        last = num2date(np.nanmax(t[:]), t.units,
                        getattr(t, 'calendar', 'standard'))
    return pd.Timestamp(str(last))


def extend_ts(img_path,
              ts_path,
              fntempl=_default_template,
              startdate=None,
              freq=None,
              n_proc=1,
              patch=True):
    """
    Update time series with the available image data. This function is only
    applied to time series file that were created using the img2ts function.

    1) If `patch` is True: Images that were replaced by a newer subversion
       (since the time series were created / last updated) are used to
       overwrite the values in the time series files.
    2) Any new images after the end of the time series are appended.

    This will process only parameters that are already present in the time
    series files.

    Parameters
    ----------
    img_path: str
        Path where the image files are stored
    ts_path: str
        Path where the time series files to append to are stored
    fntempl: str, optional (default: see :const:`c3s_sm.const.fntempl`)
        Template that image files follow, must contain a section {datetime}
        where the date is parsed from.
    startdate: str, optional (default: None)
        Date of the first image to append. If None, then we use the next
        available image to the last date in the time series.
    freq: str, optional (default: None)
        Deprecated, not used anymore. New images are found from the image
        files directly (first image after the last time stamp in the time
        series).
    n_proc: int, optional (default: 1)
        Number of parallel processes to read and write data.
    patch: bool, optional (default: True)
        Overwrite values in the time series where a newer subversion of the
        image is available than the one used to create the time series.

    Returns
    -------
    patched: list[datetime]
        Time stamps for which data was replaced with a newer subversion
    """
    ts_props = read_summary_yml(ts_path)

    update_image_summary_file(img_path, fntempl=fntempl)
    img_props = read_summary_yml(img_path)

    if freq is not None:
        warnings.warn("`freq` is not used anymore and will be removed.",
                      DeprecationWarning)
    kwargs = ts_props['img2ts_kwargs']
    kwargs['fntempl'] = fntempl
    # records created with older package versions have no subversion var
    kwargs.setdefault('subversion', False)

    # Last time stamp that is actually in the time series (the stored
    # enddate is the one that was requested, there might be no image for it)
    ts_end = _last_ts_date(ts_path)
    if ts_end is None:
        ts_end = pd.to_datetime(kwargs['enddate'])
    inv = img_inventory(img_path, fntempl=fntempl)

    # 1) Patch time stamps where a newer subversion is available ------------
    patched, not_patched = [], []
    old_periods = ts_props.get('subversion_periods', None)
    if patch and (old_periods is not None) and len(inv) > 0:
        inv_old = inv[inv.index <= ts_end]
        old = expand_subversion_periods(old_periods, inv_old.index)
        newer = inv_old['code'][old.notna() & (inv_old['code'] > old)]
        if len(newer) > 0:
            print(f"Replace data for {len(newer)} time stamps with newer "
                  f"subversions: {newer.index[0].date()} to "
                  f"{newer.index[-1].date()}")
            not_patched = patch_ts(
                img_path, ts_path, newer.index.to_pydatetime(),
                parameters=kwargs['parameters'], fntempl=fntempl,
                ignore_meta=kwargs.get('ignore_meta', False))
            patched = [d for d in newer.index.to_pydatetime()
                       if d not in set(not_patched)]

            if len(patched) > 0:
                # Update subversion info in the summary file
                codes = expand_subversion_periods(old_periods, inv_old.index)
                codes[patched] = inv_old.loc[patched, 'code']
                update_ts_summary_file(
                    ts_path, props={'subversion_periods':
                                    subversion_periods(codes)})
    elif patch and old_periods is None:
        warnings.warn("No subversion information found in time series "
                      "summary file, cannot detect replaced images. Only "
                      "new images are appended.")

    # 2) Extend time series with new images ---------------------------------
    if startdate is None:
        # first image after the last time stamp in the time series
        new = inv.index[inv.index > ts_end]
        startdate = new.min() if len(new) > 0 else None
    else:
        startdate = pd.to_datetime(startdate)

    enddate = pd.to_datetime(img_props['period_to'])

    if (startdate is not None) and (startdate <= enddate):
        kwargs["startdate"] = startdate
        kwargs["enddate"] = enddate
        kwargs["img_path"] = img_path
        kwargs["ts_start"] = kwargs.get('ts_start', None)
        img2ts(ts_path=ts_path, n_proc=n_proc, **kwargs)

    return patched


def _update_ts_attrs(ts_path, img_file, parameters, props,
                     ignore_meta=False, subversion=True):
    """
    Write attributes to the time series files. Variable attributes (units,
    flag meanings, ...) and global attributes are taken from the latest
    image file that was used (see :func:`c3s_sm.misc.read_image_attrs`).
    """
    var_attrs, glob_attrs = {}, {}
    if not ignore_meta and img_file is not None:
        var_attrs, glob_attrs = read_image_attrs(img_file, parameters=[
            p for p in parameters if p != SUBVERSION_VAR])
        glob_attrs.update({
            'product': str(props.get('sensor_type', 'unknown')).upper(),
            'temporal_sampling': str(props.get('freq', 'unknown')).upper(),
            'version': str(props.get('version', 'unknown')),
        })
    if subversion:
        var_attrs[SUBVERSION_VAR] = dict(SUBVERSION_ATTRS)
    if len(var_attrs) > 0 or len(glob_attrs) > 0:
        write_ts_attrs(ts_path, var_attrs, glob_attrs)


def img2ts(img_path,
           ts_path,
           startdate,
           enddate,
           parameters=None,
           land_points=True,
           bbox=None,
           cells=None,
           ignore_meta=False,
           fntempl=_default_template,
           overwrite=False,
           imgbuffer=250,
           n_proc=1,
           subversion=True,
           ts_start=None):
    """
    Reshuffle method applied to C3S data.
    If multiple image files are available for a time stamp (e.g. different
    subversions such as v202505.0.0 and v202505.2.0), the one with the latest
    subversion is used.

    Parameters
    ----------
    img_path: str
        input path where c3s images were downloaded.
    ts_path : str, optional (default: None)
        Output path.
    startdate : datetime or str
        Start date. If None is passed, then we will try to detect
        the start of the available image files in img_path
    enddate : datetime or str
        End date. If None is passed, then we will try to detect the date of
        the last available image file
    parameters: list, optional (default: None)
        parameters to read and convert to time series. If None is passed, then
        we use all available parameters from the input files.
    land_points : bool, optional (default: True)
        Use the land grid to calculate time series on.
        Leads to faster processing and smaller files.
    bbox : tuple, optional (default: None)
        Min lon, min lat, max lon, max lat
        BBox to read data for. Data outside the bbox is ignored in the
        conversion step. This option is incompatible with the cells keyword.
    cells: tuple, optional (default: None)
        To limit the processing to certain cells. This option is incompatible
        with the bbox keyword.
    ignore_meta : bool, optional (default: False)
        Do not transfer variable and global attributes from the image files
        to the time series. Attributes are taken from the latest image file
        (flag_values without flag_masks of older products are skipped, as
        they only describe the flags that occur in a single image).
    fntempl: str, optional (default: see :const:`c3s_sm.const.fntempl`)
        Template that image files follow, must contain a section {datetime}
        where the date is parsed from.
    overwrite: bool, optional (default: False)
        If this option is activated, then any existing files on the output
        directory will be deleted before the conversion takes place.
        Otherwise the program will try to append new data to existing files.
        To extend existing time series, it is recommended to use the `extend_ts`
        function instead.
    imgbuffer: int, optional (default: 250)
        How many images to read at once before writing time series.
    n_proc: int, optional (default: 1)
        Number of parallel processes to read and write data.
    subversion: bool, optional (default: True)
        Add a variable `subversion` to the time series, that contains the
        subversion of the image file that each value was taken from (encoded
        as integer, X.Y -> X*100+Y, e.g. v202505.2.0 -> 200). Can be used to
        filter data from older subversions.
    ts_start: datetime, optional (default: None)
        Start of the time series record (if this call extends an existing
        record). Only used for the summary file. If None, startdate is used.
    """
    if Path(img_path) in Path(ts_path).parents:
        raise ValueError("The time series directory can not be a subdirectory "
                         "of the image directory.")

    templates = fntempl  # original template(s) to parse file names

    grid = SMECV_Grid_v052('land') if land_points else SMECV_Grid_v052(None)

    if (bbox is not None) and (cells is not None):
        raise ValueError(
            "Please either pass a bounding box or cells, not both")

    if bbox:
        grid = grid.subgrid_from_bbox(*bbox)
    if cells:
        grid = grid.subgrid_from_cells(cells)

    if parameters is None:
        file_args, file_vars, fntempl = parse_filename(img_path, fntempl=fntempl)
        parameters = [p for p in file_vars if p not in ['lat', 'lon', 'time']]

    parameters = list(parameters)
    if subversion and SUBVERSION_VAR not in parameters:
        parameters.append(SUBVERSION_VAR)

    startdate = pd.to_datetime(startdate).to_pydatetime()
    enddate = pd.to_datetime(enddate).to_pydatetime()

    input_dataset = _imgstack(img_path, parameters, grid, fntempl,
                              startdate=startdate)

    # Product properties from the file names (independent of ignore_meta)
    prod_args = input_dataset.fname_args
    props = {
        'freq': str(prod_args.get('freq', 'unknown')).upper(),
        'sensor_type': str(prod_args.get('product', 'unknown')).lower(),
        'version': prod_args.get('version', 'unknown')
    }

    if overwrite:
        if os.path.exists(ts_path):
            shutil.rmtree(ts_path)

    if not os.path.exists(ts_path):
        os.makedirs(ts_path)

    # secret switch to circumvent imagebase connection (to speed up tests)
    if os.environ.get("C3S_SM_NO_IMAGE_BASE_CONNECTION", "0") == "1":
        pass
    else:
        input_dataset = ImageBaseConnection(input_dataset)

    if isinstance(grid, pygeogrids.CellGrid):
        _cellsize = None
    else:
        _cellsize = 5

    reshuffler = Img2Ts(
        input_dataset=input_dataset,
        outputpath=ts_path,
        startdate=startdate,
        enddate=enddate,
        input_grid=grid,
        imgbuffer=imgbuffer,
        cellsize_lat=_cellsize,
        cellsize_lon=_cellsize,
        global_attr=None,
        zlib=True,
        unlim_chunksize=1000,
        ts_attributes=None,
        n_proc=n_proc,
        backend='multiprocessing')

    reshuffler.calc()

    # Keep track of the subversions of the images that were used
    inv = img_inventory(img_path, fntempl=templates)
    inv = inv[(inv.index >= startdate) & (inv.index <= enddate)]

    # Variable and global attributes from the image files
    _update_ts_attrs(ts_path, inv['file'].iloc[-1] if len(inv) > 0 else None,
                     parameters, props, ignore_meta=ignore_meta,
                     subversion=subversion)
    try:
        old_periods = read_summary_yml(ts_path).get('subversion_periods', [])
    except FileNotFoundError:
        old_periods = []
    if overwrite:
        old_periods = []
    old_periods = [p for p in (old_periods or [])
                   if pd.to_datetime(p['from']) < startdate]
    for p in old_periods:  # cut at new startdate
        if pd.to_datetime(p['to']) >= startdate:
            p['to'] = str((startdate - relativedelta(days=1)).date())
    new_periods = subversion_periods(inv['code'])
    if len(old_periods) > 0 and len(new_periods) > 0 and \
            old_periods[-1]['code'] == new_periods[0]['code']:
        new_periods[0]['from'] = old_periods.pop(-1)['from']
    props['subversion_periods'] = old_periods + new_periods

    kwargs = {
        'ts_start': ts_start or startdate,
        'subversion': subversion,
        'parameters': list(parameters),
        'land_points': land_points,
        'enddate': enddate,
        'img_path': img_path,
        'cells': None if cells is None else list(cells),
        'bbox': None if bbox is None else list(bbox),
        "fntempl": templates,
        'ignore_meta': ignore_meta
    }

    props["img2ts_kwargs"] = kwargs

    update_ts_summary_file(ts_path, collect_cov=False, props=props)
