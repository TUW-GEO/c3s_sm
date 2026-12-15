import os
import numpy as np
import warnings
from glob import glob
import pandas as pd
from typing import Union, List
import yaml
from parse import parse
from c3s_sm.const import fntempl as _default_template
from c3s_sm.versions import subversion_rank, subversion_code
import xarray as xr
from repurpose.process import parallel_process


def collect_ts_cov(data_path: str, n_proc=1, progressbar=False):
    """
    Open all time series files in a directory (slow) and detect the
    temporal coverage.

    Parameters
    ----------
    data_path : str
        Path where the cell files are stored.
    progressbar: bool, optional (default: False)
        Show progress bar when looping through files.

    Returns
    -------
    periods: dict
        Periods coverged by the time series files.
        {(start, end): [cell, cell, ...], ...}
    """
    fl = glob(
        os.path.join(data_path, '**', "[0-9][0-9][0-9][0-9].nc"),
        recursive=True)

    if len(fl) == 0:
        raise ValueError(f"No matching files found in {data_path}")

    def _func(f: str) -> tuple:
        cell = int(os.path.basename(f).split('.')[0])
        with xr.open_dataset(f) as ds:
            start = pd.to_datetime(min(ds['time'].values)).to_pydatetime()
            end = pd.to_datetime(max(ds['time'].values)).to_pydatetime()
            parameters = list(ds.data_vars)

        return start, end, cell, parameters

    se = parallel_process(
        _func,
        ITER_KWARGS=dict(f=fl),
        show_progress_bars=progressbar,
        backend='threading',
        n_proc=n_proc)

    periods = {}
    parameters = None

    for start, end, cell, param in se:
        if (start, end) not in periods.keys():
            periods[(start, end)] = []
        periods[(start, end)].append(cell)
        if parameters is None:
            parameters = sorted(param)
        else:
            if sorted(param) != parameters:
                warnings.warn(f"Found different parameters for cell {cell}")

    return periods, parameters

def _parse(files, fntempl: List) -> (dict, str, str):
    if len(fntempl) == 0:
        raise ValueError("No templates given")

    for f in files:
        file_args = None
        for t in fntempl:
            file_args = parse(t, os.path.basename(f))
            if file_args is not None:
                break
        if file_args is None:
            continue
        return file_args.named, t, f

    return None, None, None


def parse_file(filename: str, fntempl: Union[str, List[str]] = _default_template
               ) -> Union[dict, None]:
    """
    Parse a single file name with the passed template(s).
    Returns the parsed fields or None if no template matches.
    """
    if isinstance(fntempl, str):
        fntempl = [fntempl]
    args, _, _ = _parse([filename], fntempl)
    return args


def file_rank(filename: str, fntempl: Union[str, List[str]] = _default_template
              ) -> tuple:
    """
    Rank of an image file. For multiple files with the same time stamp, the
    one with the highest rank should be used (i.e. the latest subversion,
    and the CDR over the ICDR for the same subversion).
    """
    args = parse_file(filename, fntempl) or {}
    return subversion_rank(args.get('version', ''), args.get('subversion'),
                           args.get('record'))


def img_inventory(path: str,
                  fntempl: Union[str, List[str]] = _default_template
                  ) -> pd.DataFrame:
    """
    List all image files in a directory (and subdirectories), and select for
    each time stamp the file to use (latest subversion).
    Does not open any files.

    Parameters
    ----------
    path: str
        Root directory of the image files
    fntempl: str or list[str], optional
        Templates to parse the file names.

    Returns
    -------
    inventory: pd.DataFrame
        Index: time stamp of the images. Columns: `file` (selected file path),
        `version`, `subversion`, `record`, `code` (integer subversion code,
        see :func:`c3s_sm.versions.subversion_code`), `major` (main subversion
        number) and `n_files` (number of files found for the time stamp).
    """
    if isinstance(fntempl, str):
        fntempl = [fntempl]

    files = glob(os.path.join(path, '**', '*.nc'), recursive=True)

    rows = {}
    for f in files:
        args = parse_file(f, fntempl)
        if args is None or 'datetime' not in args:
            continue
        try:
            dt = pd.to_datetime(args['datetime'], format='%Y%m%d%H%M%S')
        except (ValueError, TypeError):
            dt = pd.to_datetime(args['datetime'])
        rank = subversion_rank(args.get('version', ''), args.get('subversion'),
                               args.get('record'))
        entry = dict(file=f,
                     version=args.get('version'),
                     subversion=args.get('subversion'),
                     record=args.get('record'),
                     code=subversion_code(args.get('version', ''),
                                          args.get('subversion')),
                     major=rank[0],
                     rank=rank)
        if dt in rows:
            n = rows[dt]['n_files'] + 1
            # same rank: use the last file when sorted by name
            if (rank, f) > (rows[dt]['rank'], rows[dt]['file']):
                rows[dt] = entry
            rows[dt]['n_files'] = n
        else:
            entry['n_files'] = 1
            rows[dt] = entry

    cols = ['file', 'version', 'subversion', 'record', 'code', 'major',
            'n_files']
    if len(rows) == 0:
        return pd.DataFrame(columns=cols, index=pd.DatetimeIndex([]))

    df = pd.DataFrame.from_dict(rows, orient='index')[cols]
    return df.sort_index()


def subversion_periods(codes: pd.Series) -> list:
    """
    Compress a series of subversion codes (index: time stamps) into a list
    of periods with the same code.
    e.g. [{'code': 0, 'from': '2025-01-01', 'to': '2026-08-31'}, ...]
    """
    codes = codes.dropna().sort_index()
    periods = []
    if len(codes) == 0:
        return periods
    groups = (codes != codes.shift()).cumsum()
    for _, g in codes.groupby(groups):
        periods.append({'code': int(g.iloc[0]),
                        'from': str(g.index[0].date()),
                        'to': str(g.index[-1].date())})
    return periods


def expand_subversion_periods(periods: list, index: pd.DatetimeIndex
                              ) -> pd.Series:
    """
    Inverse of :func:`subversion_periods`, for the passed time stamps.
    Time stamps that are not covered by any period are NaN.
    """
    s = pd.Series(index=index, dtype=float)
    for p in periods or []:
        mask = (index >= pd.to_datetime(p['from'])) & \
               (index <= pd.to_datetime(p['to']) + pd.Timedelta(hours=23))
        s[mask] = p['code']
    return s


def img_infer_file_props(path: str,
                         fntempl: Union[str,List[str]] = _default_template,
                         start_from='last') -> dict:
    """
    Parse file names to retrieve properties from :func:`c3s_sm.const.fntempl`.
    Does not open any files.
    """
    if isinstance(fntempl, str):
        fntempl = [fntempl]

    files = glob(os.path.join(path, '**', '*.nc'), recursive=True)
    files.sort()
    if len(files) == 0:
        raise ValueError(f"No matching files for chosen template found in "
                         f"the directory {path}")
    else:
        if start_from.lower() == 'last':
            files = files[::-1]
        elif start_from.lower() == 'first':
            pass
        else:
            raise NotImplementedError(f"`start_from` must be one of: "
                                      f"`first`, `last`.")

        file_args, _, _ = _parse(files, fntempl)

        if file_args is not None:
            return file_args

    raise ValueError(f"No matching files for chosen template found in the "
                     f"directory {path}")


def read_summary_yml(path: str) -> dict:
    """
    Read image summary and return fields as dict.
    """
    path = os.path.join(path, 'overview.yml')

    with open(path, 'r') as stream:
        props = yaml.safe_load(stream)

    return props


def get_first_image_date(path: str, fntempl: str = _default_template) -> str:
    """
    Parse files in the given directory (or any subdir) using the passed
    filename template. props will contain all fields specified in the template.
    the `datetime` field is required and used to determine the first image date.

    Parameters
    ----------
    path: str
        Path to the directory containing the image files
    fntempl: str, optional
        The filename template used to parse image file names.
        Must contain a field `datetime` that indicates the location of the
        image time stamp in the filename.

    Returns
    -------
    date: str
        Parse date from the first found image file that matches `fntempl`.
    """
    try:
        props = img_infer_file_props(path, fntempl=fntempl, start_from='first')
        startdate = props['datetime']
    except ValueError:
        raise ValueError('Could not infer start date from image files. '
                         'Please specify startdate manually.')
    return startdate


def get_last_image_date(path: str, fntempl: str) -> str:
    """
    Parse files in the given directory (or any subdir) using the passed
    filename template. props will contain all fields specified in the template.
    the `datetime` field is required and used to determine the last image date.

    Parameters
    ----------
    path: str
        Path to the directory containing the image files
    fntempl: str (optional)
        The filename template used to parse image file names.
        Must contain a field `datetime` that indicates the location of the
        image time stamp in the filename.

    Returns
    -------
    date: str
        Parse date from the last found image file that matches `fntempl`.
    """
    try:
        props = img_infer_file_props(path, fntempl=fntempl, start_from='last')
        enddate = props['datetime']
    except ValueError:
        raise ValueError('Could not infer end date from image files. '
                         'Please specify enddate manually.')
    return enddate


def update_image_summary_file(data_path: str,
                              out_file=None,
                              fntempl: str = _default_template):
    """
    Summarize image metadata as yml file

    Parameters
    ----------
    data_path: str
        Root path to the image archive
    out_file: str, optional (default: None)
        Path to summary file. File will be created/updated.
        If not specified, then `data_path` is used. If a file already exists,
        it will be overwritten.
    fntempl: str, optional
        The filename template used to parse image file names.
        Must contain a field `datetime` that indicates the location of the
        image time stamp in the filename.
    """
    first_image_date = get_first_image_date(data_path, fntempl=fntempl)
    last_image_date = get_last_image_date(data_path, fntempl=fntempl)

    props = img_infer_file_props(data_path, fntempl=fntempl,
                                 start_from='first')
    _ = props.pop("datetime")
    props['period_from'] = str(pd.to_datetime(first_image_date).date())
    props['period_to'] = str(pd.to_datetime(last_image_date).date())

    # Subversions of the (latest) images, see c3s_sm.versions.subversion_code
    inv = img_inventory(data_path, fntempl=fntempl)
    if len(inv) > 0:
        props['subversion'] = str(inv['subversion'].iloc[-1])
        props['subversion_periods'] = subversion_periods(inv['code'])

    if out_file is None:
        out_file = os.path.join(data_path, f"overview.yml")

    with open(out_file, 'w') as f:
        yaml.dump(props, f, default_flow_style=False)


def update_ts_summary_file(data_path, props=None, collect_cov=False, **kwargs):
    """
    Create a summary yml file that contains the most relevant information
    for a dataset. This information is then also used to update/extent the
    record.

    Parameters
    ----------
    data_path: str
        Path where the time series files are stored and where the file
        overview.yml will be stored.
    props: dict, optional
        Additional information to write down
    collect_cov: bool, optional (False)
        Loop through all available cell files and detect their tempora coverage.
        Will add one or multiple `periodX` fields to the summary file, which
        indicate the temporal coverage of each cell.
    kwargs:
        Additional keyword arguments are passed to `collect_ts_cov`
    """

    if collect_cov:
        periods = collect_ts_cov(data_path, **kwargs)
    else:
        periods = None

    try:
        old_props = read_summary_yml(data_path)
    except FileNotFoundError:
        old_props = {}

    props = {} if props is None else props
    if periods is not None:
        i = 1
        for startend, cells in periods.items():
            props[f'period{i}'] = dict(
                start=str(startend[0]),
                end=str(startend[1]),
                N=len(cells),
                cells=sorted(cells))

    out_file = os.path.join(data_path, f"overview.yml")

    # keep old props (except datetime)
    for k, v in old_props.items():
        if k not in props and not k.startswith('period'):
            props[k] = v

    for k, v in props.items():
        if isinstance(v, tuple):
            props[k] = list(v)

    with open(out_file, 'w') as f:
        yaml.dump(props, f, default_flow_style=False, sort_keys=False)

    return props


def delete_empty_directories(path: str):
    """
    Delete empty dirs in path
    """
    for root, dirs, files in os.walk(path, topdown=False):
        for dir_name in dirs:
            dir_path = os.path.join(root, dir_name)
            # Check if the directory is empty
            if not os.listdir(dir_path):
                os.rmdir(dir_path)


# ---------------------------------------------------------------------------
# NetCDF attributes for time series (taken from the image files)
# ---------------------------------------------------------------------------
#: Global image attributes that only describe a single image file. They are
#: not transferred to the time series.
PER_FILE_GLOBAL_ATTRS = (
    'id', 'tracking_id', 'date_created', 'date_modified', 'history',
    'time_coverage_start', 'time_coverage_end', 'time_coverage_duration',
    'time_coverage_resolution', 'timestamp',
)

#: Variable attributes that are not transferred (handled by the writer)
_SKIP_VAR_ATTRS = ('_FillValue', 'missing_value', 'name', 'coordinates')

#: Variable attributes that must have the dtype of the variable
_TYPED_VAR_ATTRS = ('flag_masks', 'valid_range', 'valid_min', 'valid_max')


def read_image_attrs(filename: str,
                     parameters: Union[List[str], None] = None) -> tuple:
    """
    Read variable and global attributes from an image file.

    Parameters
    ----------
    filename: str
        Path to the netcdf image file
    parameters: list[str], optional
        Variables to read attributes for. If None, all variables except
        dimensions are used.

    Returns
    -------
    var_attrs: dict
        {variable: {attr: value}}
    glob_attrs: dict
        Global attributes, except the ones that describe a single file
        (:const:`PER_FILE_GLOBAL_ATTRS`).

    Notes
    -----
    `flag_values` / `flag_meanings` without `flag_masks` (older products)
    are skipped, as they only list the flag values that occur in the image.
    """
    from netCDF4 import Dataset
    var_attrs = {}
    with Dataset(filename) as ds:
        params = parameters if parameters is not None else \
            [v for v in ds.variables if v not in ds.dimensions]
        for p in params:
            if p not in ds.variables:
                continue
            var = ds.variables[p]
            attrs = {k: var.getncattr(k) for k in var.ncattrs()
                     if k not in _SKIP_VAR_ATTRS}
            # Only bit flags (flag_masks) describe all possible values, a
            # flag_values list (older products) only describes the values
            # in this image, so it is not transferred.
            if 'flag_masks' not in attrs:
                attrs.pop('flag_values', None)
                attrs.pop('flag_meanings', None)
            var_attrs[p] = attrs
        glob_attrs = {k: ds.getncattr(k) for k in ds.ncattrs()
                      if k not in PER_FILE_GLOBAL_ATTRS}
    return var_attrs, glob_attrs


def _cell_files(ts_path: str) -> List[str]:
    return sorted(glob(os.path.join(ts_path, '[0-9][0-9][0-9][0-9].nc')))


def write_ts_attrs(ts_path: str, var_attrs: dict, glob_attrs: dict = None):
    """
    Write variable and global attributes to all time series (cell) files.
    Existing attributes with the same name are replaced. Attributes for
    variables that are not in the files are ignored. Flag values and ranges
    are converted to the dtype of the variable.
    """
    from netCDF4 import Dataset
    glob_attrs = glob_attrs or {}
    for f in _cell_files(ts_path):
        with Dataset(f, 'a') as ds:
            for var, attrs in var_attrs.items():
                if var not in ds.variables:
                    continue
                v = ds.variables[var]
                # flag attributes that are not in the image (anymore)
                for k in ('flag_values', 'flag_masks', 'flag_meanings'):
                    if k not in attrs and k in v.ncattrs():
                        v.delncattr(k)
                for k, val in attrs.items():
                    if k in _SKIP_VAR_ATTRS:
                        continue
                    if k in _TYPED_VAR_ATTRS and v.dtype.kind in 'iuf':
                        val = np.asarray(val).astype(v.dtype)
                    v.setncattr(k, val)
            if len(glob_attrs) > 0:
                ds.setncatts(glob_attrs)
