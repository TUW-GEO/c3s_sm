# -*- coding: utf-8 -*-
"""
Conversion of images to time series (and updates of time series).
Images are always copied to a temporary folder first, as the conversion
writes a summary file into the image folder.
"""
import datetime
import glob
import os
import shutil
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
import numpy.testing as nptest
import pandas as pd
import pytest
from netCDF4 import Dataset

from c3s_sm.interface import C3STs
from c3s_sm.misc import img_infer_file_props, read_summary_yml
from c3s_sm.reshuffle import img2ts, extend_ts

testdata_path = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "c3s_sm-test-data")
v202605 = os.path.join(testdata_path, 'v202605')
vienna = (16.375, 48.125)
bbox = ['14', '46', '18', '50']  # around vienna


@pytest.fixture(autouse=True)
def _no_image_base_connection():
    # secret switch to speed up the tests
    os.environ["C3S_SM_NO_IMAGE_BASE_CONNECTION"] = "1"
    yield
    os.environ.pop("C3S_SM_NO_IMAGE_BASE_CONNECTION", None)


def _cell_file(ts_path):
    return glob.glob(os.path.join(ts_path, '[0-9][0-9][0-9][0-9].nc'))[0]


def _copy(src_dir, dst_dir, pattern='*.nc'):
    """Copy image files (keeping the year folders)"""
    for f in glob.glob(os.path.join(src_dir, '**', pattern), recursive=True):
        target = os.path.join(dst_dir, os.path.relpath(f, src_dir))
        os.makedirs(os.path.dirname(target), exist_ok=True)
        shutil.copy(f, target)


def _set_sm(filename, value):
    """Set all valid sm values in an image file (e.g. a new sub-version)"""
    with Dataset(filename, 'a') as ds:
        sm = ds.variables['sm'][:]
        ds.variables['sm'][:] = np.ma.where(sm.mask, sm, value)


def test_parse_filename():
    file_args = img_infer_file_props(
        os.path.join(v202605, 'combined-daily'), start_from='first')
    assert file_args['unit'] == 'V'
    assert file_args['product'] == 'COMBINED'
    assert file_args['freq'] == 'DAILY'
    assert file_args['record'] == 'TCDR'
    assert file_args['version'] == 'v202605'
    assert file_args['subversion'] == '0.0'


@pytest.mark.parametrize("interface", ["cmd", "python"])
def test_reshuffle_and_update_daily_subversions(interface):
    """
    Create time series from the first 2 days, then a new sub-version of the
    2nd day (replaces the values in the time series) and the 3rd day (in
    3 sub-versions, the latest is used) become available.
    """
    with TemporaryDirectory() as tmp:
        img_path = os.path.join(tmp, 'img')
        ts_path = os.path.join(tmp, 'ts')
        src = os.path.join(v202605, 'combined-daily')
        _copy(src, img_path, '*-20251229*.0.0.nc')
        _copy(src, img_path, '*-20251230*-TCDR-*.0.0.nc')

        if interface == 'python':
            img2ts(img_path, ts_path, '2025-12-29', '2025-12-30',
                   bbox=[int(b) for b in bbox], n_proc=2)
        else:
            r = subprocess.call(['c3s_sm', 'reshuffle', img_path, ts_path,
                                 '-s', '2025-12-29', '-e', '2025-12-30',
                                 '--bbox', *bbox, '--n_proc', '2'])
            assert r == 0

        assert read_summary_yml(ts_path)['subversion_periods'] == [
            {'code': 0, 'from': '2025-12-29', 'to': '2025-12-30'}]

        # new data: 12-30 in sub-version 1, 12-31 in sub-versions 0 and 2
        _copy(src, img_path, '*-20251230*.1.0.nc')
        _copy(src, img_path, '*-20251231*.nc')
        _set_sm(glob.glob(os.path.join(img_path, '2025',
                                       '*-20251230*.1.0.nc'))[0], 0.11)

        if interface == 'python':
            patched = extend_ts(img_path, ts_path)
            assert patched == [datetime.datetime(2025, 12, 30)]
        else:
            r = subprocess.call(['c3s_sm', 'update_ts', img_path, ts_path])
            assert r == 0
            out = subprocess.run(['c3s_sm', 'update_ts', img_path, ts_path,
                                  '--dry-run', 'True'], text=True,
                                 stdout=subprocess.PIPE).stdout
            assert out.split()[:2] == [img_path, ts_path]

        ds = C3STs(ts_path, remove_nans=True)
        ts = ds.read(*vienna)
        ds.close()
        assert isinstance(ts.index, pd.DatetimeIndex)
        assert list(ts['subversion'].values) == [0, 100, 200]
        nptest.assert_allclose(ts['sm'].values, [0.28456, 0.11, 0.27959],
                               rtol=1e-4)
        # filter values of older sub-versions
        assert ts[ts['subversion'] >= 200].index.size == 1

        props = read_summary_yml(ts_path)
        assert props['freq'] == 'DAILY'
        assert props['version'] == 'v202605'
        assert props['sensor_type'] == 'combined'
        assert props['img2ts_kwargs']['enddate'] == \
            datetime.datetime(2025, 12, 31)
        assert props['subversion_periods'] == [
            {'code': 0, 'from': '2025-12-29', 'to': '2025-12-29'},
            {'code': 100, 'from': '2025-12-30', 'to': '2025-12-30'},
            {'code': 200, 'from': '2025-12-31', 'to': '2025-12-31'}]

        # attributes and data types come from the images
        with Dataset(_cell_file(ts_path)) as nc:
            sensor = nc['sensor']
            assert sensor.dtype == np.int32
            assert nc['flag'].dtype == np.int16
            assert nc['dnflag'].dtype == np.int8
            assert sensor.flag_masks.dtype == sensor.dtype
            assert sensor.flag_masks.tolist() == [2 ** i for i in range(17)]
            assert sensor.flag_meanings.split()[-1] == 'FY3C'
            assert 'flag_values' not in sensor.ncattrs()
            assert nc['sm'].units == 'm3 m-3'
            assert nc['subversion'].comment.startswith('Subversion')
            assert nc.product_version == 'v202605.0.0'
            assert nc.temporal_sampling == 'DAILY'
            assert not hasattr(nc, 'tracking_id')


@pytest.mark.parametrize("product,dates,var,should", [
    ('rzsm-daily', ('2025-12-31', '2025-12-31'), 'rzsm_1', [0.29591]),
    ('ft-daily', ('2025-12-31', '2025-12-31'), 'ft', [0]),
    ('combined-monthly', ('2025-11-01', '2025-12-01'), 'sm',
     [0.29659, 0.30898]),
])
def test_reshuffle_products(product, dates, var, should):
    with TemporaryDirectory() as tmp:
        img_path = os.path.join(tmp, 'img')
        ts_path = os.path.join(tmp, 'ts')
        _copy(os.path.join(v202605, product), img_path)
        img2ts(img_path, ts_path, *dates, bbox=[int(b) for b in bbox])

        ds = C3STs(ts_path, remove_nans=True)
        ts = ds.read(*vienna)
        ds.close()
        nptest.assert_allclose(ts[var].values, should, rtol=1e-4)
        assert list(ts['subversion'].values) == [0] * len(should)
        props = read_summary_yml(ts_path)
        assert props['sensor_type'] == product.split('-')[0]
        assert props['freq'] == product.split('-')[1].upper()


def test_update_ts_after_requested_enddate():
    # The time series were created with an end date after the last image
    # (e.g. end of month for monthly images). The next image must still be
    # appended, independent of the requested end date.
    with TemporaryDirectory() as tmp:
        img_path = os.path.join(tmp, 'img')
        ts_path = os.path.join(tmp, 'ts')
        src = os.path.join(v202605, 'combined-monthly')
        _copy(src, img_path, '*-20251101*.nc')
        img2ts(img_path, ts_path, startdate='2025-11-01',
               enddate='2025-11-30', bbox=[int(b) for b in bbox])

        _copy(src, img_path, '*-20251201*.nc')
        extend_ts(img_path, ts_path)

        ds = C3STs(ts_path, remove_nans=True, parameters=['sm'])
        ts = ds.read(*vienna)
        ds.close()
        assert list(ts.index) == [pd.Timestamp('2025-11-01'),
                                  pd.Timestamp('2025-12-01')]
        assert read_summary_yml(ts_path)['img2ts_kwargs']['enddate'] == \
            datetime.datetime(2025, 12, 1)


@pytest.mark.parametrize("interface", ["cmd", "python"])
def test_reshuffle_older_product_version(interface):
    """
    Older products (here v201912) use a different file format (e.g. flag
    values instead of masks, that only describe the values in the image).
    These flag descriptions are not transferred to the time series.
    """
    with TemporaryDirectory() as tmp:
        img_path = os.path.join(tmp, 'img')
        ts_path = os.path.join(tmp, 'ts')
        _copy(os.path.join(testdata_path, 'v201912', 'combined-monthly'), img_path)

        if interface == 'python':
            img2ts(img_path, ts_path, '2019-10-01', '2019-10-01',
                   bbox=[-10, 40, 10, 50], land_points=False)
            extend_ts(img_path, ts_path)
        else:
            subprocess.call(['c3s_sm', 'reshuffle', img_path, ts_path,
                             '-s', '2019-10-01', '-e', '2019-10-01',
                             '--bbox', '-10', '40', '10', '50',
                             '--land', 'False'])
            subprocess.call(['c3s_sm', 'update_ts', img_path, ts_path])

        ds = C3STs(ts_path, remove_nans=True)
        ts = ds.read(4.125, 46.875)
        ds.close()
        # the (ICDR) image 2020-01 is appended
        assert list(ts.index) == [pd.Timestamp('2019-10-01'),
                                  pd.Timestamp('2020-01-01')]
        nptest.assert_allclose(ts['sm'].values, [0.291388, 0.316130],
                               rtol=1e-5)
        nptest.assert_allclose(ts['sensor'].values, [768, 256])
        assert list(ts['subversion'].values) == [0, 0]

        props = read_summary_yml(ts_path)
        assert props['version'] == 'v201912'
        assert props['freq'] == 'MONTHLY'

        with Dataset(_cell_file(ts_path)) as nc:
            assert nc['sm'].units == 'm3 m-3'
            for attr in ['flag_values', 'flag_masks', 'flag_meanings']:
                assert attr not in nc['sensor'].ncattrs()
