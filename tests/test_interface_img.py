# -*- coding: utf-8 -*-
"""
Reading C3S SM images (single files and image stacks).
Test data: end of 2025 of C3S SM v202605 (see readme in the test data),
with renamed copies of some combined daily files to simulate sub-versions.
"""
import os
from datetime import datetime

import numpy as np
import numpy.testing as nptest
import pytest
from smecv_grid.grid import SMECV_Grid_v052

from c3s_sm.interface import C3SImg, C3S_Nc_Img_Stack

testdata = os.path.join(os.path.dirname(__file__), 'c3s_sm-test-data',
                        'v202605')
vienna = (16.375, 48.125)


def _file(folder, name):
    return os.path.join(testdata, folder, '2025', name)


def _rowcol(img, lon, lat):
    return np.where((img.lon == lon) & (img.lat == lat))


@pytest.mark.parametrize("folder,name,var,should,long_name", [
    ('combined-daily',
     'C3S-SOILMOISTURE-L3S-SSMV-COMBINED-DAILY-20251231000000-TCDR-v202605.0.0.nc',
     'sm', 0.27959, 'Volumetric Soil Moisture'),
    ('combined-dekadal',
     'C3S-SOILMOISTURE-L3S-SSMV-COMBINED-DEKADAL-20251221000000-TCDR-v202605.0.0.nc',
     'sm', 0.30036, 'Volumetric Soil Moisture'),
    ('combined-monthly',
     'C3S-SOILMOISTURE-L3S-SSMV-COMBINED-MONTHLY-20251201000000-TCDR-v202605.0.0.nc',
     'sm', 0.30898, 'Volumetric Soil Moisture'),
    ('rzsm-daily',
     'C3S-RZSM-L3S-RZSMV-DAILY-20251231000000-TCDR-v202605.0.0.nc',
     'rzsm_1', 0.29591, 'Root Zone Soil Moisture at 0-10 cm'),
    ('ft-daily',
     'C3S-SOILMOISTURE-L3S-FT-DAILY-20251231000000-TCDR-v202605.0.0.nc',
     'ft', 0, 'Soil moisture freeze-thaw state'),
])
def test_read_img_products(folder, name, var, should, long_name):
    ds = C3SImg(_file(folder, name), parameters=None, flatten=False)
    image = ds.read()
    row, col = _rowcol(image, *vienna)
    assert image.data[var].shape == (720, 1440)
    nptest.assert_almost_equal(image.data[var][row, col], should, 4)
    assert image.metadata[var]['long_name'] == long_name


def test_read_img_fillvalues_and_dtypes():
    f = _file('combined-daily', 'C3S-SOILMOISTURE-L3S-SSMV-COMBINED-DAILY-'
                                '20251231000000-TCDR-v202605.0.0.nc')
    subgrid = SMECV_Grid_v052('land').subgrid_from_bbox(-14, 30, 44, 73)
    image = C3SImg(f, parameters=['sm', 'flag', 'sensor', 'dnflag'],
                   fillval={'sm': np.nan, 'flag': 256}, flatten=False,
                   subgrid=subgrid).read()
    assert np.any(np.isnan(image['sm']))
    assert image['flag'].max() == 256
    # integer variables keep their dtype (also with a fill value / without
    # a _FillValue attribute in the file)
    assert image['flag'].dtype == np.int16
    assert image['sensor'].dtype == np.int32
    assert image['dnflag'].dtype == np.int8
    assert 'flag_masks' in image.metadata['sensor']


@pytest.mark.parametrize("subgrid", [
    SMECV_Grid_v052(None),
    SMECV_Grid_v052('land'),
    SMECV_Grid_v052('land').subgrid_from_bbox(74, 13, 78, 15)])
def test_read_img_1d(subgrid):
    f = _file('combined-daily', 'C3S-SOILMOISTURE-L3S-SSMV-COMBINED-DAILY-'
                                '20251231000000-TCDR-v202605.0.0.nc')
    image = C3SImg(f, parameters='sm', flatten=True, subgrid=subgrid).read()
    idx = np.where((image.lon == 75.625) & (image.lat == 14.625))[0]
    assert subgrid.find_nearest_gpi(75.625, 14.625) == (602942, 0)
    nptest.assert_almost_equal(image.data['sm'][idx], 0.19331, 4)
    assert image.data['sm'].size == subgrid.activegpis.size


def test_img_stack_daily_latest_subversion():
    path = os.path.join(testdata, 'combined-daily')
    stack = C3S_Nc_Img_Stack(path, parameters=['sm', 'subversion'])
    start, end = datetime(2025, 12, 29), datetime(2025, 12, 31)
    assert list(stack.tstamps_for_daterange(start, end)) == \
        [datetime(2025, 12, 29), datetime(2025, 12, 30),
         datetime(2025, 12, 31)]

    subversions = []
    for img in stack.iter_images(start, end):
        row, col = _rowcol(img, *vienna)
        subversions.append(int(img.data['subversion'][row, col][0]))
    # the file with the latest sub-version is used for each day
    assert subversions == [0, 100, 200]

    with pytest.raises(Exception):
        C3S_Nc_Img_Stack(path, parameters=['sm'], solve_ambiguity='error')\
            .read(datetime(2025, 12, 31))


@pytest.mark.parametrize("folder,dates,should", [
    ('combined-monthly', [datetime(2025, 11, 1), datetime(2025, 12, 1)],
     [0.29659, 0.30898]),
    ('combined-dekadal', [datetime(2025, 12, 11), datetime(2025, 12, 21)],
     [0.31177, 0.30036]),
])
def test_img_stack_monthly_dekadal(folder, dates, should):
    subgrid = SMECV_Grid_v052('land').subgrid_from_bbox(-30, 30, 30, 70)
    stack = C3S_Nc_Img_Stack(os.path.join(testdata, folder), parameters='sm',
                             subgrid=subgrid)
    imgs = list(stack.iter_images(dates[0], dates[-1]))
    assert [i.timestamp for i in imgs] == dates
    for img, s in zip(imgs, should):
        row, col = _rowcol(img, *vienna)
        nptest.assert_almost_equal(img.data['sm'][row, col], s, 4)
