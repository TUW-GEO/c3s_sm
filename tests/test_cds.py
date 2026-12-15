# -*- coding: utf-8 -*-
"""
Tests for the CDS metadata handling. These tests use a snapshot of the CDS
metadata (tests/cds_snapshot) and don't need a network connection.
"""
import copy
import os
from tempfile import TemporaryDirectory

import pytest

from c3s_sm.cds import CDSDataset, CDSMetadataError, load_config
from c3s_sm.versions import (
    split_version, is_cdr_version, subversion_rank, subversion_code,
    best_version
)
from c3s_sm.download import plan_download
from c3s_sm.misc import img_inventory

snapshot = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        'cds_snapshot')


@pytest.fixture
def cds():
    return CDSDataset.from_dir(snapshot)


def test_split_version():
    assert split_version('v202505') == ('v202505', 0, False)
    assert split_version('v202505_2') == ('v202505', 2, False)
    assert split_version('deprecated_v201912') == ('v201912', 0, True)
    assert is_cdr_version('v202505')
    assert not is_cdr_version('v202505_1')
    assert not is_cdr_version('deprecated_v201912')
    with pytest.raises(ValueError):
        split_version('latest')


def test_subversion_rank_and_code():
    # file v202505.2.0 and CDS version v202505_2 have the same rank
    assert subversion_rank('v202505', '2.0')[:2] == \
        subversion_rank('v202505_2')[:2]
    assert subversion_rank('v202505', '2.0') > \
        subversion_rank('v202505', '1.0', 'TCDR')
    assert subversion_rank('v202505', '0.0', 'TCDR') > \
        subversion_rank('v202505', '0.0', 'ICDR')
    assert subversion_rank('v201912', '0.1') > subversion_rank('v201912', '0.0')
    assert subversion_code('v202505', '2.0') == 200
    assert subversion_code('v202505', '0.0') == 0
    assert subversion_code('v201912', '0.1') == 1
    assert best_version([('v202505', 'cdr'), ('v202505_2', 'icdr')]) == \
        ('v202505_2', 'icdr')
    assert best_version([('v202505', 'cdr'), ('v202505', 'icdr')]) == \
        ('v202505', 'cdr')


def test_versions(cds):
    assert cds.latest_cdr() == 'v202505'
    assert cds.resolve_versions('latest') == \
        ['v202505', 'v202505_1', 'v202505_2']
    assert cds.resolve_versions('v202505') == \
        ['v202505', 'v202505_1', 'v202505_2']
    assert cds.resolve_versions('v202505_1') == ['v202505_1']
    assert cds.resolve_versions('v202212') == ['v202212']
    assert 'v202312' in cds.cdr_versions()
    assert 'deprecated_v201912' not in cds.versions()
    with pytest.raises(CDSMetadataError):
        cds.resolve_versions('v209901')


def test_latest_without_form(cds):
    # without form, the newest version is used
    ds = CDSDataset(cds.inputs, form=None, constraints=cds.constraints)
    assert ds.latest_cdr() == 'v202505'


def test_product_selection(cds):
    sel = cds.product_selection('combined', 'daily')
    assert sel == {'variable': 'surface_soil_moisture_volumetric',
                   'type_of_sensor': 'combined',
                   'time_aggregation': 'daily'}
    sel = cds.product_selection('rzsm', 'monthly')
    assert sel == {'variable': 'root_zone_soil_moisture_volumetric',
                   'time_aggregation': 'month_average'}
    with pytest.raises(ValueError):
        cds.product_selection('something', 'daily')


def _renamed(cds: CDSDataset) -> CDSDataset:
    """Simulate renamed fields and values on the CDS"""
    ren_field = {'type_of_sensor': 'sensor_type'}
    ren_val = {'surface_soil_moisture_volumetric':
               'volumetric_surface_soil_moisture',
               'month_average': 'monthly_average'}

    def _v(v):
        return ren_val.get(v, v)

    inputs = {}
    for k, v in cds.inputs.items():
        v = copy.deepcopy(v)
        enum = v['schema']['items']['enum']
        v['schema']['items']['enum'] = [_v(e) for e in enum]
        inputs[ren_field.get(k, k)] = v
    constraints = [{ren_field.get(k, k): [_v(e) for e in v]
                    for k, v in c.items()} for c in cds.constraints]
    form = copy.deepcopy(cds.form)
    for w in form:
        w['name'] = ren_field.get(w.get('name'), w.get('name'))
    return CDSDataset(inputs, form=form, constraints=constraints)


def test_renamed_fields_and_values(cds):
    ds = _renamed(cds)
    with pytest.warns(UserWarning):
        sel = ds.product_selection('passive', 'monthly')
    assert sel == {'variable': 'volumetric_surface_soil_moisture',
                   'sensor_type': 'passive',
                   'time_aggregation': 'monthly_average'}
    # unchanged values for other products still work (renamed field
    # is only reported once)
    sel = ds.product_selection('active', 'daily')
    assert sel['variable'] == 'surface_soil_moisture_saturation'
    assert sel['sensor_type'] == 'active'

    with pytest.warns(UserWarning):
        jobs = plan_download(ds, '/nonexistent', '2026-08-01', '2026-11-30',
                             product='passive', freq='monthly',
                             version='v202505')
    assert [j['version'] for j in jobs] == ['v202505', 'v202505_2']
    assert jobs[1]['request']['sensor_type'] == 'passive'


def test_unresolvable_rename_and_config_override(cds):
    inputs = copy.deepcopy(cds.inputs)
    inputs['variable']['schema']['items']['enum'] = [
        'a', 'b', 'c', 'something_completely_different']
    ds = CDSDataset(inputs, form=cds.form, constraints=cds.constraints)
    with pytest.raises(CDSMetadataError, match='Available values'):
        ds.product_selection('combined', 'daily')

    cfg = load_config(overrides={'products': {'combined': {
        'variable': 'something_completely_different'}}})
    ds = CDSDataset(inputs, form=cds.form, constraints=cds.constraints,
                    config=cfg)
    sel = ds.product_selection('combined', 'daily')
    assert sel['variable'] == 'something_completely_different'
    # other products are not affected by the override
    assert cfg['products']['passive']['variable'] == \
        'surface_soil_moisture_volumetric'


def test_config_file(tmp_path):
    p = tmp_path / 'cfg.yml'
    p.write_text("fields:\n  variable: new_variable\n"
                 "extra:\n  data_format: netcdf\n")
    cfg = load_config(str(p))
    assert cfg['fields']['variable'] == 'new_variable'
    assert cfg['fields']['sensor'] == 'type_of_sensor'
    assert cfg['extra'] == {'data_format': 'netcdf'}


def test_new_required_field(cds):
    inputs = copy.deepcopy(cds.inputs)
    form = copy.deepcopy(cds.form)
    inputs['data_format'] = {'title': 'Format', 'schema': {
        'type': 'array', 'items': {'type': 'string',
                                   'enum': ['netcdf', 'zip']}}}
    form.append({'name': 'data_format', 'required': True})
    ds = CDSDataset(inputs, form=form, constraints=cds.constraints)
    with pytest.raises(CDSMetadataError, match='data_format'):
        ds.product_selection('combined', 'daily')

    # single option is filled automatically
    inputs['data_format']['schema']['items']['enum'] = ['zip']
    ds = CDSDataset(inputs, form=form, constraints=cds.constraints)
    with pytest.warns(UserWarning):
        sel = ds.product_selection('combined', 'daily')
    assert sel['data_format'] == 'zip'


def test_plan_download_subversions(cds):
    # RZSM: v202505_1 until 2026-08, then v202505_2
    jobs = plan_download(cds, '/nonexistent', '2026-08-30', '2026-12-31',
                         product='rzsm', freq='daily', version='v202505')
    assert [j['version'] for j in jobs] == \
        ['v202505_1', 'v202505_2', 'v202505_2', 'v202505_2']
    assert jobs[0]['request']['day'] == ['30', '31']
    assert jobs[1]['request']['month'] == ['09']
    assert len(jobs[1]['dates']) == 30
    assert all(j['request']['type_of_record'] == 'icdr' for j in jobs)
    assert 'type_of_sensor' not in jobs[0]['request']

    # Combined: no v202505_1, so v202505 until 2026-08, then v202505_2
    jobs = plan_download(cds, '/nonexistent', '2026-07-01', '2026-12-31',
                         product='combined', freq='monthly', version='latest')
    assert [(j['version'], j['request']['month']) for j in jobs] == \
        [('v202505', ['07', '08']), ('v202505_2', ['09', '10', '11'])]

    # Exact version: only that one is used
    jobs_exact = plan_download(cds, '/nonexistent', '2026-07-01',
                               '2026-12-31', product='combined',
                               freq='monthly', version='v202505_2')
    assert [j['version'] for j in jobs_exact] == ['v202505_2']


def test_plan_download_cdr_icdr_transition(cds):
    jobs = plan_download(cds, '/nonexistent', '2022-12-25', '2023-01-05',
                         product='combined', freq='daily', version='v202212')
    assert len(jobs) == 2
    assert jobs[0]['request']['type_of_record'] == 'cdr'
    assert jobs[0]['request']['year'] == ['2022']
    assert jobs[0]['request']['month'] == ['12']
    assert jobs[0]['request']['day'] == ['25', '26', '27', '28', '29', '30',
                                         '31']
    assert jobs[0]['request']['version'] == 'v202212'
    assert jobs[1]['request']['type_of_record'] == 'icdr'
    assert jobs[1]['request']['year'] == ['2023']
    assert jobs[1]['request']['day'] == ['01', '02', '03', '04', '05']


def _touch(path, name):
    os.makedirs(path, exist_ok=True)
    open(os.path.join(path, name), 'w').close()


def test_plan_download_skip_existing(cds):
    templ = "C3S-RZSM-L3S-RZSMV-MONTHLY-{d}000000-ICDR-v202505.{s}.0.nc"
    with TemporaryDirectory() as path:
        p = os.path.join(path, '2026')
        _touch(p, templ.format(d='20260801', s=1))  # up-to-date
        _touch(p, templ.format(d='20260901', s=0))  # replaced by .2
        _touch(p, templ.format(d='20261001', s=2))  # up-to-date
        jobs = plan_download(cds, path, '2026-08-01', '2026-12-31',
                             product='rzsm', freq='monthly',
                             version='v202505')
        assert len(jobs) == 1
        assert jobs[0]['version'] == 'v202505_2'
        assert jobs[0]['request']['month'] == ['09', '11']

        inv = img_inventory(path)
        assert list(inv['code']) == [100, 0, 200]

        # also keep the replaced file -> latest is selected
        _touch(p, templ.format(d='20260901', s=2))
        inv = img_inventory(path)
        assert list(inv['code']) == [100, 200, 200]
        assert list(inv['n_files']) == [1, 2, 1]
        assert inv.loc['2026-09-01', 'file'].endswith('v202505.2.0.nc')

        jobs = plan_download(cds, path, '2026-08-01', '2026-12-31',
                             product='rzsm', freq='monthly',
                             version='v202505')
        assert [j['request']['month'] for j in jobs] == [['11']]

        jobs = plan_download(cds, path, '2026-08-01', '2026-12-31',
                             product='rzsm', freq='monthly',
                             version='v202505', skip_existing=False)
        assert sum(len(j['dates']) for j in jobs) == 4
