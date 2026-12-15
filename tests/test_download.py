import time
from tempfile import TemporaryDirectory
import pandas as pd
import os
import pytest
import subprocess
from c3s_sm.download import download_and_extract
from c3s_sm.misc import read_summary_yml
from c3s_sm.cds import dotrc
from c3s_sm.cds import CDSDataset
from datetime import datetime

snapshot = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        'cds_snapshot')


def test_download_dry_run():
    cds = CDSDataset.from_dir(snapshot)
    with TemporaryDirectory() as outpath:
        jobs = download_and_extract(
            outpath, startdate=pd.to_datetime('2022-12-25').to_pydatetime(),
            enddate=pd.to_datetime('2023-01-05').to_pydatetime(),
            version='v202212', dry_run=True, cds=cds)
        assert len(jobs) == 2

        total_days = 0
        for q in jobs:
            total_days += len(q['request']['day'])
        assert total_days == 12

        assert jobs[0]['dataset'] == 'satellite-soil-moisture'
        assert jobs[0]['request']['type_of_record'] == 'cdr'
        assert jobs[0]['request']['year'] == ['2022']
        assert jobs[0]['request']['month'] == ['12']
        assert jobs[0]['request']['day'] == ['25', '26', '27', '28', '29', '30', '31']
        assert jobs[0]['request']['version'] == 'v202212'
        assert jobs[0]['target_dir'] == os.path.join(outpath, '2022')

        assert jobs[1]['request']['type_of_record'] == 'icdr'
        assert jobs[1]['request']['year'] == ['2023']
        assert jobs[1]['request']['month'] == ['01']
        assert jobs[1]['request']['day'] == ['01', '02', '03', '04', '05']
        assert jobs[1]['request']['version'] == 'v202212'
        assert jobs[1]['target_dir'] == os.path.join(outpath, '2023')

        # nothing is downloaded in dry run mode
        assert os.listdir(outpath) == []


def test_download_dry_run_latest_subversion():
    cds = CDSDataset.from_dir(snapshot)
    with TemporaryDirectory() as outpath:
        jobs = download_and_extract(
            outpath, startdate=datetime(2026, 8, 1),
            enddate=datetime(2026, 12, 31), product='passive', freq='dekadal',
            version='v202505', dry_run=True, cds=cds)
        assert [j['version'] for j in jobs] == ['v202505', 'v202505_2']
        assert jobs[1]['request']['day'] == ['01', '11', '21']
        assert jobs[1]['request']['month'] == ['09', '10', '11']


@pytest.mark.skipif(("CDS_APIKEY" not in os.environ) and (not os.path.exists(dotrc)),
                    # To run this test on Github, the CDS_APIKEY env secret must be set (also in ci.yml!)
                    reason="No environment variable CDS_APIKEY or "
                           ".cdsapirc file found.")
@pytest.mark.skipif(("CDS_APIKEY" in os.environ and len(os.environ["CDS_APIKEY"]) == 0),
                    reason="The environment variable CDS_APIKEY is empty.")
@pytest.mark.parametrize("prod", ["combined", "active", "passive"])
def test_download_with_token(prod):
    with TemporaryDirectory() as outpath:
        e = ['-e', '2022-07-31'] if prod != "ft" else ['-e', '2022-06-10']
        freq = ['--freq', 'monthly'] if prod != "ft" else ['--freq', 'daily']
        args = [outpath] \
               + ['-s', '2022-06-01'] \
               + e \
               + ['--product', prod] \
               + freq \
               + ['--version', 'v202505']

        if not os.path.exists(dotrc):
           args += ['--cds_token', os.environ['CDS_APIKEY']]

        r = subprocess.call(['c3s_sm', 'download', *args],
                            env=os.environ.copy())
        assert r == 0
        print(os.listdir(outpath))

        for f in os.listdir(os.path.join(outpath, '000_log')):
            with open(os.path.join(outpath, '000_log', f), 'r') as fc:
                print(fc.read())

        files = os.listdir(os.path.join(outpath, '2022'))
        ovr = read_summary_yml(outpath)

        if prod == "ft":
            assert len(files) == 10
            assert "C3S-SOILMOISTURE-L3S-FT-DAILY-20220601000000-TCDR-v202505.0.0.nc" in files
            assert "C3S-SOILMOISTURE-L3S-FT-DAILY-20220610000000-TCDR-v202505.0.0.nc" in files
            assert ovr['period_from'] == '2022-06-01'
            assert ovr['period_to'] == '2022-06-10'
            assert ovr['version'] == 'v202505'
        elif prod == "rzsm":
            assert len(files) == 2
            assert f"C3S-RZSM-L3S-RZSMV-MONTHLY-20220601000000-TCDR-v202505.0.0.nc" in files
            assert f"C3S-RZSM-L3S-RZSMV-MONTHLY-20220701000000-TCDR-v202505.0.0.nc" in files
            assert ovr['period_from'] == '2022-06-01'
            assert ovr['period_to'] == '2022-07-01'
            assert ovr['version'] == 'v202505'
        else:
            assert len(files) == 2
            u = "S" if prod == "active" else "V"
            assert f"C3S-SOILMOISTURE-L3S-SSM{u}-{prod.upper()}-MONTHLY-20220601000000-TCDR-v202505.0.0.nc" in files
            assert f"C3S-SOILMOISTURE-L3S-SSM{u}-{prod.upper()}-MONTHLY-20220701000000-TCDR-v202505.0.0.nc" in files
            assert ovr['period_from'] == '2022-06-01'
            assert ovr['period_to'] == '2022-07-01'
            assert ovr['version'] == 'v202505'


        args = ["--dry-run", "True"]
        if not os.path.exists(dotrc):
           args += ['--cds_token', os.environ['CDS_APIKEY']]


        # Check the update command without actually downloading anything
        r = subprocess.run(['c3s_sm', 'update_img', outpath] + args,
                           text=True, stdout=subprocess.PIPE,
                           env=os.environ.copy())

        assert r.returncode == 0
        path, sd, tagg, vers, p =  r.stdout\
                                    .replace("\n", "")\
                                    .split(' ')

        assert path == outpath
        assert sd == "2022-08-01T00:00:00" if prod != "ft" else "2022-06-11T00:00:00"
        assert tagg == "monthly" if prod != "ft" else "daily"
        assert vers == "v202505"
        assert p == prod

        print(args)