import gc
import os

import psutil
import pytest


def _open_nc_files() -> set:
    if os.path.isdir('/proc/self/fd'):
        # Linux: psutil skips files that were deleted while still open
        paths = []
        for fd in os.listdir('/proc/self/fd'):
            try:
                paths.append(os.readlink(f'/proc/self/fd/{fd}')
                             .removesuffix(' (deleted)'))
            except OSError:  # closed in the meantime
                pass
    else:
        paths = [f.path for f in psutil.Process().open_files()]
    return {p for p in paths if p.endswith('.nc')}


@pytest.hookimpl(wrapper=True)
def pytest_pyfunc_call(pyfuncitem):
    """
    Fail tests that leave netCDF files open. Open files cannot be deleted on
    Windows (e.g. when a temporary test directory is removed).
    Automatic garbage collection is disabled while the test runs, so that
    files that are only closed when an object is garbage collected are found
    reliably on all platforms. The check runs directly after the test
    function, as pytest collects garbage itself after each test.
    """
    before = _open_nc_files()
    gc.disable()
    try:
        result = yield
        left = _open_nc_files() - before
    finally:
        gc.enable()
    gc.collect()
    assert not left, f"Files left open by the test: {sorted(left)}"
    return result
