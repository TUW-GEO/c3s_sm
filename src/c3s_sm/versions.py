# -*- coding: utf-8 -*-
"""
Version names of C3S SM, on the CDS and in the image file names.

A CDR (e.g. ``v202505``) can have sub-versions that replace and continue
its data. On the CDS they are named ``v202505_1``, ``v202505_2``, in the
image file names ``v202505.1.0``, ``v202505.2.0``.
"""
import re
from typing import Iterable, Optional, Tuple
from unittest import case

_VERSION_RE = re.compile(
    r'^(?P<deprecated>deprecated_)?(?P<cdr>v\d{6})(?:[_.](?P<sub>\d+))?$')


# ---------------------------------------------------------------------------
def split_version(version: str) -> Tuple[str, int, bool]:
    """
    Split a CDS version name into CDR version, sub-version and a flag
    indicating if the version is marked as deprecated.

    Examples
    --------
    >>> split_version('v202505')
    ('v202505', 0, False)
    >>> split_version('v202505_2')
    ('v202505', 2, False)
    >>> split_version('deprecated_v201912')
    ('v201912', 0, True)
    """
    m = _VERSION_RE.match(str(version).strip())
    if m is None:
        raise ValueError(f"Cannot interpret version name: {version}")
    sub = m.group('sub')
    return m.group('cdr'), int(sub) if sub is not None else 0, \
        m.group('deprecated') is not None


def is_cdr_version(version: str) -> bool:
    """
    True if the passed version is a CDR version without sub-version
    (e.g. v202505), i.e. it stands for the CDR and all its sub-versions.
    """
    try:
        _, sub, depr = split_version(version)
    except ValueError:
        return False
    return (not depr) and ('_' not in version) and (sub == 0)


def best_version(options: Iterable[Tuple[str, str]]) -> Tuple[str, str]:
    """
    From a list of (version, record) tuples pick the one to use: highest
    sub-version first, then CDR before ICDR.
    """
    return max(options, key=lambda vr: (
        split_version(vr[0])[1], 1 if vr[1] == 'cdr' else 0))


def subversion_rank(version: str, subversion: Optional[str] = None,
                    record: Optional[str] = None) -> tuple:
    """
    Rank of an image file based on the version and subversion parsed from
    its name. Files with a larger rank replace those with a smaller rank.
    e.g. version='v202505', subversion='2.0' -> (2, 0, 1)
    CDS versions like 'v202505_2' are mapped to the same rank as files
    'v202505.2.0'.
    """
    try:
        _, sub, _ = split_version(version)
    except ValueError:
        sub = 0
    parts = []
    if subversion is not None:
        for p in str(subversion).split('.'):
            try:
                parts.append(int(p))
            except ValueError:
                parts.append(0)
    if len(parts) == 0:
        parts = [0]
    parts[0] = max(parts[0], sub)
    while len(parts) < 2:
        parts.append(0)
    rec = 0
    if record is not None:
        rec = 0 if str(record).upper().startswith('I') else 1
    return tuple(parts[:2]) + (rec,)


def subversion_code(version: str, subversion: Optional[str] = None) -> int:
    """
    Integer code for the subversion of an image, as stored in time series.
    Subversion X.Y is encoded as X*100+Y, e.g. v202505.2.0 -> 200.
    """
    major, minor, _ = subversion_rank(version, subversion)
    return int(major * 100 + minor)
