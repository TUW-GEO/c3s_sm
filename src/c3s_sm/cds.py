# -*- coding: utf-8 -*-
"""
Access to the (public) metadata of the C3S SM dataset on the Climate Data
Store: the request fields and their allowed values, the version groups shown in
the download form ("Latest", "Previous") and the constraints that describe
which combinations of field values (dates, versions, records, ...) exist.

None of the functions in this module submit a data request. The metadata
endpoints do not require a CDS account.

The module allows the download tools to
    - find the latest CDR version and all its sub-versions (e.g. v202505,
      v202505_1, v202505_2) without updating this package,
    - decide for each date which (sub-)version to download,
    - adapt to (moderate) renaming of request fields and values on the CDS,
      and fail with a helpful message (listing the available options) when no
      unambiguous match is found. Field names and values can then be set
      manually in a config file (see :func:`load_config`).
"""
import calendar
import copy
import difflib
import gzip
import json
import logging
import os
import re
import warnings
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import requests
import yaml

from c3s_sm.versions import _VERSION_RE, split_version, is_cdr_version

logger = logging.getLogger('dl_logger')

#: Name of the C3S SM dataset on the CDS
DATASET = 'satellite-soil-moisture'

# ---------------------------------------------------------------------------
# Connection settings
# ---------------------------------------------------------------------------
#: Default CDS API url (can be overridden in the .cdsapirc file or with the
#: CDSAPI_URL environment variable)
cds_api_url = "https://cds.climate.copernicus.eu/api"

#: Path to the CDS API credentials file (CDSAPI_RC variable or home dir)
dotrc = os.environ.get('CDSAPI_RC', os.path.join(Path.home(), '.cdsapirc'))


def check_api_read() -> bool:
    """
    Check that CDS API credentials are available (.cdsapirc file or
    CDSAPI_KEY environment variable). Raises a ValueError if not.
    """
    if not os.path.isfile(dotrc):
        key = os.environ.get('CDSAPI_KEY')
        if "CDSAPI_URL" not in os.environ:
            os.environ['CDSAPI_URL'] = cds_api_url

        if key is None:
            raise ValueError(
                'Neither CDSAPI_KEY variable nor .cdsapirc file found, '
                'download will not work! '
                'Please create a .cdsapirc file with your API key. '
                'See: https://cds.climate.copernicus.eu/how-to-api'
            )
        else:
            api_ready = True
    else:
        if "CDSAPI_URL" in os.environ:
            os.environ.pop("CDSAPI_URL")   # Use URL from file
        api_ready = True

    return api_ready


def api_url() -> str:
    """
    The CDS API url: from the CDSAPI_URL environment variable, the url in
    the .cdsapirc file, or the default url (in this order).
    """
    url = os.environ.get('CDSAPI_URL', None)
    if url is None and os.path.isfile(dotrc):
        with open(dotrc) as f:
            for line in f.readlines():
                if ':' in line:
                    k, v = line.strip().split(':', 1)
                    if k.strip() == 'url':
                        url = v.strip()
    return (url or cds_api_url).rstrip('/')


# ---------------------------------------------------------------------------
# Names in this package and on the CDS
# ---------------------------------------------------------------------------
#: Default mapping between the names used in this package and the CDS
#: request. This can be (partially) overridden with a yaml config file, see
#: :func:`load_config`. Only use this when the automatic matching fails.
DEFAULT_CONFIG = {
    'dataset': DATASET,
    # internal name -> CDS request field name
    'fields': {
        'variable': 'variable',
        'sensor': 'type_of_sensor',
        'freq': 'time_aggregation',
        'record': 'type_of_record',
        'version': 'version',
        'year': 'year',
        'month': 'month',
        'day': 'day',
    },
    # product -> CDS values for the `variable` and `sensor` fields.
    # `None` means that the field is not used for this product.
    'products': {
        'combined': {'variable': 'surface_soil_moisture_volumetric',
                     'sensor': 'combined'},
        'passive': {'variable': 'surface_soil_moisture_volumetric',
                    'sensor': 'passive'},
        'active': {'variable': 'surface_soil_moisture_saturation',
                   'sensor': 'active'},
        'ft': {'variable': 'freeze_thaw_classification',
               'sensor': None},
        'rzsm': {'variable': 'root_zone_soil_moisture_volumetric',
                 'sensor': None},
    },
    # frequency -> CDS value of the `freq` field
    'freqs': {
        'daily': 'daily',
        'dekadal': '10_day_average',
        'monthly': 'month_average',
    },
    # record -> CDS value of the `record` field
    'records': {
        'cdr': 'cdr',
        'icdr': 'icdr',
    },
    # Additional, fixed request fields {cds_field: value} that are added to
    # each request (e.g. if a new required field appears on the CDS).
    'extra': {},
}

class CDSMetadataError(ValueError):
    """Raised when the CDS metadata does not fit the expected structure."""
    pass


def load_config(path: Optional[str] = None,
                overrides: Optional[dict] = None) -> dict:
    """
    Load the mapping between package and CDS names. The default
    (:const:`DEFAULT_CONFIG`) is updated with the content of the passed
    yaml file and / or overrides dict (deep merge).

    Example of a config file to use when the CDS renamed the `variable`
    field to `soil_moisture_variable` and the value for the active product:

    .. code-block:: yaml

        fields:
          variable: soil_moisture_variable
        products:
          active:
            variable: surface_soil_moisture_percent_of_saturation

    Parameters
    ----------
    path: str, optional
        Path to a yaml file. If None is given, the environment variable
        C3S_SM_CDS_CONFIG is checked.
    overrides: dict, optional
        Additional overrides, applied after the file content.
    """
    cfg = copy.deepcopy(DEFAULT_CONFIG)

    if path is None:
        path = os.environ.get('C3S_SM_CDS_CONFIG', None)

    updates = []
    if path is not None:
        with open(path, 'r') as f:
            updates.append(yaml.safe_load(f) or {})
    if overrides is not None:
        updates.append(overrides)

    def _merge(a: dict, b: dict):
        for k, v in b.items():
            if isinstance(v, dict) and isinstance(a.get(k), dict):
                _merge(a[k], v)
            else:
                a[k] = v

    for u in updates:
        _merge(cfg, u)

    return cfg


def _tokens(s: str) -> set:
    return set(t for t in re.split(r'[\W_]+', str(s).lower()) if t)


def _closest(target: str,
             options: Iterable[str],
             labels: Optional[dict] = None,
             exclude: Iterable[str] = (),
             min_score: float = 0.6) -> Optional[str]:
    """
    Find the (unique) best matching option for the target name. Compares
    word tokens (order independent) and character similarity of the option
    names and their labels. Returns None if there is no unambiguous match.
    """
    labels = labels or {}
    options = [o for o in options if o not in set(exclude)]
    t_tok = _tokens(target)
    scores = {}
    for o in options:
        cands = [str(o)] + ([str(labels[o])] if o in labels else [])
        s = 0.
        for c in cands:
            c_tok = _tokens(c)
            jac = len(t_tok & c_tok) / max(len(t_tok | c_tok), 1)
            seq = difflib.SequenceMatcher(
                None, str(target).lower(), c.lower()).ratio()
            s = max(s, jac, seq)
        scores[o] = s

    if len(scores) == 0:
        return None
    best = max(scores.values())
    winners = [o for o, s in scores.items() if s == best]
    if best >= min_score and len(winners) == 1:
        return winners[0]
    return None


# ---------------------------------------------------------------------------
# Dataset metadata
# ---------------------------------------------------------------------------
class CDSDataset:
    """
    Metadata of a dataset on the CDS (request fields, allowed values,
    version groups and constraints).

    Parameters
    ----------
    inputs: dict
        The `inputs` of the CDS process description
        (retrieve/v1/processes/<dataset>), i.e. the request fields and their
        allowed values.
    form: list, optional
        The CDS form description (used for value labels, required fields and
        version groups such as `Latest`).
    constraints: list, optional
        The CDS constraints (valid combinations of field values).
    config: dict, optional
        Mapping between package and CDS names, see :func:`load_config`.
        If None is passed, the default config is loaded.
    """

    def __init__(self,
                 inputs: dict,
                 form: Optional[list] = None,
                 constraints: Optional[list] = None,
                 config: Optional[dict] = None):
        self.inputs = inputs
        self.form = form or []
        self.constraints = constraints
        self.config = load_config() if config is None else config
        self.dataset = self.config.get('dataset', DATASET)
        self._field_cache = {}

    # -- construction -------------------------------------------------------
    @classmethod
    def from_cds(cls,
                 dataset: Optional[str] = None,
                 config: Optional[dict] = None,
                 url: Optional[str] = None,
                 timeout: int = 120) -> 'CDSDataset':
        """
        Fetch the metadata from the CDS (3-4 small GET requests, no data
        request and no CDS account needed).
        """
        config = load_config() if config is None else config
        dataset = dataset or config.get('dataset', DATASET)
        url = url or api_url()

        def _get(u):
            r = requests.get(u, timeout=timeout)
            r.raise_for_status()
            return r.json()

        proc = _get(f"{url}/retrieve/v1/processes/{dataset}")
        inputs = proc['inputs']

        form, constraints = None, None
        try:
            coll = _get(f"{url}/catalogue/v1/collections/{dataset}")
            links = {l.get('rel'): l.get('href')
                     for l in coll.get('links', [])}
            if links.get('form'):
                form = _get(links['form'])
            if links.get('constraints'):
                constraints = _get(links['constraints'])
        except requests.RequestException as e:
            warnings.warn(f"Could not load form / constraints for {dataset} "
                          f"from the CDS catalogue: {e}")

        return cls(inputs, form=form, constraints=constraints, config=config)

    @classmethod
    def from_dir(cls, path: str, config: Optional[dict] = None):
        """
        Load metadata snapshot from json(.gz) files that were stored with
        :func:`CDSDataset.to_dir`.
        """
        def _load(name):
            for fn, opener in [(f"{name}.json.gz", gzip.open),
                               (f"{name}.json", open)]:
                p = os.path.join(path, fn)
                if os.path.isfile(p):
                    with opener(p, 'rt') as f:
                        return json.load(f)
            return None

        return cls(_load('inputs'), form=_load('form'),
                   constraints=_load('constraints'), config=config)

    def to_dir(self, path: str):
        """Store a snapshot of the metadata as gzipped json files."""
        os.makedirs(path, exist_ok=True)
        for name, data in [('inputs', self.inputs), ('form', self.form),
                           ('constraints', self.constraints)]:
            if data is None:
                continue
            with gzip.open(os.path.join(path, f"{name}.json.gz"), 'wt') as f:
                json.dump(data, f)

    # -- fields and values --------------------------------------------------
    @property
    def fields(self) -> List[str]:
        """Names of all request fields on the CDS"""
        return list(self.inputs.keys())

    def options(self, field: str) -> List[str]:
        """Allowed values for a CDS request field"""
        if field not in self.inputs:
            raise CDSMetadataError(
                f"Field `{field}` does not exist on the CDS. "
                f"Available fields: {self.fields}")
        schema = self.inputs[field].get('schema', {})
        enum = schema.get('items', {}).get('enum', schema.get('enum', None))
        return list(enum) if enum is not None else []

    def _widget(self, field: str) -> dict:
        for w in self.form:
            if w.get('name') == field:
                return w
        return {}

    def labels(self, field: str) -> dict:
        """Labels (as shown in the web form) of the values of a field"""
        d = self._widget(field).get('details', {})
        labels = dict(d.get('labels', {}))
        for g in d.get('groups', []):
            labels.update(g.get('labels', {}))
        return labels

    def help(self, field: str) -> Optional[str]:
        """Help text for a field (as shown in the web form)"""
        return self._widget(field).get('help', None)

    def field(self, key: str) -> str:
        """
        Get the CDS request field name for an internal key (e.g. 'sensor').
        If the configured name does not exist (anymore) on the CDS, try to
        find the renamed field.
        """
        if key in self._field_cache:
            return self._field_cache[key]

        name = self.config['fields'].get(key, key)
        if name in self.inputs:
            self._field_cache[key] = name
            return name

        known = set(self.config['fields'].values())
        titles = {f: self.inputs[f].get('title', f) for f in self.fields}
        match = _closest(name, self.fields, labels=titles, exclude=known)
        if match is None:
            # second attempt: compare via the values of the field
            match = self._match_field_by_values(key)

        if match is None:
            raise CDSMetadataError(
                f"The request field `{name}` (`{key}`) does not exist on the "
                f"CDS (anymore) and no unambiguous replacement was found. "
                f"Available fields are: {self.fields}. You can set the field "
                f"name manually in a config file (see c3s_sm.cds.load_config),"
                f" e.g. `fields: {{{key}: <new_name>}}`.")

        warnings.warn(f"CDS request field `{name}` not found, using "
                      f"`{match}` instead (automatic match).")
        self._field_cache[key] = match
        return match

    def _match_field_by_values(self, key: str) -> Optional[str]:
        """Find a field whose allowed values contain the expected values"""
        if key == 'variable':
            expected = [p['variable'] for p in self.config['products'].values()]
        elif key == 'sensor':
            expected = [p['sensor'] for p in self.config['products'].values()]
        elif key == 'freq':
            expected = list(self.config['freqs'].values())
        elif key == 'record':
            expected = list(self.config['records'].values())
        elif key == 'version':
            return next((f for f in self.fields if any(
                _VERSION_RE.match(str(o)) for o in self.options(f))), None)
        else:
            return None
        expected = set(e for e in expected if e is not None)
        known = set(self.config['fields'].values())
        hits = [f for f in self.fields if f not in known and
                len(expected & set(self.options(f))) > 0]
        return hits[0] if len(hits) == 1 else None

    def value(self, key: str, value: str, exclude: Iterable[str] = ()) -> str:
        """
        Get the CDS value for the given internal field key and the configured
        value. If the value does not exist (anymore) on the CDS, try to find
        the renamed value.
        """
        field = self.field(key)
        options = self.options(field)
        if value in options or len(options) == 0:
            return value
        match = _closest(value, options, labels=self.labels(field),
                         exclude=exclude)
        if match is None:
            raise CDSMetadataError(
                f"The value `{value}` for field `{field}` does not exist on "
                f"the CDS (anymore) and no unambiguous replacement was found. "
                f"Available values are: {options}. You can set the value "
                f"manually in a config file (see c3s_sm.cds.load_config).")
        warnings.warn(f"CDS value `{value}` for field `{field}` not found, "
                      f"using `{match}` instead (automatic match).")
        return match

    def product_selection(self, product: str, freq: str) -> Dict[str, str]:
        """
        Resolve the fixed part of a request for a product and frequency.

        Returns
        -------
        selection: dict
            CDS field name -> CDS value (single values).
        """
        product, freq = product.lower(), freq.lower()
        products = self.config['products']
        freqs = self.config['freqs']
        if product not in products:
            raise ValueError(f"{product} is not a supported product. "
                             f"Choose one of {list(products.keys())}")
        if freq not in freqs:
            raise ValueError(f"{freq} is not a supported frequency. "
                             f"Choose one of {list(freqs.keys())}")

        sel = {}
        for key in ['variable', 'sensor']:
            val = products[product].get(key, None)
            if val is None:
                continue
            # values that exactly exist for other products can't be a match
            others = set(p.get(key) for n, p in products.items()
                         if n != product and p.get(key) is not None)
            others = others & set(self.options(self.field(key)))
            sel[self.field(key)] = self.value(key, val, exclude=others)

        others = set(v for k, v in freqs.items() if k != freq) & \
            set(self.options(self.field('freq')))
        sel[self.field('freq')] = self.value('freq', freqs[freq],
                                             exclude=others)

        for f, v in self.config.get('extra', {}).items():
            sel[f] = v

        self._check_required(sel)

        return sel

    def record_value(self, record: str) -> str:
        """CDS value for a record type (cdr or icdr)"""
        others = set(v for k, v in self.config['records'].items()
                     if k != record) & set(self.options(self.field('record')))
        return self.value('record', self.config['records'][record],
                          exclude=others)

    def _check_required(self, selection: dict):
        """Warn about required fields on the CDS that we don't fill."""
        # Fields that this package knows (even if not used for a product,
        # e.g. the sensor for RZSM) are not checked.
        handled = set(selection.keys())
        for key in self.config['fields'].keys():
            handled.add(self.field(key))
        for w in self.form:
            name = w.get('name')
            if not w.get('required', False) or name in handled or \
                    name not in self.inputs:
                continue
            opts = self.options(name)
            if len(opts) == 1:
                selection[name] = opts[0]
                warnings.warn(f"New required CDS field `{name}` found, "
                              f"using its only option `{opts[0]}`.")
            else:
                raise CDSMetadataError(
                    f"The CDS requires a value for the field `{name}` which "
                    f"is unknown to this package. Options are {opts}. "
                    f"Please set it in a config file under "
                    f"`extra: {{{name}: <value>}}` (see "
                    f"c3s_sm.cds.load_config).")

    # -- versions -----------------------------------------------------------
    def versions(self, include_deprecated: bool = False) -> List[str]:
        """All versions available on the CDS"""
        vers = self.options(self.field('version'))
        out = []
        for v in vers:
            try:
                _, _, depr = split_version(v)
            except ValueError:
                continue
            if depr and not include_deprecated:
                continue
            out.append(v)
        return out

    def cdr_versions(self) -> List[str]:
        """
        All (non-deprecated) CDR versions, e.g. ['v201706', ..., 'v202505'],
        sorted from oldest to newest.
        """
        return sorted(set(split_version(v)[0] for v in self.versions()))

    def latest_cdr(self) -> str:
        """
        Find the latest CDR version. Uses the 'Latest' group of the CDS form
        if available, otherwise the newest version name.
        """
        d = self._widget(self.field('version')).get('details', {})
        for g in d.get('groups', []):
            if str(g.get('label', '')).lower().startswith('latest'):
                cdrs = []
                for v in g.get('values', []):
                    try:
                        cdr, _, depr = split_version(v)
                    except ValueError:
                        continue
                    if not depr:
                        cdrs.append(cdr)
                if len(cdrs) > 0:
                    return max(cdrs)
        cdrs = self.cdr_versions()
        if len(cdrs) == 0:
            raise CDSMetadataError("No versions found on the CDS.")
        return cdrs[-1]

    def subversions(self, cdr: str) -> List[str]:
        """
        All CDS versions that belong to a CDR, sorted by sub-version, e.g.
        'v202505' -> ['v202505', 'v202505_1', 'v202505_2']
        """
        cdr = split_version(cdr)[0]
        vers = [v for v in self.versions() if split_version(v)[0] == cdr]
        if len(vers) == 0:
            raise CDSMetadataError(
                f"No version {cdr} found on the CDS. Available CDR versions: "
                f"{self.cdr_versions()}")
        return sorted(vers, key=lambda v: split_version(v)[1])

    def resolve_versions(self, version: str = 'latest') -> List[str]:
        """
        Turn a version selection into the list of exact CDS versions to
        consider (sorted from oldest to newest sub-version).

        - 'latest': The latest CDR and all its sub-versions
        - 'v202505': This CDR and all its sub-versions
        - 'v202505_1', 'deprecated_v201912' etc.: Exactly this version
        """
        if version is None or str(version).lower() == 'latest':
            return self.subversions(self.latest_cdr())
        if is_cdr_version(version):
            return self.subversions(version)
        if version not in self.options(self.field('version')):
            raise CDSMetadataError(
                f"Version {version} not found on the CDS. Available: "
                f"{self.options(self.field('version'))}")
        return [version]

    # -- constraints --------------------------------------------------------
    def availability(self,
                     selection: dict,
                     versions: Iterable[str],
                     records: Optional[Iterable[str]] = None
                     ) -> Dict[datetime, List[Tuple[str, str]]]:
        """
        Use the CDS constraints to find out which dates are available in
        which version and record.

        Parameters
        ----------
        selection: dict
            Fixed part of the request (see :func:`product_selection`)
        versions: list[str]
            CDS versions to check
        records: list[str], optional
            Record types to check (internal names, default: all records in
            the config)

        Returns
        -------
        avail: dict
            date -> list of (version, record) in which the date is available.
            record is the internal name (cdr, icdr)
        """
        if records is None:
            records = list(self.config['records'])
        if self.constraints is None:
            raise CDSMetadataError(
                "No constraints available for the dataset, cannot check "
                "data availability.")

        f_vers, f_rec = self.field('version'), self.field('record')
        f_y, f_m, f_d = self.field('year'), self.field('month'), \
            self.field('day')
        rec_lut = {self.record_value(r): r for r in records}
        versions = set(versions)

        avail = defaultdict(set)
        for c in self.constraints:
            ok = True
            for k, v in selection.items():
                if k not in c or v not in c[k]:
                    ok = False
                    break
            if not ok:
                continue
            vs = versions & set(c.get(f_vers, []))
            rs = [rec_lut[r] for r in c.get(f_rec, []) if r in rec_lut]
            if len(vs) == 0 or len(rs) == 0:
                continue
            for y in c.get(f_y, []):
                for m in c.get(f_m, []):
                    ndays = calendar.monthrange(int(y), int(m))[1]
                    for d in c.get(f_d, []):
                        if int(d) > ndays:
                            continue
                        dt = datetime(int(y), int(m), int(d))
                        for v in vs:
                            for r in rs:
                                avail[dt].add((v, r))

        return {k: sorted(v) for k, v in sorted(avail.items())}


