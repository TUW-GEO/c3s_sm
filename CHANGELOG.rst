=========
Changelog
=========

Version 1.0.0
=============
- Downloads use the CDS metadata instead of hard-coded options, so new CDR
  versions and sub-versions work without a package update. ``--version``
  takes ``latest`` (new default), a CDR (e.g. ``v202505``, always the latest
  sub-version) or an exact version. ``update_img`` also re-downloads images
  replaced by a newer sub-version. Renamed request fields are matched
  automatically or set in a config file. New command ``cds_info``.
- Time series contain the sub-version of each value (new variable
  ``subversion``); ``update_ts`` replaces values for which a newer
  sub-version is available and continues after the last time stamp in the
  time series (images could be skipped before).
- Time series attributes are taken from the latest image instead of the
  removed ``c3s_sm.metadata`` module (whose flag meanings were wrong);
  integer variables keep their data type (were int64). Image and time series
  files are closed after reading (could not be deleted on Windows).
- Breaking changes: ``download`` defaults to the latest CDR,
  ``ignore_meta`` is off by default, ``download_and_extract()`` returns a
  list of jobs, ``c3s_sm.metadata`` and ``download_c3ssm()`` were removed,
  CDS settings moved from ``c3s_sm.const`` to ``c3s_sm.cds`` (version helpers
  in the new ``c3s_sm.versions``), Python >= 3.9 is required. Existing image
  and time series records can still be updated.
- Tests use v202605 data; smaller Docker image; dependabot and opencode
  workflows added.

Version 0.4.0
=============
- Add dry-run option to update commands (img and ts) that return the chosen
  options.
- Added templates for RZSM and FT products templates
- Ignore_meta is on by default for time series generation
- Fixing keyword changes in CDS due to v202505 data updates
- The default version for download is now v202505


Version 0.3.2
=============
- Fixed an issue when downloading active data, because the variable
  keyword in the API has changed (`soil_moisture_saturation` -> `surface_soil_moisture`)
- The default version for download is now v202312

Version 0.3.1
=============
- Fixing CDS API access (new token and API url)

Version 0.3.0
=============
- Added CLI module
- Added a program for regular dataset updates (pulling new
  images and time series creation)
- Version specific metadata was dropped
- Dockerfile added
- Tutorials submodule was updated

Version 0.2.0
=============
- Support C3S v202212
- Add tutorials submodule to docs
- Allow reading and reshuffling spatial subsets (bbox)
- Add support for new versions v201912, v202012
- Add module to generate metadata for time series files
- Add Reader for image stacks
- CI runs in Github Actions now

Version 0.1.2
=============
- Update pyscaffold structure
- Add automatic pypi deploy
- Add option to remove time zone info from time series

Version 0.1.1
=============
- Contains extended time series reader

Version 0.1
===========
- Add smecv grid support
- Add reader from images and image stacks
- Add reshuffle module
- Add first version of metadata module
- Add basic documentation
- Add unit tests for all modules
