Variable names for C3S Soil Moisture
====================================

Variables in the C3S SM image files (as of v202605). Time series created with
``c3s_sm reshuffle`` contain the same variables (or the ones selected with
``-p``) and the variable attributes of the latest image. Flag variables
(``flag``, ``sensor``, ``freqbandID``, ``dnflag``, ``mode``) are bit fields,
their meanings are given in the ``flag_masks`` and ``flag_meanings``
attributes. See the product documentation on the CDS for details.

.. list-table:: Surface soil moisture (combined, active, passive)
   :header-rows: 1

   * - Name
     - Description
     - Units
   * - sm
     - Volumetric Soil Moisture (combined, passive) /
       Percent of Saturation Soil Moisture (active)
     - m3 m-3 / percent
   * - sm_uncertainty
     - Soil Moisture Uncertainty
     - as sm
   * - flag
     - Flag
     -
   * - freqbandID
     - Frequency Band Identification
     -
   * - dnflag
     - Day / Night Flag
     -
   * - mode
     - Satellite Mode
     -
   * - sensor
     - Sensor
     -
   * - t0
     - Observation Timestamp
     - days since 1970-01-01 00:00:00 UTC

.. list-table:: Root-zone soil moisture (rzsm)
   :header-rows: 1

   * - Name
     - Description
     - Units
   * - rzsm_1, rzsm_2, rzsm_3, rzsm_4
     - Root Zone Soil Moisture at 0-10, 10-40, 40-100, 100-200 cm
     - m3 m-3
   * - rzsm_1m
     - Root Zone Soil Moisture at 0-1 m
     - m3 m-3
   * - uncertainty_1, ..., uncertainty_4
     - Root Zone Soil Moisture uncertainty of the 4 layers
     - m3 m-3

.. list-table:: Freeze/thaw (ft)
   :header-rows: 1

   * - Name
     - Description
     - Units
   * - ft
     - Soil moisture freeze-thaw state (0=not frozen, 1=frozen)
     -
   * - ft_agreement
     - Frozen soils agreement index
     - 1
   * - sensor_count, sensor_count_frozen
     - Sensor count total / frozen
     -
   * - dnflag, mode, sensor
     - as for surface soil moisture
     -

.. list-table:: Added to time series by this package
   :header-rows: 1

   * - Name
     - Description
     - Units
   * - subversion
     - Sub-version of the image file that each value is taken from, X.Y
       encoded as X*100+Y (e.g. v202505.2.0 -> 200). Use it to filter
       values of older sub-versions.
     -
