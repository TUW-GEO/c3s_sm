"""
Names of the C3S SM image files (as downloaded from the CDS).
CDS related settings are in :mod:`c3s_sm.cds`, version names in
:mod:`c3s_sm.versions`.
"""

#: File name templates of C3S SM images (surface soil moisture, root-zone
#: soil moisture, freeze/thaw)
fntempl = [
    "C3S-SOILMOISTURE-L3S-SSM{unit}-{product}-{freq}-{datetime}-{record}-{version}.{subversion}.nc",
    "C3S-{product}-L3S-RZSM{unit}-{freq}-{datetime}-{record}-{version}.{subversion}.nc",
    "C3S-SOILMOISTURE-L3S-{product}-{freq}-{datetime}-{record}-{version}.{subversion}.nc"
]
