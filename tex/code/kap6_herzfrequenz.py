# Abschnitt 6.2 und 6.4.2: Annotationen der Datensätze 100 und 103
import os
import numpy as np
import wfdb
from kap6_verfahren import fs, N

daten = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "data")
schlaege = "NLRBAaJSVrFejnE/fQ?"

for name in ["100", "103"]:
    ann = wfdb.rdann(os.path.join(daten, name), "atr")
    r = np.array([p for p, z in zip(ann.sample, ann.symbol) if z in schlaege and p < N])
    rr = np.diff(r) / fs
    print(f"{name}: Mittel {60 / np.mean(rr):.1f}/min, langsamster Schlag {60 / np.max(rr):.1f}/min")
    for p, z, s in zip(ann.sample, ann.symbol, ann.subtype):
        if z == "~" and p < N:
            print(f"  ab {p / fs:7.1f} s: Signalqualität {s}")