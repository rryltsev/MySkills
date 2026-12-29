"""Validate ordinary static/relaxation DFT and record the final labels in VASP units."""
import json
import math
from pathlib import Path
import xml.etree.ElementTree as ET


def require(condition, message):
    if not condition:
        raise ValueError(message)


def matrix(calc, name, rows):
    values = [[float(x) for x in v.text.split()] for v in
              calc.findall("varray[@name='{}']/v".format(name))]
    require(len(values) == rows and all(len(v) == 3 for v in values), "Invalid " + name)
    require(all(math.isfinite(x) for v in values for x in v), "Nonfinite " + name)
    return values


def validate():
    ended = ionic_ok = False
    converged = 0
    with open("OUTCAR", errors="replace") as stream:
        for line in stream:
            if "aborting loop because EDIFF is reached" in line:
                converged += 1
            if "reached required accuracy" in line:
                ionic_ok = True
            if "General timing and accounting" in line:
                ended = True
    require(ended, "Missing normal VASP termination footer")
    steps = 0
    result = {}
    ions = None
    nsw = ibrion = None
    with open("vasprun.xml", "rb") as xml:
        for _, element in ET.iterparse(xml, events=("end",)):
            if element.tag == "parameters":
                ibrion = int(element.findtext(".//i[@name='IBRION']"))
                nsw = int(element.findtext(".//i[@name='NSW']"))
                require(nsw == 0 or ibrion in (1, 2, 3), "Unsupported ionic protocol")
            if element.tag == "atominfo":
                ions = int(element.findtext("atoms"))
                require(ions > 0, "Empty cell")
            if element.tag == "calculation":
                steps += 1
                energy = float(element.findtext("energy/i[@name='e_fr_energy']"))
                require(math.isfinite(energy), "Nonfinite free energy")
                result = dict(free_energy_eV=energy, forces_eV_A=matrix(element, "forces", ions),
                              stress_kbar=matrix(element, "stress", 3), atoms=ions)
                element.clear()
    require(nsw is not None, "Missing ionic protocol")
    require(steps > 0 and converged == steps, "SCF convergence not confirmed for every ionic step")
    if nsw > 0 and ibrion > 0:
        require(ionic_ok, "Relaxation did not reach the ionic stopping condition")
    result.update(ionic_steps=steps, scf_converged_steps=converged)
    return result


if __name__ == "__main__":
    Path("result.json").write_text(json.dumps(validate(), indent=2, allow_nan=False) + "\n")
