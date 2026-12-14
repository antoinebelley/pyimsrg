"""Run parameters with the same names, defaults and parsing rules as imsrg++ (Parameters.hh).

Usage from the command line is identical:  pyimsrg 2bme=file.me2j.gz emax=6 reference=O16 ...
Extra pyimsrg-only parameters: ``device`` (auto/cpu/cuda[:n], default $PYIMSRG_DEVICE or auto) and ``verbose``.
"""
import copy
import os
import re

STRING_PAR = {
    "2bme": "none", "3bme": "none", "3bme_type": "full", "no2b_precision": "single",
    "core_generator": "atan", "valence_generator": "shell-model-atan", "flowfile": "default", "intfile": "default",
    "fmt2": "me2j", "fmt3": "me3j", "input_op_fmt": "navratil", "reference": "default", "valence_space": "",
    "custom_valence_space": "", "basis": "HF", "method": "magnus", "denominator_delta_orbit": "none",
    "LECs": "EM2.0_2.0", "scratch": "", "use_brueckner_bch": "false", "valence_file_format": "tokyo",
    "occ_file": "none", "goose_tank": "false", "write_omega": "false", "nucleon_mass_correction": "false",
    "hunter_gatherer": "false", "relativistic_correction": "false", "IMSRG3": "false", "imsrg3_n7": "false",
    "imsrg3_mp4": "false", "imsrg3_at_end": "false", "imsrg3_no_qqq": "false", "physical_system": "nuclear",
    "freeze_occupations": "false", "discard_no2b_from_3n": "false", "use_NAT_occupations": "false",
    "order_NAT_by_energy": "false", "NAT_order": "occupation", "store_3bme_pn": "false",
    "discard_residual_input3N": "false", "only_2b_eta": "false", "only_2b_omega": "false",
    "perturbative_triples": "false", "write_HO_ops": "false", "write_HF_ops": "false",
    "denominator_partitioning": "Epstein_Nesbet",
    # pyimsrg-specific
    "device": os.environ.get("PYIMSRG_DEVICE", "auto"), "verbose": "true",
    # scalar operator .snt files: "false" keeps every proton-neutron two-body element as computed; "true" is
    # imsrg++.cc (ReadWrite::WriteTokyo mode "op"), which averages each pn element with its charge-exchanged
    # partner and so changes charge-asymmetric operators such as Rp2
    "isospin_average_ops": "false",
    # shell-model diagonalization of the written .snt files in the same run (pyimsrg.shellmodel): on when
    # sm_states is given (KSHELL-like '0+3,2+2'); nuclei like 'Ca48' (default: the target A, Z)
    "sm_states": "", "sm_nucleus": "default", "sm_daughter": "default", "sm_daughter_states": "default",
    "sm_store_device": "default", "sm_output": "default", "sm_hw_truncation": "none", "sm_ph_truncation": "none",
    # parity-violating observables (pyimsrg.pvflow): on when pv_interactions is given
    "pv_method": "split", "pv_generator": "default", "pv_core_generator": "white", "pv_file_hermiticity": "anti",
    "pv_output": "default", "pv_solver": "gmres",
    # devices for the large intermediates of the IMSRG(3f2) factorized commutators (pyimsrg.devices): "auto" = the
    # other GPUs of the job, "none", "cpu", or a list such as "cuda:1,cuda:2"
    "storage_devices": "auto",
}

DOUBLE_PAR = {
    "hw": 20.0, "smax": 200.0, "dsmax": 0.5, "ds_0": 0.5, "domega": 0.1, "omega_norm_max": 0.25,
    "ode_tolerance": 1e-6, "denominator_delta": 0.0, "BetaCM": 0.0, "hwBetaCM": -1.0, "eta_criterion": 1e-6,
    "hw_trap": -1.0, "dE3max": 99.0, "OccNat3Cut": -1.0, "threebody_threshold": 0.0,
    "pv_ds": -1.0, "pv_eta_criterion": 1e-12,
}

INT_PAR = {
    "A": -1, "e3max": 12, "emax": 6, "lmax": 99999, "lmax3": -1, "nsteps": -1, "file2e1max": 12,
    "file2e2max": -1, "file2lmax": -1, "file3e1max": 12, "file3e2max": -1, "file3e3max": 12, "atomicZ": -1,
    "emax_unocc": -1, "emax_imsrg": -1, "e2max_imsrg": -1, "e3max_imsrg": -1, "emax_3body_imsrg": -1,
    "pv_max_iter": 500,
}

VEC_PAR = {"Operators": [], "OperatorsFromFile": [], "OperatorsPT1": [], "OperatorsRPA": [], "OperatorsTDA": [], "SPWF": [],
           # pyimsrg-specific: PV interactions 'label:source[:scale[:anti|herm]]' and observables (pyimsrg.pvflow)
           "pv_interactions": [], "pv_operators": []}


def _cpp_int(s):
    """std::istringstream >> int : leading integer part, 0 if none."""
    s = s.strip()
    num = ""
    for i, ch in enumerate(s):
        if ch in "0123456789" or (i == 0 and ch in "+-"):
            num += ch
        else:
            break
    return int(num) if num not in ("", "+", "-") else 0


_CPP_DOUBLE = re.compile(r"[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?")


def _cpp_double(s):
    """std::istringstream >> double : leading decimal number, 0 if none (no '_' separators, unlike float())."""
    m = _CPP_DOUBLE.match(s.lstrip())
    return float(m.group(0)) if m else 0.0


def _cpp_hw(x):
    """Reproduce std::setprecision(0) on a double in default float mode (as in Parameters.hh)."""
    return f"{x:.0g}" if x != 0 else "0"


class Parameters:
    def __init__(self, args=None, **kwargs):
        self.s = copy.deepcopy(STRING_PAR)
        self.d = copy.deepcopy(DOUBLE_PAR)
        self.i = copy.deepcopy(INT_PAR)
        self.v = copy.deepcopy(VEC_PAR)
        self.unknown = {}
        for a in (args or []):
            self.parse(a)
        for k, val in kwargs.items():
            self.set(k, val)
        if self.s["flowfile"] == "default":
            self.s["flowfile"] = self.default_flowfile()
        if self.s["intfile"] == "default":
            self.s["intfile"] = self.default_intfile()

    def parse(self, arg):
        pos = arg.find("=")
        var = arg[:pos] if pos >= 0 else arg
        val = arg[pos + 1:]          # no '=': C++ arg.substr(npos + 1) is the whole arg
        self.set(var, val)

    def set(self, var, val):
        if isinstance(val, (list, tuple)):
            val = ",".join(map(str, val))
        val = str(val)
        if var in self.s:
            if val.split():          # a blank value fails the C++ extraction and keeps the old value
                self.s[var] = val.split()[0]
        elif var in self.d:
            if val:
                self.d[var] = _cpp_double(val)
        elif var in self.i:
            if val:
                self.i[var] = _cpp_int(val)
        elif var in self.v:
            if val:                  # getline(ss, tmp, ','): no empty field after a trailing comma
                self.v[var].extend(val[:-1].split(",") if val.endswith(",") else val.split(","))
        else:
            print(f"Unkown parameter: {var} => {val}")
            self.unknown[var] = val

    def default_flowfile(self):
        s, d, i = self.s, self.d, self.i
        return f"output/BCH_{s['method']}_{s['reference']}_{s['valence_space']}_hw{_cpp_hw(d['hw'])}_e{i['emax']}_A{i['A']}"

    def default_intfile(self):
        s, d, i = self.s, self.d, self.i
        return f"output/{s['method']}_{s['reference']}_{s['valence_space']}_hw{_cpp_hw(d['hw'])}_e{i['emax']}_A{i['A']}"

    def flag(self, name):
        return self.s[name] == "true"

    def __getitem__(self, k):
        for dct in (self.s, self.d, self.i, self.v):
            if k in dct:
                return dct[k]
        raise KeyError(k)

    def dump(self):
        lines = ["====================  Parameters  ==================="]
        for dct in (self.s, self.d, self.i, self.v):
            for k, val in dct.items():
                lines.append(f"{k} => {val}")
        return "\n".join(lines)
