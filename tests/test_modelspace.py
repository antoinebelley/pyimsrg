"""ModelSpace (orbits, occupations, core/valence partition, two-body channels and kets) vs imsrg++."""
import numpy as np
import pytest

from pyimsrg.modelspace import ModelSpace, channel_index, get_AZ_from_string, string_to_qnumbers

CASES = [
    (2, "O16", "O16"),
    (3, "N14", "p-shell"),
    (3, "Mg25", "Mg25"),
    (4, "O16", "sd-shell"),
    (4, "Ca48", "sd-shell"),
    (3, "O18", "0hw-shell"),
    (3, "O18", "jj-shell"),
    (3, "O18", "FCI"),
    (3, "O18", "O16,p0d5,n0d5,p1s1,n1s1"),
    (3, "Ca40", "fp-shell"),
    (2, "He4", "psd-shell"),
]

KET_CLASSES = ["hh", "pp", "ph", "cc", "vc", "qc", "vv", "qv", "qq"]


def _ids(c):
    return "-".join(map(str, c))


def _compare(ms, cms):
    assert ms.norbits == cms.GetNumberOrbits()
    for i in range(ms.norbits):
        o = cms.GetOrbit(i)
        assert (ms.n[i], ms.l[i], ms.j2[i], ms.tz2[i], ms.cvq[i]) == (o.n, o.l, o.j2, o.tz2, o.cvq), f"orbit {i}"
        assert ms.occ[i] == pytest.approx(o.occ, abs=1e-14), f"occupation of orbit {i}"
    for name in ("holes", "particles", "core", "valence", "qspace"):
        assert sorted(getattr(ms, name)) == sorted(getattr(cms, name)), name
    assert ms.Aref == cms.GetAref() and ms.Zref == cms.GetZref()
    assert ms.target_mass == cms.GetTargetMass() and ms.target_Z == cms.GetTargetZ()

    assert ms.n_channels == cms.GetNumberTwoBodyChannels() == cms.GetNumberTwoBodyChannels_CC()
    for ich in range(cms.GetNumberTwoBodyChannels()):
        ctbc = cms.GetTwoBodyChannel(ich)
        assert channel_index(ctbc.J, ctbc.parity, ctbc.Tz) == ich
        tbc = ms.channels[ich]
        assert (tbc.J, tbc.parity, tbc.Tz) == (ctbc.J, ctbc.parity, ctbc.Tz)
        assert tbc.nkets == ctbc.GetNumberKets(), repr(tbc)
        kets = [(ctbc.GetKet(i).p, ctbc.GetKet(i).q) for i in range(ctbc.GetNumberKets())]
        assert kets == list(zip(tbc.p.tolist(), tbc.q.tolist())), repr(tbc)
        for cls in KET_CLASSES:
            got = sorted(getattr(tbc, "kets_" + cls).tolist())
            ref = sorted(getattr(ctbc, "GetKetIndex_" + cls)())
            assert got == ref, f"{tbc} kets_{cls}"


@pytest.mark.cpp
@pytest.mark.parametrize("case", CASES, ids=_ids)
def test_modelspace_vs_cpp(cpp, case):
    emax, ref, val = case
    ms = ModelSpace(emax, ref, val)
    cms = cpp.ModelSpace(emax, ref, val)
    _compare(ms, cms)


@pytest.mark.cpp
@pytest.mark.parametrize("space", ["sd-shell", "p-shell", "fp-shell"])
def test_named_space_single_argument(cpp, space):
    """ModelSpace(emax, 'sd-shell'): reference = core of the named space."""
    ms = ModelSpace(4, space)
    _compare(ms, cpp.ModelSpace(4, space))


# (emax, reference, valence, emax_unocc): orbits above emax_unocc are kept only if they can mix with
# the holes, i.e. l <= max hole l + 2 (ModelSpace::SetEmaxUnocc)
UNOCC_CASES = [(2, "O16", "O16", 1), (4, "O16", "O16", 2), (4, "N14", "p-shell", 2), (4, "He4", "He4", 1),
               (4, "O18", "sd-shell", 3)]


@pytest.mark.cpp
@pytest.mark.parametrize("case", UNOCC_CASES, ids=_ids)
def test_emax_unocc_vs_cpp(cpp, case):
    emax, ref, val, emax_unocc = case
    ms = ModelSpace(emax, ref, val, emax_unocc=emax_unocc)
    cms = cpp.ModelSpace(emax, ref, val)
    cms.SetEmaxUnocc(emax_unocc)
    _compare(ms, cms)


def test_emax_unocc_orbit_selection():
    """O16, emax 4, emax_unocc 2: every orbit with l <= 3 is kept (max hole l = 1), only 0g9/2, 0g7/2 dropped."""
    ms = ModelSpace(4, "O16", "O16", emax_unocc=2)
    assert ms.norbits == 26
    assert ms.l.max() == 3 and ModelSpace(4, "O16", "O16").norbits == 30
    from pyimsrg.driver import build_modelspace
    from pyimsrg.parameters import Parameters
    p = Parameters(["emax=4", "reference=O16", "valence_space=O16", "emax_unocc=2"])
    assert build_modelspace(p).norbits == 26
    assert ModelSpace(2, "O16", "O16", emax_unocc=1).norbits == ModelSpace(2, "O16", "O16").norbits


@pytest.mark.parametrize("case", CASES, ids=_ids)
def test_ket_tables_consistent(case):
    ms = ModelSpace(*case)
    for tbc in ms.channels:
        if tbc.nkets == 0:
            continue
        loc = np.arange(tbc.nkets)
        assert np.all(ms.ket_local[tbc.J, tbc.p, tbc.q] == loc)
        assert np.all(ms.ket_local[tbc.J, tbc.q, tbc.p] == loc)
        assert np.all(ms.pair_channel(tbc.J, tbc.p, tbc.q) == tbc.index)
        assert np.all(tbc.p <= tbc.q)
        assert not np.any((tbc.p == tbc.q) & (tbc.J % 2 == 1))
    for tbc in ms.cc_channels:
        if tbc.nkets == 0:
            continue
        loc = np.arange(tbc.nkets)
        assert np.all(ms.cc_local[tbc.J, tbc.p, tbc.q] == loc)
        off = tbc.p != tbc.q
        assert np.all(ms.cc_local[tbc.J, tbc.q[off], tbc.p[off]] == loc[off] + tbc.nkets)
        assert np.all(ms.cc_pair_channel(tbc.J, tbc.p, tbc.q) == tbc.index)


def test_orbit_ordering_convention():
    ms = ModelSpace(3, "O16", "O16")
    assert np.all(ms.tz2[0::2] == -1) and np.all(ms.tz2[1::2] == 1)
    assert np.all(ms.e[:-1] <= ms.e[1:])
    labels = [ms.orbit_label(i) for i in range(0, 12, 2)]
    assert labels == ["p0s1", "p0p3", "p0p1", "p0d5", "p0d3", "p1s1"]


def test_pair_phase():
    ms = ModelSpace(2, "O16", "O16")
    p, q = 2, 5  # p0p3, n0p1
    for J in (1, 2):
        expected = (-1) ** ((ms.j2[p] + ms.j2[q]) // 2 + 1 + J)
        assert ms.pair_phase(J, q, p) == expected
        assert ms.pair_phase(J, p, q) == 1.0


def test_string_parsing():
    assert get_AZ_from_string("O16") == (16, 8)
    assert get_AZ_from_string("vacuum") == (0, 0)
    assert get_AZ_from_string("mix_A4.5_Z2.5") == (4.5, 2.5)
    assert string_to_qnumbers("p0f7") == (0, 3, 7, -1)
    assert string_to_qnumbers("n1p1") == (1, 1, 1, 1)
    with pytest.raises(ValueError):
        get_AZ_from_string("Xx12")
