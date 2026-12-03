"""Reference parity-violating IMSRG flows assembled from imsrg++ building blocks (pyIMSRG).

The C++ IMSRGSolverPV cannot be driven from Python: GeneratorPV::AddToEtaPV never sets Generator::H_denom,
so IMSRGSolverPV.Solve_magnus_euler / Solve_RK4 dereference an uninitialized pointer and crash.  These
functions reproduce IMSRGSolverPV::Solve_magnus_euler_PV, Solve_flow_RK4_PV and Transform step by step
with the C++ GeneratorPV (after setting H_denom = H with the inherited Generator::UpdateGeneral), the C++
commutators and BCH::BCH_ProductPV / BCH::BCH_TransformPV.
"""
import math

from .cpp_bridge import pyIMSRG


def _zero_like(cop, herm):
    z = pyIMSRG.Operator(cop)
    z.Erase()
    {1: z.SetHermitian, -1: z.SetAntiHermitian, 0: z.SetNonHermitian}[herm]()
    return z


def _herm(cop):
    return 1 if cop.IsHermitian() else (-1 if cop.IsAntiHermitian() else 0)


class CppPVFlow:
    def __init__(self, cH, cV, generator="white"):
        self.H0, self.V0 = cH, cV
        self.g = pyIMSRG.GeneratorPV()
        self.g.SetType(generator)
        self.Eta = _zero_like(cH, -1)
        self.Etapv = _zero_like(cV, -1 if cV.IsHermitian() else 1)
        self.H, self.V = pyIMSRG.Operator(cH), pyIMSRG.Operator(cV)
        self.omegas = [_zero_like(self.Eta, -1)]
        self.omegas_pv = [_zero_like(self.Etapv, _herm(self.Etapv))]
        self.s = 0.0
        self.H_saved = self.V_saved = None
        self.nsteps = 0

    def update(self, H, V):
        self.g.UpdateGeneral(H, H, self.Eta)     # sets Generator::H_denom = &H (not done by GeneratorPV)
        self.g.Update(H, V, self.Eta, self.Etapv)

    def magnus(self, smax, ds_max=0.5, norm_domega=0.1, omega_norm_max=2.0, eta_criterion=1e-6):
        """IMSRGSolverPV::Solve_magnus_euler_PV (magnus_adaptive, no scratch files)."""
        self.update(self.H, self.V)
        if abs(omega_norm_max - norm_domega) < 1e-6:
            norm_domega += 1e-4
        while self.s < smax:
            ne, nepv = self.Eta.Norm(), self.Etapv.Norm()
            nt = math.sqrt(ne * ne + nepv * nepv)
            if nt < eta_criterion:
                break
            no = math.hypot(self.omegas[-1].Norm(), self.omegas_pv[-1].Norm())
            if no > omega_norm_max:
                self.H_saved, self.V_saved = self.H, self.V
                self.omegas.append(_zero_like(self.Eta, -1))
                self.omegas_pv.append(_zero_like(self.Etapv, _herm(self.Etapv)))
                no = 0.0
            ds = min(norm_domega / nt, norm_domega / nt / (no + 1.0e-9), (omega_norm_max + 1e-5) / nt, ds_max)
            ds = min(ds, smax - self.s)
            self.s += ds
            self.Eta *= ds
            self.Etapv *= ds
            self.omegas[-1], self.omegas_pv[-1] = pyIMSRG.BCH.BCH_ProductPV(self.Eta, self.Etapv, self.omegas[-1], self.omegas_pv[-1])
            H0, V0 = (self.H0, self.V0) if len(self.omegas) < 2 else (self.H_saved, self.V_saved)
            self.H, self.V = pyIMSRG.BCH.BCH_TransformPV(H0, V0, self.omegas[-1], self.omegas_pv[-1])
            self.update(self.H, self.V)
            self.nsteps += 1

    def transform(self, cO, cOpv):
        for om, ompv in zip(self.omegas, self.omegas_pv):
            cO, cOpv = pyIMSRG.BCH.BCH_TransformPV(cO, cOpv, om, ompv)
        return cO, cOpv

    def rk4(self, smax, ds_max=0.5, eta_criterion=1e-6, extra=()):
        """IMSRGSolverPV::Solve_flow_RK4_PV; ``extra`` = further (O, O_PV) pairs flowing along."""
        C = pyIMSRG.Commutator.Commutator
        Hs = [self.H] + [pyIMSRG.Operator(o) for o, _ in extra]
        Vs = [self.V] + [pyIMSRG.Operator(o) for _, o in extra]
        self.update(Hs[0], Vs[0])

        def K(hs, vs):
            KV = [C(self.Eta, v) + C(self.Etapv, h) for h, v in zip(hs, vs)]
            KH = [C(self.Eta, h) + C(self.Etapv, v) for h, v in zip(hs, vs)]
            return KH, KV

        while self.s < smax:
            if math.hypot(self.Eta.Norm(), self.Etapv.Norm()) < eta_criterion:
                break
            ds = min(ds_max, smax - self.s)
            self.s += ds
            K1H, K1V = K(Hs, Vs)
            tH = [h + 0.5 * ds * k for h, k in zip(Hs, K1H)]
            tV = [v + 0.5 * ds * k for v, k in zip(Vs, K1V)]
            self.update(tH[0], tV[0])
            K2H, K2V = K(tH, tV)
            tH = [h + 0.5 * ds * k for h, k in zip(Hs, K2H)]
            tV = [v + 0.5 * ds * k for v, k in zip(Vs, K2V)]
            self.update(tH[0], tV[0])
            K3H, K3V = K(tH, tV)
            tH = [h + 1.0 * ds * k for h, k in zip(Hs, K3H)]
            tV = [v + 1.0 * ds * k for v, k in zip(Vs, K3V)]
            self.update(tH[0], tV[0])
            K4H, K4V = K(tH, tV)
            for i in range(len(Hs)):
                Hs[i] += ds / 6.0 * (K1H[i] + 2 * K2H[i] + 2 * K3H[i] + K4H[i])
                Vs[i] += ds / 6.0 * (K1V[i] + 2 * K2V[i] + 2 * K3V[i] + K4V[i])
            self.update(Hs[0], Vs[0])
            self.nsteps += 1
        self.H, self.V = Hs[0], Vs[0]
        return list(zip(Hs[1:], Vs[1:]))
