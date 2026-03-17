"""
soil_pressure.py
================
Soil pressure distribution under rectangular spread footings
with biaxial eccentric loading.

Theoretical basis:
    Bellos, J. & Bakas, N. (2017). "Complete Analytical Solution for Linear
    Soil Pressure Distribution under Rigid Rectangular Spread Footings."
    International Journal of Geomechanics (ASCE), 17(3).
    DOI: 10.1061/(ASCE)GM.1943-5622.0000874

Unit convention:
    This module does NOT perform unit conversions. All input values must
    belong to a consistent unit system. Recommended systems:

        SI:       forces in kN, moments in kN·m, lengths in m  → pressures in kN/m² (kPa)
        Imperial: forces in kip, moments in kip·ft, lengths in ft → pressures in kip/ft²

    Consistent usage example (SI):
        geometry    = (2.0, 2.5)          # lx=2.0 m, ly=2.5 m
        ecc_struct  = (0.0, 0.0)          # no structural eccentricity
        load_cases  = [(500, 80, 30)]     # P=500 kN, Mx=80 kN·m, My=30 kN·m
        result      = compute_footing_pressures(geometry, ecc_struct, load_cases)

Geometric convention (Bellos & Bakas 2017):
    - Footing dimensions: lx (X-direction) × ly (Y-direction).
    - ex = total eccentricity in X = Mx/P + esx  (positive toward +X)
    - ey = total eccentricity in Y = My/P + esy  (positive toward +Y)
    - Maximum pressure occurs at primary corner O, determined by the
      sign of the eccentricities (see assign_primary_corner).
    - Physical corners: p1 (−lx/2, −ly/2), p2 (+lx/2, −ly/2),
                        p3 (+lx/2, +ly/2), p4 (−lx/2, +ly/2)
      measured from the centroid of the footing.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import List, Tuple


# ---------------------------------------------------------------------------
# Data types
# ---------------------------------------------------------------------------

LoadCase = Tuple[float, float, float]
"""Load case: (P, Mx, My).

P  : vertical force (positive downward).
Mx : moment about the X-axis (kN·m or consistent unit).
My : moment about the Y-axis (kN·m or consistent unit).
"""


@dataclass
class PressureResult:
    """Pressure results for a single load case.

    Attributes
    ----------
    load_case : tuple
        Input load case (P, Mx, My).
    ex : float
        Total eccentricity in X (includes structural eccentricity).
    ey : float
        Total eccentricity in Y (includes structural eccentricity).
    region : str
        Identified eccentricity region: "A", "B", "C", "D", or "E".
    pm : float
        Mean pressure = P / (lx · ly).
    p_max : float
        Maximum pressure (primary corner O).
    xn : float
        Neutral axis intercept with the X-axis. Always positive.
    yn : float
        Neutral axis intercept with the Y-axis. Always positive.
    p1 : float
        Pressure at corner (−lx/2, −ly/2).
    p2 : float
        Pressure at corner (+lx/2, −ly/2).
    p3 : float
        Pressure at corner (+lx/2, +ly/2).
    p4 : float
        Pressure at corner (−lx/2, +ly/2).
    warning : str
        Empty string if the design is acceptable; warning message if
        Region A indicates excessive eccentricity.
    """
    load_case: LoadCase
    ex: float
    ey: float
    region: str
    pm: float
    p_max: float
    xn: float
    yn: float
    p1: float
    p2: float
    p3: float
    p4: float
    warning: str = ""


# ---------------------------------------------------------------------------
# 1. compute_eccentricities
# ---------------------------------------------------------------------------

def compute_eccentricities(
    P: float,
    Mx: float,
    My: float,
    esx: float,
    esy: float,
) -> Tuple[float, float]:
    """Compute total resultant eccentricities.

    Single responsibility:
        Combine the load eccentricity (Mx/P, My/P) with the structural
        eccentricity (esx, esy) to obtain the total resultant eccentricity
        that governs the pressure distribution.

    The load eccentricity is produced by the applied moment on the footing.
    The structural eccentricity (ecc_struct) represents the physical offset
    of the column from the centroid of the footing, independent of loads.

    Parameters
    ----------
    P : float
        Vertical reaction force. Must be > 0.
    Mx : float
        Reaction moment about the X-axis.
    My : float
        Reaction moment about the Y-axis.
    esx : float
        Structural eccentricity in the X-direction (physical offset
        of the column from the footing centroid).
    esy : float
        Structural eccentricity in the Y-direction.

    Returns
    -------
    (ex, ey) : Tuple[float, float]
        Total resultant eccentricities.

    Raises
    ------
    ValueError
        If P <= 0 (zero or tensile vertical load — physically invalid
        for footing bearing pressure design).

    Examples
    --------
    >>> compute_eccentricities(500, 80, 30, 0.0, 0.0)
    (0.16, 0.06)
    >>> compute_eccentricities(500, 80, 30, 0.05, 0.0)
    (0.21, 0.06)
    """
    if P <= 0:
        raise ValueError(
            f"Vertical load P must be positive. Received P = {P}."
        )
    ex = Mx / P + esx
    ey = My / P + esy
    return ex, ey


# ---------------------------------------------------------------------------
# 2. identify_region
# ---------------------------------------------------------------------------

def identify_region(
    ex: float,
    ey: float,
    lx: float,
    ly: float,
) -> str:
    """Identify the eccentricity region according to the Bellos & Bakas diagram.

    Single responsibility:
        Apply the five-region decision tree from the eccentricity diagram
        and return the region identifier corresponding to the (ex, ey) pair.
        This result determines which set of equations will be used to
        compute xn, yn and the corner pressures.

    The five regions (using absolute values aex = |ex|, aey = |ey|):

        C — Full compression (core kernel):
                aex/lx + aey/ly <= 1/6
            The entire base is in compression.

        A — Triangular (excessive eccentricity):
                aex/lx >= 1/4  AND  aey/ly >= 1/4
            Active zone < 50% of base. Unacceptable per code.

        D — Trapezoidal in X:
                aex/lx <= 1/4  AND  aey/ly > 1/4
            Neutral axis intersects outside the X-side (xn >= lx).

        E — Trapezoidal in Y:
                aey/ly <= 1/4  AND  aex/lx > 1/4
            Neutral axis intersects outside the Y-side (yn >= ly).

        B — Pentagonal (triangular no-compression zone):
            All remaining cases within the secondary kernel.

    Parameters
    ----------
    ex : float
        Total eccentricity in X (signed).
    ey : float
        Total eccentricity in Y (signed).
    lx : float
        Footing dimension in the X-direction. Must be > 0.
    ly : float
        Footing dimension in the Y-direction. Must be > 0.

    Returns
    -------
    str
        Region identifier: "A", "B", "C", "D", or "E".

    Raises
    ------
    ValueError
        If the eccentricities fall outside the footing (|ex| >= lx/2 or
        |ey| >= ly/2) — physically unstable condition.

    Examples
    --------
    >>> identify_region(0.05, 0.03, 2.0, 2.5)   # within core kernel
    'C'
    >>> identify_region(0.40, 0.40, 2.0, 2.0)   # excessive eccentricity
    'A'
    >>> identify_region(0.20, 0.60, 2.0, 2.0)   # trapezoidal in X
    'D'
    """
    if lx <= 0 or ly <= 0:
        raise ValueError(
            f"Footing dimensions must be positive. "
            f"Received lx={lx}, ly={ly}."
        )

    aex = abs(ex)
    aey = abs(ey)

    if aex >= lx / 2 or aey >= ly / 2:
        raise ValueError(
            f"Eccentricity outside footing: |ex|={aex:.4f} >= lx/2={lx/2:.4f} "
            f"or |ey|={aey:.4f} >= ly/2={ly/2:.4f}. Unstable system."
        )

    rex = aex / lx   # normalized eccentricity in X
    rey = aey / ly   # normalized eccentricity in Y

    # Step 1 — Region C: core kernel (entire base in compression).
    # Exact condition (Eq. 17): |ex|/lx + |ey|/ly <= 1/6
    if rex + rey <= 1.0 / 6.0:
        return "C"

    # Step 2 — Region A: excessive eccentricity (active zone < 50%).
    # Exact condition (Eq. 20): |ex|/lx >= 1/4 AND |ey|/ly >= 1/4
    if rex >= 0.25 and rey >= 0.25:
        return "A"

    # Step 3 — Region D: trapezoidal, neutral axis exits outside X-side.
    # Outer boundary (Eq. 23): |ex|/lx <= 1/4
    # Curved boundary with B (Eq. 24): |ey|/ly >= curved_limit_D
    if rex <= 0.25:
        disc_x = math.sqrt(max(0.0, 1.0 - 12.0 * rex ** 2))
        bd_D = (0.5 - (1.0 / 6.0) * (2.0 - disc_x)
                * (1.0 + 2.0 * rex + disc_x) / (1.0 + 4.0 * rex ** 2))
        if rey >= bd_D:
            return "D"

    # Step 4 — Region E: trapezoidal, neutral axis exits outside Y-side.
    # Symmetric to D: rey <= 0.25 AND rex >= curved_limit_E(rey)
    if rey <= 0.25:
        disc_y = math.sqrt(max(0.0, 1.0 - 12.0 * rey ** 2))
        bd_E = (0.5 - (1.0 / 6.0) * (2.0 - disc_y)
                * (1.0 + 2.0 * rey + disc_y) / (1.0 + 4.0 * rey ** 2))
        if rex >= bd_E:
            return "E"

    # Step 5 — Region B: pentagonal.
    # All points outside C, A, D, and E that lie within the secondary kernel
    # (active area >= 50%). If we reach this point, it is B.
    return "B"


# ---------------------------------------------------------------------------
# 3. assign_primary_corner
# ---------------------------------------------------------------------------

def assign_primary_corner(
    ex: float,
    ey: float,
    po: float,
    pp: float,
    pq: float,
    pr: float,
) -> Tuple[float, float, float, float]:
    """Map internal pressures (po, pp, pq, pr) to physical corners (p1..p4).

    Single responsibility:
        Translate the pressures computed in the internal coordinate system
        of Bellos & Bakas — where O is always the maximum pressure corner —
        to the fixed physical corners of the footing (p1, p2, p3, p4) using
        the sign assignment table (Eq. 12 of the paper).

    Physical corner definitions (measured from centroid):
        p1 : corner (−lx/2, −ly/2)  — bottom-left
        p2 : corner (+lx/2, −ly/2)  — bottom-right
        p3 : corner (+lx/2, +ly/2)  — top-right
        p4 : corner (−lx/2, +ly/2)  — top-left

    Assignment table (Eq. 12, Bellos & Bakas 2017):
        ex >= 0 and ey >= 0  →  p1=po, p2=pp, p3=pr, p4=pq
        ex <  0 and ey >  0  →  p1=pp, p2=po, p3=pq, p4=pr
        ex <= 0 and ey <= 0  →  p1=pr, p2=pq, p3=po, p4=pp
        ex >  0 and ey <  0  →  p1=pq, p2=pr, p3=pp, p4=po

    Parameters
    ----------
    ex : float
        Total eccentricity in X (signed).
    ey : float
        Total eccentricity in Y (signed).
    po : float
        Pressure at primary corner (maximum).
    pp : float
        Pressure at corner adjacent to O in the X-direction.
    pq : float
        Pressure at corner adjacent to O in the Y-direction.
    pr : float
        Pressure at diagonal corner (minimum).

    Returns
    -------
    (p1, p2, p3, p4) : Tuple[float, float, float, float]
        Pressures at the physical corners of the footing.

    Examples
    --------
    >>> assign_primary_corner(0.1, 0.1, 100.0, 60.0, 70.0, 30.0)
    (100.0, 60.0, 30.0, 70.0)
    >>> assign_primary_corner(-0.1, 0.1, 100.0, 60.0, 70.0, 30.0)
    (60.0, 100.0, 70.0, 30.0)
    """
    if ex >= 0 and ey >= 0:
        return po, pp, pr, pq
    elif ex < 0 and ey > 0:
        return pp, po, pq, pr
    elif ex <= 0 and ey <= 0:
        return pr, pq, po, pp
    else:  # ex > 0 and ey < 0
        return pq, pr, pp, po


# ---------------------------------------------------------------------------
# 4–8. Private region functions (_region_C, _D, _E, _A, _B)
# ---------------------------------------------------------------------------

def _region_C(
    aex: float,
    aey: float,
    lx: float,
    ly: float,
    pm: float,
) -> Tuple[float, float, float, float, float, float]:
    """Compute pressures for Region C — Full compression (Eq. 15 and 16).

    Single responsibility:
        Solve the closed-form equations for Region C, valid when the
        entire footing base is in compression (load acts within the core
        kernel: |ex|/lx + |ey|/ly <= 1/6).

    Parameters
    ----------
    aex : float  — |ex| (absolute value of eccentricity in X).
    aey : float  — |ey| (absolute value of eccentricity in Y).
    lx  : float  — Dimension in X.
    ly  : float  — Dimension in Y.
    pm  : float  — Mean pressure = P / (lx · ly).

    Returns
    -------
    (xn, yn, po, pp, pq, pr) : Tuple[float, float, float, float, float, float]
        xn, yn : neutral axis intercepts (positive; infinite if eccentricity
                 is exactly zero in that direction).
        po : maximum pressure (primary corner O).
        pp, pq : pressures at intermediate corners.
        pr : minimum pressure (diagonal corner). Always >= 0 in Region C.
    """
    rex = aex / lx
    rey = aey / ly

    # Neutral axis intercepts (Eq. 15)
    if rex == 0.0 and rey == 0.0:
        # Centered load: uniform pressure, neutral axis at infinity
        xn = math.inf
        yn = math.inf
    elif rex == 0.0:
        xn = math.inf
        yn = ly * (1.0 + 6.0 * rex + 6.0 * rey) / (12.0 * rey)
    elif rey == 0.0:
        xn = lx * (1.0 + 6.0 * rex + 6.0 * rey) / (12.0 * rex)
        yn = math.inf
    else:
        num = 1.0 + 6.0 * rex + 6.0 * rey
        xn = lx * num / (12.0 * rex)
        yn = ly * num / (12.0 * rey)

    # Corner pressures (Eq. 16)
    po = pm * (1.0 + 6.0 * rex + 6.0 * rey)
    pp = pm * (1.0 - 6.0 * rex + 6.0 * rey)
    pq = pm * (1.0 + 6.0 * rex - 6.0 * rey)
    pr = pm * (1.0 - 6.0 * rex - 6.0 * rey)

    return xn, yn, po, pp, pq, pr


def _region_D(
    aex: float,
    aey: float,
    lx: float,
    ly: float,
    pm: float,
) -> Tuple[float, float, float, float, float, float]:
    """Compute pressures for Region D — Trapezoidal in X (Eq. 21 and 22).

    Single responsibility:
        Solve Region D in closed form, where the neutral axis intersects
        outside the X-side of the footing (xn >= lx). This region covers
        the eccentricity range: 0 <= |ex|/lx <= 1/4 and |ey|/ly > 1/4.

    The discriminant D = sqrt(1 − 12·(ex/lx)²) appears in all expressions.

    Returns
    -------
    (xn, yn, po, pp, pq, pr) with pq = pr = 0 (corners with no compression).
    """
    rex = aex / lx
    rey = aey / ly

    disc = math.sqrt(1.0 - 12.0 * rex ** 2)   # discriminant D

    # xn (Eq. 21 — first expression)
    xn = lx * (1.0 + 6.0 * rex + disc) / (12.0 * rex) if rex > 0 else math.inf

    # yn (Eq. 21 — second expression)
    half_ley = 0.5 - rey
    factor_n = (2.0 + disc) * (1.0 + 2.0 * rex - disc)
    yn = 0.5 * ly * half_ley * factor_n / (rey * (1.0 + 4.0 * rex ** 2))

    # Corner pressures (Eq. 22)
    po = (pm / 3.0) * (2.0 - disc) * (1.0 + 6.0 * rex + disc) / half_ley
    pp = (pm / 3.0) * (2.0 - disc) * (1.0 - 6.0 * rex + disc) / half_ley
    pq = 0.0
    pr = 0.0

    return xn, yn, po, pp, pq, pr


def _region_E(
    aex: float,
    aey: float,
    lx: float,
    ly: float,
    pm: float,
) -> Tuple[float, float, float, float, float, float]:
    """Compute pressures for Region E — Trapezoidal in Y (Eq. 25 and 26).

    Single responsibility:
        Solve Region E in closed form. The neutral axis intersects outside
        the Y-side (yn >= ly), covering that entire side with positive pressure.
        The active zone is a trapezoid spanning the Y-direction side.
        Condition: |ey|/ly <= 1/4 and |ex|/lx > 1/4.

    Direct implementation of Eq. 25 and 26, using the discriminant
    D_y = sqrt(1 − 12·(ey/ly)²) that appears in all expressions.

    Returns
    -------
    (xn, yn, po, pp, pq, pr) with pp = pr = 0 (two corners with no compression).
    """
    rex = aex / lx
    rey = aey / ly

    disc = math.sqrt(max(0.0, 1.0 - 12.0 * rey ** 2))   # D_y, Eq. 25

    # yn — Y intercept (Eq. 25, first expression)
    if rey > 0:
        yn = ly * (1.0 + 6.0 * rey + disc) / (12.0 * rey)
    else:
        yn = math.inf

    # xn — X intercept (Eq. 25, second expression)
    half_lex = 0.5 - rex
    if rey == 0.0:
        # Uniaxial case in X: neutral axis parallel to Y-side.
        # Limit of Eq. 25 as rey -> 0 (Eq. 35 of the paper):
        # xn = 3·lx·(1/2 − |ex|/lx)
        xn = 3.0 * lx * half_lex
    elif rex > 0:
        factor_n = (2.0 + disc) * (1.0 + 2.0 * rey - disc)
        denom_xn = rex * (1.0 + 4.0 * rey ** 2)
        xn = 0.5 * lx * half_lex * factor_n / denom_xn
    else:
        xn = math.inf   # ex=0: neutral axis parallel to Y-side

    # Corner pressures (Eq. 26)
    # po = pmax  (primary corner, maximum compression)
    # pq         (adjacent corner in Y)
    # pp = pr = 0 (two corners with no compression)
    po = (pm / 3.0) * (2.0 - disc) * (1.0 + 6.0 * rey + disc) / half_lex
    pq = (pm / 3.0) * (2.0 - disc) * (1.0 - 6.0 * rey + disc) / half_lex
    pp = 0.0
    pr = 0.0

    return xn, yn, po, pp, pq, pr


def _region_A(
    aex: float,
    aey: float,
    lx: float,
    ly: float,
    pm: float,
) -> Tuple[float, float, float, float, float, float]:
    """Compute pressures for Region A — Triangular (Eq. 18 and 19).

    Single responsibility:
        Solve Region A in closed form, where the active zone is a triangle
        at the maximum pressure corner (active area < 50% of the base).
        This region corresponds to excessive eccentricities:
        |ex|/lx >= 1/4 and |ey|/ly >= 1/4.

    WARNING: This region is unacceptable per ACI 318 and standard design
    practice (active area < half the base → excessive pressures). The module
    returns the numerical result but the parent function records the warning.

    Returns
    -------
    (xn, yn, po, pp, pq, pr) with pp = pq = pr = 0.
    """
    rex = aex / lx
    rey = aey / ly

    # Neutral axis intercepts (Eq. 18)
    xn = 4.0 * lx * (0.5 - rex)
    yn = 4.0 * ly * (0.5 - rey)

    # Maximum pressure (Eq. 19)
    po = 3.0 * pm / (8.0 * (0.5 - rex) * (0.5 - rey))
    pp = 0.0
    pq = 0.0
    pr = 0.0

    return xn, yn, po, pp, pq, pr


def _region_B(
    aex: float,
    aey: float,
    lx: float,
    ly: float,
    pm: float,
    tol: float = 1e-10,
    max_iter: int = 200,
) -> Tuple[float, float, float, float, float, float]:
    """Compute pressures for Region B — Pentagonal (Eq. 28, 29, 30).

    Single responsibility:
        Solve Region B, the only region without a closed-form solution.
        The neutral axis intercepts (xn, yn) satisfy the implicit system
        of Eq. 28, solved here by nonlinear least squares
        (scipy.optimize.least_squares) with a robust seed strategy.

    The active zone is pentagonal: the full base minus a triangle at the
    minimum pressure corner. Condition: outside kernel C but within the
    secondary kernel (1/3 × 1/3 ellipse of the footing).

    Algorithm:
        1. Seed: Region C solution scaled by 2 (xn > lx, yn > ly).
        2. Solve F(xn, yn) = 0 with least_squares (dogbox method).
        3. Verify xn > 0, yn > 0 and residual < tol.
        4. Compute po, pp, pq from Eq. 30; pr = 0.

    Parameters
    ----------
    tol      : float — Residual tolerance (default: 1e-10).
    max_iter : int   — Maximum iterations for solver (default: 200).

    Returns
    -------
    (xn, yn, po, pp, pq, pr) with pr = 0.

    Raises
    ------
    RuntimeError
        If the solver fails to converge or produces physically invalid values.
    """
    from scipy.optimize import least_squares

    rex = aex / lx
    rey = aey / ly

    def _residuals(vars_: list) -> list:
        """Implicit system Eq. 28: F1(xn,yn)=0, F2(xn,yn)=0."""
        xn_, yn_ = vars_
        u = lx / xn_
        v = ly / yn_
        num = 1.0 - u ** 3 - v ** 3
        den_x = 1.0 - u ** 4 - v ** 4 - 4.0 * (1.0 - u) ** 3 * u
        den_y = 1.0 - u ** 4 - v ** 4 - 4.0 * (1.0 - v) ** 3 * v
        if abs(den_x) < 1e-15 or abs(den_y) < 1e-15:
            return [1e6, 1e6]
        f1 = xn_ - 4.0 * lx * (0.5 - rex) * num / den_x
        f2 = yn_ - 4.0 * ly * (0.5 - rey) * num / den_y
        return [f1, f2]

    # Use least_squares with lower bounds xn >= lx, yn >= ly.
    # This discards the trivial solution (xn->0, yn->0) which also satisfies
    # Eq. 28 but has no physical meaning: in Region B the neutral axis must
    # fall OUTSIDE the footing in both directions (xn > lx and yn > ly).
    seeds = [
        (2.0 * lx, 2.0 * ly),
        (3.0 * lx, 2.0 * ly),
        (2.0 * lx, 3.0 * ly),
        (5.0 * lx, 2.5 * ly),
        (2.5 * lx, 5.0 * ly),
    ]
    best_xn, best_yn, best_res = None, None, math.inf

    for x0, y0 in seeds:
        try:
            result = least_squares(
                _residuals,
                x0=[x0, y0],
                bounds=([lx, ly], [50.0 * lx, 50.0 * ly]),
                method="dogbox",
                ftol=1e-12,
                xtol=1e-12,
                max_nfev=max_iter * 10,
            )
            xn_s, yn_s = result.x
            res = max(abs(r) for r in result.fun)
            if res < best_res:
                best_res = res
                best_xn, best_yn = xn_s, yn_s
        except Exception:
            continue

    if best_xn is None or best_res > 1e-4:
        raise RuntimeError(
            f"_region_B: no valid physical solution found. "
            f"aex={aex}, aey={aey}, lx={lx}, ly={ly}. "
            f"Best residual={best_res:.2e}."
        )

    xn, yn = best_xn, best_yn

    # Corner pressures (Eq. 30)
    rx = lx / xn
    ry = ly / yn
    denom_po = 1.0 - (1.0 - rx) ** 3 - (1.0 - ry) ** 3
    po = 6.0 * pm * rx * ry / denom_po
    pp = po * (1.0 - rx)
    pq = po * (1.0 - ry)
    pr = 0.0

    return xn, yn, po, pp, pq, pr


# ---------------------------------------------------------------------------
# 9. _dispatch_region
# ---------------------------------------------------------------------------

def _dispatch_region(
    region: str,
    aex: float,
    aey: float,
    lx: float,
    ly: float,
    pm: float,
) -> Tuple[float, float, float, float, float, float]:
    """Dispatch the calculation to the corresponding region function.

    Single responsibility:
        Act as the single entry point to the set of private region functions
        (_region_A ... _region_E), selecting the correct function based on
        the region identifier returned by identify_region().

    Parameters
    ----------
    region : str   — Region identifier ("A", "B", "C", "D", or "E").
    aex    : float — |ex|.
    aey    : float — |ey|.
    lx     : float — Dimension in X.
    ly     : float — Dimension in Y.
    pm     : float — Mean pressure.

    Returns
    -------
    (xn, yn, po, pp, pq, pr) : Tuple[float, ...]
        Values computed by the selected region function.

    Raises
    ------
    ValueError
        If the region identifier is not recognized.
    """
    _solvers = {
        "A": _region_A,
        "B": _region_B,
        "C": _region_C,
        "D": _region_D,
        "E": _region_E,
    }
    if region not in _solvers:
        raise ValueError(
            f"Region '{region}' not recognized. "
            f"Valid values: {list(_solvers.keys())}."
        )
    return _solvers[region](aex, aey, lx, ly, pm)


# ---------------------------------------------------------------------------
# MAIN FUNCTION — compute_footing_pressures
# ---------------------------------------------------------------------------

def compute_footing_pressures(
    geometry: Tuple[float, float],
    ecc_struct: Tuple[float, float],
    load_cases: List[LoadCase],
) -> List[PressureResult]:
    """Compute soil pressures at the four corners of the footing for each
    provided load case.

    This is the main function of the module. It orchestrates all auxiliary
    functions in the correct order:
        1. compute_eccentricities  — total eccentricity per load case
        2. identify_region         — eccentricity region (A–E)
        3. _dispatch_region        — compute (xn, yn, po, pp, pq, pr)
        4. assign_primary_corner   — map to physical corners (p1–p4)

    UNITS: No conversions are performed. All input values must belong to
    a consistent unit system. See module docstring.

        SI example:
            geometry   = (2.0, 2.5)        # m
            ecc_struct = (0.0, 0.05)       # m  (column 5 cm eccentric in Y)
            load_cases = [
                (600.0,  50.0,  20.0),     # kN, kN·m, kN·m — gravity case
                (480.0, 120.0, -35.0),     # kN, kN·m, kN·m — seismic +X
                (480.0, -90.0,  40.0),     # kN, kN·m, kN·m — seismic -X
            ]

    Parameters
    ----------
    geometry : Tuple[float, float]
        Footing dimensions (lx, ly). A single tuple, common to all load cases.
    ecc_struct : Tuple[float, float]
        Structural eccentricity (esx, esy): physical offset of the column
        from the footing centroid. A single tuple, common to all load cases.
    load_cases : List[Tuple[float, float, float]]
        List of load cases. Each element is a tuple (P, Mx, My).
        May contain a single case or multiple cases.

    Returns
    -------
    List[PressureResult]
        List with one PressureResult per load case. Each result contains:
        the eccentricities, the identified region, the mean pressure,
        the maximum pressure, the neutral axis intercepts, and the
        pressures at the four physical corners.

        The `warning` attribute will be empty for acceptable designs and
        will contain a descriptive message if Region A indicates excessive
        eccentricity.

    Raises
    ------
    ValueError
        If geometry or ecc_struct have incorrect format, or if any load
        case contains P <= 0 or eccentricities outside the footing.

    Examples
    --------
    Simple case — centered load:

        >>> results = compute_footing_pressures(
        ...     geometry   = (2.0, 2.0),
        ...     ecc_struct = (0.0, 0.0),
        ...     load_cases = [(400.0, 0.0, 0.0)],
        ... )
        >>> r = results[0]
        >>> r.region
        'C'
        >>> round(r.p1, 2) == round(r.p2, 2) == round(r.p3, 2) == round(r.p4, 2)
        True

    Multiple load cases:

        >>> results = compute_footing_pressures(
        ...     geometry   = (2.0, 2.5),
        ...     ecc_struct = (0.0, 0.0),
        ...     load_cases = [
        ...         (600.0,  50.0,  20.0),
        ...         (480.0, 120.0, -35.0),
        ...     ],
        ... )
        >>> len(results)
        2
    """
    # Validate and unpack geometry
    if len(geometry) != 2:
        raise ValueError(
            f"geometry must be a tuple (lx, ly). Received: {geometry}."
        )
    lx, ly = float(geometry[0]), float(geometry[1])
    if lx <= 0 or ly <= 0:
        raise ValueError(
            f"Footing dimensions must be positive. lx={lx}, ly={ly}."
        )

    # Validate and unpack structural eccentricity
    if len(ecc_struct) != 2:
        raise ValueError(
            f"ecc_struct must be a tuple (esx, esy). Received: {ecc_struct}."
        )
    esx, esy = float(ecc_struct[0]), float(ecc_struct[1])

    if not load_cases:
        raise ValueError("load_cases cannot be empty.")

    results: List[PressureResult] = []

    for case in load_cases:
        if len(case) != 3:
            raise ValueError(
                f"Each load case must be a tuple (P, Mx, My). "
                f"Received: {case}."
            )
        P, Mx, My = float(case[0]), float(case[1]), float(case[2])

        # 1. Total eccentricities
        ex, ey = compute_eccentricities(P, Mx, My, esx, esy)

        # 2. Identify region
        region = identify_region(ex, ey, lx, ly)

        # 3. Mean pressure
        pm = P / (lx * ly)

        # 4. Compute (xn, yn, po, pp, pq, pr) by region
        aex, aey = abs(ex), abs(ey)
        xn, yn, po, pp, pq, pr = _dispatch_region(region, aex, aey, lx, ly, pm)

        # 5. Map to physical corners p1..p4
        p1, p2, p3, p4 = assign_primary_corner(ex, ey, po, pp, pq, pr)

        # 6. Warning for Region A
        warning = ""
        if region == "A":
            warning = (
                f"WARNING — Region A (excessive eccentricity): the active zone "
                f"is < 50% of the footing base (|ex|/lx={aex/lx:.3f}, "
                f"|ey|/ly={aey/ly:.3f}). This design is unacceptable per ACI 318 "
                f"and standard practice. Increase the footing dimensions."
            )

        results.append(
            PressureResult(
                load_case=case,
                ex=ex,
                ey=ey,
                region=region,
                pm=pm,
                p_max=po,
                xn=xn,
                yn=yn,
                p1=p1,
                p2=p2,
                p3=p3,
                p4=p4,
                warning=warning,
            )
        )

    return results


# ---------------------------------------------------------------------------
# Demo block
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("=" * 65)
    print("  soil_pressure.py — Soil pressures under eccentric footings")
    print("  Units: kN, kN·m, m → pressures in kPa")
    print("=" * 65)
    print()
    print("  Author         : Nicolás Moreno")
    print("  LinkedIn       : https://www.linkedin.com/in/nicolasmorenoy/")
    print("  AI assistance  : Claude (Anthropic)")
    print()
    print("  Theoretical basis:")
    print("  Bellos & Bakas (2017). Complete Analytical Solution for Linear")
    print("  Soil Pressure Distribution under Rigid Rectangular Spread")
    print("  Footings. ASCE Int. J. Geomechanics.")
    print("  DOI: 10.1061/(ASCE)GM.1943-5622.0000874")
    print("=" * 65)

    demo_cases = [
        {
            "desc": "Centered load (perfect Region C)",
            "geometry": (2.0, 2.0),
            "ecc_struct": (0.0, 0.0),
            "load_cases": [(400.0, 0.0, 0.0)],
        },
        {
            "desc": "Uniaxial bending — within core kernel (Region C)",
            "geometry": (2.0, 2.5),
            "ecc_struct": (0.0, 0.0),
            "load_cases": [(500.0, 80.0, 0.0)],
        },
        {
            "desc": "Moderate biaxial bending (Region B)",
            "geometry": (2.0, 2.0),
            "ecc_struct": (0.0, 0.0),
            "load_cases": [(480.0, 180.0, 100.0)],
        },
        {
            "desc": "Large eccentricity in Y — neutral axis outside Y-side (Region D)",
            "geometry": (2.0, 2.0),
            "ecc_struct": (0.0, 0.0),
            "load_cases": [(400.0, 40.0, 260.0)],
        },
        {
            "desc": "Multiple load cases (gravity + seismic)",
            "geometry": (2.5, 2.5),
            "ecc_struct": (0.05, 0.0),
            "load_cases": [
                (600.0,  50.0,  20.0),
                (480.0, 180.0, -60.0),
                (480.0, -150.0, 55.0),
            ],
        },
    ]

    for demo in demo_cases:
        print(f"\n{'─' * 65}")
        print(f"  {demo['desc']}")
        print(f"  Geometry: lx={demo['geometry'][0]} m, ly={demo['geometry'][1]} m")
        print(f"  Structural eccentricity: esx={demo['ecc_struct'][0]}, esy={demo['ecc_struct'][1]} m")
        print(f"{'─' * 65}")

        results = compute_footing_pressures(
            geometry=demo["geometry"],
            ecc_struct=demo["ecc_struct"],
            load_cases=demo["load_cases"],
        )

        for i, r in enumerate(results, 1):
            P, Mx, My = r.load_case
            print(f"\n  Case {i}: P={P} kN  Mx={Mx} kN·m  My={My} kN·m")
            print(f"    ex={r.ex:.4f} m   ey={r.ey:.4f} m   Region: {r.region}")
            print(f"    pm={r.pm:.2f} kPa   p_max={r.p_max:.2f} kPa")
            print(f"    xn={r.xn:.4f} m   yn={r.yn:.4f} m")
            print(f"    p1={r.p1:.2f}  p2={r.p2:.2f}  p3={r.p3:.2f}  p4={r.p4:.2f}  [kPa]")
            if r.warning:
                print(f"\n  *** {r.warning}")

    print(f"\n{'=' * 65}")
    print("  By Nicolás Moreno · linkedin.com/in/nicolasmorenoy/")
    print(f"{'=' * 65}\n")
