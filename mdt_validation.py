"""
mdt_validation.py
=================
Controlled validation of the Mass Damping Theory (MDT) modified gravity model
applied to a simplified axisymmetric galaxy disk.

Physics summary
---------------
Baseline model   : Newtonian rotation curve from a Freeman (1970) exponential
                   stellar disk (razor-thin).
MDT modification : A phenomenological Lorentzian amplification term A(ρ_b, S)
                   is added to the effective gravitational acceleration:

                       g_eff(r) = g_Newton(r) * (1 + A(ρ_b(r), S))

                   giving an MDT rotation speed:

                       v_MDT(r) = sqrt(r * g_eff(r))
                                = v_Newton(r) * sqrt(1 + A(ρ_b(r), S))

Unit system
-----------
All quantities use the (kpc, km/s, M_sun) system throughout.
G is pre-converted to units of  kpc (km/s)² M_sun⁻¹.

No SI units are introduced at any stage.

Date   : 2026-03-03
Stage  : Controlled validation — parameters are fixed, no fitting.
"""

# ---------------------------------------------------------------------------
# Standard library imports
# ---------------------------------------------------------------------------
import sys

# ---------------------------------------------------------------------------
# Third-party imports
# ---------------------------------------------------------------------------
import numpy as np
from scipy.special import i0, i1, k0, k1   # Modified Bessel functions for Freeman formula
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

# ---------------------------------------------------------------------------
# SECTION 1 — PHYSICAL CONSTANTS
# ---------------------------------------------------------------------------
# Gravitational constant G in the (kpc, km/s, M_sun) unit system.
#
# Derivation:
#   G_SI  = 6.674e-11  m³ kg⁻¹ s⁻²
#   1 kpc = 3.0857e19  m
#   1 M☉  = 1.9885e30  kg
#   1 km/s = 1e3       m/s   →   1 (km/s)² = 1e6 m² s⁻²
#
#   G [kpc (km/s)² M☉⁻¹] = G_SI * M☉ / (kpc * (km/s)²)
#                         = 6.674e-11 * 1.9885e30 / (3.0857e19 * 1e6)
#                         ≈ 4.302e-6
G_KPC = 4.302e-6   # kpc (km/s)² M_sun⁻¹

# ---------------------------------------------------------------------------
# SECTION 2 — MODEL PARAMETERS
# ---------------------------------------------------------------------------

# --- Galaxy (baryonic exponential disk) ------------------------------------
SIGMA0 = 1.0e5   # Central surface density         [M_sun / kpc²]
R_D    = 3.5     # Disk scale length                [kpc]
H_Z    = 0.4     # Disk vertical scale height       [kpc]
        # ρ_b(r) ≈ Σ(r) / (2 h_z)  (isothermal slab approximation)

# --- MDT Lorentzian amplification ------------------------------------------
ALPHA      = 5.0        # Dimensionless peak amplification coefficient
RHO_CRIT   = 1.5e4      # Critical density at Lorentzian peak  [M_sun / kpc³]
DELTA_RHO  = 0.5e4      # Lorentzian half-width in density     [M_sun / kpc³]
S          = 0.8        # Fixed shear proxy (dimensionless)

# A_max = ALPHA * S  =  5.0 * 0.8 = 4.0
# => at the radial position where ρ_b = RHO_CRIT, v_MDT / v_Newton = sqrt(5) ≈ 2.24

# --- Radial grid -----------------------------------------------------------
R_MIN   = 0.1    # Start well away from r = 0 to avoid Bessel singularities [kpc]
R_MAX   = 30.0   # Outer edge of the modelled disk                          [kpc]
N_RADII = 500    # Number of radial sample points

R_KPC = np.linspace(R_MIN, R_MAX, N_RADII)   # Radial grid [kpc]


# ---------------------------------------------------------------------------
# SECTION 3 — DENSITY FUNCTIONS
# ---------------------------------------------------------------------------

def exponential_surface_density(r, Sigma0=SIGMA0, R_d=R_D):
    """Return the baryonic surface mass density of an exponential disk.

    Model
    -----
    Freeman (1970) exponential disk:

        Σ(r) = Σ₀ · exp(−r / R_d)

    The profile is axisymmetric and decreases monotonically from the centre.
    No bulge, gas disk, or dark halo contribution is included here; this is
    the pure stellar (baryonic) component used as the MDT baseline.

    Parameters
    ----------
    r : array_like
        Galactocentric radius [kpc].  Must be > 0 for physical validity.
    Sigma0 : float
        Central surface density [M_sun / kpc²].
    R_d : float
        Exponential disk scale length [kpc].

    Returns
    -------
    Sigma : ndarray
        Surface mass density at each r [M_sun / kpc²].
    """
    r = np.asarray(r, dtype=float)
    return Sigma0 * np.exp(-r / R_d)


def volume_density(Sigma, h_z=H_Z):
    """Convert surface density to mid-plane volume density via the isothermal slab model.

    Approximation
    -------------
    For a razor-thin slab of half-thickness h_z the mid-plane volume density is:

        ρ_b(r) = Σ(r) / (2 · h_z)

    This is commonly called the "slab" or "sheet" approximation and is valid
    when h_z ≪ r (thin-disk limit).  It does NOT account for the vertical
    density profile (e.g. sech² distribution), but suffices for the MDT
    validation at this stage because the Lorentzian amplification depends only
    on the mid-plane density, not the full 3-D distribution.

    Parameters
    ----------
    Sigma : array_like
        Surface mass density [M_sun / kpc²].
    h_z : float
        Vertical scale height of the disk [kpc].

    Returns
    -------
    rho_b : ndarray
        Mid-plane volume density [M_sun / kpc³].
    """
    Sigma = np.asarray(Sigma, dtype=float)
    return Sigma / (2.0 * h_z)


# ---------------------------------------------------------------------------
# SECTION 4 — NEWTONIAN ROTATION CURVE  (Freeman 1970)
# ---------------------------------------------------------------------------

def newtonian_rotation_curve(r, Sigma0=SIGMA0, R_d=R_D):
    """Compute the Newtonian circular velocity and radial acceleration for an
    infinitely thin exponential disk using the Freeman (1970) analytic formula.

    Physics
    -------
    For a razor-thin disk with surface density Σ(r) = Σ₀ exp(−r/R_d), the
    squared circular velocity is (Freeman 1970, ApJ 160, 811):

        v_c²(r) = 4π G Σ₀ R_d · y² · [I₀(y)K₀(y) − I₁(y)K₁(y)]

    where
        y  = r / (2 R_d)        (dimensionless half-radius argument)
        I₀, I₁  — modified Bessel functions of the first kind, orders 0 and 1
        K₀, K₁  — modified Bessel functions of the second kind, orders 0 and 1

    Numerical stability at r → 0
    ----------------------------
    As r → 0, y → 0 and y² → 0.  Although K₀(y) diverges logarithmically,
    y² K₀(y) → 0 faster, so v_c² → 0 smoothly.  scipy's Bessel routines
    handle small y stably; the y² factor provides the additional suppression.
    Starting the radial grid at R_MIN = 0.1 kpc (y ≈ 0.014) gives a clean
    result with no special-case handling needed.

    Radial acceleration
    -------------------
    For circular motion in the disk plane:

        g_Newton(r) = v_c²(r) / r

    This is the centripetal acceleration that the disk self-gravity provides,
    directed inward.

    Parameters
    ----------
    r : array_like
        Galactocentric radius [kpc].  Must be > 0.
    Sigma0 : float
        Central surface density [M_sun / kpc²].
    R_d : float
        Exponential disk scale length [kpc].

    Returns
    -------
    v_Newton : ndarray
        Newtonian circular speed  [km/s].
    g_Newton : ndarray
        Newtonian radial gravitational acceleration  [km²/s²/kpc] = [(km/s)²/kpc].
    """
    r = np.asarray(r, dtype=float)

    # Dimensionless argument for the Bessel functions
    y = r / (2.0 * R_d)                          # shape (N,)

    # Freeman (1970) prefactor:  4π G Σ₀ R_d  [(km/s)²]
    prefactor = 4.0 * np.pi * G_KPC * Sigma0 * R_d

    # Bessel combination — all four functions evaluated at y
    # scipy.special.i0/i1/k0/k1 accept array arguments directly
    bessel_term = i0(y) * k0(y) - i1(y) * k1(y)  # dimensionless, shape (N,)

    # Squared circular velocity  [(km/s)²]
    vc2 = prefactor * y**2 * bessel_term

    # Clip to zero to guard against any tiny negative floating-point residuals
    # near y = 0 (purely numerical, not physical)
    vc2 = np.clip(vc2, 0.0, None)

    v_Newton = np.sqrt(vc2)                        # [km/s]
    g_Newton = vc2 / r                             # [(km/s)² / kpc]

    return v_Newton, g_Newton


# ---------------------------------------------------------------------------
# SECTION 5 — LORENTZIAN AMPLIFICATION
# ---------------------------------------------------------------------------

def lorentzian_amplification(rho_b, alpha=ALPHA, rho_crit=RHO_CRIT,
                              delta_rho=DELTA_RHO, S=S):
    """Compute the MDT Lorentzian amplification factor A(ρ_b, S).

    Phenomenological motivation
    ---------------------------
    In Mass Damping Theory the effective gravitational coupling is enhanced
    when the local baryonic density is near a critical value ρ_crit.  The
    enhancement is modelled as a Lorentzian (Cauchy) peak in density space:

        A(ρ_b) = α · S / { 1 + [(ρ_b − ρ_crit) / Δρ]² }

    Physical interpretation of each parameter
    -----------------------------------------
    α (alpha)      : dimensionless peak amplitude — sets the maximum possible
                     amplification when ρ_b = ρ_crit and S = 1.
    ρ_crit         : the critical mid-plane density at which the MDT coupling
                     is strongest [M_sun / kpc³].  Corresponds physically to
                     the density regime where the hypothesised mass-damping
                     interaction is most efficient.
    Δρ (delta_rho) : Lorentzian half-width at half-maximum in density space
                     [M_sun / kpc³].  Controls how sharply peaked the response
                     is:  small Δρ → narrow resonance, large Δρ → broad coupling.
    S              : shear proxy — a dimensionless scalar in [0, 1] that
                     modulates the peak amplitude.  Fixed at S = 0.8 for this
                     validation run; in a full model S(r) would be derived from
                     the local velocity shear tensor.

    Numerical stability
    -------------------
    The denominator is 1 + (…)² ≥ 1 everywhere, so there is no risk of
    division by zero for any finite ρ_b input.  Pure NumPy arithmetic.

    Peak value:  A_max = α · S = 5.0 × 0.8 = 4.0
    At A_max:    v_MDT / v_Newton = sqrt(1 + 4.0) = sqrt(5) ≈ 2.236

    Parameters
    ----------
    rho_b : array_like
        Baryonic mid-plane volume density [M_sun / kpc³].
    alpha : float
        Peak amplification coefficient (dimensionless).
    rho_crit : float
        Critical density at the Lorentzian centre [M_sun / kpc³].
    delta_rho : float
        Lorentzian half-width in density [M_sun / kpc³].
    S : float
        Fixed shear proxy (dimensionless scalar).

    Returns
    -------
    A : ndarray
        Dimensionless amplification factor at each density value.
        Range: (0, α·S].  A → 0 as |ρ_b − ρ_crit| → ∞.
    """
    rho_b = np.asarray(rho_b, dtype=float)

    # Normalised density deviation from the critical point
    x = (rho_b - rho_crit) / delta_rho           # dimensionless, shape (N,)

    # Lorentzian profile — denominator always ≥ 1
    A = (alpha * S) / (1.0 + x**2)

    return A


# ---------------------------------------------------------------------------
# SECTION 6 — MDT MODIFIED ROTATION CURVE
# ---------------------------------------------------------------------------

def mdt_rotation_curve(r, v_Newton, g_Newton, A):
    """Compute the MDT circular velocity by applying Lorentzian amplification
    to the Newtonian gravitational acceleration.

    Effective acceleration
    ----------------------
    The MDT modification enters as a multiplicative boost to g_Newton:

        g_eff(r) = g_Newton(r) · (1 + A(r))

    where A(r) = A(ρ_b(r), S) is the Lorentzian amplification evaluated at
    each radius via the local mid-plane density.

    Circular velocity — two equivalent forms
    -----------------------------------------
    From v² = r · g_eff:

        v_MDT(r) = sqrt( r · g_Newton(r) · (1 + A(r)) )    [form 1 — fundamental]

    Since v_Newton² = r · g_Newton, this simplifies to:

        v_MDT(r) = v_Newton(r) · sqrt(1 + A(r))             [form 2 — convenient]

    Both forms are mathematically identical; form 2 is used for numerical
    efficiency and clarity (avoids re-multiplying r · g_Newton).

    Sanity check embedded
    ---------------------
    At the Lorentzian peak (A = A_max = α·S = 4.0):
        v_MDT / v_Newton = sqrt(1 + 4.0) = sqrt(5) ≈ 2.236

    Parameters
    ----------
    r : array_like
        Galactocentric radius [kpc].  Passed through for completeness; not
        used in form 2 but kept in the signature for API consistency and to
        allow future callers to switch to form 1.
    v_Newton : ndarray
        Newtonian circular speed at each r [km/s].
    g_Newton : ndarray
        Newtonian radial gravitational acceleration at each r [(km/s)²/kpc].
        Not used in form 2; retained for API transparency.
    A : ndarray
        Dimensionless Lorentzian amplification factor at each r.

    Returns
    -------
    v_MDT : ndarray
        MDT circular speed at each r [km/s].
    """
    v_Newton = np.asarray(v_Newton, dtype=float)
    A        = np.asarray(A,        dtype=float)

    # Form 2: v_MDT = v_Newton · sqrt(1 + A)
    # (1 + A) ≥ 1 everywhere, so sqrt is always real — no clipping needed.
    v_MDT = v_Newton * np.sqrt(1.0 + A)

    return v_MDT


# ---------------------------------------------------------------------------
# SECTION 7a — DIAGNOSTIC PLOTS
# ---------------------------------------------------------------------------

def plot_results(r, v_Newton, v_MDT, A_r, rho_b, A_rho):
    """Generate three vertically stacked diagnostic plots and save to PNG.

    Panel layout
    ------------
    Top    : Rotation curves — v_Newton (dashed) and v_MDT (solid) vs radius.
             Visualises the velocity boost introduced by the MDT amplification.
    Middle : Lorentzian amplification A(r) vs radius.
             Shaded area highlights the active coupling region; a vertical
             dashed line marks the radius of maximum amplification.
    Bottom : Lorentzian profile A(ρ_b) vs baryonic density over a dense
             sample from 0 to max(ρ_b).  A vertical dashed line marks ρ_crit,
             confirming the peak is centred correctly.

    Output
    ------
    Figure saved to  mdt_rotation_validation.png  in the working directory.

    Parameters
    ----------
    r        : ndarray   Radial grid [kpc].
    v_Newton : ndarray   Newtonian circular speed on r-grid [km/s].
    v_MDT    : ndarray   MDT circular speed on r-grid [km/s].
    A_r      : ndarray   Lorentzian amplification on r-grid (dimensionless).
    rho_b    : ndarray   Dense baryonic density sample for bottom panel
                         [M_sun / kpc³], from 0 to max(ρ_b(r)).
    A_rho    : ndarray   Lorentzian amplification at each rho_b value.
    """
    fig, axes = plt.subplots(3, 1, figsize=(8, 12))

    # ------------------------------------------------------------------ #
    # Panel 1 — Rotation curves
    # ------------------------------------------------------------------ #
    ax1 = axes[0]
    ax1.plot(r, v_Newton, color='steelblue',  linestyle='--', linewidth=2,
             label='Newtonian (baseline)')
    ax1.plot(r, v_MDT,    color='darkorange', linestyle='-',  linewidth=2,
             label='MDT (Lorentzian amplified)')
    ax1.set_xlabel('Radius  [kpc]',  fontsize=12)
    ax1.set_ylabel('Circular speed  [km/s]', fontsize=12)
    ax1.set_title('Rotation Curves: Newtonian vs MDT', fontsize=13, fontweight='bold')
    ax1.legend(fontsize=11)
    ax1.set_xlim(r[0], r[-1])
    ax1.set_ylim(0, None)
    ax1.xaxis.set_minor_locator(ticker.AutoMinorLocator())
    ax1.yaxis.set_minor_locator(ticker.AutoMinorLocator())
    ax1.grid(True, which='major', alpha=0.3)

    # ------------------------------------------------------------------ #
    # Panel 2 — Amplification vs radius
    # ------------------------------------------------------------------ #
    ax2 = axes[1]
    r_peak = r[np.argmax(A_r)]          # radius of maximum amplification

    ax2.fill_between(r, A_r, alpha=0.25, color='darkorange', label='A(r)')
    ax2.plot(r, A_r, color='darkorange', linewidth=2)
    ax2.axvline(r_peak, color='crimson', linestyle='--', linewidth=1.5,
                label=f'Peak at r = {r_peak:.2f} kpc')
    ax2.set_xlabel('Radius  [kpc]', fontsize=12)
    ax2.set_ylabel('Amplification  A(r)  [dimensionless]', fontsize=12)
    ax2.set_title('Lorentzian Amplification vs Radius', fontsize=13, fontweight='bold')
    ax2.legend(fontsize=11)
    ax2.set_xlim(r[0], r[-1])
    ax2.set_ylim(0, None)
    ax2.xaxis.set_minor_locator(ticker.AutoMinorLocator())
    ax2.yaxis.set_minor_locator(ticker.AutoMinorLocator())
    ax2.grid(True, which='major', alpha=0.3)

    # ------------------------------------------------------------------ #
    # Panel 3 — Amplification vs baryonic density
    # ------------------------------------------------------------------ #
    ax3 = axes[2]
    ax3.plot(rho_b, A_rho, color='mediumseagreen', linewidth=2)
    ax3.axvline(RHO_CRIT, color='crimson', linestyle='--', linewidth=1.5,
                label=r'$\rho_\mathrm{crit}$' + f' = {RHO_CRIT:.1e} M☉/kpc³')
    ax3.set_xlabel(r'Baryonic mid-plane density  $\rho_b$  [M$_\odot$ kpc$^{-3}$]',
                   fontsize=12)
    ax3.set_ylabel('Amplification  A  [dimensionless]', fontsize=12)
    ax3.set_title('Lorentzian Amplification vs Baryonic Density',
                  fontsize=13, fontweight='bold')
    ax3.legend(fontsize=11)
    ax3.set_xlim(rho_b[0], rho_b[-1])
    ax3.set_ylim(0, None)
    ax3.xaxis.set_minor_locator(ticker.AutoMinorLocator())
    ax3.yaxis.set_minor_locator(ticker.AutoMinorLocator())
    ax3.grid(True, which='major', alpha=0.3)

    # ------------------------------------------------------------------ #
    # Finalise and save
    # ------------------------------------------------------------------ #
    plt.tight_layout(pad=2.5)
    output_path = 'mdt_rotation_validation.png'
    fig.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"[MDT] Plot saved → {output_path}")
    plt.show()


# ---------------------------------------------------------------------------
# SECTION 7b — MAIN PIPELINE
# ---------------------------------------------------------------------------

def main():
    """Run the full MDT validation pipeline on the global radial grid.

    Execution order
    ---------------
    1. Compute baryonic surface density Σ(r) and mid-plane volume density ρ_b(r).
    2. Compute the Newtonian rotation curve (Freeman 1970): v_Newton(r), g_Newton(r).
    3. Evaluate the Lorentzian amplification A(r) on the radial grid.
    4. Compute the MDT rotation curve v_MDT(r).
    5. Build a dense ρ_b sample (0 → max ρ_b) for the analytical A vs ρ profile.
    6. Pass all results to plot_results() for three-panel diagnostic figure.
    """
    print("[MDT] Starting controlled validation run")
    print(f"      Σ₀ = {SIGMA0:.2e} M☉/kpc²   R_d = {R_D} kpc   h_z = {H_Z} kpc")
    print(f"      α  = {ALPHA}   ρ_crit = {RHO_CRIT:.2e}   Δρ = {DELTA_RHO:.2e}"
          f"   S = {S}")
    print(f"      Radial grid: {R_MIN}–{R_MAX} kpc  ({N_RADII} points)\n")

    # -- Step 1: Density profiles ------------------------------------------
    Sigma   = exponential_surface_density(R_KPC)          # [M_sun / kpc²]
    rho_b_r = volume_density(Sigma)                        # [M_sun / kpc³]

    # -- Step 2: Newtonian rotation curve ----------------------------------
    v_Newton, g_Newton = newtonian_rotation_curve(R_KPC)   # [km/s], [(km/s)²/kpc]

    # -- Step 3: Lorentzian amplification on the radial grid ---------------
    A_r = lorentzian_amplification(rho_b_r)                # dimensionless

    # -- Step 4: MDT rotation curve ----------------------------------------
    v_MDT = mdt_rotation_curve(R_KPC, v_Newton, g_Newton, A_r)  # [km/s]

    # -- Step 5: Dense ρ_b sample for the A-vs-density panel --------------
    # Sample from 0 to the central (maximum) density with 1000 points so
    # the Lorentzian shape is well-resolved at all widths.
    rho_b_dense = np.linspace(0.0, rho_b_r.max(), 1000)   # [M_sun / kpc³]
    A_rho_dense = lorentzian_amplification(rho_b_dense)    # dimensionless

    # -- Sanity print -------------------------------------------------------
    r_peak  = R_KPC[np.argmax(A_r)]
    A_peak  = A_r.max()
    vN_peak = v_Newton[np.argmax(A_r)]
    vM_peak = v_MDT[np.argmax(A_r)]
    print(f"[MDT] Results summary")
    print(f"      Peak A(r)    = {A_peak:.4f}  at r ≈ {r_peak:.2f} kpc")
    print(f"      v_Newton     = {vN_peak:.2f} km/s  at peak radius")
    print(f"      v_MDT        = {vM_peak:.2f} km/s  at peak radius")
    print(f"      v_MDT/v_N    = {vM_peak/vN_peak:.4f}  (expected √5 ≈ {5**0.5:.4f})\n")

    # -- Step 6: Plot -------------------------------------------------------
    plot_results(R_KPC, v_Newton, v_MDT, A_r, rho_b_dense, A_rho_dense)


if __name__ == "__main__":
    main()
