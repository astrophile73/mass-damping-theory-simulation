# Mass Damping Theory (MDT) — Phase 1: Controlled Validation

A modular Python implementation of a phenomenological Lorentzian amplification
model applied to Newtonian gravity in a simplified axisymmetric galaxy disk.

---

## Overview

This repository contains the Phase 1 controlled validation of **Mass Damping Theory (MDT)**,
a modified gravity model in which the effective gravitational coupling is enhanced
when the local baryonic density is near a critical value ρ_crit.

The model is built on a Freeman (1970) exponential disk baseline. No dark matter
halo is introduced — the goal is to test whether the MDT Lorentzian amplification
alone can produce a rotation curve enhancement consistent with flat or rising
outer rotation curves.

**Objective:** Controlled validation of model behaviour — parameter fitting is
explicitly out of scope at this stage.

---

## Physics Summary

### Baryonic disk

The baryonic disk is modelled as a Freeman (1970) exponential disk:

$$
\rho(r) = \frac{\Sigma_0}{\sqrt{1 + \left(\frac{r}{R_d}\right)^2}}
$$

The disk is assumed to be a slab of constant height h_z, so that the total
mass of the disk is:

$$
M_{\text{disk}} = \int_0^\infty \rho(r) \cdot 2\pi r \cdot h_z \, dr
$$

The rotation curve is then given by the Newtonian formula:

$$
v(r) = \sqrt{\frac{G M_{\text{disk}}}{r}}
$$

### Lorentzian amplification

The MDT model introduces a Lorentzian amplification factor A(r):

$$
A(r) = \frac{\alpha}{\left(\frac{r}{R_d}\right)^2 + \left(\frac{h_z}{\Delta\rho}\right)^2}
$$

This amplification factor is applied to the Newtonian rotation curve:

$$
v_{\text{MDT}}(r) = A(r) \cdot v(r)
$$

The amplification factor has a peak value of α at r = 0, and decays to zero
as r increases. The peak value of the amplification factor is related to
the critical density ρ_crit by:

$$
\rho_{\text{crit}} = \frac{1.5 \times 10^4}{\text{M}_\odot/\text{kpc}^3}
$$

The half-width of the Lorentzian profile is related to the disk scale length
R_d and vertical scale height h_z by:

$$
\Delta\rho = \frac{0.5 \times 10^4}{\text{M}_\odot/\text{kpc}^3}
$$

---

## Model Parameters

| Parameter | Value | Units | Description |
|-----------|-------|-------|-------------|
| Σ₀ | 1 × 10⁵ | M☉ / kpc² | Central surface density |
| R_d | 3.5 | kpc | Disk scale length |
| h_z | 0.4 | kpc | Vertical scale height (slab) |
| α | 5.0 | — | Peak amplification coefficient |
| ρ_crit | 1.5 × 10⁴ | M☉ / kpc³ | Critical density (Lorentzian centre) |
| Δρ | 0.5 × 10⁴ | M☉ / kpc³ | Lorentzian half-width |
| S | 0.8 | — | Fixed shear proxy |

**Unit system:** kpc · km/s · M☉ throughout. No SI units.

---

## Validation Results

| Quantity | Expected | Actual |
|----------|----------|--------|
| Peak A(r) | 4.0 (= α · S) | 3.9997 |
| Peak radius | ~7.4 kpc | 7.41 kpc |
| v_MDT / v_Newton at peak | √5 ≈ 2.2361 | 2.2360 |

---

## Output

Running the script produces `mdt_rotation_validation.png` — a three-panel figure:

- **Top** — Newtonian vs MDT rotation curves (km/s vs kpc)
- **Middle** — Lorentzian amplification A(r) vs radius, with peak marker
- **Bottom** — Lorentzian profile A(ρ_b) vs density, with ρ_crit marker

---

## Requirements
