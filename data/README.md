# Input data

Inputs that the scripts read, for example the Assignment 1 interior models we build on.
For each file, note here where it comes from and its units.

## jaraorue2016_fig1_fig2.csv

Love numbers h2 and k2 against ice-I shell thickness, digitised from Jara-Orué & Vermeersen (2016),
*Netherlands Journal of Geosciences* 95(2), 191–201, doi:10.1017/njg.2015.23: Fig. 1 (h2) and Fig. 2 (k2).
Used to validate the Part 1b layered model (`p1b_model.py`).

- Columns: `shell_km` (ice-I shell thickness, km), `mu_ice_GPa` (rigidity of ice I, GPa), `eta_ductile`
  (viscosity of the ductile lower part of the shell, Pa s), `h2`, `k2` (dimensionless; magnitude of the
  complex Love numbers at the orbital frequency).
- Their model (Table 1): six layers, R = 2634 km, ocean 1100 kg/m³, HP-ice viscosity 1e17 Pa s,
  20 km lid at 1e21 Pa s, Maxwell rheology. Their Table 1 radii and densities give C/MR² = 0.3105
  (computed; mean density 1935 kg/m³), although their text quotes 0.312.
- Method: PDF page rendered at 600 dpi; pixel positions of each coloured curve (blue 1 GPa, red 3.5 GPa,
  black 10 GPa; dash-dot 1e14 Pa s, solid 1e17 Pa s) mapped linearly to the axis frame
  (x 20–160 km; h2 0.9–1.5; k2 0.3–0.55). Digitised 10 Dec 2026 (with Claude; see the AI statement).
- Reading uncertainty: about ±0.005 in h2 and ±0.002 in k2. At 40 km (and 60 km for k2) the two
  1 GPa curves overlap and get the same value.
- Check against the paper's text: for 10 GPa and 1e17 Pa s, h2 and k2 decrease by 34 % and 36 % between
  40 and 150 km (text: ~35 % and ~37 %); lowering the viscosity to 1e14 Pa s at 150 km raises them by
  37 % and 36 % (text: up to ~37 %).
