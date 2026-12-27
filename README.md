# BW-NUCLEAR-PRISM (OP-22B): Sesquicentennial Milestone Paper #150

**Conservation-Law Residual Anchoring and One-Sided Conformal Safety Margins Across Six Nuclear Reactor, Radiation Shielding, and Fusion Engineering Disciplines**

Author: Theo Coleman, [BespokeWorks AI Ltd](https://bespokeworks.ai) | Preprint: [BW_NUCLEAR_PRISM_PREPRINT.pdf](BW_NUCLEAR_PRISM_PREPRINT.pdf) (CC-BY-4.0) | Code: Apache-2.0

![BW-NUCLEAR-PRISM Dashboard](results/bw_nuclear_prism_dashboard.png)

## Headline Verified Results (360 Unseen Test Cases/Model, 2,880 Evaluations, $0.00 Cloud Spend)

- **Live Conservation / Eigenvalue / Particle-Balance / MHD Verification (`6/6 <= 5.8e-14`, all `1,140` dataset solves `<= 2.645e-09`):** `Core2G_Reflected_Peaking` `4.7e-14`; `Kinetics6G_XeDoppler_Surge` `1.4e-15`; `FuelPin_Subchannel_DNBR` `1.3e-15`; `ShieldSN_MultiLayer_Dose` `2.1e-16`; `Tokamak_GradShafranov_q95` `5.8e-14`; `Divertor_ELM_PeakTemp` `4.7e-14`.
- **Unanimous `#1/8` Accuracy (`6/6` Individual Discipline Sweep!) & `#1/7` Calibrated Safety Efficiency:** Macro NRMSE **`0.0342`** (`-38.9%` vs `Abl_NoPhysicsAnchor 0.0560`, `-43.0%` vs `GPR_Mat52 0.0600`, `-91.2%` vs `CatBoost_Direct 0.3906`), Sub-1% Macro MAPE **`0.98%`**, Pooled P95 **`3.19%`**, Certified **`95.00%` Global Safe Enclosure** (`>= 90.0%` on ALL `6/6` disciplines; `0.099%` mean unsafe violation = `5.51x` reduction vs uncalibrated `Abl_NoConformalSafety`), and **`2.42%` Over-Design Margin** (`-45.7%` vs `Abl_NoPhysicsAnchor`, `-51.8%` vs `GPR_Mat52`).
- **Standout Physics Wins & Audit:** `4.5x` lower NRMSE & `6.7x` tighter OD on `ShieldSN_MultiLayer_Dose`, `2.1x` on lower-critical `Tokamak_GradShafranov_q95`, `1.8x` & `3.2x` tighter OD on lower-critical `FuelPin_Subchannel_DNBR`; unanimous paired 360-case Wilcoxon sweep (`p_err <= 2.19e-18`, `p_OD <= 3.25e-28`, `p_gap <= 5.02e-21`); live `+1e9` corruption drift `0.000000e+00`; `0.000e+00` disk replay drift; `6/6` hostile pytest gates passed (`0` warnings).

## Quick Verification

```bash
pip install -r requirements.txt
python nuclear_physics.py                  # Verify all 6/6 conservation laws <= 5.8e-14
python -m pytest -v test_nuclear_op16.py   # Run all 6 hostile OP-16 verification gates
```
