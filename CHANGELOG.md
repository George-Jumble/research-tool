# Changelog

## 2026.11.28 — DESI joint fit, FRB host redshifts, Belle II echo

Tool version **2026.11.28**. Corpus date stays **2026-11-04** (Superblock Universe v5; Zenodo draft 23953533). Live rulings are recorded separately as **2026-11-11** (`LIVE_RULINGS_DATE` in `sb_engine/constants.py`). The mass floor stays \(\Delta = 313.1\) MeV. The 309.3 MeV print stays excluded.

### DESI (Template E)

- The DESI residual loads the 13-point DR2 BAO vector (\(D_V/r_d\), \(D_M/r_d\), \(D_H/r_d\)) and scores it against a flat \(\Lambda\)CDM baseline at the Planck 2018 parameters, using the full covariance. \(\chi^2_\Lambda\) is that full-covariance number, not the diagonal sum.
- `Joint DESI+SN+Planck Fit` adds Pantheon+SH0ES (STAT+SYS, \(z_{\mathrm{HD}} > 0.01\), \(M_B\) marginalised analytically) and a compressed Planck prior (Chen, Huang & Wang 2019, or the DESI DR2 \(\theta_\ast\) prior as a cross-check).
- Comparison rows are fits: flat \(\Lambda\)CDM, CPL \(w_0 w_a\), and Superblock ledger rows (lid, eta spin-down, optional Q release, and an angular-momentum brake in one of the open forms). \(\chi^2_{\mathrm{SB}}\) is not evaluated. Nothing in those rows is a zero-parameter prediction.
- Neutrino bookkeeping in the engine follows CLASS counting: \(N_{\mathrm{ur}} = 2.0328\) plus one 0.06 eV species evolved with the Fermi–Dirac integral. The massive species is not also booked as radiation at all \(z\).
- \(L(a)\) is smoothed only in a compact window around \(z_{\mathrm{coll}} = 0.6\). The CLASS-table early continuation defaults to the crossing-free \(a_m = 0.02\) taper. Engine \(E(z)\) does not apply that early taper. Calibration constants that recover \(r_d = 147.09\) Mpc and \(100\theta_\ast = 1.04110\) are \(\mathrm{CAL}_D = 0.9759641791939736\) and \(\mathrm{CAL}_S = 1.001387244194215\).

### FRB (Template E)

- Analyze DM Residuals prefers a merged spectroscopic host-\(z\) catalog (FRBs/FRB, Sharma+2026, CHIME Outriggers). DM-inferred redshifts are not used. If that catalog cannot be built, the run falls back to the CHIME catalog guard and does not invent a residual.
- The excess is \(\mathrm{DM}_{\mathrm{obs}} - \mathrm{DM}_{\mathrm{ISM}}(\mathrm{NE2001})\) against \(855\,z + 50\). The likelihood is Macquart+2020 with a \(\beta_v L_{\mathrm{void}}\) term. \(L_{\mathrm{void}}\) is the union of ray-sphere chords through SDSS DR7 VoidFinder, DESIVAST DR1, and 2M++ VIDE. This is not a Superblock prediction, and \(\chi^2_{\mathrm{SB}}\) stays unset.

### Belle II and LHCb

- Belle II is a limits-only grounding-echo submenu. The cache action writes curated HFLAV / Belle II tables under `datasets/belle_ii/`. \(\varepsilon\) and \(\tau_r\) stay underived. Mixing is the primary channel, charged \(B\) is the null control, and blinding is on by default. These actions are not scored by Template C.
- LHCb Graphics mode defaults to a Tk window. Plot and Full Report still save a PNG. Score opens that window only when Graphics mode is popup. The UI selects the TkAgg backend before any pyplot import.

### Ledger notes

- \(5.4015\) is recorded as our draw (`DARK_TO_ORDINARY_DRAW`). `DARK_TO_ORDINARY_LOCK` remains an alias of that number and is not a locked derivation.
- The dark-energy ledger hard-locks \(\varepsilon_t = 1/16\) and \(f_b = 1/8\). The 2026-11-18 numerical snapshot (supply 113.8%, felt 99.6%, \(H_0 \approx 69.6\) with friction) warns if the live copy drifts. It does not close the Q-share, sound-horizon, or eta six-wall questions.
- Photonic-quark energy is one-sixth of the flavour's named PDG mass (MSbar at 2 GeV for \(u,d,s\); running for \(c,b\); pole for \(t\)). The old one-fifth of 313.1 MeV (62.62 MeV) assignment is retired. Naming the mass definition does not choose constituent versus MSbar as a unique basis.

### Suite

On 2026-11-28, with DESI DR2, SPARC, AlterBBN, and GW150914 strain cached, Planck TT absent, and CMS ROOT files present: **229 passed, 2 skipped, 6 xfailed**. The two skips are the uncached Planck TT spectrum and the already-cached CMS ROOT guard. The xfails are lithium-7, the \(\gamma^1\) weighting, the Lyman-\(\alpha\) check, the 88 µm lid (C7), the neutrino rest-mass gap, and the eta six-wall reading.

### Not in this release as live science

- A zero-parameter Superblock prediction for the DESI joint fit or the FRB void-path likelihood.
- A Template C score for Belle II, CERN dimuon, or Casimir.
- Closing C7, the neutrino rest-mass gap, the eta six-wall, lithium-7, \(\gamma^1\), or Lyman-\(\alpha\).

## 2026.11.06 — Superblock flagship v5

Release of the local `v5-tests-update` line onto `main`. Corpus date stays **2026-11-04** (Superblock Universe v5; rulings through N30). Tool version is **2026.11.06**.

### Live ledger

- Floor \(\Delta = 313.1\) MeV. \(r_M = 0.6302\) fm. The 309.3 MeV print is excluded.
- Template B is the hierarchical \(L_{\mathrm{res}}\) kernel \(V_{\mathrm{RL}}\), one core radius per galaxy. \(G_{\mathrm{avg}}\) is retired and is not evaluated.
- Prime sound horizon is the standard \(r_d\). `calibrate_gamma()` is gone (\(\gamma = 10.74\) retired).
- Template C (Mirron) is \(S_C(q^2) = \alpha_s(313.1\,\mathrm{MeV})\, M^2/(M^2+q^2)\) with \(M = 313.1\) MeV and no fitted amplitude. One-loop \(\alpha_s = 0.887\) is used because higher-loop running hits the Landau pole. The kernel scores **LHCb only**. CERN dimuon and Casimir keep \(\chi^2_\Lambda\) and refuse Template C pending a mapping ruling.
- LHCb data are the published 2020 \(B^0 \to K^{*0}\mu^+\mu^-\) angular bins (8 narrow \(q^2\) bins; default \(\langle P_5'\rangle\)), not an interpolated \(C_9\) series. Legacy \(C_9\) files still load and are marked synthetic.
- Glueball \(0^{++}\) pack is RETIRED. Neutron row is a live local mass-ratio consistency check (bottle lifetime and beam gap), not an appearance claim.
- Prime Past baseline is AlterBBN v2.2 at Planck 2018 inputs (\(\eta = 6.114\times 10^{-10}\), \(\tau_n = 877.75\) s, \(N_{\mathrm{eff}} = 3.044\)). The repo fetches the sha256-pinned tarball into `datasets/prime_past/` and builds `sb_bbn.x` and `sb_bbn_full.x` with no OpenMP. Gates G1–G5 are computed from that output. The v5 D/H \(2.51\times 10^{-5}\) figure is the Yeh 2021 (LUNA) reference plus an AlterBBN shift, not the raw AlterBBN yield.
- LIGO ringdown: one catalog entry per event (mass and redshift preferred, then highest version), final spin from the per-event PE JSON, whitened strain, and a blind \((f,\tau)\) fit. Default stack is coherent H1+L1+V1 with a null-stream glitch veto, plus a 20–300 ms post-merger scan. `HEAVY_BBH` is the 10-event preset. Residual rows are \(f\) and \(\gamma\), both in Hz.
- Tau/Tav menus, scripts, and guard names are removed. Old module tags, staging directory, ledger prefixes, and `TAV_*` environment variables still resolve through `sb_shared/legacy_names.py`. Nothing already on disk is moved.

### Tooling

- Curses line editor: digits and the keypad no longer submit the field; only Enter does. Backspace works. Numpad Enter is Enter, not cancel.
- A missing or stale archive path (I/O error on `~/Public` → `Storage7TB`) is treated as absent, so startup does not abort.
- `scripts/run_v5_tests.sh` bootstraps AlterBBN, then pytest. On 2026-11-06, with DESI DR2, SPARC, AlterBBN, and GW150914 strain cached, Planck TT absent, and CMS ROOT files present: **150 passed, 2 skipped, 3 xfailed**. The xfails are lithium-7, the \(\gamma^1\) weighting, and the Lyman-\(\alpha\) check. Further skips appear when DESI, AlterBBN, or the Planck spectrum are absent.

### Not in this release as live science

- Lithium-7 versus the Spite plateau, a derivation of the \(\gamma^1\) weight, and the Lyman-\(\alpha\) small-scale power check.
- A Template C mapping for CERN dimuon or Casimir.
- A Superblock formula for the Prime Past (Template D) prediction. \(\chi^2_{\mathrm{SB}}\) stays unset there.

## 2026.10.13 — Superblock / Mirron residual engine

Corpus date: 2026-10-13. Default path is 3+1D Superblock / Mirron. Tau / Tav / compact \(S^1_\tau\) / 142857 / 7 Mpc 5D are off the live menu.

### Live ledger

- Topological floor \(m_0 = 309.3\) MeV (insertion; old print 313.1 was \(M_n/3\)). \(r_M = \hbar c / m_0\).
- `sb_engine/constants.py` is the single source for \(m_0\), \(V_{\mathrm{orb}}\), \(\Delta N_{\mathrm{plasma}}\), \(r_{d,\mathrm{obs}}\).
- SPARC Template B: frozen \(G_{\mathrm{avg}}/G_N\) on the full local SPARC table (not CamB-only). Kernel `G_avg_equal_tick_gamma_inv2`.
- DESI: \(r_d = \Delta N_{\mathrm{plasma}}\, r_{d,\mathrm{obs}} / \gamma\). Residual identically zero when \(\gamma = \Delta N_{\mathrm{plasma}}\). No \(n_{\mathrm{hier}}\).
- Glueball \(0^{++}\): \(m^{\mathrm{th}} = 2 m_0 e\), \(e\) LIVE, TRUE_PREDICTION vs lattice 1710 ± 50 MeV (\(\Delta \approx 28.47\) MeV, \(z \approx 0.57\)). \(0^{-+}\): \(15 m_0 / 2\) stays PACKED / SCALE_CONTACT.
- Neutron: HOLD. J-PARC is appearance (arXiv:2412.19519). \(\varepsilon\) does not apply to J-PARC. Channel: Prime-invisible leak.
- BBN empirical row: FAIL_INTEGRATOR. Recovery skeleton in `bbn_isolated/` (not wired to the empirical pipeline).
- FRB Template E: loads CHIME DM; Macquart residual only with independent host \(z\). No 1/7 Tav score.

### Tooling

- Boot: `config/superblock_only.json`. `tau_5d_templates` forced false.
- Residual scorer: `superblock_residual.py`. Synthetic illustrations in `sb_engine/{cms,casimir,sparc}.py` are labeled SYNTHETIC and are not Open Data / SPARC / Casimir detections.
- Casimir diagnostics: self-normalized \(\chi^2\) removed; hash ledger; bound-energy module present but \(\Delta E\) is not the live claim.
- Empirical artifacts use `artifacts/empirical_tests/{DD-MM-YYYY}_{HH-MM}_{dataset}/` naming.
- Live pytest gate: `tests/test_live_corpus.py`. Retired 1/7 / Tav / Berard tests are skipped, not deleted.

### Not in this release as live science

- Extra \(J^{PC}\) glueball packs (2++, 1+-, 0++*).
- Invented unquenched / string-tension lattice tables.
- Treating planted 7-fold CMS or log7 Casimir illustrations as detections.
