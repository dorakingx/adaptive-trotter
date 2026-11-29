# Verified references for the noise-adaptive Trotterization paper

BibTeX file: `../../paper/references.bib` (38 entries).

Verification date: 2026-11-29.

Method. Each entry was checked against machine-readable records, not from memory:

- **Crossref** = `https://api.crossref.org/works/<DOI>` (title, authors, journal, volume, issue, pages / article number, date).
- **arXiv** = `https://export.arxiv.org/api/query?id_list=<ID>` (title, authors, linked DOI, journal reference).

"Crossref + arXiv" means both records were retrieved and agree with each other (the arXiv record links the same DOI or journal reference). Where the published title differs from the arXiv title, the published title is used in the `.bib`.

## 1. Product formulas and Trotter error

| Key | Citation | Link | Verified via |
|---|---|---|---|
| `trotter1959` | H. F. Trotter, "On the product of semi-groups of operators", Proc. Amer. Math. Soc. **10**(4), 545-551 (1959) | [doi:10.1090/S0002-9939-1959-0108732-6](https://doi.org/10.1090/S0002-9939-1959-0108732-6) | Crossref |
| `suzuki1990` | M. Suzuki, "Fractal decomposition of exponential operators with applications to many-body theories and Monte Carlo simulations", Phys. Lett. A **146**(6), 319-323 (1990) | [doi:10.1016/0375-9601(90)90962-N](https://doi.org/10.1016/0375-9601(90)90962-N) | Crossref |
| `suzuki1991` | M. Suzuki, "General theory of fractal path integrals with applications to many-body theories and statistical physics", J. Math. Phys. **32**(2), 400-407 (1991) | [doi:10.1063/1.529425](https://doi.org/10.1063/1.529425) | Crossref |
| `lloyd1996` | S. Lloyd, "Universal Quantum Simulators", Science **273**(5278), 1073-1078 (1996) | [doi:10.1126/science.273.5278.1073](https://doi.org/10.1126/science.273.5278.1073) | Crossref |
| `childs2021` | A. M. Childs, Y. Su, M. C. Tran, N. Wiebe, S. Zhu, "Theory of Trotter Error with Commutator Scaling", Phys. Rev. X **11**, 011020 (2021) | [doi:10.1103/PhysRevX.11.011020](https://doi.org/10.1103/PhysRevX.11.011020), [arXiv:1912.08854](https://arxiv.org/abs/1912.08854) | Crossref + arXiv (arXiv title is "A Theory of Trotter Error") |
| `childs2018` | A. M. Childs, D. Maslov, Y. Nam, N. J. Ross, Y. Su, "Toward the first quantum simulation with quantum speedup", Proc. Natl. Acad. Sci. U.S.A. **115**(38), 9456-9461 (2018) | [doi:10.1073/pnas.1801723115](https://doi.org/10.1073/pnas.1801723115), [arXiv:1711.10980](https://arxiv.org/abs/1711.10980) | Crossref + arXiv |
| `heyl2019` | M. Heyl, P. Hauke, P. Zoller, "Quantum localization bounds Trotter errors in digital quantum simulation", Sci. Adv. **5**(4), eaau8342 (2019) | [doi:10.1126/sciadv.aau8342](https://doi.org/10.1126/sciadv.aau8342), [arXiv:1806.11123](https://arxiv.org/abs/1806.11123) | Crossref + arXiv |
| `poulin2015` | D. Poulin, M. B. Hastings, D. Wecker, N. Wiebe, A. C. Doherty, M. Troyer, "The Trotter step size required for accurate quantum simulation of quantum chemistry", Quantum Inf. Comput. **15**(5-6), 361-384 (2015) | [doi:10.26421/QIC15.5-6-1](https://doi.org/10.26421/QIC15.5-6-1), [arXiv:1406.4920](https://arxiv.org/abs/1406.4920) | Crossref + arXiv. Crossref misspells one author as "Doberty"; arXiv gives "Doherty", which is used. Crossref has no volume field; volume 15 is taken from the arXiv journal reference "QIC 15, 361 (2015)" and the DOI suffix. |

## 2. Digital quantum simulation of Ising / kicked Ising dynamics

| Key | Citation | Link | Verified via |
|---|---|---|---|
| `smith2019` | A. Smith, M. S. Kim, F. Pollmann, J. Knolle, "Simulating quantum many-body dynamics on a current digital quantum computer", npj Quantum Inf. **5**, 106 (2019) | [doi:10.1038/s41534-019-0217-0](https://doi.org/10.1038/s41534-019-0217-0), [arXiv:1906.06343](https://arxiv.org/abs/1906.06343) | Crossref + arXiv |
| `kim2023` | Y. Kim, A. Eddins, S. Anand, K. X. Wei, E. van den Berg, S. Rosenblatt, H. Nayfeh, Y. Wu, M. Zaletel, K. Temme, A. Kandala, "Evidence for the utility of quantum computing before fault tolerance", Nature **618**(7965), 500-505 (2023) | [doi:10.1038/s41586-023-06096-3](https://doi.org/10.1038/s41586-023-06096-3) | Crossref. An arXiv title search returned no preprint of this paper, so no `eprint` field. |
| `tindall2024` | J. Tindall, M. Fishman, E. M. Stoudenmire, D. Sels, "Efficient Tensor Network Simulation of IBM's Eagle Kicked Ising Experiment", PRX Quantum **5**, 010308 (2024) | [doi:10.1103/PRXQuantum.5.010308](https://doi.org/10.1103/PRXQuantum.5.010308), [arXiv:2306.14887](https://arxiv.org/abs/2306.14887) | Crossref + arXiv |
| `bertini2019` | B. Bertini, P. Kos, T. Prosen, "Exact Correlation Functions for Dual-Unitary Lattice Models in 1+1 Dimensions", Phys. Rev. Lett. **123**, 210601 (2019) | [doi:10.1103/PhysRevLett.123.210601](https://doi.org/10.1103/PhysRevLett.123.210601), [arXiv:1904.02140](https://arxiv.org/abs/1904.02140) | Crossref + arXiv |
| `bertini2018` | B. Bertini, P. Kos, T. Prosen, "Exact Spectral Form Factor in a Minimal Model of Many-Body Quantum Chaos", Phys. Rev. Lett. **121**, 264101 (2018) | [doi:10.1103/PhysRevLett.121.264101](https://doi.org/10.1103/PhysRevLett.121.264101), [arXiv:1805.00931](https://arxiv.org/abs/1805.00931) | Crossref + arXiv |

## 3. Error mitigation

| Key | Citation | Link | Verified via |
|---|---|---|---|
| `temme2017` | K. Temme, S. Bravyi, J. M. Gambetta, "Error Mitigation for Short-Depth Quantum Circuits", Phys. Rev. Lett. **119**, 180509 (2017) | [doi:10.1103/PhysRevLett.119.180509](https://doi.org/10.1103/PhysRevLett.119.180509), [arXiv:1612.02058](https://arxiv.org/abs/1612.02058) | Crossref + arXiv |
| `li2017` | Y. Li, S. C. Benjamin, "Efficient Variational Quantum Simulator Incorporating Active Error Minimization", Phys. Rev. X **7**, 021050 (2017) | [doi:10.1103/PhysRevX.7.021050](https://doi.org/10.1103/PhysRevX.7.021050), [arXiv:1611.09301](https://arxiv.org/abs/1611.09301) | Crossref + arXiv (arXiv title spells "minimisation") |
| `giurgica2020` | T. Giurgica-Tiron, Y. Hindy, R. LaRose, A. Mari, W. J. Zeng, "Digital zero noise extrapolation for quantum error mitigation", 2020 IEEE International Conference on Quantum Computing and Engineering (QCE), pp. 306-316 (2020) | [doi:10.1109/QCE49297.2020.00045](https://doi.org/10.1109/QCE49297.2020.00045), [arXiv:2005.10921](https://arxiv.org/abs/2005.10921) | Crossref + arXiv |
| `urbanek2021` | M. Urbanek, B. Nachman, V. R. Pascuzzi, A. He, C. W. Bauer, W. A. de Jong, "Mitigating Depolarizing Noise on Quantum Computers with Noise-Estimation Circuits", Phys. Rev. Lett. **127**, 270502 (2021) | [doi:10.1103/PhysRevLett.127.270502](https://doi.org/10.1103/PhysRevLett.127.270502), [arXiv:2103.08591](https://arxiv.org/abs/2103.08591) | Crossref + arXiv |
| `rahman2022` | S. A Rahman, R. Lewis, E. Mendicelli, S. Powell, "Self-mitigating Trotter circuits for SU(2) lattice gauge theory on a quantum computer", Phys. Rev. D **106**, 074502 (2022) | [doi:10.1103/PhysRevD.106.074502](https://doi.org/10.1103/PhysRevD.106.074502), [arXiv:2205.09247](https://arxiv.org/abs/2205.09247) | Crossref + arXiv. Crossref records the family name as "A Rahman" (given name "Sarmed"); the `.bib` follows that. |
| `bonet2018` | X. Bonet-Monroig, R. Sagastizabal, M. Singh, T. E. O'Brien, "Low-cost error mitigation by symmetry verification", Phys. Rev. A **98**, 062339 (2018) | [doi:10.1103/PhysRevA.98.062339](https://doi.org/10.1103/PhysRevA.98.062339), [arXiv:1807.10050](https://arxiv.org/abs/1807.10050) | Crossref + arXiv |
| `mcardle2019` | S. McArdle, X. Yuan, S. Benjamin, "Error-Mitigated Digital Quantum Simulation", Phys. Rev. Lett. **122**, 180501 (2019) | [doi:10.1103/PhysRevLett.122.180501](https://doi.org/10.1103/PhysRevLett.122.180501), [arXiv:1807.02467](https://arxiv.org/abs/1807.02467) | Crossref + arXiv |
| `cai2023` | Z. Cai, R. Babbush, S. C. Benjamin, S. Endo, W. J. Huggins, Y. Li, J. R. McClean, T. E. O'Brien, "Quantum error mitigation", Rev. Mod. Phys. **95**, 045005 (2023) | [doi:10.1103/RevModPhys.95.045005](https://doi.org/10.1103/RevModPhys.95.045005), [arXiv:2210.00921](https://arxiv.org/abs/2210.00921) | Crossref + arXiv |
| `hakoshima2024` | H. Hakoshima, S. Endo, K. Yamamoto, Y. Matsuzaki, N. Yoshioka, "Localized Virtual Purification", Phys. Rev. Lett. **133**, 080601 (2024) | [doi:10.1103/PhysRevLett.133.080601](https://doi.org/10.1103/PhysRevLett.133.080601), [arXiv:2308.13500](https://arxiv.org/abs/2308.13500) | Crossref + arXiv. A purification-based mitigation paper, not a Trotter-step-optimization paper (see section 8). |

## 4. Prior work on Trotter error versus hardware noise (item 20)

The one-sentence summaries below are based on the abstracts returned by the arXiv API, not on a full-text reading. Check the full text before making fine-grained novelty claims against any of them.

| Key | Citation | Link | Verified via | What it does |
|---|---|---|---|---|
| `knee2015` | G. C. Knee, W. J. Munro, "Optimal Trotterization in universal quantum simulators under faulty control", Phys. Rev. A **91**, 052327 (2015) | [doi:10.1103/PhysRevA.91.052327](https://doi.org/10.1103/PhysRevA.91.052327), [arXiv:1502.04536](https://arxiv.org/abs/1502.04536) | Crossref + arXiv | Shows that imperfect gates turn the Trotter number into a trade-off with an ultimate precision limit, and calculates the optimum Trotter number n* that minimizes the statistical distance to the ideal simulation. |
| `endo2019` | S. Endo, Q. Zhao, Y. Li, S. Benjamin, X. Yuan, "Mitigating algorithmic errors in a Hamiltonian simulation", Phys. Rev. A **99**, 012334 (2019) | [doi:10.1103/PhysRevA.99.012334](https://doi.org/10.1103/PhysRevA.99.012334), [arXiv:1808.03623](https://arxiv.org/abs/1808.03623) | Crossref + arXiv (arXiv title omits "a") | Numerically finds the optimal number of Trotter steps N_opt for a given physical error model, then extrapolates over results with N <= N_opt to mitigate the algorithmic (Trotter) error alongside physical-error mitigation, tested on a five-qubit system. |
| `avtandilyan2025` | A. A. Avtandilyan, W. V. Pogosov, "Optimal-order Trotter-Suzuki decomposition for quantum simulation on noisy quantum computers", Quantum Inf. Process. **24**, 8 (2025) | [doi:10.1007/s11128-024-04627-z](https://doi.org/10.1007/s11128-024-04627-z), [arXiv:2405.01131](https://arxiv.org/abs/2405.01131) | Crossref + arXiv. Published online 27 Dec 2024, assigned to volume 24 (2025). | Compares Trotter-Suzuki orders for the transverse-field Ising and XY models under gate noise and finds that higher orders give the global minimum of total (Trotter + gate) error only once gate errors are roughly an order of magnitude below typical current values. This is the closest prior work in model and question. |
| `xu2025` | J. Xu, C. Zhao, J. Fan, Q. Zhao, "Exponentially Decaying Quantum Simulation Error with Noisy Devices", arXiv:2504.10247 (2025) | [arXiv:2504.10247](https://arxiv.org/abs/2504.10247) | arXiv only. No journal reference or DOI on the arXiv record, and a Crossref title search found no published version. | Proves that under noise the per-step algorithmic error, as well as the physical error, decays exponentially with circuit depth, and from this derives the optimal number of Trotter steps and the noise level required for a target total precision. |
| `zhao2023` | H. Zhao, M. Bukov, M. Heyl, R. Moessner, "Making Trotterization Adaptive and Energy-Self-Correcting for NISQ Devices and Beyond", PRX Quantum **4**, 030319 (2023) | [doi:10.1103/PRXQuantum.4.030319](https://doi.org/10.1103/PRXQuantum.4.030319), [arXiv:2209.12653](https://arxiv.org/abs/2209.12653) | Crossref + arXiv | Introduces an adaptive-step Trotter algorithm with a feedback loop that chooses each time step so that conservation laws (e.g. energy) are respected to a tolerance, reducing circuit depth; the step is adapted to the Trotter error, not to a hardware noise model. |
| `clinton2021` | L. Clinton, J. Bausch, T. Cubitt, "Hamiltonian simulation algorithms for near-term quantum hardware", Nat. Commun. **12**, 4989 (2021) | [doi:10.1038/s41467-021-25196-0](https://doi.org/10.1038/s41467-021-25196-0), [arXiv:2003.06886](https://arxiv.org/abs/2003.06886) | Crossref + arXiv | Combines non-asymptotic Trotter error bounds with error-propagation analysis under per-gate and per-time noise models to minimize the circuit depth of 2D Fermi-Hubbard time-dynamics simulation on near-term hardware. |

Additional verified entries related to item 20 (in the `.bib`, less central):

| Key | Citation | Link | Verified via | What it does |
|---|---|---|---|---|
| `zhao2024` | H. Zhao, M. Bukov, M. Heyl, R. Moessner, "Adaptive Trotterization for Time-Dependent Hamiltonian Quantum Dynamics Using Piecewise Conservation Laws", Phys. Rev. Lett. **133**, 010603 (2024) | [doi:10.1103/PhysRevLett.133.010603](https://doi.org/10.1103/PhysRevLett.133.010603), [arXiv:2307.10327](https://arxiv.org/abs/2307.10327) | Crossref + arXiv | Extends the adaptive-step scheme of `zhao2023` to time-dependent Hamiltonians using piecewise conserved quantities; the abstract explicitly frames the accuracy versus circuit-depth error trade-off. |
| `ikeda2023` | T. N. Ikeda, A. Abrar, I. L. Chuang, S. Sugiura, "Minimum Trotterization Formulas for a Time-Dependent Hamiltonian", Quantum **7**, 1168 (2023) | [doi:10.22331/q-2023-11-06-1168](https://doi.org/10.22331/q-2023-11-06-1168), [arXiv:2212.06788](https://arxiv.org/abs/2212.06788) | Crossref + arXiv | Derives fourth- and sixth-order product formulas with the minimum number of exponentials for time-dependent two-term generators; about formula design, not noise. |
| `poulin2015` | see section 1 | | | Studies the Trotter step size needed for a target accuracy in quantum chemistry simulation (noise-free setting). |

## 5. Benchmarking (mirror circuits)

| Key | Citation | Link | Verified via |
|---|---|---|---|
| `proctor2022` | T. Proctor, K. Rudinger, K. Young, E. Nielsen, R. Blume-Kohout, "Measuring the capabilities of quantum computers", Nat. Phys. **18**(1), 75-79 (2022) | [doi:10.1038/s41567-021-01409-7](https://doi.org/10.1038/s41567-021-01409-7), [arXiv:2008.11294](https://arxiv.org/abs/2008.11294) | Crossref + arXiv (online 20 Dec 2021, print issue Jan 2022) |
| `proctor2022mirror` | T. Proctor, S. Seritan, K. Rudinger, E. Nielsen, R. Blume-Kohout, K. Young, "Scalable Randomized Benchmarking of Quantum Computers Using Mirror Circuits", Phys. Rev. Lett. **129**, 150502 (2022) | [doi:10.1103/PhysRevLett.129.150502](https://doi.org/10.1103/PhysRevLett.129.150502), [arXiv:2112.09853](https://arxiv.org/abs/2112.09853) | Crossref + arXiv |

## 6. Software and hardware

| Key | Citation | Link | Verified via |
|---|---|---|---|
| `qiskit2024` | A. Javadi-Abhari, M. Treinish, K. Krsulich, C. J. Wood, J. Lishman, J. Gacon, S. Martiel, P. D. Nation, L. S. Bishop, A. W. Cross, B. R. Johnson, J. M. Gambetta, "Quantum computing with Qiskit", arXiv:2405.08810 (2024) | [arXiv:2405.08810](https://arxiv.org/abs/2405.08810) | arXiv only (no DOI or journal reference on the record) |
| `iqm2024` | L. Abdurakhimov et al. (IQM; more than 100 authors), "Technology and Performance Benchmarks of IQM's 20-Qubit Quantum Computer", arXiv:2408.12433 (2024) | [arXiv:2408.12433](https://arxiv.org/abs/2408.12433) | arXiv only (no DOI or journal reference on the record; Crossref title search found no published version). The `.bib` lists the first five authors followed by "and others". |

## 7. Exact solutions and classical simulation

| Key | Citation | Link | Verified via |
|---|---|---|---|
| `jordan1928` | P. Jordan, E. Wigner, "Über das Paulische Äquivalenzverbot", Z. Phys. **47**(9-10), 631-651 (1928) | [doi:10.1007/BF01331938](https://doi.org/10.1007/BF01331938) | Crossref |
| `lieb1961` | E. Lieb, T. Schultz, D. Mattis, "Two soluble models of an antiferromagnetic chain", Ann. Phys. **16**(3), 407-466 (1961) | [doi:10.1016/0003-4916(61)90115-4](https://doi.org/10.1016/0003-4916(61)90115-4) | Crossref |
| `pfeuty1970` | P. Pfeuty, "The one-dimensional Ising model with a transverse field", Ann. Phys. **57**(1), 79-90 (1970) | [doi:10.1016/0003-4916(70)90270-8](https://doi.org/10.1016/0003-4916(70)90270-8) | Crossref |
| `vidal2003` | G. Vidal, "Efficient Classical Simulation of Slightly Entangled Quantum Computations", Phys. Rev. Lett. **91**, 147902 (2003) | [doi:10.1103/PhysRevLett.91.147902](https://doi.org/10.1103/PhysRevLett.91.147902), [arXiv:quant-ph/0301063](https://arxiv.org/abs/quant-ph/0301063) | Crossref + arXiv |

## 8. Corrections to the candidate list

- **Ikeda, Abrar, Chuang, Sugiura**: verified as Quantum **7**, 1168 (2023), arXiv:2212.06788. (arXiv:2209.06242, which I tried first, is a different paper: Kovalsky et al., "Self-healing of Trotter error in digital adiabatic state preparation", Phys. Rev. Lett. 131, 060602 (2023). It is not in the `.bib`.)
- **Poulin et al.**: published as Quantum Inf. Comput. 15(5-6), 361-384 (2015); six authors (Poulin, Hastings, Wecker, Wiebe, Doherty, Troyer).
- **Avtandilyan**: the half-remembered name is A. A. Avtandilyan and W. V. Pogosov, Quantum Inf. Process. 24, 8 (2025).
- **Hakoshima and Endo, "Localized virtual purification"**: verified (five authors, PRL 133, 080601), but it is an error-mitigation method for purification-based simulation and does not study Trotter step selection. It is filed under error mitigation.
- **Childs et al. 2021**: the arXiv version is titled "A Theory of Trotter Error"; the published PRX title is as in the candidate list.
- **Proctor et al., Nature Physics**: pages 75-79; published online in December 2021, in the January 2022 issue.
- **Giurgica-Tiron et al.**: pages 306-316 of the QCE 2020 proceedings.
- **Trotter 1959 / Suzuki 1990 / Suzuki 1991 / Lloyd 1996 / Lieb-Schultz-Mattis / Pfeuty**: full page ranges added (545-551, 319-323, 400-407, 1073-1078, 407-466, 79-90).
- All other candidates matched the recollection (title, authors, journal, volume, article number, year).

## 9. Not verified / not included

- **Nothing on the candidate list was dropped**: all 25 numbered items resolved to a Crossref and/or arXiv record.
- **Published versions of arXiv-only items** (`qiskit2024`, `iqm2024`, `xu2025`): no journal version was found by a Crossref title search or on the arXiv record. This is absence of evidence only; recheck before submission.
- **Item-20 summaries** are abstract-level only (see the note in section 4).
- **Seen during the search but not added** (records exist on arXiv; relevance not assessed beyond the abstract):
  - R. Trivedi, J. I. Cirac, "Noise robustness of problem-to-simulator mappings for quantum many-body physics", arXiv:2509.17579 (2025): proves local observables under Trotterization remain stable to noise, with precision scaling sublinearly in the noise rate.
  - K. R. Fratus et al., "Describing Trotterized Time Evolutions on Noisy Quantum Computers via Static Effective Lindbladians", Quantum 9, 1854 (2025), arXiv:2210.11371.
  - E. Granet, H. Dreyer, "Dilution of error in digital Hamiltonian simulation", PRX Quantum 6, 010333 (2025), arXiv:2409.04254.
  - The DOIs and journal references for these three come from the arXiv records only and were not cross-checked against Crossref.

- `layden2022` — D. Layden, "First-Order Trotter Error from a Second-Order Perspective", Phys. Rev. Lett. 128, 210501 (2022). https://doi.org/10.1103/PhysRevLett.128.210501 — verified via the Crossref API (title, author, journal, volume, article number) on 2026-11-29. Relevance: explains why first-order formulas can show second-order accuracy, which we observe for Z-basis states and Z-diagonal observables.
