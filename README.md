# Physics-Guided Learning for Temperature-Dependent Semiconductor Conductivity

![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white)
![LaTeX](https://img.shields.io/badge/LaTeX-008080?style=flat-square&logo=latex&logoColor=white)
![Reproducible](https://img.shields.io/badge/results-fully%20reproducible-2ea44f?style=flat-square)

Manuscript, reference implementation and synthetic benchmark for the paper
**"Physics-Guided Learning for Synthetic Temperature-Dependent Semiconductor Conductivity: Effects of Closed-Form Model Mismatch"**
by Mohammed Hamzah Khudhur, Department of Electrical Engineering, University of Wasit, Iraq.

## Overview

The model predicts the electrical conductivity of a semiconductor as a function of temperature from electronic-structure descriptors: band gap, effective masses, density of states at the Fermi level, doping concentration and Debye temperature. A closed-form layer derived from Boltzmann transport theory carries the physics, and a learned component corrects for higher-order effects.

It is compared with a black-box MLP, tree ensembles and a loss-only physics-informed baseline on a synthetic benchmark that is released with the code. The paper reports all seven experiments in order, including the ones that failed. The main lesson is that the closed form has to match the functional family of the data: a reduced closed form was the worst model on every metric, while a richer one with an explicit second conduction channel matched the strongest neural baseline. Section 6 of the paper gives the full comparison.

## Repository layout

```
papers/35-physics-guided-ml-semiconductor-conductivity/
├── *.tex, *.pdf          manuscript (English abstract plus Arabic abstract)
└── code/
    ├── physics.py        ground-truth generator (reduced Boltzmann transport)
    ├── descriptors.py    electronic-structure descriptors for 24 real materials
    ├── dataset.py        benchmark assembly and transport-regime labels
    ├── models.py         PGML model and all baselines
    ├── losses.py         physics-consistency loss
    ├── train.py          trains and evaluates every model for one seed
    ├── run_multi_seed.py 5-seed run with mean ± std
    ├── significance_tests.py, bootstrap_tests.py
    └── results_*.json    stored outputs used in the paper
AI_DISCLOSURE.md          statement on the use of AI tools
```

## Reproducing the results

```bash
cd papers/35-physics-guided-ml-semiconductor-conductivity/code
pip install -r requirements.txt
python train.py --seed 0      # single seed
python run_multi_seed.py      # all 5 seeds, aggregated
python significance_tests.py
python bootstrap_tests.py
```

The manuscript compiles with XeLaTeX; the Arabic abstract needs the Amiri font. Details are in [the paper folder README](papers/35-physics-guided-ml-semiconductor-conductivity/README.md) and [code/README.md](papers/35-physics-guided-ml-semiconductor-conductivity/code/README.md).

## Author

**Mohammed Hamzah Khudhur**, University of Wasit
[ORCID 0000-0002-7839-982X](https://orcid.org/0000-0002-7839-982X) · [mohammedkk.github.io](https://mohammedkk.github.io)
