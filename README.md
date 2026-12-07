# Identifying a contact-law exponent from the last two impacts of a cascade

**Haibo Lu** · Shanghai Institute of Technology · [ORCID 0009-0000-2717-5968](https://orcid.org/0009-0000-2717-5968)  
**Preprint, 7 December 2026** · [Read the paper (PDF)](manuscript/painleve-contact-law-identification.pdf)

This paper studies inverse identification in compliant mechanical contact near a planar **Painlevé dynamic jam**. At a prescribed stop, the observable data are the touchdown positions and detector-crossing durations of the **last two completed impacts**.

## Main results

- **Known detector depth.** With exact readings and unknown compliance bounded by a ceiling `E`, the worst-case exponent error falls as a positive power of `E`. The theorem includes zero depth and barely detected positive-depth events.
- **Mechanical realization.** Near planar dynamic jam, tangential slip arrest drives a three-quarter-power return in touchdown position; the paper verifies the return and timing assumptions needed for identification.
- **Hidden detector depth.** Two finite mechanical runs can have different exponents but exactly the same observed records. With the later touchdown index supplied, the sharp error scale is inverse logarithmic in `1/E` on the specified product families when the spread in equation (4.1) is positive. Without the index, the same examples give the lower bound.

The proofs establish the exact indistinguishability statement; the numerical examples illustrate it with finite-precision trajectories. This is an inverse-observation result for the recording protocol and model families specified in the manuscript, not a general contact-law identification guarantee.

## Reproduce the calculations

The `reproduction/` directory contains the LaTeX source, figure definitions, and numerical checks. Use Python 3, pdfLaTeX (with AMS math and TikZ packages), GNU Make and an isolated Python environment:

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r reproduction/requirements.txt
make -C reproduction check
```

This builds the manuscript, verifies internal PDF links, checks the mechanical coefficients and clock relations, and replays the known-depth and hidden-depth examples. `make -C reproduction refit` reruns the numerical matching fit. Small floating-point differences can occur across platforms.

## Citation and discovery

Haibo Lu (2026), *Identifying a contact-law exponent from the last two impacts of a cascade*, preprint. Archived as [Zenodo v1.0.1, DOI 10.5281/zenodo.24928235](https://doi.org/10.5281/zenodo.24928235). [All versions](https://doi.org/10.5281/zenodo.24915584). The [original v1.0.0](https://doi.org/10.5281/zenodo.24915586) remains citable. See [CITATION.cff](CITATION.cff).

**Keywords:** Painlevé paradox; dynamic jam; compliant contact; contact-law identification; impact cascade; parameter identification; inverse problems; nonsmooth mechanics; dynamical systems.  
**MSC:** 34A55, 34E15, 70F40, 37N15.

The author and AI-assistance statement are in the paper. Copyright is retained by the author. The manuscript and reproduction archive deposited on Zenodo are available under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
