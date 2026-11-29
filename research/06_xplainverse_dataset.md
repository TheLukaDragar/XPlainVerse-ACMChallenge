# XPlainVerse — dataset & challenge references

There is **no standalone XPlainVerse arXiv/ACM paper** in public release as of June 2026. Official sources:

| Resource | Path / URL |
|---|---|
| Challenge website | https://explainable-deepfake-detection.github.io/ |
| Dataset (HF) | https://huggingface.co/datasets/Abhijeet8901/XPlainVerse |
| Eval repo | https://github.com/Abhijeet8901/XPlainVerse-ACMChallenge |
| CodaBench | https://www.codabench.org/competitions/16461/ |
| Grand Challenge proposal (OpenReview PDF) | `papers/deepfake_explainability_challenge_2026_openreview.pdf` |
| Foundation dataset paper (MultiFakeVerse) | `papers/multifakeverse_arxiv_2506.00868.pdf` |

## What XPlainVerse is

Large-scale **image** benchmark for explainable deepfake detection (ACM Multimedia 2026 Grand Challenge). Built **on top of MultiFakeVerse** with added paired explanation annotations.

### Scale

| Split | Images | Real | Fake |
|---|---:|---:|---:|
| Train | 450,000 | 130,000 | 320,000 |
| Val | 110,000 | 50,000 | 60,000 |
| Test | 200,000 | — | — |

### Tasks

1. **Detection** — predict `real` or `fake`
2. **Explanation** — generate:
   - `complex_explanation`: detailed, evidence-grounded
   - `simple_explanation`: short, accessible (fake samples; real uses complex text for scoring)

### Explanation metrics (val)

- Complex: 0.3·BERT + 0.4·EntityF1 + 0.3·FactsF1
- Simple: 0.7·BERT + 0.3·SLE (simplicity)
- Challenge explanation score: average of complex BERT and simple overall on 10k subset

## Official challenge proposal (OpenReview)

**Title:** Deepfake Explainability Challenge 2026  
**Organizers:** Dhall (Monash), Ghosh (UQ), Khan (MBZUAI), Tariq (AUS)  
**PDF:** `papers/deepfake_explainability_challenge_2026_openreview.pdf`

Key points from the proposal:

- Core gap: **detection alone is not enough** — need interpretable, evidence-driven understanding of *why* an image is manipulated.
- Built on **MultiFakeVerse [1]** (845,286 VLM-guided person-centric manipulations).
- **2026 release (XPlainVerse):** challenge website adds paired complex/simple explanation annotations on top of this lineage (560k train+val for development).
- **Two sub-tasks:** (a) image-level real/fake detection, (b) grounded explainability.
- Manipulations target actions, object interactions, roles, scene semantics — not just face swaps.

**Reference [1]:** Gupta et al., MultiFakeVerse, ACM MM 2025 — `papers/multifakeverse_arxiv_2506.00868.pdf`
