# Contributing

Thank you for helping keep this handbook accurate and useful.

## Priorities (highest first)

1. **Corrections.** A wrong fact, outdated limit or license, broken link, or failing script. Open an issue with the *primary source* that shows the correct information.
2. **Updates.** New model versions, benchmark results, API changes.
3. **New content.** Examples, chapters, translations.

## The sourcing rule

Every factual claim must link to a **primary source**:

| Accepted | Not accepted as the only source |
|---|---|
| Peer-reviewed papers (DOI / proceedings / OpenReview) | Blog posts, social media, newsletters |
| arXiv preprints and technical reports (label them *Preprint* and say "reports" / "claims") | Secondary summaries of a paper |
| Official repositories, READMEs, docs, model cards | Vendor marketing without a technical report |

- Quote numbers the way the source states them (e.g. "up to 50,000 rows"), and say which version they apply to.
- Label self-reported results as self-reported.
- Add new references to `REFERENCES.md` with the verified title and authors.

## Code

- Scripts use the `# %%` cell format and must run on a laptop CPU in under ~5 minutes, unless marked [GPU].
- Use built-in scikit-learn datasets or OpenML so nothing needs manual download.
- Use `common.utils.get_tfm_classifier()` so scripts work with TabICL or TabPFN.
- If you add a measured result to a README, state the hardware and say it is a single illustrative run.

## Style for low cognitive load

- Each section starts with a one-sentence mental model.
- Tables over paragraphs when comparing things.
- One idea per section. Keep the **TL;DR → concepts → code → pitfalls → interview check** structure.
