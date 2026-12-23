# Large language models on the Korean Pharmacist Licensing Examination

[Journal article](https://doi.org/10.1186/s12909-026-11130-9) · [Code archive on Zenodo](https://doi.org/10.5281/zenodo.15209032) · [Data on Harvard Dataverse](https://doi.org/10.7910/DVN/YCXPT5) · [Preprint](https://doi.org/10.1101/2025.04.15.25325584)

This repository accompanies a comparison of 27 language models on the 2019–2024 Korean Pharmacist Licensing Examination (KPLE). Each model took six exams in Korean and six in English translation. You can score the saved responses and generate the study figures locally without an API key, model weights or a GPU.

## Reproduce the analysis

From the repository root, run the following commands in a Linux shell with Python 3.13.

```sh
python3.13 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements-analysis.txt
python reproduce.py
```

The runner executes the scoring and plotting notebooks in a temporary directory. It checks both answer keys against the 2,100 item records, compares 228 score tables, the merged results, six filtered tables and the item classifications with the archive, then saves nine PDFs in `build/figures/`. The expected pass counts are **107 of 162** exams in English and **68 of 162** in Korean. To keep previous results, choose a new directory with `python reproduce.py --output build/second-run`.

The pinned packages describe a tested reproduction environment. PDF layout can vary with the rendering environment. These checks measure agreement with the archived analysis. They do not test the validity of the statistical methods.

## Files and model groups

- `0_data/` contains item metadata, answer keys, model selection flags, human reference scores and preparation scripts.
- `1_run/output/` contains 76 response files for 38 model entries in two languages. The historical inference scripts are separate from the reproduction workflow.
- `2_analyze/` contains the file mapping, scoring notebooks and archived tables. In [model_info.csv](0_data/model_info.csv), `Scoring` selects the 27 study models. `Scoring2` selects the 24 models in Figure 3. `High` and `Low` each select 11 models.
- `3_plot/` contains the plotting notebooks and archived figure files.

| Figure | Source | Output PDF |
| --- | --- | --- |
| 1 | `3_plot/plot1.ipynb` | `1-combined.pdf` |
| 2 | `3_plot/plot2.ipynb` | `2-dist_over_time_all.pdf` |
| 3 | `3_plot/plot3.ipynb` | `3-combined.pdf` |
| 4 | `3_plot/plot4.ipynb` | `4-combined.pdf` |
| 5 | `3_plot/plot5.ipynb` | `5-combined_high.pdf` |
| 6 | `3_plot/plot5.ipynb` | `6-subject_difficulty_compare.pdf` |
| S1 | `3_plot/plot2.ipynb` | `2-combined.pdf` |
| S2 | `3_plot/plot5.ipynb` | `5-combined_low.pdf` |
| S3 | `2_analyze/2-contamination-annual.py` | `7-annual_high.pdf` |

Figure 3 reads the archived unedited-item tables. The runner checks them against the tables computed from the responses. In Figure 4c–d, the original notebook assigns edited-item flags by row position after sorting and retains the first value for repeated question numbers within each topic. This aggregation does not preserve unique item identifiers across years. For Figures 5 and S2, the notebook assigns easy, medium and hard to 9–11, 5–8 and 0–4 correct responses out of 11, respectively.

## Access and licensing

The original questions and processed exam texts are excluded for copyright reasons. Consult the [Korea Health Personnel Licensing Examination Institute](https://www.kuksiwon.or.kr/CollectOfQuestions/brd/m_116/list.do) for the source exams. The [MIT license](LICENSE) covers the code. See the data record and journal article for their respective terms.

## Citation

David Hyunyoo Jang and Juyong Lee. [Proprietary and open-source large language models on the Korean Pharmacist Licensing Examination: a comparative benchmarking study](https://doi.org/10.1186/s12909-026-11130-9). *BMC Medical Education* (2026).

```bibtex
@article{Jang2026KPLE,
  author  = {Jang, David Hyunyoo and Lee, Juyong},
  title   = {Proprietary and open-source large language models on the {Korean Pharmacist Licensing Examination}: a comparative benchmarking study},
  journal = {BMC Medical Education},
  year    = {2026},
  doi     = {10.1186/s12909-026-11130-9}
}
```

For reproducible software citations, include the commit or the DOI of the release you used. The [Zenodo concept DOI](https://doi.org/10.5281/zenodo.15209032) groups all archived releases. See the [changelog](CHANGELOG.md) for differences between versions.
