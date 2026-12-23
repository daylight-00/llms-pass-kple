"""Re-score the archived responses and render the KPLE figures in a scratch tree."""

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd


ROOT = Path(__file__).resolve().parent
S3 = "2-contamination-annual.py"
PLOTS = (
    "1-combined", "2-dist_over_time_all", "2-combined", "3-combined",
    "4-combined", "5-combined_high", "5-combined_low", "6-subject_difficulty_compare",
)


def run(path):
    # Only the named analysis notebooks run, each in a new interpreter.
    print(f"Running {path.name}", flush=True)
    if path.suffix == ".ipynb":
        cells = json.loads(path.read_text(encoding="utf-8"))["cells"]
        code = "\n\n".join("".join(c["source"]) for c in cells if c["cell_type"] == "code")
        path = path.with_suffix(".py")
        path.write_text(code, encoding="utf-8")
    subprocess.run([sys.executable, path.name], cwd=path.parent,
                   env={**os.environ, "MPLBACKEND": "Agg"}, check=True)


def check_keys():
    items = pd.read_json(ROOT / "0_data/exam_origin.json")
    counts = items.groupby("year").size().to_dict()
    if counts != {year: 350 for year in range(2019, 2025)} or items.answer.isna().any():
        raise ValueError("Expected 350 answer keys per year for 2019–2024")
    for filename, groups in (("answer.csv", items.subject_id.str[0]),
                             ("answer_detailed.csv", items.subject_id)):
        labels = items.year.astype(str) + "_" + groups
        positions = items.groupby(labels).cumcount() + 1
        expected = items.pivot_table(index=positions, columns=labels, values="answer")
        actual = pd.read_csv(ROOT / "0_data" / filename, index_col=0)
        pd.testing.assert_frame_equal(expected, actual, check_names=False,
                                      check_dtype=False, check_exact=True, obj=filename)
    print("Verified 2,100 answers at both subject and topic level.", flush=True)


def compare_csv(expected, actual, *, indexed=True):
    def load(path):
        if not indexed:
            return pd.read_csv(path)
        return pd.read_csv(path, index_col=0).sort_index().sort_index(axis=1)

    pd.testing.assert_frame_equal(load(expected), load(actual), check_exact=False,
                                  rtol=1e-10, atol=1e-10, obj=expected.name)


def reproduce(work, output):
    check_keys()
    analysis = work / "2_analyze"
    plots = work / "3_plot"
    analysis.mkdir()
    plots.mkdir()
    shutil.copytree(ROOT / "1_run/output", work / "1_run/output")
    (work / "0_data").mkdir()
    for name in ("answer.csv", "answer_detailed.csv", "model_info.csv",
                 "reference.csv", "exam_origin.json"):
        shutil.copy2(ROOT / "0_data" / name, work / "0_data" / name)
    for name in ("path_list.csv", "1-analyze-subject.ipynb", "1-analyze-topic.ipynb", S3):
        shutil.copy2(ROOT / "2_analyze" / name, analysis / name)
    # Use the archived model-to-file mapping, including its parsing delimiters.
    run(analysis / "1-analyze-subject.ipynb")
    run(analysis / "1-analyze-topic.ipynb")
    for pattern, count in ((".subjects/*/analysis_60.csv", 76),
                           (".subjects/*/analysis_40.csv", 76),
                           (".detailed/score/*.csv", 76), (".out/mean_merged.csv", 1)):
        files = sorted((ROOT / "2_analyze").glob(pattern))
        if len(files) != count or len(list(analysis.glob(pattern))) != count:
            raise ValueError(f"Expected {count} files for {pattern}")
        for f in files:
            compare_csv(f, work / f.relative_to(ROOT))
        print(f"Verified {count} files for {pattern}", flush=True)

    models = pd.read_csv(ROOT / "0_data/model_info.csv", index_col=0)
    scores = pd.read_csv(analysis / ".out/mean_merged.csv", index_col=0)
    study = scores.loc[models.index[models.Scoring]]
    passed = study[["eng-pass", "kor-pass"]].sum().tolist()
    if len(study) != 27 or passed != [107, 68]:
        raise ValueError(f"Unexpected study cohort or pass totals: {len(study)}, {passed}")
    print("Verified 107/162 English and 68/162 Korean passes.", flush=True)

    # Figure 3 reads the archived unedited-item tables.
    shutil.copytree(ROOT / "2_analyze/.filtered", analysis / ".filtered")
    run(analysis / S3)
    for i in range(1, 6):
        name = f"plot{i}.ipynb"
        run(Path(shutil.copy2(ROOT / "3_plot" / name, plots / name)))
    # plot3 writes new tables under 3_plot but reads those under 2_analyze.
    for subset in ("non", "cen", "tot"):
        for lang in ("eng", "kor"):
            table = Path(".filtered") / subset / f"{lang}.csv"
            compare_csv(analysis / table, plots / table)
    print("Verified all six filtered score tables.", flush=True)
    items = Path("3_plot/.plot/exam_origin_with_difficulty.csv")
    compare_csv(ROOT / items, work / items, indexed=False)
    output.mkdir(parents=True, exist_ok=False)
    for stem in PLOTS:
        shutil.copy2(plots / ".plot" / f"{stem}.pdf", output)
    shutil.copy2(analysis / ".contamination/annual_high.pdf", output / "7-annual_high.pdf")
    print(f"Verified item counts and classifications. Wrote nine PDFs to {output}.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "build/figures",
                        help="New directory for the nine generated PDFs")
    out = parser.parse_args().output.resolve()
    if out.exists():
        parser.error(f"{out} exists. Choose a fresh --output directory.")
    with TemporaryDirectory(prefix="kple-") as tmp:
        reproduce(Path(tmp), out)
