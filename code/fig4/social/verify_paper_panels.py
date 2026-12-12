"""Verify publication assets, TIFF pixels, source hashes, and pair identities."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from common import CODE_ROOT, ROOT, sha256_file
from paper_panels import (
    CHANNELS, DISPLAY, MATRIX_STAR_PT, OUT, SEED_STAR_PT, STEMS,
    load_data, matrix_arrays,
)


def verify(output: Path = OUT) -> dict:
    output = output.resolve()
    audit = json.loads((output / "export_audit.json").read_text(encoding="utf-8"))
    errors = []
    manifest = pd.read_csv(output / "panel_sha256.csv")
    for row in manifest.itertuples(index=False):
        path = (output / row.relative_path).resolve()
        if not path.is_relative_to(output) or not path.is_file():
            errors.append(f"Missing or unsafe output: {row.relative_path}")
        elif path.stat().st_size != row.size_bytes or sha256_file(path) != row.sha256:
            errors.append(f"Output hash mismatch: {row.relative_path}")
    for row in audit["source_files"]:
        anchor = CODE_ROOT if row.get("root") == "workflow_code" else ROOT
        path = (anchor / row["relative_path"]).resolve()
        if not path.is_relative_to(anchor) or not path.is_file() or sha256_file(path) != row["sha256"]:
            errors.append(f"Source changed since export: {row['relative_path']}")

    checked_tiffs = 0
    for stem in STEMS:
        variants = (stem, f"{stem}_no_text") if audit.get("with_variants", True) else (stem,)
        for variant in variants:
            for suffix in audit["formats"]:
                if not (output / f"{variant}.{suffix}").is_file():
                    errors.append(f"Missing required asset: {variant}.{suffix}")
            if "tif" not in audit["formats"]:
                continue
            with Image.open(output / f"{variant}.tif") as image:
                dpi = image.info.get("dpi", ())
                if image.mode != "RGB" or image.n_frames != 1 or not np.allclose(dpi, (600, 600)):
                    errors.append(f"Invalid TIFF mode/page count/DPI: {variant}")
                if "png" in audit["formats"]:
                    with Image.open(output / f"{variant}.png") as png:
                        if not np.array_equal(np.asarray(image), np.asarray(png.convert("RGB"))):
                            errors.append(f"TIFF pixels differ from 600 dpi PNG: {variant}")
                image.load()
                checked_tiffs += 1

    data = load_data()
    matrix, lookup, limit = matrix_arrays(data["social_stats"])
    for row in data["social_stats"].loc[data["social_stats"]["band"].eq("high_gamma")].itertuples(index=False):
        i, j = CHANNELS.index(row.source), CHANNELS.index(row.target)
        if matrix[i, j] != row.mean_difference_contact_minus_nonsocial:
            errors.append(f"Matrix channel mapping changed: {row.source}/{row.target}")
        feature = f"coh_high_gamma_{'__'.join(sorted((row.source, row.target), key=CHANNELS.index))}"
        wide = data["subject_values"].loc[data["subject_values"]["feature"].eq(feature)].pivot(
            index="subject", columns="label", values="value"
        ).dropna(subset=["contact", "nonsocial"])
        if len(wide) != 5 or not np.isclose(
            (wide["contact"] - wide["nonsocial"]).mean(), matrix[i, j], atol=1e-10, rtol=0.0
        ):
            errors.append(f"Seed values disagree with matrix: {feature}")
    if not np.allclose(matrix, matrix.T, equal_nan=True):
        errors.append("Matrix is not symmetric")
    if audit["channel_order"] != [DISPLAY[channel] for channel in CHANNELS]:
        errors.append("Display channel order changed")
    if audit["matrix_star_pt"] != MATRIX_STAR_PT or audit["seed_star_pt"] != SEED_STAR_PT:
        errors.append("Approved star sizes changed")
    if len(lookup) != 15 or not np.isclose(limit, audit["symmetric_color_limits"][1]):
        errors.append("Pair count or color limit changed")
    if "tif" in audit["formats"]:
        with Image.open(output / "Fig4_e_social_recording_photo.tif") as tiff:
            if tiff.mode != "RGB" or tiff.n_frames != 1 or not np.allclose(tiff.info.get("dpi", ()), (600, 600)):
                errors.append("Photo TIFF has invalid mode/page count/DPI")
            with Image.open(output / "Fig4_e_social_recording_photo.png") as png:
                if not np.array_equal(np.asarray(tiff), np.asarray(png.convert("RGB"))):
                    errors.append("Photo pixels changed during TIFF export")
    report = {"passed": not errors, "checked_outputs": len(manifest),
              "checked_plot_tiffs": checked_tiffs, "verified_unique_pairs": len(lookup),
              "paired_mice": 5, "errors": errors}
    (output / "verification.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    if errors:
        raise RuntimeError("Paper-panel verification failed:\n" + "\n".join(errors))
    print(f"PASS: {len(manifest)} assets; {checked_tiffs} TIFFs; all 15 matrix/seed pairs agree.")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    verify(args.output)


if __name__ == "__main__":
    main()
