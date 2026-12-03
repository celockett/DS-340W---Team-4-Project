
from pathlib import Path
import pandas as pd

# Project paths
ROOT = Path(__file__).resolve().parents[1]

PHOTO_PREDICTIONS = ROOT / "results" / "accessai_model_predictions.csv"
SEGMENTS_FILE = ROOT / "data" / "segments.csv"
OUTPUT_FILE = ROOT / "results" / "accessai_segment_predictions.csv"


def main():
    # Load source files
    photos = pd.read_csv(PHOTO_PREDICTIONS)
    segments = pd.read_csv(SEGMENTS_FILE)

    # Identify photo-level prediction columns
    score_cols = [
        col for col in photos.columns
        if col.startswith("score_")
    ]

    if not score_cols:
        raise ValueError("No score_ columns found in photo predictions.")

    # Validate photo IDs
    if photos["photo_id"].duplicated().any():
        duplicates = photos.loc[
            photos["photo_id"].duplicated(), "photo_id"
        ].tolist()
        raise ValueError(f"Duplicate photo IDs: {duplicates}")

    photo_lookup = photos.set_index("photo_id")

    # Aggregate photo predictions into segment predictions
    rows = []

    for _, segment in segments.iterrows():
        segment_id = segment["segment_id"]

        photo_ids = [
            photo.strip()
            for photo in str(segment["photos"]).split(",")
            if photo.strip()
        ]

        if not photo_ids:
            raise ValueError(f"{segment_id} has no assigned photos.")

        missing = sorted(set(photo_ids) - set(photo_lookup.index))

        if missing:
            raise ValueError(
                f"{segment_id} references missing photos: {missing}"
            )

        # Average each condition score across assigned photos
        photo_group = photo_lookup.loc[photo_ids]

        row = {
            "segment_id": segment_id,
            "num_photos": len(photo_ids)
        }

        row.update(photo_group[score_cols].mean().to_dict())
        rows.append(row)

    # Create segment-level prediction dataframe
    segment_predictions = pd.DataFrame(rows)

    # Validate segment coverage
    network_ids = set(segments["segment_id"])
    prediction_ids = set(segment_predictions["segment_id"])

    if network_ids != prediction_ids:
        raise ValueError("Segment predictions do not match network segments.")

    if segment_predictions["segment_id"].duplicated().any():
        raise ValueError("Duplicate segment IDs found.")

    # Save output
    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    segment_predictions.to_csv(OUTPUT_FILE, index=False)

    print("Segment predictions generated successfully.")
    print(f"Photos available: {len(photos)}")
    print(f"Network segments: {len(segments)}")
    print(f"Prediction columns: {len(score_cols)}")
    print(f"Output rows: {len(segment_predictions)}")
    print(f"Output file: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
