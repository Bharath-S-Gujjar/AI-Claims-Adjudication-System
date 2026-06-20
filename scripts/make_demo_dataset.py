#!/usr/bin/env python3
"""
Generates demo_dataset/ -- a tiny synthetic dataset with the EXACT schema of
the real challenge files, plus solid-color placeholder images, so the whole
pipeline (CSV I/O, image loading, caching, concurrency, eval scoring) can be
exercised end-to-end with zero network calls (LLM_PROVIDER=mock).

This is NOT a substitute for running against the real dataset/ -- it exists
purely to catch plumbing bugs before spending real API calls.
"""
import csv
from pathlib import Path
from PIL import Image, ImageDraw

OUT = Path(__file__).resolve().parent.parent / "demo_dataset"


def make_image(path: Path, color, label):
    path.parent.mkdir(parents=True, exist_ok=True)
    im = Image.new("RGB", (320, 240), color)
    d = ImageDraw.Draw(im)
    d.text((10, 10), label, fill=(255, 255, 255))
    im.save(path)


def main():
    claims = [
        {
            "user_id": "demo_user_1",
            "image_paths": "images/demo/case_001/img_1.jpg",
            "user_claim": "Customer: The rear bumper has a dent. | Agent: Anything else? | Customer: No, just the bumper.",
            "claim_object": "car",
        },
        {
            "user_id": "demo_user_2",
            "image_paths": "images/demo/case_002/img_1.jpg;images/demo/case_002/img_2.jpg",
            "user_claim": "Customer: My laptop screen has a crack after shipping. | Agent: Just the screen? | Customer: Yes.",
            "claim_object": "laptop",
        },
        {
            "user_id": "demo_user_3",
            "image_paths": "images/demo/case_003/img_1.jpg",
            "user_claim": "Customer: The package box arrived crushed on one corner.",
            "claim_object": "package",
        },
        {
            "user_id": "demo_user_4",
            "image_paths": "images/demo/case_004/img_missing.jpg",
            "user_claim": "Customer: My laptop hinge is broken.",
            "claim_object": "laptop",
        },
    ]

    img_dir = OUT / "images" / "demo"
    make_image(img_dir / "case_001" / "img_1.jpg", (120, 120, 130), "case_001 img_1")
    make_image(img_dir / "case_002" / "img_1.jpg", (90, 90, 200), "case_002 img_1")
    make_image(img_dir / "case_002" / "img_2.jpg", (90, 90, 200), "case_002 img_2")
    make_image(img_dir / "case_003" / "img_1.jpg", (180, 140, 90), "case_003 img_1")
    # case_004's image is intentionally NOT created -> tests the missing-file path

    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "claims.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["user_id", "image_paths", "user_claim", "claim_object"])
        w.writeheader()
        w.writerows(claims)

    with open(OUT / "user_history.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=[
            "user_id", "past_claim_count", "accept_claim", "manual_review_claim",
            "rejected_claim", "last_90_days_claim_count", "history_flags", "history_summary",
        ])
        w.writeheader()
        w.writerow({"user_id": "demo_user_1", "past_claim_count": 2, "accept_claim": 2,
                    "manual_review_claim": 0, "rejected_claim": 0,
                    "last_90_days_claim_count": 1, "history_flags": "", "history_summary": "Clean history."})
        w.writerow({"user_id": "demo_user_2", "past_claim_count": 5, "accept_claim": 2,
                    "manual_review_claim": 0, "rejected_claim": 2,
                    "last_90_days_claim_count": 3, "history_flags": "frequent_filer",
                    "history_summary": "Elevated rejection rate."})

    with open(OUT / "evidence_requirements.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["requirement_id", "claim_object", "applies_to", "minimum_image_evidence"])
        w.writeheader()
        w.writerow({"requirement_id": "REQ_CAR_DENT", "claim_object": "car", "applies_to": "dent",
                    "minimum_image_evidence": "At least one clear photo showing the damaged panel."})
        w.writerow({"requirement_id": "REQ_LAPTOP_SCREEN", "claim_object": "laptop", "applies_to": "crack",
                    "minimum_image_evidence": "At least one photo of the screen powered on or off showing the crack."})
        w.writerow({"requirement_id": "REQ_PKG_CORNER", "claim_object": "package", "applies_to": "crushed_packaging",
                    "minimum_image_evidence": "At least one photo of the affected box corner/side."})

    print(f"Demo dataset written to {OUT}")


if __name__ == "__main__":
    main()
