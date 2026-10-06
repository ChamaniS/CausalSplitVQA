import json
from pathlib import Path
from typing import Optional

import numpy as np
import torch

from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms


# ============================================================
# ANSWER NORMALIZATION
# ============================================================

YES = {
    "yes",
    "true",
    "present"
}

NO = {
    "no",
    "false",
    "absent"
}


def normalize_binary_answer(answer: str) -> Optional[int]:

    answer = str(answer).strip().lower()

    if answer in YES:
        return 1

    if answer in NO:
        return 0

    return None


# ============================================================
# TEXT NORMALIZATION
# ============================================================

def normalize_text(text):

    text = str(text).lower().strip()

    # basic plural normalization
    text = text.replace("kidneys", "kidney")
    text = text.replace("lungs", "lung")

    return text


# ============================================================
# LOAD DETECTION.JSON
# ============================================================

def load_detection_file(image_path):

    """
    SLAKE structure:

        xmlab0/
            source.jpg
            detection.json
            mask.png
            question.json
    """

    detection_path = (
        image_path.parent /
        "detection.json"
    )

    if not detection_path.exists():

        return []

    try:

        with open(
            detection_path,
            "r",
            encoding="utf-8"
        ) as f:

            detections = json.load(f)

        return detections

    except Exception:

        return []


# ============================================================
# FIND QUESTION-RELEVANT BOXES
# ============================================================

def find_question_boxes(
    question,
    detections
):

    """
    Example:

    question:
        "Does the picture contain kidney?"

    detections:
        Liver
        Left Kidney
        Right Kidney
        Spleen

    output:
        Left Kidney bbox
        Right Kidney bbox
    """

    question = normalize_text(
        question
    )

    matched_boxes = []

    matched_labels = []


    # --------------------------------------------------------
    # Convert detection JSON into label -> box
    # --------------------------------------------------------

    detection_items = []

    for item in detections:

        if not isinstance(
            item,
            dict
        ):
            continue

        for label, box in item.items():

            detection_items.append(
                (
                    normalize_text(label),
                    label,
                    box
                )
            )


    # --------------------------------------------------------
    # Special handling for paired organs
    # --------------------------------------------------------

    if "kidney" in question:

        for (
            normalized_label,
            original_label,
            box
        ) in detection_items:

            if "kidney" in normalized_label:

                matched_boxes.append(box)

                matched_labels.append(
                    original_label
                )

        return (
            matched_boxes,
            matched_labels
        )


    # --------------------------------------------------------
    # Lung
    # --------------------------------------------------------

    if "lung" in question:

        for (
            normalized_label,
            original_label,
            box
        ) in detection_items:

            if "lung" in normalized_label:

                # If question specifies left/right,
                # try to preserve laterality

                if "left" in question:

                    if "left" not in normalized_label:
                        continue

                if "right" in question:

                    if "right" not in normalized_label:
                        continue

                matched_boxes.append(
                    box
                )

                matched_labels.append(
                    original_label
                )

        if len(matched_boxes) > 0:

            return (
                matched_boxes,
                matched_labels
            )


    # --------------------------------------------------------
    # General anatomical matching
    #
    # e.g.
    #
    # liver
    # spleen
    # heart
    # bladder
    # etc.
    # --------------------------------------------------------

    for (
        normalized_label,
        original_label,
        box
    ) in detection_items:

        # Example:
        #
        # label = "liver"
        #
        # question =
        # "does the picture contain liver?"
        #

        if normalized_label in question:

            matched_boxes.append(
                box
            )

            matched_labels.append(
                original_label
            )


    return (
        matched_boxes,
        matched_labels
    )


# ============================================================
# CREATE QUESTION-SPECIFIC MASK
# ============================================================

def create_question_mask(
    question,
    detections,
    original_width,
    original_height,
    output_size=224
):

    """
    detection box format:

        [x, y, width, height]

    Convert the matched boxes to a binary mask.
    """

    (
        boxes,
        labels
    ) = find_question_boxes(

        question,

        detections
    )


    # --------------------------------------------------------
    # No matching anatomical evidence
    # --------------------------------------------------------

    if len(boxes) == 0:

        return None, []


    # --------------------------------------------------------
    # Original-resolution mask
    # --------------------------------------------------------

    mask = np.zeros(

        (
            original_height,
            original_width
        ),

        dtype=np.float32
    )


    # --------------------------------------------------------
    # Fill matched bounding boxes
    # --------------------------------------------------------

    for box in boxes:

        if len(box) != 4:
            continue

        x, y, w, h = box


        x1 = int(round(x))

        y1 = int(round(y))

        x2 = int(round(x + w))

        y2 = int(round(y + h))


        # clip to image

        x1 = max(
            0,
            min(
                x1,
                original_width - 1
            )
        )

        y1 = max(
            0,
            min(
                y1,
                original_height - 1
            )
        )


        x2 = max(
            x1 + 1,
            min(
                x2,
                original_width
            )
        )

        y2 = max(
            y1 + 1,
            min(
                y2,
                original_height
            )
        )


        mask[
            y1:y2,
            x1:x2
        ] = 1.0


    # --------------------------------------------------------
    # Resize to model image size
    # --------------------------------------------------------

    mask_image = Image.fromarray(

        (
            mask * 255
        ).astype(
            np.uint8
        )
    )


    mask_image = mask_image.resize(

        (
            output_size,
            output_size
        ),

        Image.NEAREST
    )


    mask = (

        np.array(
            mask_image
        ) > 0

    ).astype(
        np.float32
    )


    mask = torch.tensor(

        mask,

        dtype=torch.float32
    ).unsqueeze(0)


    return (
        mask,
        labels
    )


# ============================================================
# SLAKE DATASET
# ============================================================

class SlakeDataset(Dataset):

    def __init__(
        self,
        slake_root: str,
        split: str = "train",
        annotation_file: Optional[str] = None,
        image_size: int = 224,
        english_only: bool = True,
        closed_only: bool = True,
        grounding_only: bool = False
    ):

        self.root = Path(
            slake_root
        )

        self.image_size = (
            image_size
        )


        # ----------------------------------------------------
        # Select annotation JSON
        # ----------------------------------------------------

        split_map = {

            "train":
            "train.json",

            "val":
            "validate.json",

            "validate":
            "validate.json",

            "test":
            "test.json"
        }


        path = (

            Path(annotation_file)

            if annotation_file

            else self.root /
                 split_map[split]
        )


        with open(
            path,
            "r",
            encoding="utf-8"
        ) as f:

            rows = json.load(f)


        # ----------------------------------------------------
        # English only
        # ----------------------------------------------------

        if english_only:

            rows = [

                x

                for x in rows

                if x.get(
                    "q_lang",
                    "en"
                ) == "en"
            ]


        # ----------------------------------------------------
        # Closed questions only
        # ----------------------------------------------------

        if closed_only:

            kept = []

            for x in rows:

                label = (
                    normalize_binary_answer(
                        x.get(
                            "answer",
                            ""
                        )
                    )
                )

                if label is not None:

                    item = dict(x)

                    item[
                        "_binary_label"
                    ] = label

                    kept.append(
                        item
                    )

            rows = kept


        # ----------------------------------------------------
        # Grounding-only filtering
        #
        # Keep only questions for which detection.json
        # provides question-relevant anatomical evidence.
        # ----------------------------------------------------

        if grounding_only:

            groundable_rows = []


            for row in rows:

                image_path = (

                    self.root
                    /
                    "imgs"
                    /
                    row["img_name"]
                )


                if not image_path.exists():
                    continue


                detections = (
                    load_detection_file(
                        image_path
                    )
                )


                (
                    boxes,
                    labels
                ) = find_question_boxes(

                    row["question"],

                    detections
                )


                if len(boxes) > 0:

                    item = dict(
                        row
                    )

                    item[
                        "_ground_labels"
                    ] = labels

                    groundable_rows.append(
                        item
                    )


            rows = (
                groundable_rows
            )


        self.rows = rows


        # ----------------------------------------------------
        # Image transformation
        # ----------------------------------------------------

        self.transform = (
            transforms.Compose(
                [

                    transforms.Resize(
                        (
                            image_size,
                            image_size
                        )
                    ),

                    transforms.ToTensor(),

                    transforms.Normalize(

                        mean=(
                            0.485,
                            0.456,
                            0.406
                        ),

                        std=(
                            0.229,
                            0.224,
                            0.225
                        )
                    )
                ]
            )
        )


    # ========================================================
    # LENGTH
    # ========================================================

    def __len__(self):

        return len(
            self.rows
        )


    # ========================================================
    # GET ITEM
    # ========================================================

    def __getitem__(
        self,
        idx
    ):

        x = self.rows[
            idx
        ]


        # ----------------------------------------------------
        # Image path
        # ----------------------------------------------------

        image_path = (

            self.root
            /
            "imgs"
            /
            x[
                "img_name"
            ]
        )


        # ----------------------------------------------------
        # Read original image
        # ----------------------------------------------------

        original_image = (
            Image.open(
                image_path
            )
            .convert(
                "RGB"
            )
        )


        original_width, original_height = (
            original_image.size
        )


        # ----------------------------------------------------
        # Load detections
        # ----------------------------------------------------

        detections = (
            load_detection_file(
                image_path
            )
        )


        # ----------------------------------------------------
        # Create question-specific mask
        # ----------------------------------------------------

        (
            question_mask,
            grounding_labels
        ) = create_question_mask(

            question=x[
                "question"
            ],

            detections=
            detections,

            original_width=
            original_width,

            original_height=
            original_height,

            output_size=
            self.image_size
        )


        # ----------------------------------------------------
        # If not groundable:
        # return zero mask.
        #
        # Grounding training uses grounding_only=True,
        # so these should normally not occur there.
        # ----------------------------------------------------

        if question_mask is None:

            question_mask = (
                torch.zeros(

                    (
                        1,
                        self.image_size,
                        self.image_size
                    ),

                    dtype=torch.float32
                )
            )


        # ----------------------------------------------------
        # Transform image
        # ----------------------------------------------------

        image = self.transform(
            original_image
        )


        # ----------------------------------------------------
        # Label
        # ----------------------------------------------------

        label = x.get(
            "_binary_label"
        )


        if label is None:

            label = (
                normalize_binary_answer(
                    x.get(
                        "answer",
                        ""
                    )
                )
            )


        if label is None:

            label = -1


        # ----------------------------------------------------
        # Return
        # ----------------------------------------------------

        return {

            "image":
            image,

            "question":
            x[
                "question"
            ],

            "answer":
            x.get(
                "answer",
                ""
            ),

            "label":
            torch.tensor(
                label,
                dtype=torch.long
            ),

            "mask":
            question_mask,

            "grounding_labels":
            grounding_labels,

            "qid":
            x.get(
                "qid",
                idx
            ),

            "img_id":
            x.get(
                "img_id"
            ),

            "img_name":
            x.get(
                "img_name"
            ),

            "modality":
            x.get(
                "modality",
                "unknown"
            ),

            "location":
            x.get(
                "location",
                "unknown"
            ),

            "content_type":
            x.get(
                "content_type",
                "unknown"
            )
        }