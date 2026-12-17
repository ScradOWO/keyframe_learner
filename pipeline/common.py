"""Shared constants and paths for the perception pipeline.

Authors: Atharva Keskar, Romit Basak, Darshan Kedari
Date: 2026-11-24
CS 7170 Advanced Perception

We use the M-OWODB class order and task boundaries from ORE (Joseph et al., CVPR 2021).
The benchmark definitions are in eval/ore_ref/pascal_voc.py.
"""

import os

# ---------------------------------------------------------------------------------------------------------------------
# Keep the data root local unless the caller supplies an existing cache.
# ---------------------------------------------------------------------------------------------------------------------
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
KF_ROOT = os.environ.get("KF_ROOT", os.path.join(REPO, "datasets", "ore_explorer"))
RAW = os.path.join(KF_ROOT, "data", "raw")  # extracted datasets
INDEX = os.path.join(KF_ROOT, "data", "index")  # images.jsonl, queues, VOC-style eval annotations
CACHE = os.path.join(KF_ROOT, "cache")  # per-queue shard caches (docs/cache_format.md)
WEIGHTS = os.path.join(KF_ROOT, "weights")
SPLITS = os.path.join(REPO, "eval", "splits", "ore_m_owodb")

# ---------------------------------------------------------------------------------------------------------------------
# Models and feature recipe. DINOv2 only ever receives standard sRGB crops.
# ---------------------------------------------------------------------------------------------------------------------
SAM_MODEL = "facebook/sam-vit-base"
DINO_MODEL = "facebook/dinov2-base"
# Pin the Hugging Face weights so the demo and feature extraction use the same models.
REVISIONS = {
    SAM_MODEL: "70c1a07f894ebb5b307fd9eaaee97b9dfc16068f",
    DINO_MODEL: "f9e44c814b77203eaa57a6bdbbd535f21ede1415",
}
FEAT_DIM = 768
CROP_SIDE = 224
CROP_CONTEXT = 0.1
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
# SAM mask settings selected on calibration images.
SAM_POINTS_PER_SIDE = 32
SAM_PRED_IOU_THRESH = 0.7
SAM_STABILITY_THRESH = 0.8
# Drop boxes below the minimum area or with either side shorter than the minimum length.
MIN_BOX_AREA = 32 * 32
MIN_BOX_SIDE = 8

# ---------------------------------------------------------------------------------------------------------------------
# M-OWODB classes, in ORE's index order. Index 80 is "unknown".
# ---------------------------------------------------------------------------------------------------------------------
VOC_CLASSES = [
    "aeroplane",
    "bicycle",
    "bird",
    "boat",
    "bottle",
    "bus",
    "car",
    "cat",
    "chair",
    "cow",
    "diningtable",
    "dog",
    "horse",
    "motorbike",
    "person",
    "pottedplant",
    "sheep",
    "sofa",
    "train",
    "tvmonitor",
]
T2_CLASSES = [
    "truck",
    "traffic light",
    "fire hydrant",
    "stop sign",
    "parking meter",
    "bench",
    "elephant",
    "bear",
    "zebra",
    "giraffe",
    "backpack",
    "umbrella",
    "handbag",
    "tie",
    "suitcase",
    "microwave",
    "oven",
    "toaster",
    "sink",
    "refrigerator",
]
T3_CLASSES = [
    "frisbee",
    "skis",
    "snowboard",
    "sports ball",
    "kite",
    "baseball bat",
    "baseball glove",
    "skateboard",
    "surfboard",
    "tennis racket",
    "banana",
    "apple",
    "sandwich",
    "orange",
    "broccoli",
    "carrot",
    "hot dog",
    "pizza",
    "donut",
    "cake",
]
T4_CLASSES = [
    "bed",
    "toilet",
    "laptop",
    "mouse",
    "remote",
    "keyboard",
    "cell phone",
    "book",
    "clock",
    "vase",
    "scissors",
    "teddy bear",
    "hair drier",
    "toothbrush",
    "wine glass",
    "cup",
    "fork",
    "knife",
    "spoon",
    "bowl",
]
CLASSES = VOC_CLASSES + T2_CLASSES + T3_CLASSES + T4_CLASSES
UNKNOWN = len(CLASSES)  # 80
TASKS = [VOC_CLASSES, T2_CLASSES, T3_CLASSES, T4_CLASSES]
CLASS_INDEX = {c: i for i, c in enumerate(CLASSES)}
# COCO category names that differ from the VOC spelling ORE uses for the same class.
COCO_TO_ORE = {
    "airplane": "aeroplane",
    "dining table": "diningtable",
    "motorcycle": "motorbike",
    "potted plant": "pottedplant",
    "couch": "sofa",
    "tv": "tvmonitor",
}
ORE_TO_COCO = {v: k for k, v in COCO_TO_ORE.items()}


def task_of_class(idx):
    """Task number (0..3) in which class index `idx` is introduced."""
    return idx // 20


def known_classes(task):
    """Class indices known after learning tasks 0..task."""
    return list(range(20 * (task + 1)))


def image_source(image_id):
    """Dataset an ORE image id belongs to, from its format: 6 chars = VOC2007, 11 = VOC2012, 12 = COCO 2017."""
    n = len(image_id)
    return {6: "voc07", 11: "voc12", 12: "coco"}[n]
