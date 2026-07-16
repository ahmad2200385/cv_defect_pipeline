import fiftyone as fo
import fiftyone.brain as fob
import os

IMAGES_DIR = "data/data/severstal/train_images"
LABELS_DIR = "data/data/severstal/labels"

# Match these to your actual defect classes (check Kaggle dataset description)
CLASS_NAMES = ["class_1", "class_2", "class_3", "class_4"]

def yolo_to_fiftyone_bbox(x_center, y_center, w, h):
    """YOLO format (center x,y,w,h) -> FiftyOne format (top-left x,y,w,h), both normalized 0-1"""
    x_top_left = x_center - w / 2
    y_top_left = y_center - h / 2
    return [x_top_left, y_top_left, w, h]

dataset = fo.Dataset(name="steel_defects", overwrite=True)
samples = []

image_files = [f for f in os.listdir(IMAGES_DIR) if f.endswith(".jpg")]
print(f"Found {len(image_files)} images")

for img_file in image_files:
    img_path = os.path.join(IMAGES_DIR, img_file)
    label_path = os.path.join(LABELS_DIR, img_file.replace(".jpg", ".txt"))

    sample = fo.Sample(filepath=img_path)
    detections = []

    if os.path.exists(label_path):
        with open(label_path) as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) != 5:
                    continue
                class_id, x, y, w, h = int(parts[0]), *map(float, parts[1:])
                bbox = yolo_to_fiftyone_bbox(x, y, w, h)
                label = CLASS_NAMES[class_id] if class_id < len(CLASS_NAMES) else f"class_{class_id}"
                detections.append(fo.Detection(label=label, bounding_box=bbox))

    sample["ground_truth"] = fo.Detections(detections=detections)
    samples.append(sample)

dataset.add_samples(samples)
print(f"Loaded {len(dataset)} samples into FiftyOne")

# 1. Class distribution — spot the imbalance
counts = dataset.count_values("ground_truth.detections.label")
print("Class distribution:", counts)

# 2. Compute embeddings for similarity/duplicate analysis
fob.compute_similarity(dataset, brain_key="img_sim")
fob.compute_uniqueness(dataset)

# 3. Launch the app to visually inspect
session = fo.launch_app(dataset)
session.wait()