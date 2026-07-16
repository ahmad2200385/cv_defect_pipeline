import os
from collections import Counter
import shutil
import random

labels_dir = "data/data/severstal/labels"
images_dir = "data/data/severstal/train_images"

# Count class frequency
class_counts = Counter()
file_classes = {}
for label_file in os.listdir(labels_dir):
    classes_in_file = set()
    with open(os.path.join(labels_dir, label_file)) as f:
        for line in f:
            cls = int(line.split()[0])
            class_counts[cls] += 1
            classes_in_file.add(cls)
    file_classes[label_file] = classes_in_file

print("Class counts:", class_counts)
max_count = max(class_counts.values())

# Oversample images containing minority classes by duplicating (with slight naming change)
for label_file, classes in file_classes.items():
    for cls in classes:
        ratio = max_count // max(class_counts[cls], 1)
        if ratio > 1:
            img_file = label_file.replace(".txt", ".jpg")
            for i in range(min(ratio - 1, 3)):  # cap duplication to avoid overfitting
                new_img = img_file.replace(".jpg", f"_dup{i}.jpg")
                new_label = label_file.replace(".txt", f"_dup{i}.txt")
                shutil.copy(f"{images_dir}/{img_file}", f"{images_dir}/{new_img}")
                shutil.copy(f"{labels_dir}/{label_file}", f"{labels_dir}/{new_label}")
print("Balancing done.")