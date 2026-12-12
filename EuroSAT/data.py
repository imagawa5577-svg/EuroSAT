from pathlib import Path
import numpy as np
from PIL import Image
from sklearn.model_selection import train_test_split

CLASSES = ["AnnualCrop", "Forest", "HerbaceousVegetation", "Highway", "Industrial",
           "Pasture", "PermanentCrop", "Residential", "River", "SeaLake"]
IMG_DIR = Path("D:/project/eurosat/data/EuroSAT_RGB")
CACHE = Path("eurosat_cache.npz")

# download dataset
def load_eurosat():
    if CACHE.exists():
        d = np.load(CACHE)
        return d["X"], d["y"]

    images, labels = [], []
    for label, cls in enumerate(CLASSES):
        files = sorted((IMG_DIR / cls).glob("*.jpg"), key=lambda p:int (p.stem.split("_")[1]))
        for f in files:
            img = Image.open(f)
            img=img.convert("RGB")
            img=np.array(img)                   
            images.append(img)
            labels.append(label)
    X = np.stack(images)
    y = np.array(labels)
    np.savez(CACHE,X=X,y=y)
    return X, y

# split the dataset 80\20 72\8\20
def make_split(y, seed=2027):
    idx = np.arange(len(y))
    dev, test = train_test_split(idx, test_size=0.2, stratify=y, random_state=seed)
    train, val = train_test_split(dev, test_size=0.1, stratify=y[dev], random_state=seed)
    return train, val, test


if __name__ == "__main__":
    X, y = load_eurosat()
    print(X.shape, X.dtype)             
    print(np.bincount(y))               
    train, val, test = make_split(y)
    print(len(train), len(val), len(test))   
    print(len(set(train) & set(test)))                         