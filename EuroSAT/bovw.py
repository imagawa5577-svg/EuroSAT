from pathlib import Path
import cv2
import numpy as np
from sklearn.cluster import MiniBatchKMeans
from sklearn.svm import SVC
from data import load_eurosat, make_split

RESULTS = Path("results")

# set SIFT descriptors 
def sift_descriptors(X):
    sift = cv2.SIFT_create(contrastThreshold=0.005)            
    all_desc = []
    for img in X:
        gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)                         
        _, d = sift.detectAndCompute(gray, None)               
        if d is None:
            d = np.zeros((0, 128), dtype=np.float32)
        all_desc.append(d)
    return all_desc

# set visual vocabulary
def fit_vocabulary(all_desc, train, k, seed=0):
    train_desc = np.concatenate([all_desc[i] for i in train])   
    rng = np.random.default_rng(seed)
    if len(train_desc) > 200_000:
        pick = rng.choice(len(train_desc), 200_000, replace=False)
        train_desc = train_desc[pick]
    km = MiniBatchKMeans(n_clusters=k, random_state=seed, n_init=3)   
    km.fit(train_desc)
    return km

# normalised histogram per image
def histograms(all_desc, km, k):
    H = np.zeros((len(all_desc), k), dtype=np.float32)
    for i, d in enumerate(all_desc):
        if len(d) == 0:
            continue
        words = km.predict(all_desc[i])                               
        h = np.bincount(words, minlength=k)                 
        H[i] = h / h.sum()
    return np.sqrt(H)

# SVM
def train_svm(H, y, train, val):
    best_acc, best_model = 0, None
    for C in [1, 10, 100]:
        model = SVC(kernel="rbf", C=C, gamma="scale")
        model.fit(H[train], y[train])                             
        acc = (model.predict(H[val]) == y[val]).mean()        
        print(f"  C={C}  val acc={acc:.4f}")
        if acc > best_acc:
            best_acc, best_model = acc, model
    return best_model

if __name__ == "__main__":
    X, y = load_eurosat()
    train, val, test = make_split(y)
    all_desc = sift_descriptors(X)
    RESULTS.mkdir(exist_ok=True)
    for k in [10, 100, 500]:
        km = fit_vocabulary(all_desc, train, k)
        H = histograms(all_desc, km, k)
        model = train_svm(H, y, train, val)
        y_pred = model.predict(H[test])                        
        print(f"k={k}  test acc={(y_pred == y[test]).mean():.4f}")
        np.savez(RESULTS / f"bovw_k{k}.npz", y_true=y[test], y_pred=y_pred)   