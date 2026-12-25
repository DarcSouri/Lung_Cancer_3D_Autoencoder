# Lung_Cancer_3D_Autoencoder
A 3D convolutional autoencoder trained without labels on lung nodule CT volumes from NoduleMNIST3D. After training, I tested what the learned 32-number embeddings contain: whether they carry information about benign vs. malignant nodules, and what a k-means clustering of them captures.

This is a learning project, not a clinical tool. It is a small-scale version of the representation-learning idea behind unsupervised analysis of 3D cryo-electron tomography data.

## Contents

| File | What it is |
|---|---|
| `lung_cancer_3D_autoencoder.py` | Baselines, encoder/decoder, training with early stopping, reconstructions, embedding tests, and clustering |

## Data

[NoduleMNIST3D](https://medmnist.com/) from the MedMNIST collection: 1,633 small 3D CT patches of lung nodules, each 28×28×28 voxels with one channel and values already scaled to 0-1, with a fixed split.

| Split | Volumes | Benign | Malignant |
|---|---|---|---|
| Train | 1,158 | 863 | 295 |
| Validation | 165 | 123 | 42 |
| Test | 310 | 246 | 64 |

Labels (`0` = benign, `1` = malignant) are never used to train the autoencoder. They are used only afterwards, to evaluate the embeddings. The test set was not used in this project.

## Method

**Baselines.** To know what counts as a good reconstruction, I first measured the validation mean squared error (MSE) of two predictions that ignore each input volume:

| Baseline | Validation MSE |
|---|---|
| All zeros | 0.1373 |
| The mean training volume (voxel-by-voxel average) | 0.0694 |

**Model.** A 3D autoencoder with 361,545 parameters:
- Encoder: `Conv3d(1, 8, 3)` → ReLU → `MaxPool3d(2)` → `Conv3d(8, 16, 3)` → ReLU → `MaxPool3d(2)` → flatten (5,488) → `Linear(5488, 32)`
- Decoder: `Linear(32, 5488)` → reshape to 16×7×7×7 → `ConvTranspose3d(16, 8, 2, stride 2)` → ReLU → `ConvTranspose3d(8, 1, 2, stride 2)` → sigmoid

The two linear layers hold about 99% of the parameters (356,752 of 361,545), so the 32-number bottleneck is where nearly all the capacity sits.

**Training.** MSE reconstruction loss against the input volume, Adam with learning rate 0.001, batches of 32, 60 epochs, keeping the weights from the epoch with the lowest validation loss.

## Results

### Reconstruction

| | MSE |
|---|---|
| Mean-volume baseline (validation) | 0.0694 |
| Autoencoder, validation (best epoch 58 of 60) | 0.0108 |
| Autoencoder, train (epoch 60) | 0.0097 |

The autoencoder removes about 84% of the error left by the mean-volume baseline. Validation loss was flat from about epoch 50 (0.0108 to 0.0111), so "epoch 58" is not meaningful in itself, and a small train/validation gap (0.0097 vs 0.0108) has opened, which is a first sign of overfitting.

Looking at the middle slice of validation volumes, the reconstructions keep the nodule's position, size, and brightness and the surrounding bright structures, but smooth away speckle noise and fine detail (a thin curved structure became a faint dot, and an irregular shape became a round blob). In one validation batch of 32, per-volume MSE ranged from 0.0018 to 0.029; the five worst-reconstructed volumes were all benign, which could easily be chance.

### Do the embeddings carry label information?

I standardized the 32-dimensional embeddings (fitting on the training set only) and fit a logistic regression to predict benign vs. malignant:

| Encoder | Train AUC | Validation AUC |
|---|---|---|
| Trained autoencoder | 0.855 | 0.833 |
| Random, untrained encoder (seed 0) | 0.791 | 0.791 |
| Random, untrained encoder (seed 1) | 0.802 | 0.762 |
| Random, untrained encoder (seed 2) | 0.829 | 0.828 |

The embeddings carry real label information (a validation AUC of 0.83 against 0.5 for chance), but **an untrained encoder with random weights already reaches a validation AUC of 0.76 to 0.83.** The trained encoder is about 0.04 ahead of the random average, which is smaller than the spread between random seeds and is within the noise of a validation set with only 42 malignant volumes. So most of the label information is available without training, and this experiment cannot show that training added much.

For reference, a supervised 3D CNN trained directly on the labels reached a validation AUC of 0.86 to 0.88 in a separate project.

### What does clustering find?

K-means on the standardized training embeddings:

- **Silhouette scores** for k = 2 to 7 were between 0.14 and 0.19, with no clear best k, and inertia fell smoothly with no elbow. This indicates weak cluster structure.
- **k = 2:** the malignant fraction in the two clusters was 0.258 (776 volumes) and 0.249 (382 volumes), against 0.255 overall. The clusters do not track diagnosis. An untrained encoder gave a similar result (0.274 and 0.240).
- **k = 4:** malignant fractions of 0.24, 0.17, 0.27, and 0.30 (cluster sizes 162, 184, 571, and 241). Differences this size are within noise for clusters of this size.
- **What the clusters capture:** the average volume of each k = 4 cluster shows a similar centered nodule in all four, with the clusters differing in where the bright surrounding tissue sits (upper left, lower left, right, or an evenly dark background). So the clusters mainly reflect the position and brightness of the background, not the nodule.

A plausible explanation, which I did not test, is that the reconstruction loss counts all 21,952 voxels equally and most of them are background, so the largest variation in the embeddings is background variation. A linear classifier can still find a label-related direction that carries little of the total variance, which is consistent with the 0.83 AUC from the classifier alongside the uninformative clusters.

## What I learned

- How to build the decoder half of a network with `ConvTranspose3d`, and how shapes grow back from 7³ to 28³
- Why unsupervised models need reference baselines: predicting zeros and predicting the mean volume set the bar the autoencoder has to beat
- Saving and loading weights with `state_dict`, so analysis code does not retrain the model
- Why a control matters: comparing against untrained encoders changed the reading of a good-looking AUC
- What silhouette scores, inertia, and cluster-wise label fractions say about whether clusters are meaningful, and why clusters can follow the dominant variation in the data (here, the background) instead of the variable of interest

## Limitations

- Every setting was trained once. The trained-vs-random gap and the cluster fractions come from single runs, and I did not repeat them over several seeds.
- The validation set has only 42 malignant volumes, so AUC differences of about 0.04 are within noise, and a random-encoder control with 3 seeds is a small sample.
- The reconstruction images and per-volume errors come from a single batch of validation volumes.
- The volumes are tiny (28×28×28), and the 32-number embedding limits the detail the model can keep.
- Clustering used only the training set, with no hyperparameter tuning beyond the number of clusters.

## Possible next steps

- Crop each volume to its central block, so the reconstruction loss and the embedding focus on the nodule instead of the background (untested idea)
- Repeat the random-encoder control over 10 or more seeds, and add a baseline using simple hand-made features (mean intensity, size of the central bright region)
- A deep-clustering step that trains the encoder to make clusters tighter, as in the DISCA approach for cryo-ET subtomograms
- Data augmentation, and a larger embedding size to test whether the bottleneck limits detail

## How to run

**Requirements:** Python 3, `torch`, `medmnist`, `scikit-learn`, `numpy`, `matplotlib`

```
pip install torch medmnist scikit-learn numpy matplotlib
python lung_cancer_3D_autoencoder.py
```

The dataset downloads automatically to `~/.medmnist` the first time. The first run trains the model (60 epochs, which takes a while) and saves the best weights to `autoencoder.pt`. Later runs load that file instead of retraining. Delete the file to retrain, and do so whenever you change a layer size. The weights file is not included in this repository.

**If the download fails with `CERTIFICATE_VERIFY_FAILED` (macOS, Python from python.org):** run the "Install Certificates" script that comes with your Python install, or download the file manually:

```
mkdir -p ~/.medmnist
curl -L -o ~/.medmnist/nodulemnist3d.npz "https://zenodo.org/records/10519652/files/nodulemnist3d.npz?download=1"
md5 ~/.medmnist/nodulemnist3d.npz
```

The checksum should be `8755a7e9e05a4d9ce80a24c3e7a256f3`.

## Data source

Yang et al., MedMNIST v2. NoduleMNIST3D is derived from the LIDC-IDRI lung CT dataset.
