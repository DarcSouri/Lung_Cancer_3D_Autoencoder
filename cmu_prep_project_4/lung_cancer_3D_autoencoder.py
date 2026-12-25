from medmnist import NoduleMNIST3D
import numpy as np
import torch.utils.data as data
import torch 
import torch.nn as nn
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.decomposition import PCA
from sklearn import cluster
from sklearn.metrics import silhouette_score
from sklearn.cluster import KMeans

#split and transform the imported data
train_ds = NoduleMNIST3D(split='train', download=True)
val_ds = NoduleMNIST3D(split='val', download=True)
test_ds = NoduleMNIST3D(split='test', download=True)

#print(len(train_ds), len(val_ds), len(test_ds))
#img, label = train_ds[0]
#print(img.shape, img.dtype, label)
#print(np.unique(train_ds.labels, return_counts=True))

# dataloaders 
train_loader = data.DataLoader(train_ds, batch_size=32, shuffle=True)
val_loader = data.DataLoader(val_ds, batch_size=32, shuffle=False)
test_loader = data.DataLoader(test_ds, batch_size=32, shuffle=False)


running_loss1 = 0.0
running_loss2 = 0.0
criterion = nn.MSELoss()
#calculate loss of predicting all zeros for every voxel 
for imgs, labels in val_loader:
    imgs = imgs.float()
    all_zero_vol = torch.zeros_like(imgs)
    loss1 = criterion(all_zero_vol, imgs)
    running_loss1 += loss1.item() * imgs.size(0)

final_loss1 = running_loss1 / len(val_ds)

#build a mean volume of the training dataset
running_total = torch.zeros(1, 28, 28, 28)
for imgs, labels in train_loader:
    imgs = imgs.float()
    running_total += imgs.sum(dim=0)

mean_vol = running_total / len(train_ds)

#calculate loss of predicting the mean volume for every voxel
for imgs, labels in val_loader:
    imgs = imgs.float()
    mean_vol_expanded = mean_vol.expand_as(imgs)
    loss2 = criterion(mean_vol_expanded, imgs)
    running_loss2 += loss2.item() * imgs.size(0)

final_loss2 = running_loss2 / len(val_ds)

#print(f"Loss of predicting all zeros for every voxel: {final_loss1:.4f}")
#print(f"Loss of predicting the mean volume for every voxel: {final_loss2:.4f}")

#show the average volume of the training dataset
#vol, label = val_ds[0]
#plt.imshow(vol[0, 14], cmap="gray")
#plt.colorbar()
#plt.show()

#show some examples from the validation dataset
#fig, axes = plt.subplots(1, 4, figsize=(12, 3))
#for i, ax in enumerate(axes):
    #vol, label = val_ds[i]
    #ax.imshow(vol[0, 14], cmap="gray", vmin=0, vmax=1)
    #ax.set_title(f"label {label[0]}")
    #ax.axis("off")
#plt.show()


# build Encoder
class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv3d(1, 8, kernel_size=3, padding=1)
        self.conv2 = nn.Conv3d(8, 16, kernel_size=3, padding=1)
        self.pool = nn.MaxPool3d(2)
        self.fc = nn.Linear(16*7*7*7, 32)

    def forward(self, x):
        x = self.pool(torch.relu(self.conv1(x)))
        x = self.pool(torch.relu(self.conv2(x)))
        x = x.flatten(1)
        return self.fc(x)
    
#get the output of the encoder for a batch of images 
enc = Encoder()
imgs, labels = next(iter(train_loader))
z = enc(imgs.float())
#print(z.shape)

# build Decoder 
class Decoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(32, 16*7*7*7)
        self.deconv1 = nn.ConvTranspose3d(16, 8, kernel_size=2, stride=2)
        self.deconv2 = nn.ConvTranspose3d(8, 1, kernel_size=2, stride=2)

    def forward(self, x):
        x = self.fc(x)
        x = x.view(-1, 16, 7, 7, 7)
        x = torch.relu(self.deconv1(x))
        x = torch.sigmoid(self.deconv2(x))
        return x
    
# build Autoencoder
class Autoencoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = Encoder()
        self.decoder = Decoder()
    
    def forward(self, x):
        z = self.encoder(x)
        return self.decoder(z)
    

auto = Autoencoder()
imgs, labels = next(iter(train_loader))
out = auto(imgs.float())
#print(out.shape, out.min().item(), out.max().item()) #[32,1,28,28,28]
#print(sum(p.numel() for p in auto.parameters())) #361545

#train the autoencoder

criterion = nn.MSELoss()
optimizer = torch.optim.Adam(auto.parameters(), lr=0.001)
n_epochs = 60
best_val_loss = float("inf")
best_epoch = 0
best_state = None

if Path("autoencoder.pt").exists():
    auto.load_state_dict(torch.load("autoencoder.pt"))
else:
    for epoch in range(n_epochs):
        auto.train()
        running_loss3 = 0.0
        
        for imgs, labels in train_loader:
            imgs = imgs.float()
            recon = auto(imgs)
            loss3 = criterion(recon, imgs)

            optimizer.zero_grad()
            loss3.backward()
            optimizer.step()

            running_loss3 += loss3.item() * imgs.size(0)

        epoch_train_loss = running_loss3 / len(train_ds)

        val_running_loss = 0.0
        auto.eval()
        with torch.no_grad():
            for imgs, labels in val_loader:
                val_running_loss += criterion(auto(imgs.float()), imgs.float()).item() * imgs.size(0)
        val_loss = val_running_loss / len(val_ds)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch + 1
            best_state = {k: v.clone() for k, v in auto.state_dict().items()}

        print(f"Epoch {epoch+1}: train {epoch_train_loss:.4f}  val {val_loss:.4f}")

    auto.load_state_dict(best_state)
    print("best epoch:", best_epoch, " best val loss:", round(best_val_loss, 4))

    torch.save(auto.state_dict(), "autoencoder.pt")

#restore a batch of images from the validation dataset and pass them through the autoencoder to get the reconstructed images
auto.eval()
with torch.no_grad():
    imgs, labels = next(iter(val_loader))
    imgs = imgs.float()
    recon_imgs = auto(imgs)

fig, axes = plt.subplots(1, 4, figsize=(12, 3))
for i, ax in enumerate(axes):
    vol, label = val_ds[i]
    ax.imshow(vol[0, 14], cmap="gray", vmin=0, vmax=1)
    ax.set_title(f"label {label[0]}")
    ax.axis("off")
plt.show()

fig, axes = plt.subplots(1, 4, figsize=(12, 3))
for i, ax in enumerate(axes):
    ax.imshow(recon_imgs[i, 0, 14].numpy(), cmap='gray', vmin=0, vmax=1)
    ax.set_title(f"label {labels[i].item()}")
    ax.axis("off")
plt.show()

#per volume MSE 
mse_list = []
for i in range(len(imgs)):
    mse = criterion(recon_imgs[i], imgs[i])
    mse_list.append(mse.item())
print("Max MSE:", round(max(mse_list), 4))
print("Min MSE:", round(min(mse_list), 4))

#find worst 5 reconstructed volumes based on MSE
per_vol = ((recon_imgs - imgs) ** 2).mean(dim=(1, 2, 3, 4))
worst = per_vol.argsort(descending=True)[:5]
print(worst.tolist())
print(labels[worst].flatten().tolist())


#get and standardize embeddings
def get_embeddings(loader, model):
    model.eval()
    zs, ys = [], []
    with torch.no_grad():
        for imgs, labels in loader:
            zs.append(model.encoder(imgs.float()))
            ys.append(labels)
    return torch.cat(zs).numpy(), torch.cat(ys).numpy().ravel()

Z_train, y_train = get_embeddings(train_loader, auto)
Z_val, y_val = get_embeddings(val_loader, auto)
print(Z_train.shape, Z_val.shape)          # expect (1158, 32) and (165, 32)

# standardize: fit on train only
scaler = StandardScaler()
Z_train_s = scaler.fit_transform(Z_train)
Z_val_s = scaler.transform(Z_val)

# logistic regression on the embeddings
clf = LogisticRegression(max_iter=1000)
clf.fit(Z_train_s, y_train)

train_auc = roc_auc_score(y_train, clf.predict_proba(Z_train_s)[:, 1])
val_auc = roc_auc_score(y_val, clf.predict_proba(Z_val_s)[:, 1])
print("train AUC:", round(train_auc, 3), " val AUC:", round(val_auc, 3))

# 2D PCA of the validation embeddings, colored by label
pca = PCA(n_components=2)
pca.fit(Z_train_s)
P_val = pca.transform(Z_val_s)
print(pca.explained_variance_ratio_)

plt.scatter(P_val[:, 0], P_val[:, 1], c=y_val, cmap="coolwarm", s=15)
plt.colorbar(label="label (1 = malignant)")
plt.xlabel("PC1")
plt.ylabel("PC2")
plt.show()

#control test with untrained autoencoder to test the effect of the autoencoder on the embeddings (using auc score as the metric)
train_loader_ns = data.DataLoader(train_ds, batch_size=32, shuffle=False) #defined new dataloader with shuffle=False to ensure the same order of samples for each seed
results = []
for seed in [0, 1, 2]:
    torch.manual_seed(seed)
    rand_auto = Autoencoder()

    Z_tr, y_tr = get_embeddings(train_loader_ns, rand_auto)
    Z_v, y_v = get_embeddings(val_loader, rand_auto)

    scaler_r = StandardScaler()
    Z_tr_s = scaler_r.fit_transform(Z_tr)
    Z_v_s = scaler_r.transform(Z_v)

    clf_r = LogisticRegression(max_iter=1000)
    clf_r.fit(Z_tr_s, y_tr)

    tr_auc = roc_auc_score(y_tr, clf_r.predict_proba(Z_tr_s)[:, 1])
    v_auc = roc_auc_score(y_v, clf_r.predict_proba(Z_v_s)[:, 1])
    results.append((seed, tr_auc, v_auc))
    print(seed, "train AUC:", round(tr_auc, 3), " val AUC:", round(v_auc, 3))

#cluster the embeddings using k-means and visualize the clusters in 2D PCA space
for i in range(2, 8):
    kmeans = cluster.KMeans(n_clusters=i, n_init=10, random_state=0).fit(Z_train_s)
    inertia = kmeans.inertia_
    sil_score = silhouette_score(Z_train_s, kmeans.labels_)
    print(f"n_clusters: {i}, inertia: {inertia:.2f}, silhouette score: {sil_score:.4f}")


Z_train, y_train = get_embeddings(train_loader_ns, auto)
Z_train_s = StandardScaler().fit_transform(Z_train)

# 1. k=2: do the clusters line up with the labels?
km2 = KMeans(n_clusters=2, n_init=10, random_state=0).fit(Z_train_s)
print("overall malignant fraction:", round(y_train.mean(), 3))
for c in range(2):
    mask = km2.labels_ == c
    print(f"cluster {c}: size {mask.sum()}, malignant fraction {y_train[mask].mean():.3f}")

# 2. the same check with an untrained encoder, for comparison
torch.manual_seed(0)
rand_auto = Autoencoder()
Zr, yr = get_embeddings(train_loader_ns, rand_auto)
Zr_s = StandardScaler().fit_transform(Zr)
kmr = KMeans(n_clusters=2, n_init=10, random_state=0).fit(Zr_s)
for c in range(2):
    mask = kmr.labels_ == c
    print(f"random encoder, cluster {c}: size {mask.sum()}, malignant fraction {yr[mask].mean():.3f}")

# 3. what do the k=4 clusters look like? average volume per cluster
vols = torch.cat([imgs.float() for imgs, _ in train_loader_ns])    # (1158, 1, 28, 28, 28)

km4 = KMeans(n_clusters=4, n_init=10, random_state=0).fit(Z_train_s)
fig, axes = plt.subplots(1, 4, figsize=(12, 3))
for c, ax in enumerate(axes):
    mask = km4.labels_ == c
    mean_c = vols[torch.from_numpy(mask)].mean(dim=0)
    ax.imshow(mean_c[0, 14].numpy(), cmap="gray", vmin=0, vmax=1)
    ax.set_title(f"cluster {c}: n={mask.sum()}, mal {y_train[mask].mean():.2f}")
    ax.axis("off")
plt.show()


  
