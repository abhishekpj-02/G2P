"""
g2p.py — Genomic-to-Phenotype Prediction Pipeline
Rice grain-length prediction using the RDP1/RDP2 diversity panel.

Steps:
  1. Quality-control genotypes with PLINK
  2. Load and align genotype / phenotype data
  3. Impute missing SNP values
  4. Train a regularised MLP with early stopping
  5. Evaluate and plot results
"""

import subprocess
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


# ---------------------------------------------------------------------------
# 1. INSTALL PLINK AND DOWNLOAD DATA  (run once, comment out afterwards)
# ---------------------------------------------------------------------------

def setup_environment():
    """Download PLINK, raw genotype files, and phenotype files."""
    cmds = [
        "wget -q https://s3.amazonaws.com/plink1-assets/plink_linux_x86_64_20231211.zip",
        "unzip -q -o plink_linux_x86_64_20231211.zip -d plink_bin",
        "mv plink_bin/plink /usr/local/bin/",
        "rm -rf plink_linux_x86_64_20231211.zip plink_bin",
        "wget -q --no-check-certificate http://www.ricediversity.org/data/sets_hydra/HDRA-G6-4-RDP1-RDP2-NIAS-2.tar.gz",
        "wget -q --no-check-certificate http://www.ricediversity.org/data/sets_hydra/phenoAvLen_G6_4_RDP12_ALL.tar.gz",
        "tar -xf HDRA-G6-4-RDP1-RDP2-NIAS-2.tar.gz",
        "tar -xf phenoAvLen_G6_4_RDP12_ALL.tar.gz",
    ]
    for cmd in cmds:
        subprocess.run(cmd, shell=True, check=True)
    print("Environment ready.")


# ---------------------------------------------------------------------------
# 2. PLINK QUALITY CONTROL
# ---------------------------------------------------------------------------

def run_plink_qc(
    bfile: str = "HDRA-G6-4-RDP1-RDP2-NIAS/HDRA-G6-4-RDP1-RDP2-NIAS",
    out_clean: str = "rdp1_clean",
    out_matrix: str = "rdp1_numeric_matrix",
):
    """Apply MAF / missingness / HWE filters and export a numeric additive matrix."""
    subprocess.run(
        f"plink --bfile {bfile} --maf 0.05 --geno 0.1 --mind 0.1 --hwe 1e-4 "
        f"--make-bed --out {out_clean}",
        shell=True, check=True,
    )
    subprocess.run(
        f"plink --bfile {out_clean} --recode A --out {out_matrix}",
        shell=True, check=True,
    )
    print(f"QC complete. Numeric matrix written to {out_matrix}.raw")


# ---------------------------------------------------------------------------
# 3. LOAD AND ALIGN GENOTYPES / PHENOTYPES
# ---------------------------------------------------------------------------

def load_and_align(
    genotype_raw: str = "rdp1_numeric_matrix.raw",
    fam_file: str = "HDRA-G6-4-RDP1-RDP2-NIAS/HDRA-G6-4-RDP1-RDP2-NIAS.fam",
    phenotype_file: str = "phenoAvLen_G6_4_RDP12_ALL/phenoAvLen_G6_4_RDP12_ALL.txt",
) -> tuple[np.ndarray, np.ndarray]:
    """
    Align genotype rows to phenotype records using numeric IDs extracted from
    PLINK's .fam file (which shares the same row order as the .raw matrix).

    Returns
    -------
    X : float32 array, shape (n_samples, n_markers)
    Y : float32 array, shape (n_samples,)
    """
    # -- Genotypes (additive-coded 0/1/2 matrix) --
    genotypes = pd.read_csv(genotype_raw, sep=" ")

    # .fam column 1 holds the true sample IDs; rows align with the .raw matrix
    fam = pd.read_csv(fam_file, sep=r"\s+", header=None)
    genotypes["clean_id"] = (
        fam[1].astype(str).str.extract(r"(\d+)").astype(float).fillna(-1).astype(int).values
    )

    # -- Phenotypes --
    phenotypes = pd.read_csv(phenotype_file, sep=r"\s+")
    phenotypes["clean_id"] = (
        phenotypes["IID"].astype(str).str.extract(r"(\d+)").astype(int)
    )

    print(f"Genotypes: {genotypes.shape}  |  Phenotypes: {phenotypes.shape}")

    # -- Inner merge on numeric ID --
    merged = pd.merge(phenotypes, genotypes, on="clean_id", how="inner")
    print(f"Merged dataset: {merged.shape}")

    if merged.shape[0] == 0:
        raise RuntimeError(
            "Merge returned 0 rows. Check that ID formats in the .fam and "
            "phenotype files overlap."
        )

    Y = merged["AVERAGE_LENGTH"].to_numpy(dtype=np.float32)

    meta_cols = [
        "FID_x", "IID_x", "AVERAGE_LENGTH", "clean_id",
        "FID_y", "IID_y", "PAT", "MAT", "SEX", "PHENO",
    ]
    X_df = merged.drop(columns=[c for c in meta_cols if c in merged.columns])
    X = X_df.to_numpy(dtype=np.float32)

    print(f"X shape: {X.shape}  |  Y shape: {Y.shape}")
    return X, Y


# ---------------------------------------------------------------------------
# 4. IMPUTE MISSING VALUES
# ---------------------------------------------------------------------------

def impute_column_mean(X: np.ndarray) -> np.ndarray:
    """Replace NaNs with per-column mean (0 for all-NaN columns)."""
    col_means = np.nanmean(X, axis=0)
    X_imputed = X.copy()
    for col in range(X_imputed.shape[1]):
        mask = np.isnan(X_imputed[:, col])
        if mask.any():
            fill = col_means[col] if not np.isnan(col_means[col]) else 0.0
            X_imputed[mask, col] = fill
    print(f"NaNs remaining after imputation: {np.isnan(X_imputed).sum()}")
    return X_imputed


# ---------------------------------------------------------------------------
# 5. MODEL DEFINITION
# ---------------------------------------------------------------------------

class GenomicPredictionMLP(nn.Module):
    """
    Two-hidden-layer MLP for regression.
    Architecture: input -> 64 -> 32 -> 1
    Regularisation: BatchNorm + Dropout + weight decay (set in optimiser).
    """

    def __init__(self, input_dim: int):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(),
            nn.BatchNorm1d(64),
            nn.Dropout(0.5),

            nn.Linear(64, 32),
            nn.ReLU(),
            nn.BatchNorm1d(32),
            nn.Dropout(0.4),

            nn.Linear(32, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)


# ---------------------------------------------------------------------------
# 6. TRAINING WITH EARLY STOPPING
# ---------------------------------------------------------------------------

def train(
    X: np.ndarray,
    Y: np.ndarray,
    test_size: float = 0.2,
    random_state: int = 42,
    lr: float = 0.001,
    weight_decay: float = 1e-3,
    epochs: int = 250,
    patience: int = 20,
    checkpoint_path: str = "best_genomic_model.pth",
) -> tuple[GenomicPredictionMLP, StandardScaler, StandardScaler, np.ndarray, np.ndarray]:
    """
    Split, scale, train, and return the best model along with scalers and
    the held-out test arrays (unscaled) for evaluation.
    """
    X_train, X_test, y_train, y_test = train_test_split(
        X, Y, test_size=test_size, random_state=random_state
    )

    scaler_X = StandardScaler()
    X_train = scaler_X.fit_transform(X_train)
    X_test = scaler_X.transform(X_test)

    scaler_Y = StandardScaler()
    y_train_scaled = scaler_Y.fit_transform(y_train.reshape(-1, 1))
    y_test_scaled = scaler_Y.transform(y_test.reshape(-1, 1))

    X_train_t = torch.tensor(X_train, dtype=torch.float32)
    X_test_t = torch.tensor(X_test, dtype=torch.float32)
    y_train_t = torch.tensor(y_train_scaled, dtype=torch.float32)
    y_test_t = torch.tensor(y_test_scaled, dtype=torch.float32)

    model = GenomicPredictionMLP(input_dim=X_train_t.shape[1])
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    train_losses, test_losses = [], []
    best_test_loss = float("inf")
    patience_counter = 0
    stopped_epoch = epochs

    for epoch in range(epochs):
        # -- forward / backward --
        model.train()
        optimizer.zero_grad()
        loss = criterion(model(X_train_t), y_train_t)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        # -- validation --
        model.eval()
        with torch.no_grad():
            test_loss = criterion(model(X_test_t), y_test_t)

        train_losses.append(loss.item())
        test_losses.append(test_loss.item())

        if (epoch + 1) % 25 == 0:
            print(
                f"Epoch [{epoch+1:3d}/{epochs}] "
                f"| Train MSE: {loss.item():.4f} "
                f"| Test MSE:  {test_loss.item():.4f}"
            )

        # -- early stopping --
        if test_loss.item() < best_test_loss:
            best_test_loss = test_loss.item()
            torch.save(model.state_dict(), checkpoint_path)
            patience_counter = 0
        else:
            patience_counter += 1

        if patience_counter >= patience:
            stopped_epoch = epoch + 1
            print(f"Early stopping at epoch {stopped_epoch}.")
            break

    # Reload best weights
    model.load_state_dict(torch.load(checkpoint_path))

    _plot_losses(train_losses, test_losses, stopped_epoch, patience)

    return model, scaler_X, scaler_Y, X_test_t, y_test


# ---------------------------------------------------------------------------
# 7. EVALUATION
# ---------------------------------------------------------------------------

def evaluate(
    model: GenomicPredictionMLP,
    scaler_Y: StandardScaler,
    X_test_t: torch.Tensor,
    y_test: np.ndarray,
    n_samples: int = 5,
):
    """Print MAE in original units and show a few sample predictions."""
    model.eval()
    with torch.no_grad():
        raw_preds = model(X_test_t).numpy()

    predictions = scaler_Y.inverse_transform(raw_preds).flatten()
    mae = np.mean(np.abs(predictions - y_test))
    print(f"\nTest MAE: {mae:.3f} mm")

    print(f"\n{'Sample':>8}  {'Actual':>10}  {'Predicted':>10}")
    for i in range(min(n_samples, len(y_test))):
        print(f"{i+1:>8}  {y_test[i]:>10.2f}  {predictions[i]:>10.2f}")


# ---------------------------------------------------------------------------
# 8. HELPERS
# ---------------------------------------------------------------------------

def _plot_losses(
    train_losses: list,
    test_losses: list,
    stopped_epoch: int,
    patience: int,
):
    plt.figure(figsize=(10, 4))
    plt.plot(train_losses, label="Train loss (scaled MSE)")
    plt.plot(test_losses, label="Test loss (scaled MSE)")
    if stopped_epoch < len(train_losses):
        plt.axvline(
            x=stopped_epoch - patience,
            color="red",
            linestyle="--",
            label="Best checkpoint",
        )
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Genomic Prediction — Training Profile")
    plt.legend()
    plt.tight_layout()
    plt.show()


# ---------------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    # Uncomment the two lines below on first run:
    # setup_environment()
    # run_plink_qc()

    X_raw, Y = load_and_align()
    X_imputed = impute_column_mean(X_raw)

    model, scaler_X, scaler_Y, X_test_t, y_test = train(X_imputed, Y)
    evaluate(model, scaler_Y, X_test_t, y_test)