"""Optional local neural estimators; no checkpoint downloads during evaluation."""

import os
from pathlib import Path
import socket
import sys

import numpy as np

POLICY = "exploratory_neural_extension_20261025_v1"
_OFFLINE_GUARD = False


def local_inference_only():
    """Deny Python network connections in this evaluation process, including SDK fallbacks."""
    global _OFFLINE_GUARD
    for key in ("TABPFN_TOKEN", "API_KEY", "HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
        os.environ.pop(key, None)
    if not _OFFLINE_GUARD:
        def guard(event, args):
            if event == "socket.getaddrinfo" or (event in ("socket.connect", "socket.sendto")
                    and args[0].family in (socket.AF_INET, socket.AF_INET6)):
                raise RuntimeError("Network access is disabled during local model evaluation")
        sys.addaudithook(guard)
        _OFFLINE_GUARD = True


def batch_size(n, requested=128):
    if n < 2:
        raise ValueError("TabNet requires at least two training rows")
    size = min(n, requested)
    while n % size == 1 and size > 2:
        size -= 1
    if n % size == 1:
        size = n
    return size


class FixedEpochTabNet:
    """Epoch budget is an inner-CV hyperparameter, never an outer-test callback."""

    def __init__(self, candidate, classification, seed):
        self.candidate, self.classification, self.seed = candidate, classification, seed

    def fit(self, x, y):
        import torch
        from pytorch_tabnet.tab_model import TabNetClassifier, TabNetRegressor

        torch.set_num_threads(1)
        c = self.candidate
        cls = TabNetClassifier if self.classification else TabNetRegressor
        self.model = cls(n_d=c["width"], n_a=c["width"], n_steps=c["n_steps"],
                         gamma=1.5, lambda_sparse=c["lambda_sparse"], seed=self.seed,
                         optimizer_params={"lr": c["learning_rate"]},
                         device_name=c.get("device", "cuda"), verbose=0)
        size = batch_size(len(y))
        target = np.asarray(y, dtype=np.int64) if self.classification else np.asarray(y, dtype=np.float32).reshape(-1, 1)
        self.model.fit(np.asarray(x, dtype=np.float32), target,
                       max_epochs=c["epochs"], patience=0, eval_set=[],
                       batch_size=size, virtual_batch_size=min(32, size),
                       weights=1 if self.classification else 0, drop_last=False,
                       num_workers=0, compute_importance=False)
        if self.classification:
            self.classes_ = self.model.classes_
        return self

    def predict(self, x):
        return self.model.predict(np.asarray(x, dtype=np.float32)).reshape(-1)

    def predict_proba(self, x):
        return self.model.predict_proba(np.asarray(x, dtype=np.float32))


def neural_estimator(candidate, classification, seed):
    if candidate["family"] == "tabnet":
        return FixedEpochTabNet(candidate, classification, seed)
    if candidate["family"] != "tabpfn":
        raise ValueError("Unknown neural family")
    path = Path(candidate["model_path"])
    if not path.is_file():
        raise ValueError("TabPFN requires a pre-downloaded, licensed local checkpoint")
    local_inference_only()
    # Set before import, including when called outside the standalone runner.
    os.environ.update(SCARF_NO_ANALYTICS="true", DO_NOT_TRACK="1", HF_HUB_OFFLINE="1",
                      HF_HUB_DISABLE_TELEMETRY="1", TABPFN_NO_BROWSER="1", TABPFN_DISABLE_TELEMETRY="1")
    from tabpfn import TabPFNClassifier, TabPFNRegressor
    import torch
    torch.set_num_threads(1)
    cls = TabPFNClassifier if classification else TabPFNRegressor
    return cls(model_path=path, device=candidate.get("device", "cuda"),
               n_estimators=candidate["n_estimators"], random_state=seed, n_preprocessing_jobs=1)


def candidates(family, *, device="cuda", model_path=None):
    """Prespecified compact extension, not the old five-family 100-config search."""
    if family == "tabnet":
        grid = [(8, 3, 0.02, 50), (8, 3, 0.02, 150), (16, 3, 0.01, 150),
                (16, 5, 0.02, 150), (32, 3, 0.01, 150), (32, 5, 0.005, 300)]
        return [dict(id=f"tabnet_{i:02d}_pca{pca}", family=family, device=device,
                     width=width, n_steps=steps, learning_rate=lr, epochs=epochs,
                     lambda_sparse=0.001, pca_components=pca)
                for i, (width, steps, lr, epochs) in enumerate(grid, 1) for pca in (16, 32)]
    if family == "tabpfn" and model_path:
        return [dict(id=f"tabpfn_e{n}_pca{pca}", family=family, device=device,
                     model_path=str(Path(model_path).resolve()), n_estimators=n, pca_components=pca)
                for n in (4, 8, 16) for pca in (16, 32, 64)]
    raise ValueError("Choose tabnet or tabpfn with an explicit local checkpoint")
