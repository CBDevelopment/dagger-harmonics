"""Flash endpoint: run dagger_harmonics training on a rented GPU.

Usage:
    flash dev      # iterate: local :8888, function body executes remotely
    flash deploy   # ship a stable endpoint

The dataset (data/val_data_2010.p, ~1.8GB) is too large for a request
payload, so it must live on a Runpod NetworkVolume mounted at
/runpod-volume, with DAGGER_DATA_PATH pointed there for the remote
process. See scripts/runpod-setup.bat for local runpodctl/API-key setup,
and golden path 08 (fine-tune-to-serverless) for the volume-upload flow.

Everything the training call needs (imports, module-level constants) must
live INSIDE the decorated function body -- `flash dev` ships only the body
to the worker, so anything at module scope is invisible there even though
it works under `flash deploy` (which imports the whole module).
"""

from runpod_flash import Endpoint, GpuGroup, NetworkVolume

# Fill in after `runpodctl network-volume create` (see golden path 08 / 07).
# id="" until then -- flash will refuse to attach an unset volume, which is
# the intended guard against silently training with no data mounted.
DATA_VOLUME = NetworkVolume(id="", name="dagger-harmonics-data", size=50)


@Endpoint(
    name="dagger-train",
    gpu=GpuGroup.AMPERE_80,
    workers=(0, 1),
    idle_timeout=60,
    volume=DATA_VOLUME,
    env={"DAGGER_DATA_PATH": "/runpod-volume"},
    dependencies=[
        "torch",
        "torch-harmonics",
        "numpy",
        "pandas",
        "scipy",
        "pydantic-settings",
        "python-dotenv",
        "tqdm",
    ],
)
async def train_remote(**kwargs) -> dict:
    """Train DAGGER on the mounted dataset and report where the checkpoint landed.

    kwargs:
        max_records: int, optional cap on training records (default: all).
    """
    from dagger_harmonics.train import train

    max_records = kwargs.get("max_records")
    save_path = "/runpod-volume/outputs/trained_models/dagger_model.pt"
    train(max_records=max_records, save_path=save_path)
    return {"status": "done", "max_records": max_records, "save_path": save_path}
