
"""Inspect model weights and configuration in the pitch checkpoint."""

import torch

CHECKPOINT_PATH = "models/snapshot.ckpt"

# Load the trusted local checkpoint onto the CPU.
checkpoint = torch.load(
    CHECKPOINT_PATH,
    map_location="cpu",
    weights_only=False
)

# Inspect saved model configuration.
print("Hyperparameters:")
print(checkpoint.get("hyper_parameters", "Not saved"))

# Inspect the learned model parameters.
state_dict = checkpoint.get("state_dict", {})

print("\nTotal model parameters:", len(state_dict))
print("\nFirst 30 parameter names and shapes:")

for name, value in list(state_dict.items())[:30]:
    if isinstance(value, torch.Tensor):
        print(f"{name}: {tuple(value.shape)}")
    else:
        print(f"{name}: {type(value).__name__}")

# Identify the main model components.
print("\nTop-level model components:")

components = sorted({
    name.split(".")[0]
    for name in state_dict
})

print(components)
