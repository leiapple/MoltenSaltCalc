"""Implementation of the matgl MLIPs."""

from moltensaltcalc.registry import register_model

# matgl.get_available_pretrained_models()
AVAILABLE_MODELS = [
    "CHGNet-PES-MatPES-PBE-1M-2026.9",
    "CHGNet-PES-MatPES-PBE-2025.2.10",
    "CHGNet-PES-MatPES-r2SCAN-1M-2026.9",
    "CHGNet-PES-MatPES-r2SCAN-2025.2.10",
    "GRACE-3L-PES-MatPES-PBE-2025.3",
    "GRACE-3L-PES-MatPES-r2SCAN-2025.3",
    "M3GNet-Eform-MP-2019.4.1",
    "M3GNet-PES-MatPES-PBE-2025.2",
    "M3GNet-PES-MatPES-r2SCAN-2025.2",
    "MACE-PES-MatPES-PBE-2025.3",
    "MACE-PES-MatPES-r2SCAN-2025.3",
    "QET-PES-MatPES-PBE-2025.2",
    "QET-PES-MatPES-PBE-2025.3",
    "QET-PES-MatPES-r2SCAN-2025.2",
    "QET-PES-MatPES-r2SCAN-2025.3",
    "TensorNet-PES-MatPES-PBE-2025.2",
    "TensorNet-PES-MatPES-PBE-2025.2-m",
    "TensorNet-PES-MatPES-PBE-2025.3",
    "TensorNet-PES-MatPES-r2SCAN-2025.2",
    "TensorNet-PES-MatPES-r2SCAN-2025.2-m",
    "TensorNet-PES-MatPES-r2SCAN-2025.3",
]


@register_model(
    "matgl",
    metadata={
        "model_name": {
            "type": "str",
            "choices": AVAILABLE_MODELS,
            "description": "The name of the model to use.",
            "default": "QET-PES-MatPES-PBE-2025.3",
        },
    },
)
def _build(params, device):
    """Import and build the matgl MLIPs."""
    from matgl import load_model
    from matgl.ext.ase import PESCalculator

    model_name = params.get("model_name", "QET-PES-MatPES-PBE-2025.3")

    pot = load_model(model_name)
    if str(device).startswith(
        "cuda"
    ):  # matgl loads the potential on the CPU and ignores the device argument of the calculator
        pot = pot.to("cuda")

    return PESCalculator(pot, use_voigt=True, stress_unit="eV/A3", device=device)
