"""Implementation of the 7net MLIP."""

from moltensaltcalc.registry import register_model


@register_model(
    "7net",
    metadata={
        "model_name": {
            "type": "str",
            "choices": [
                "7net-omni",
                "7net-mf-ompa",
                "7net-omat",
                "7net-l3i5",
                "7net-0",
                "7net-0_22may2024",
                "7net-mf-0",
                "7net-omni-i8",
                "7net-omni-i12",
            ],
            "description": "Name of pretrained models or path to the checkpoint, deployed model or the model itself.",
            "default": "7net-omni",
        },
        "model_task": {
            "type": "str",
            "choices": [
                "mpa",
                "omat24",
                "matpes_pbe",
                "matpes_r2scan",
                "mp_r2scan",
                "oc20",
                "oc22",
                "odac23",
                "omol25_low",
                "omol25_high",
                "spice",
                "qcml",
                "pet_mad",
            ],
            "description": "Task head (modal) of a multi-modal model, case insensitive (depends on the model, e.g. omni, omni-i8, omni-i12: mpa, omat24, matpes_pbe, ...; mf-ompa: mpa, omat24). Use an empty string for models without modals (7net-0, 7net-l3i5, 7net-omat).",
            "default": "omat24",
        },
    },
)
def _build(params, device):
    """Import and build the 7net MLIP."""
    from sevenn.calculator import SevenNetCalculator

    model_name = params.get("model_name", "7net-omni").lower()
    modal = params.get("model_task", "omat24") or None
    # The modals of most models are lower case (omat24, mpa, ...), those of 7net-mf-0 are upper case (PBE, R2SCAN)
    candidates = [None] if modal is None else list(dict.fromkeys([modal.lower(), modal, modal.upper()]))
    for i, candidate in enumerate(candidates):
        try:
            return SevenNetCalculator(model=model_name, modal=candidate, device=device)
        except ValueError as e:
            if "unknown modal" not in str(e) or i == len(candidates) - 1:
                raise
    raise ValueError(f"No model found for model_name {model_name}, candidates {candidates}")
