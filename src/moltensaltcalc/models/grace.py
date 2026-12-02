"""Implementation of the GRACE MLIP."""

from moltensaltcalc.registry import register_model


@register_model(
    "grace",
    metadata={
        "model_name": {
            "type": "str",
            "description": "Name of any GRACE foundation model of the tensorpotential package (e.g. 'GRACE-2L-OAM', 'GRACE-FS-OMAT', 'GRACE-2L-SMAX-OMAT-large', 'GRACE-1L-OMAT-large-ft-E-fp64'), see tensorpotential.calculator.foundation_models.MODELS_NAME_LIST. If given, model_size, num_layers and model_task are ignored.",
            "default": None,
        },
        "model_size": {
            "type": "str",
            "choices": ["small", "medium", "large"],
            "description": "Size of the GRACE model.",
            "default": "small",
        },
        "num_layers": {
            "type": "int",
            "choices": [1, 2, 3],
            "description": "Number of message-passing layers.",
            "default": 1,
        },
        "model_task": {
            "type": "str",
            "choices": ["oam", "omat"],
            "description": "Task the model is trained for.",
            "default": "omat",
        },
    },
)
def _build(params, device):
    """Import and build the GRACE MLIP."""
    from tensorpotential.calculator.foundation_models import (
        GRACEModels,
        grace_fm,
    )

    if params.get("model_name"):
        name = params["model_name"]
        try:
            model = GRACEModels[name.replace("-", "_")]
        except KeyError:
            try:
                model = GRACEModels[name.upper().replace("-", "_")]
            except KeyError as e:
                raise ValueError(f"Unknown GRACE model '{name}'. Known models: {list(GRACEModels.__members__)}") from e
        return grace_fm(model, device=device)

    size = params.get("model_size", "small").lower()
    layers = params.get("num_layers", 1)
    task = params.get("model_task", "omat").lower()

    mapping = {
        ("omat", "small", 1): GRACEModels.GRACE_1L_OMAT,  # type: ignore
        ("omat", "small", 2): GRACEModels.GRACE_2L_OMAT,  # type: ignore
        ("omat", "medium", 1): GRACEModels.GRACE_1L_OMAT_medium_base,  # type: ignore
        ("omat", "medium", 2): GRACEModels.GRACE_2L_OMAT_medium_base,  # type: ignore
        ("omat", "large", 1): GRACEModels.GRACE_1L_OMAT_large_base,  # type: ignore
        ("omat", "large", 2): GRACEModels.GRACE_2L_OMAT_large_base,  # type: ignore
        ("omat", "large", 3): GRACEModels.GRACE_3L_OMAT_large,  # type: ignore
        ("oam", "small", 1): GRACEModels.GRACE_1L_OAM,  # type: ignore
        ("oam", "small", 2): GRACEModels.GRACE_2L_OAM,  # type: ignore
        ("oam", "medium", 1): GRACEModels.GRACE_1L_OMAT_medium_ft_AM,  # type: ignore
        ("oam", "medium", 2): GRACEModels.GRACE_2L_OMAT_medium_ft_AM,  # type: ignore
        ("oam", "large", 1): GRACEModels.GRACE_1L_OMAT_large_ft_AM,  # type: ignore
        ("oam", "large", 2): GRACEModels.GRACE_2L_OMAT_large_ft_AM,  # type: ignore
        ("oam", "large", 3): GRACEModels.GRACE_3L_OMAT_large_ft_AM,  # type: ignore
    }
    try:
        model = mapping[(task, size, int(layers))]
    except KeyError as e:
        raise ValueError(f"Unknown model parameters: {params}. Known parameters: {list(mapping.keys())}") from e

    return grace_fm(model, device=device)
