"""Implementation of the MACE MLIP."""

from moltensaltcalc.registry import register_model


class _PolarCalculator:
    """MACE-POLAR models need the total charge, the spin multiplicity, and the external field in ``atoms.info``.

    The wrapper sets neutral, non-spin-polarised defaults (charge 0, spin multiplicity 1, no field) before every calculation.
    """

    def __init__(self, calc):
        """init"""
        self._calc = calc

    def __getattr__(self, name):
        return getattr(self._calc, name)

    @staticmethod
    def _prepare(atoms):
        """Prepare initial charge and spin"""
        atoms.info.setdefault("charge", 0)
        atoms.info.setdefault("spin", 1)
        atoms.info.setdefault("external_field", [0.0, 0.0, 0.0])

    def calculate(self, atoms=None, properties=None, system_changes=None):
        """Update charge and spin"""
        self._prepare(atoms)
        return self._calc.calculate(atoms, properties, system_changes)

    def get_property(self, name, atoms=None, allow_calculation=True):
        """Return the selected property"""
        self._prepare(atoms)
        return self._calc.get_property(name, atoms, allow_calculation)


@register_model(
    "mace",
    metadata={
        "model_path": {
            "type": "str",
            "choices": ["small", "medium", "large"],
            "description": "Name of a MACE-POLAR model (polar-1-s, polar-1-m, polar-1-l), or path to a local file path (e.g. mace_models_custom/mace-mh-0.model), an URL or a string specifier ('small', 'medium' or 'large'). Models can be downloaded from https://github.com/ACEsuit/mace-foundations. If either of 'small', 'medium' or 'large' are provided, the respective model is downloaded from figshare.",
            "default": "https://github.com/ACEsuit/mace-foundations/releases/download/mace_omat_0/mace-omat-0-medium.model?raw=true",
        },
        "model_task": {
            "type": "str",
            "choices": [
                "omat_pbe",
                "omol",
                "spice_wB97M",
                "rgd1_b3lyp",
                "oc20_usemppbe",
                "matpes_r2scan",
                "default",
            ],
            "description": "Task head used by the model (depend on the provided model file, see https://github.com/acesuit/mace#pretrained-foundation-models).",
            "default": "omat_pbe",
        },
    },
)
def _build(params, device):
    """Import and build the MACE MLIP."""
    from mace.calculators import mace_mp

    model_path = str(params.get("model_path", ""))
    if model_path.lower().startswith("polar-"):  # MACE-POLAR-1 S / M / L
        from mace.calculators import mace_polar

        return _PolarCalculator(mace_polar(model=model_path.lower(), device=device))

    return mace_mp(
        model=params.get(
            "model_path",
            "https://github.com/ACEsuit/mace-foundations/releases/download/mace_omat_0/mace-omat-0-medium.model?raw=true",
        ),
        head=params.get("model_task", "default"),
        device=device,
    )
