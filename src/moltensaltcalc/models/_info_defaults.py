"""Wrapper that sets default entries of ``atoms.info`` before every calculation.

Several models (MACE-POLAR, the Orb OMol / OrbMol models, DPA-3 models with a charge/spin embedding) need the total charge and the spin
multiplicity (or an external field) of the system in ``atoms.info``. The wrapper sets neutral, non-spin-polarised defaults that the
user can override by setting the entries in ``atoms.info`` before the calculation.
"""


class InfoDefaultsCalculator:
    """Delegates to a calculator after ``atoms.info.setdefault(key, value)`` for all given defaults."""

    def __init__(self, calc, defaults: dict):
        self._calc = calc
        self._defaults = defaults

    def __getattr__(self, name):
        return getattr(self._calc, name)

    def _prepare(self, atoms):
        if atoms is not None:
            for key, value in self._defaults.items():
                atoms.info.setdefault(key, value)

    def calculate(self, atoms=None, properties=None, system_changes=None):
        """Calculate properties"""
        self._prepare(atoms)
        return self._calc.calculate(atoms, properties, system_changes)

    def get_property(self, name, atoms=None, allow_calculation=True):
        """Return properties"""
        self._prepare(atoms)
        return self._calc.get_property(name, atoms, allow_calculation)

    def get_potential_energy(self, atoms=None, force_consistent=False):
        """Return the potential energies"""
        self._prepare(atoms)
        return self._calc.get_potential_energy(atoms, force_consistent)
