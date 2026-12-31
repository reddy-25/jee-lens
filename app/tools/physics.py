"""Units (pint) and CODATA constants for the physics and chemistry solvers."""

from __future__ import annotations

from functools import lru_cache
from typing import Any

import pint

from app.tools.base import Tool, ToolError

# Name -> pint expression. Values come from the installed pint release (pint 0.26: CODATA 2022).
CONSTANTS: dict[str, str] = {
    "speed_of_light": "speed_of_light",
    "planck_constant": "planck_constant",
    "reduced_planck_constant": "reduced_planck_constant",
    "elementary_charge": "elementary_charge",
    "electron_mass": "electron_mass",
    "proton_mass": "proton_mass",
    "neutron_mass": "neutron_mass",
    "atomic_mass_unit": "atomic_mass_constant",
    "avogadro_constant": "avogadro_constant",
    "boltzmann_constant": "boltzmann_constant",
    "gas_constant": "molar_gas_constant",
    "faraday_constant": "faraday_constant",
    "gravitational_constant": "gravitational_constant",
    "standard_gravity": "standard_gravity",
    "vacuum_permittivity": "vacuum_permittivity",
    "vacuum_permeability": "vacuum_permeability",
    "coulomb_constant": "1 / (4 * pi * vacuum_permittivity)",
    "stefan_boltzmann_constant": "stefan_boltzmann_constant",
    "rydberg_constant": "rydberg_constant",
    "bohr_radius": "bohr_radius",
    "electron_volt": "electron_volt",
    "standard_atmosphere": "standard_atmosphere",
}


@lru_cache(maxsize=1)
def _ureg() -> pint.UnitRegistry:
    return pint.UnitRegistry()


def _constant(name: str) -> Any:
    key = name.strip().lower().replace(" ", "_")
    if key not in CONSTANTS:
        raise ToolError(f"unknown constant {name!r}; known: {', '.join(sorted(CONSTANTS))}")
    expr = CONSTANTS[key]
    if key == "wien_constant":
        return _ureg().Quantity(2.897771955e-3, "meter * kelvin")
    return _ureg()(expr).to_base_units()


def constants_tool() -> Tool:
    async def run(name: str) -> dict[str, Any]:
        q = _constant(name)
        return {
            "name": name,
            "value": float(q.magnitude),
            "unit": f"{q.units:~P}",
            "source": f"CODATA via pint {pint.__version__}",
        }

    return Tool(
        name="physical_constant",
        description=(
            "Look up a CODATA physical constant in SI units: speed_of_light, planck_constant, "
            "elementary_charge, electron_mass, proton_mass, avogadro_constant, boltzmann_constant, gas_constant, "
            "faraday_constant, gravitational_constant, vacuum_permittivity, vacuum_permeability, coulomb_constant, "
            "stefan_boltzmann_constant, rydberg_constant, bohr_radius, electron_volt. Prefer values the question gives."
        ),
        parameters={
            "type": "object",
            "properties": {"name": {"type": "string", "description": "constant name, e.g. planck_constant"}},
            "required": ["name"],
        },
        handler=run,
        tags=("physics", "chemistry"),
    )


def units_tool() -> Tool:
    async def run(value: float, from_unit: str, to_unit: str) -> dict[str, Any]:
        ureg = _ureg()
        try:
            q = ureg.Quantity(float(value), from_unit).to(to_unit)
        except (pint.errors.DimensionalityError, pint.errors.UndefinedUnitError, ValueError) as exc:
            raise ToolError(str(exc)) from exc
        return {"value": float(q.magnitude), "unit": to_unit, "input": f"{value} {from_unit}"}

    return Tool(
        name="unit_convert",
        description=(
            "Convert a quantity between units with pint and catch dimension mistakes, e.g. 72 km/h to m/s, "
            "1 eV to joule, 760 mmHg to Pa, 1 atm*L to joule, 300 K to degC, 5 gram/cm**3 to kg/m**3."
        ),
        parameters={
            "type": "object",
            "properties": {
                "value": {"type": "number"},
                "from_unit": {"type": "string", "description": "e.g. km/hour"},
                "to_unit": {"type": "string", "description": "e.g. m/s"},
            },
            "required": ["value", "from_unit", "to_unit"],
        },
        handler=run,
        tags=("physics", "chemistry"),
    )


def dimensions_tool() -> Tool:
    async def run(expression: str) -> dict[str, Any]:
        ureg = _ureg()
        try:
            q = ureg(expression)
        except Exception as exc:
            raise ToolError(f"cannot parse {expression!r}: {exc}") from exc
        if not isinstance(q, pint.Quantity):
            return {"expression": expression, "dimensionless": True}
        base = q.to_base_units()
        return {
            "expression": expression,
            "dimensionality": str(q.dimensionality),
            "si_value": float(base.magnitude),
            "si_unit": f"{base.units:~P}",
        }

    return Tool(
        name="dimensions",
        description=(
            "Dimensional analysis of a unit expression with pint, e.g. 'newton * meter / second' or "
            "'planck_constant * speed_of_light / (1 nm)'. Returns dimensionality and the SI value; use it to "
            "check that a formula has the right units."
        ),
        parameters={
            "type": "object",
            "properties": {"expression": {"type": "string"}},
            "required": ["expression"],
        },
        handler=run,
        tags=("physics",),
    )
