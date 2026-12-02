# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (C) 2025 CESBIO / Centre National d'Etudes Spatiales
"""
Module containing functions to convert variables
used to prepare data for STIC model
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

from sweat.stic.constant import KELVIN_CST


def convert_kelvin_to_celsius(lst: npt.ArrayLike) -> npt.NDArray:
    """
    Converting from Kelvin to Celsius degree

    Parameters
    ----------
    lst: np.array_like
        Temperature in kelvin

    Returns
    -------
    lst: np.array
        Temperature in Celsius
    """
    return np.array(lst) - KELVIN_CST


def convert_celsius_to_kelvin(lst: npt.ArrayLike) -> npt.NDArray:
    """
    Converting from Celsius to Kelvin degree

    Parameters
    ----------
    lst: np.array_like
        Temperature in kelvin

    Returns
    -------
    lst: np.array
        Temperature in Celsius
    """
    return np.array(lst) + KELVIN_CST


def convert_to_rh(
    t2m: npt.ArrayLike, d2m: npt.ArrayLike, b: float = 17.625, c: float = 243.04
) -> npt.NDArray:
    """
    Converting 2m air temperature and dewpoint temperature
    to relative humidity in percentage.

    Notes
    -----
    The relative humidity is calculated from air temperature and
    dew-point temperature with the following formula:

    $$
    RH = 100 \\times e^{bc\\frac{T_{D} - T_{a}}{\\left( T_{D} + c \\right)
    \\left( c + T_{a} \\right)}}
    $$

    with b and c coefficient values are provided by
    Alduchov, O. A., and R. E. Eskridge, 1996:
    Improved Magnus Form Approximation of Saturation Vapor Pressure.
    J. Appl. Meteor. Climatol., 35, 601-609

    Parameters
    ----------
    t2m: np.array_like
        2m air temperature (in Celsius)
    d2m : np.array_like
        dewpoint temperature (in Celsius)
    b : float
        Parameter
    C : float
        Parameter

    Returns
    -------
    rh: np.array
        Relative humidity in percentage
    """
    # Converting from dewpoint temperature to rh (0-1)
    rh = np.exp(
        b
        * c
        * (np.array(d2m) - np.array(t2m))
        / ((c + np.array(d2m)) * (c + np.array(t2m)))
    )
    rh = np.clip(rh, 0.0, 1.0)
    # Return in percentage
    return rh * 100
