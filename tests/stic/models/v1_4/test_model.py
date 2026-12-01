# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (C) 2025 CESBIO / Centre National d'Etudes Spatiales


import numpy as np
import pytest

from sweat.stic.models.v1_4.model import (
    run_batch_init_stic_model,
    run_batch_stic_model,
    run_stic_model,
    run_stic_model_pixel,
)


@pytest.mark.unit
@pytest.mark.parametrize(
    (
        "lst",
        "ta",
        "td",
        "rh",
        "fc",
        "lai",
        "rn",
        "ln",
        "nir",
        "swir",
        "vari_green",
        "gli",
        "ndvi",
        "gndvi",
        "msavi",
        "emis",
        "local_time",
        "threshold",
        "nb_steps",
        "le_expected",
        "ef_expected",
        "e_interception_expected",
        "e_soil_expected",
        "t_expected",
        "converged_expected",
        "stressed_expected",
        "e0_flags_expected",
        "t0d_flags_expected",
    ),
    [
        pytest.param(
            34.35,
            31.575,
            20.51,
            52.0,
            0.54,
            1.61,
            529.72,
            -89.6,
            0.336,
            0.226,
            0.112,
            0.0,
            0.5,
            0.46,
            0.02,
            0.98,
            38440,
            0.01,
            15,
            422.30,
            0.83,
            68.33,
            45.11,
            308.86,
            True,
            False,
            False,
            False,
            id="nominal case",
        ),
    ],
)
def test_run_stic_model_pixel(
    lst,
    ta,
    td,
    rh,
    fc,
    lai,
    rn,
    ln,
    nir,
    swir,
    vari_green,
    gli,
    ndvi,
    gndvi,
    msavi,
    emis,
    local_time,
    threshold,
    nb_steps,
    le_expected,
    ef_expected,
    e_interception_expected,
    e_soil_expected,
    t_expected,
    converged_expected,
    stressed_expected,
    e0_flags_expected,
    t0d_flags_expected,
) -> None:
    """
    Test function for STIC model calculation function for a single pixel
    """
    (
        le,
        _,
        ef,
        e_interception,
        e_soil,
        t,
        _,
        _,
        _,
        _,
        _,
        converged,
        stressed,
        e0_flags,
        t0d_flags,
    ) = run_stic_model_pixel(
        lst,
        ta,
        td,
        rh,
        fc,
        lai,
        rn,
        ln,
        nir,
        swir,
        vari_green,
        gli,
        ndvi,
        gndvi,
        msavi,
        emis,
        local_time,
        threshold,
        nb_steps,
        debug=False,
    )
    np.testing.assert_almost_equal(le, le_expected, decimal=2)
    np.testing.assert_almost_equal(ef, ef_expected, decimal=2)
    np.testing.assert_almost_equal(
        e_interception, e_interception_expected, decimal=2
    )
    np.testing.assert_almost_equal(e_soil, e_soil_expected, decimal=2)
    np.testing.assert_almost_equal(t, t_expected, decimal=2)
    np.testing.assert_equal(converged, converged_expected)
    np.testing.assert_equal(stressed, stressed_expected)
    np.testing.assert_equal(e0_flags, e0_flags_expected)
    np.testing.assert_equal(t0d_flags, t0d_flags_expected)


@pytest.mark.unit
@pytest.mark.parametrize(
    (
        "lst",
        "ta",
        "td",
        "rh",
        "fc",
        "lai",
        "rn",
        "ln",
        "nir",
        "swir",
        "vari_green",
        "gli",
        "ndvi",
        "gndvi",
        "msavi",
        "emis",
        "local_time",
        "valid",
        "threshold",
        "nb_steps",
        "le_expected",
        "ef_expected",
        "e_interception_expected",
        "e_soil_expected",
        "t_expected",
        "converged_expected",
        "stressed_expected",
        "e0_flags_expected",
        "t0d_flags_expected",
    ),
    [
        pytest.param(
            np.full((2, 2), 34.35, dtype=np.float32),
            np.full((2, 2), 31.575, dtype=np.float32),
            np.full((2, 2), 20.51, dtype=np.float32),
            np.full((2, 2), 52.0, dtype=np.float32),
            np.full((2, 2), 0.54, dtype=np.float32),
            np.full((2, 2), 1.61, dtype=np.float32),
            np.full((2, 2), 529.72, dtype=np.float32),
            np.full((2, 2), -89.6, dtype=np.float32),
            np.full((2, 2), 0.336, dtype=np.float32),
            np.full((2, 2), 0.226, dtype=np.float32),
            np.full((2, 2), 0.112, dtype=np.float32),
            np.full((2, 2), 0.0, dtype=np.float32),
            np.full((2, 2), 0.5, dtype=np.float32),
            np.full((2, 2), 0.46, dtype=np.float32),
            np.full((2, 2), 0.02, dtype=np.float32),
            np.full((2, 2), 0.98, dtype=np.float32),
            np.full((2, 2), 38440, dtype=np.float32),
            np.ones((2, 2), dtype=np.int64),
            0.01,
            15,
            np.full((2, 2), 422.30, dtype=np.float32),
            np.full((2, 2), 0.83, dtype=np.float32),
            np.full((2, 2), 68.33, dtype=np.float32),
            np.full((2, 2), 45.11, dtype=np.float32),
            np.full((2, 2), 308.86, dtype=np.float32),
            np.full((2, 2), True, dtype=bool),
            np.full((2, 2), False, dtype=bool),
            np.full((2, 2), False, dtype=bool),
            np.full((2, 2), False, dtype=bool),
            id="nominal case",
        ),
    ],
)
def test_run_stic_model(
    lst,
    ta,
    td,
    rh,
    fc,
    lai,
    rn,
    ln,
    nir,
    swir,
    vari_green,
    gli,
    ndvi,
    gndvi,
    msavi,
    emis,
    local_time,
    valid,
    threshold,
    nb_steps,
    le_expected,
    ef_expected,
    e_interception_expected,
    e_soil_expected,
    t_expected,
    converged_expected,
    stressed_expected,
    e0_flags_expected,
    t0d_flags_expected,
) -> None:
    """
    Test function for STIC model calculation function (raster mode)
    """
    (
        le,
        _,
        ef,
        e_interception,
        e_soil,
        t,
        _,
        _,
        _,
        _,
        _,
        cv,
        st,
        e0_flags,
        t0d_flags,
    ) = run_stic_model(
        lst,
        ta,
        td,
        rh,
        fc,
        lai,
        rn,
        ln,
        nir,
        swir,
        vari_green,
        gli,
        ndvi,
        gndvi,
        msavi,
        emis,
        local_time,
        valid,
        threshold,
        nb_steps,
    )
    np.testing.assert_almost_equal(le, le_expected, decimal=2)
    np.testing.assert_almost_equal(ef, ef_expected, decimal=2)
    np.testing.assert_almost_equal(
        e_interception, e_interception_expected, decimal=2
    )
    np.testing.assert_almost_equal(e_soil, e_soil_expected, decimal=2)
    np.testing.assert_almost_equal(t, t_expected, decimal=2)
    np.testing.assert_equal(cv, converged_expected)
    np.testing.assert_equal(st, stressed_expected)
    np.testing.assert_equal(e0_flags, e0_flags_expected)
    np.testing.assert_equal(t0d_flags, t0d_flags_expected)


@pytest.mark.unit
@pytest.mark.parametrize(
    (
        "data",
        "threshold",
        "nb_steps",
        "le_expected",
        "ef_expected",
    ),
    [
        pytest.param(
            np.array(
                [
                    [
                        34.35,
                        31.575,
                        20.51,
                        52.0,
                        0.54,
                        1.61,
                        529.72,
                        -89.6,
                        0.336,
                        0.226,
                        0.112,
                        0.0,
                        0.5,
                        0.46,
                        0.02,
                        0.98,
                        38440,
                    ]
                ],
                dtype=np.float32,
            ),
            0.01,
            15,
            422.30,
            0.83,
            id="nominal case",
        ),
    ],
)
def test_run_batch_stic_model(
    data,
    threshold,
    nb_steps,
    le_expected,
    ef_expected,
) -> None:
    """
    Test function for STIC model calculation function (batch mode)
    """
    res = run_batch_stic_model(data, threshold, nb_steps, debug=False)
    assert res.shape == (1, 15)
    np.testing.assert_almost_equal(res[0, 0], le_expected, decimal=2)
    np.testing.assert_almost_equal(res[0, 2], ef_expected, decimal=2)


@pytest.mark.unit
@pytest.mark.parametrize(
    (
        "data",
        "le_expected",
    ),
    [
        pytest.param(
            np.array(
                [
                    [
                        34.35,
                        31.575,
                        20.51,
                        52.0,
                        0.54,
                        1.61,
                        529.72,
                        -89.6,
                        0.336,
                        0.226,
                        0.112,
                        0.0,
                        0.5,
                        0.46,
                        0.02,
                        0.98,
                        38440,
                    ]
                ],
                dtype=np.float32,
            ),
            417.97,
            id="nominal case",
        ),
    ],
)
def test_run_batch_init_model(
    data,
    le_expected,
) -> None:
    """
    Test function for STIC model calculation function (init only)
    """
    res = run_batch_init_stic_model(data, debug=False)
    assert res.shape == (1, 25)
    np.testing.assert_almost_equal(res[0, 0], le_expected, decimal=2)
