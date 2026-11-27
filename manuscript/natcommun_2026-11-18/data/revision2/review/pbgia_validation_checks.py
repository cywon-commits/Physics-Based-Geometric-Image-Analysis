"""Independent checks of specific statements in the supplied PBGIA draft.

These are algebraic counterexamples, not a reproduction of the authors' code.
Run with Python and NumPy. All parameters are dimensionless lattice units.
"""
import json
import math
from pathlib import Path

import numpy as np


def main():
    results = {}

    # S6: a centered periodic difference is skew-adjoint.
    count = 8
    gradient = np.zeros((count, count))
    for i in range(count):
        gradient[i, (i + 1) % count] = 0.5
        gradient[i, (i - 1) % count] = -0.5
    zero = np.zeros_like(gradient)
    claimed_reciprocal = np.block([[zero, gradient], [-gradient.T, zero]])
    corrected_reciprocal = np.block([[zero, gradient], [gradient.T, zero]])
    assert np.allclose(gradient.T, -gradient)
    assert not np.allclose(claimed_reciprocal, claimed_reciprocal.T)
    assert np.allclose(corrected_reciprocal, corrected_reciprocal.T)
    results['S6'] = {
        'printed_reciprocal_symmetry_error': float(np.max(np.abs(claimed_reciprocal - claimed_reciprocal.T))),
        'corrected_reciprocal_symmetry_error': float(np.max(np.abs(corrected_reciprocal - corrected_reciprocal.T))),
    }

    # S15: the quadratic area coefficient of a parallel sphere is 4*pi.
    radius, offset = 8.0, 1.0
    sphere_exact = 4 * math.pi * (radius + offset) ** 2
    printed = 4 * math.pi * radius ** 2 + 8 * math.pi * radius * offset + 2 * math.pi * offset ** 2
    corrected = 4 * math.pi * radius ** 2 + 8 * math.pi * radius * offset + 4 * math.pi * offset ** 2
    assert math.isclose(sphere_exact, corrected)
    assert not math.isclose(sphere_exact, printed)
    results['S15'] = {'sphere_exact': sphere_exact, 'printed_formula': printed, 'corrected_formula': corrected}

    # Eq3/S12: actual stated EDT initialization is not the Ising limit.
    # For one isolated positive pixel, its four axial neighbors have xi=-1.
    neighbor_scalar = -math.tanh(1 / 2.3)
    scalar_field = 4 * neighbor_scalar + 2
    assert scalar_field > 0
    results['isolated_pixel_first_update'] = {
        'neighbor_s': neighbor_scalar,
        'H_s_at_isolated_positive_pixel_J1_h2': scalar_field,
        'pixel_keeps_positive_sign': True,
    }

    # Eq6: an exact synchronous 2-cycle at J=D=1,h=2 in 2D.
    yy, xx = np.indices((8, 8))
    source = np.where((xx + yy) % 2 == 0, 1.0, -1.0)
    scalar = source.copy()
    states = [scalar.copy()]
    for _ in range(4):
        grad_x = (np.roll(scalar, -1, 1) - np.roll(scalar, 1, 1)) / 2
        grad_y = (np.roll(scalar, -1, 0) - np.roll(scalar, 1, 0)) / 2
        assert np.all(grad_x == 0) and np.all(grad_y == 0)
        neighbor_sum = sum(np.roll(scalar, shift, axis) for axis in (0, 1) for shift in (-1, 1))
        scalar_field = neighbor_sum + 2 * source
        scalar = scalar_field / np.abs(scalar_field)
        states.append(scalar.copy())
    assert np.array_equal(states[0], states[2])
    assert np.array_equal(states[1], -states[0])
    results['synchronous_checkerboard'] = {
        'correlation_s_with_source_per_step': [float(np.mean(s * source)) for s in states],
        'bulk_linearized_lambda': 4 / 6,
        'converges': False,
    }

    # S32: source averaging does not commute with normalized alignment.
    transverse_field, scalar_neighbor_sum, h, gray = 4.0, 0.0, 2.0, 0.25
    def one_step_scalar(f):
        hs = scalar_neighbor_sum + h * f
        return hs / math.sqrt(transverse_field ** 2 + hs ** 2)
    continuous = one_step_scalar(2 * gray - 1)
    threshold_average = gray * one_step_scalar(1) + (1 - gray) * one_step_scalar(-1)
    assert not math.isclose(continuous, threshold_average)
    results['S32_nonlinearity'] = {'continuous_source_scalar': continuous, 'threshold_stack_mean_scalar': threshold_average}

    # S25: analytic bounded smooth complex field with the same pair distance.
    # q0=exp(-r^2/(2L^2))*[(r^2-a^2)+2*i*a*y].  Gaussian convolution:
    # positive envelope * [mu^2*r^2+2*tau^2-a^2+2*i*a*mu*y],
    # tau^2=sigma^2*L^2/(L^2+sigma^2), mu=L^2/(L^2+sigma^2).
    # Thus sigma_c^2=a^2*L^2/(2*L^2-a^2), if 2L^2>a^2.
    a, length = 1.0, 1.0
    distance = 2 * a
    sigma_c = math.sqrt(a * a * length * length / (2 * length * length - a * a))
    results['S25_pair_counterexample'] = {
        'distance': distance,
        'sigma_c': sigma_c,
        'sigma_c_over_distance': sigma_c / distance,
        'draft_special_profile_ratio': 0.4413,
        'scope': 'Refutes universality from Gaussian convolution alone; does not reproduce the PBGIA texture benchmark.',
    }

    print(json.dumps(results, ensure_ascii=False, indent=2))
    Path(__file__).with_name('pbgia_validation_results.json').write_text(
        json.dumps(results, ensure_ascii=False, indent=2), encoding='utf-8'
    )


if __name__ == '__main__':
    main()
