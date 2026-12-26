import numpy as np
import pytest

from knode_drone import DroneParams, Effects, Flight, NominalModel, RealModel, fly, replay
from knode_drone.trajectories import MANEUVERS, reference

P = DroneParams()
HOVER = np.full(4, P.hover_command)


def test_same_trajectory_near_hover_with_effects_off():
    small = ((0.05, 0.2, 0), (0.05, 0.2, 0), (0.02, 0.2, 0))
    real = fly(RealModel(effects=Effects.none()), small, 5)
    pure = replay(NominalModel(), real.command, real.state[0])
    travelled = np.ptp(real.state[:, :2], axis=0).max()
    gap = np.abs(real.state[:, :3] - pure.state[:, :3]).max()
    assert gap < 0.1 * travelled


def test_thrust_error_grows_away_from_hover_on_full_battery():
    real, pure = RealModel(), NominalModel()
    for sign in (1, -1):
        offsets = sign * np.linspace(0, 0.3, 7)
        u = P.hover_command + offsets
        error = np.abs(real.static_thrust(u) - pure.static_thrust(u))
        assert error[0] < 1e-9
        assert np.all(np.diff(error) > 0)


def test_thrust_drops_with_charge_only_in_real_model():
    real, pure = RealModel(), NominalModel()
    r, n = [], []
    for soc in (1.0, 0.8, 0.6, 0.4, 0.2, 0.05):
        real.reset(soc)
        pure.reset(soc)
        r.append(real.static_thrust(HOVER)[0])
        n.append(pure.static_thrust(HOVER)[0])
    assert np.all(np.diff(r) < 0)
    assert r[-1] < 0.8 * r[0]
    assert np.ptp(n) == 0


def _step(model, command, n=1, vel=(0, 0, 0)):
    for _ in range(n):
        out = model.step(command, np.eye(3), np.array(vel, float), np.zeros(3), 0.001)
    return out


def test_battery_switch():
    on, off = RealModel(), RealModel(effects=Effects(battery=False))
    for m in (on, off):
        _step(m, HOVER, 2000)
    assert on.soc < 1 and off.soc == 1
    assert off.voltage == P.v_ref


def test_saturation_switch():
    over = np.full(4, 1.2)
    assert RealModel().static_thrust(over)[0] == pytest.approx(P.max_thrust)
    unlimited = RealModel(effects=Effects(saturation=False))
    assert unlimited.static_thrust(over)[0] == pytest.approx(1.44 * P.max_thrust)


def test_motor_lag_switch():
    full = np.ones(4)
    lag = RealModel(effects=Effects(battery=False))
    instant = RealModel(effects=Effects(battery=False, motor_lag=False))
    _step(lag, full)
    _step(instant, full)
    assert lag.thrusts[0] < 0.6 * P.max_thrust
    assert instant.thrusts[0] == pytest.approx(P.max_thrust)
    _step(lag, full, 300)  # dieci costanti di tempo
    assert lag.thrusts[0] == pytest.approx(P.max_thrust, rel=1e-3)


def test_drag_switch():
    force, _ = _step(RealModel(), HOVER, vel=(2, 0, 0))
    assert force[0] == pytest.approx(-2 * P.drag_lin)
    force, _ = _step(RealModel(effects=Effects(drag=False)), HOVER, vel=(2, 0, 0))
    assert force[0] == 0


def test_internal_resistance_makes_voltage_sag_under_load():
    assert P.loaded_voltage(0.8, 300) < P.loaded_voltage(0.8, 100) < P.open_circuit_voltage(0.8)


@pytest.mark.parametrize("maneuver", MANEUVERS)
@pytest.mark.parametrize("soc", [1.0, 0.3])
def test_controller_tracks_every_maneuver(maneuver, soc):
    flight = fly(RealModel(), maneuver, 8, soc)
    ref = np.array([reference(maneuver, t)[0] for t in flight.time])
    error = np.linalg.norm(flight.state[:, :3] - ref, axis=1)
    assert error[1000:].max() < 0.5


def test_real_drone_needs_more_command_as_battery_drains():
    full, low = (fly(RealModel(), "hover", 6, soc).command[-250:].mean() for soc in (1.0, 0.2))
    assert low > full + 0.03


def test_flight_roundtrip(tmp_path):
    flight = fly(RealModel(), "circle", 0.2)
    flight.save(tmp_path / "f.npz")
    again = Flight.load(tmp_path / "f.npz")
    assert np.array_equal(flight.state, again.state)
    assert again.voltage.shape == again.time.shape
