"""Recharge-aware battery model (paper Section IV).

The MATLAB code in this folder does NOT implement the battery model.  It
only hard-codes active-agent changes at fixed iteration numbers (e.g. removing
agent 3 after step 15).  The paper describes a more principled model in which
agents leave service automatically when their remaining range is insufficient
to complete another coverage cycle and return to a charging station.

This module adds that model.  The interface is compatible with the rest of the
simulation: the BatteryController mutates an AgentTeam's active_agents list
and augments the cost function for returning/charging agents.

Reference: paper Section IV, Equations (10)-(13)
  H_i = alpha_i * integral( (d_w(p_i,q)/v_i)^2 phi(q) dq )
        + (1 - alpha_i) * d_w(p_i, s_i)^2

where alpha_i = 1 when the agent is serving and alpha_i = 0 when it is
returning to its charging station s_i.
"""

from __future__ import annotations

import numpy as np

from .environment import AgentTeam, BatteryModel
from .geodesic import GeodesicGraph


class BatteryController:
    """Manages the battery lifecycle of an AgentTeam.

    Call ``update_before_partition`` at the start of each step to determine
    which agents are active.  Call ``update_after_motion`` after the motion
    step to deduct travel from remaining battery.
    """

    def __init__(self, team: AgentTeam, battery: BatteryModel,
                 geodesic: GeodesicGraph) -> None:
        self.team = team
        self.battery = battery
        self.geodesic = geodesic

    def update_before_partition(self, dt: float = 1.0) -> None:
        """Advance battery state and update team.active_agents for this step.

        State transitions:
        - CHARGING → SERVING when fully recharged.
        - SERVING → RETURNING when remaining battery ≤ distance to station +
          return margin (agent cannot safely make another full service cycle).
        """
        assert self.battery.status is not None
        assert self.battery.charge_rates is not None

        active: list[int] = []
        n = self.team.n_agents

        for i in range(n):
            status = int(self.battery.status[i])

            if status == BatteryModel.CHARGING:
                # Recharge
                self.battery.remaining[i] = min(
                    self.battery.capacities[i],
                    self.battery.remaining[i] + self.battery.charge_rates[i] * dt,
                )
                if self.battery.remaining[i] >= self.battery.capacities[i] - 1e-9:
                    self.battery.status[i] = BatteryModel.SERVING
                    active.append(i)
                # Still charging → not active

            elif status == BatteryModel.RETURNING:
                # Not serving; heading to station
                pass

            else:  # SERVING
                station_dist = self.geodesic.distance(
                    self.team.positions[i], self.battery.stations[i]
                )
                if self.battery.remaining[i] <= station_dist + self.battery.return_margin:
                    self.battery.status[i] = BatteryModel.RETURNING
                else:
                    active.append(i)

        self.team.active_agents = np.asarray(active, dtype=int)

    def update_after_motion(self, previous_positions: np.ndarray) -> None:
        """Deduct travel distance from battery and check for arrival at station.

        Parameters
        ----------
        previous_positions : (n_agents, 2) positions before this step.
        """
        assert self.battery.status is not None
        current = self.team.positions
        n = self.team.n_agents

        for i in range(n):
            status = int(self.battery.status[i])
            traveled = self.geodesic.distance(previous_positions[i], current[i])

            if status in (BatteryModel.SERVING, BatteryModel.RETURNING):
                self.battery.remaining[i] = max(0.0, self.battery.remaining[i] - traveled)

            if status == BatteryModel.RETURNING:
                if float(np.linalg.norm(current[i] - self.battery.stations[i])) < 1e-6:
                    self.battery.status[i] = BatteryModel.CHARGING

    def override_targets_for_returning(
        self, targets: np.ndarray
    ) -> np.ndarray:
        """Replace targets with charging-station positions for returning agents.

        Serving agents keep their centroid targets.  Returning/charging agents
        have their target replaced by their station.

        Parameters
        ----------
        targets : (n_agents, 2)

        Returns
        -------
        (n_agents, 2) modified targets.
        """
        assert self.battery.status is not None
        out = targets.copy()
        for i in range(self.team.n_agents):
            if self.battery.status[i] in (BatteryModel.RETURNING, BatteryModel.CHARGING):
                out[i] = self.battery.stations[i]
        return out

    def returning_cost(self, agent_id: int) -> float:
        """Return (1 - alpha_i) * d_w(p_i, s_i)^2 for an inactive agent.

        Used to include non-serving agents in the total cost display.
        """
        assert self.battery.status is not None
        if self.battery.status[agent_id] in (BatteryModel.RETURNING,
                                              BatteryModel.CHARGING):
            d = self.geodesic.distance(
                self.team.positions[agent_id],
                self.battery.stations[agent_id],
            )
            return d ** 2
        return 0.0
