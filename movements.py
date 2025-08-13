from sys import exit
from abc import ABC, abstractmethod
from dataclasses import dataclass
from functools import partial
import robotic as ry
import numpy as np
import robotutils as ru
from movementABC import Movement


@dataclass
class ApproachFromAboveParameters:
    target_name: str = "goal"
    objective_order: int = 2
    min_distance_final_approach: float = .1
    safety_distance: float = 0.025
    match_rotation: bool = True
    break_before_final_approach: bool = False
    time_to_final_approach: float = 4.0
    time_for_final_approach: float = 2.0

    def __setattr__(self, name, value):
        if name in self.__dataclass_fields__:
            super().__setattr__(name, value)
        else:
            raise AttributeError(f"Cannot set attribute '{name}'")


class ApproachFromAbove(Movement):
    def __init__(self, C, bot, **kwargs):
        super().__init__(C, bot, **kwargs)
        self.parameters = ApproachFromAboveParameters(**kwargs)
        
    def solve(self):
        komo = ry.KOMO(self.C, 2, 10, 2, True)
        komo.addControlObjective([], 0, 1e-1)
        komo.addControlObjective([], self.parameters.objective_order, 1e0)

        # Feasibility Constraints
        komo.addObjective([], ry.FS.accumulatedCollisions, [], ry.OT.eq)
        komo.addObjective([], ry.FS.jointLimits, [], ry.OT.ineq)

        # position
        # be above goal
        komo.addObjective([0,1], ry.FS.positionDiff, [self.parameters.target_name,'l_gripper'], ry.OT.ineq, [0,0,1e1], [0,0,-self.parameters.min_distance_final_approach]) 
        # arrive at goal 
        komo.addObjective([2], ry.FS.positionDiff, ['l_gripper', self.parameters.target_name], ry.OT.eq, [1e1], [0,0,self.parameters.safety_distance]) 
        # keep xy aligned in final approach
        komo.addObjective([1,2], ry.FS.positionDiff, [self.parameters.target_name,'l_gripper'], ry.OT.eq, [[1e2, 0, 0],[0, 1e2, 0]]) 

        # orientation
        # orient gripper to point downwards before last approach
        komo.addObjective([1,2], ry.FS.scalarProductXZ, ['world','l_gripper'], ry.OT.eq, [1e1], [0]) 
        komo.addObjective([1,2], ry.FS.scalarProductYZ, ['world','l_gripper'], ry.OT.eq, [1e1], [0])
        if self.parameters.match_rotation: 
            # orient gripper to match goal rotation before last approach
            komo.addObjective([1,2], ry.FS.scalarProductXY, ["l_gripper", self.parameters.target_name], ry.OT.eq, [1e1])

        # speed
        if self.parameters.break_before_final_approach:
            komo.addObjective([1], ry.FS.jointState, [], ry.OT.eq, [1e1], order=1)
        komo.addObjective([2], ry.FS.jointState, [], ry.OT.eq, [1e1], order=1)

        # solve
        solver = ry.NLP_Solver(komo.nlp(), verbose=-1)
        ret = solver.solve()
        self.path = komo.get_path()
        return ret.feasible
    
    def move(self):
        self.bot.move(
            self.path, 
            np.concatenate([
                np.linspace(self.parameters.time_to_final_approach/10, self.parameters.time_to_final_approach, 10), 
                np.linspace(self.parameters.time_to_final_approach + self.parameters.time_to_final_approach/10, self.parameters.time_to_final_approach+self.parameters.time_for_final_approach, 10)
            ])
        )
        self.bot.wait(self.C, forKeyPressed=False, forTimeToEnd=True)

def main():
    C, bot = ru.setup()
    ru.add_markers_on_table(C, 1, names=["goal"], z_height=0.7)
    ru.loop_movement(
        C,
        bot,
        4,
        setup=partial(ru.add_markers_on_table, n=1, names=["goal"], z_height=0.7),
        movements=[ApproachFromAbove]
    )


if __name__ == "__main__":
    exit(main())