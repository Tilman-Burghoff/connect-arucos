"""
This is a first experiment for the onboarding project. This code controls a panda arm 
to approach a point on the table, while making sure that the last 20% of the approach is straight.
"""

import robotic as ry
import numpy as np
import time
import pprint

OBJECTIVE_ORDER = 2 # order of objective function
MIN_DISTANCE_FINAL_APPROACH = .1 # minimum length for the straight down approach
TIME_TO_FINAL_APPROACH = 4 # time (in seconds) to get to the point above the final approach
TIME_FOR_FINAL_APPROACH = 2 # time in seconds for the final approach part of the trajectory
MATCH_ROTATION = True # Whether the goals rotation is matched by the finger
BREAK_BEFORE_FINAL_APPROACH = False # briefly stop (ie q_dot = 0) before the straight down approach
SAFETY_DISTANCE = 0.025
USE_REAL_ROBOT = True

ry.params_add({'botsim/verbose': 0})

C = ry.Config()
C.addFile(ry.raiPath('../rai-robotModels/scenarios/pandaSingle.g'))

goal = C.addFrame('goal')
goal.setShape(ry.ST.marker, [.2])
qHome = C.getJointState()
C.view()
bot = ry.BotOp(C, useRealRobot=USE_REAL_ROBOT)

for k in range(10):
    # Set space
    C.setJointState(qHome)

    goalRot = np.random.randint(0,360)
    goalPos = np.random.random(2) * np.array([1,.5]) - np.array([.5,0])

    goal.setPoseByText(f"E(0 0 {goalRot}")
    goal.setPosition(list(goalPos)+[0.7])

    print(f"touch {k}, goal x: {goalPos[0]:.2f}, goal y: {goalPos[1]:.2f}, goal rotation: {goalRot} deg")

    C.view()


    # solve positions
    komo = ry.KOMO(C, 2, 10, 2, True)
    komo.addControlObjective([], 0, 1e-1)
    komo.addControlObjective([], OBJECTIVE_ORDER, 1e0)

    # Feasibility Constraints
    komo.addObjective([], ry.FS.accumulatedCollisions, [], ry.OT.eq)
    komo.addObjective([], ry.FS.jointLimits, [], ry.OT.ineq)

    # position
    # be above goal
    komo.addObjective([0,1], ry.FS.positionDiff, ['goal','l_gripper'], ry.OT.ineq, [0,0,1e1], [0,0,-MIN_DISTANCE_FINAL_APPROACH]) 
    # arrive at goal 
    komo.addObjective([2], ry.FS.positionDiff, ['l_gripper', 'goal'], ry.OT.eq, [1e1], [0,0,SAFETY_DISTANCE]) 
    # keep xy aligned in final approach
    komo.addObjective([1,2], ry.FS.positionDiff, ['goal','l_gripper'], ry.OT.eq, [[1e2, 0, 0],[0, 1e2, 0]]) 

    # orientation
    # orient gripper to point downwards before last approach
    komo.addObjective([1,2], ry.FS.scalarProductXZ, ['world','l_gripper'], ry.OT.eq, [1e1], [0]) 
    komo.addObjective([1,2], ry.FS.scalarProductYZ, ['world','l_gripper'], ry.OT.eq, [1e1], [0])
    if MATCH_ROTATION: 
        # orient gripper to match goal rotation before last approach
        komo.addObjective([1,2], ry.FS.scalarProductXY, ["l_gripper", "goal"], ry.OT.eq, [1e1])
    
    # speed
    if BREAK_BEFORE_FINAL_APPROACH:
        komo.addObjective([1], ry.FS.jointState, [], ry.OT.eq, [1e1], order=1)
    komo.addObjective([2], ry.FS.jointState, [], ry.OT.eq, [1e1], order=1)

    # solve
    solver = ry.NLP_Solver(komo.nlp(), verbose=-1)
    ret = solver.solve()
    print(f"feasible: {ret.feasible}")

    if not ret.feasible:
        pprint.pp(komo.report(), depth=2)
        pprint.pp(solver.reportLagrangeGradients(komo.getFeatureNames()), depth=2)

    komo.set_viewer(C.get_viewer())
    komo.view(True)

    if not ret.feasible:
        continue

    path = komo.getPath()

    # execute path with botop
    bot.home(C) # for some reason bot.home didnt work

    # close gripper
    #bot.gripperClose(ry._left)
    #while(not bot.gripperDone(ry._left)):
    #    bot.sync(C)
    #bot.wait(C, forKeyPressed=False, forTimeToEnd=False, forGripper=True)
    # move robot
    bot.move(
        path, 
        np.concatenate([
            np.linspace(TIME_TO_FINAL_APPROACH/10, TIME_TO_FINAL_APPROACH, 10), 
            np.linspace(TIME_TO_FINAL_APPROACH + TIME_TO_FINAL_APPROACH/10, TIME_TO_FINAL_APPROACH+TIME_FOR_FINAL_APPROACH, 10)
        ])
    )
    bot.wait(C, forKeyPressed=False, forTimeToEnd=True)

    time.sleep(1)