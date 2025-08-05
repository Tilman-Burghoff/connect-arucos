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
MATCH_ROTATION = True # Whether the goals rotation is matched by the finger
BREAK_BEFORE_FINAL_APPROACH = True # briefly stop (ie q_dot = 0) before the straight down approach

ry.params_add({'botsim/verbose': 0})

C = ry.Config()
C.addFile(ry.raiPath('../rai-robotModels/scenarios/pandaSingle.g'))
goal = C.addFrame('goal')
goal.setShape(ry.ST.marker, [.2])
qHome = C.getJointState()
C.view()

for k in range(10):
    # Set space
    C.setJointState(qHome)

    goalRot = np.random.randint(0,360)
    goalPos = np.random.random(2) * np.array([1,.5]) - np.array([.5,0])

    goal.setPoseByText(f"E(0 0 {goalRot}")
    goal.setPosition(list(goalPos)+[0.65])

    print(f"touch {k}, goal x: {goalPos[0]:.2f}, goal y: {goalPos[1]:.2f}, goal rotation: {goalRot} deg")

    C.view()


    # solve positions
    komo = ry.KOMO(C, 5, 10, 2, True)
    komo.addControlObjective([], 0, 1e-1)
    komo.addControlObjective([], OBJECTIVE_ORDER, 1e0)

    # Feasibility Constraints
    komo.addObjective([], ry.FS.accumulatedCollisions, [], ry.OT.eq)
    komo.addObjective([], ry.FS.jointLimits, [], ry.OT.ineq)

    # position
    # be above goal
    komo.addObjective([1,4], ry.FS.positionDiff, ['goal','l_gripper'], ry.OT.ineq, [0,0,1e1], [0,0,-MIN_DISTANCE_FINAL_APPROACH]) 
    # arrive at goal 
    komo.addObjective([5], ry.FS.positionDiff, ['l_gripper', 'goal'], ry.OT.eq, [1e1]) 
    # keep xy aligned in final approach
    komo.addObjective([4,5], ry.FS.positionDiff, ['goal','l_gripper'], ry.OT.eq, [[1e2, 0, 0],[0, 1e2, 0]]) 

    # orientation
    # orient gripper to point downwards before last approach
    komo.addObjective([4,5], ry.FS.scalarProductXZ, ['world','l_gripper'], ry.OT.eq, [1e1], [0]) 
    komo.addObjective([4,5], ry.FS.scalarProductYZ, ['world','l_gripper'], ry.OT.eq, [1e1], [0])
    if MATCH_ROTATION: 
        # orient gripper to match goal rotation before last approach
        komo.addObjective([4,5], ry.FS.scalarProductXY, ["l_gripper", "goal"], ry.OT.eq, [1e1])
    
    # speed
    if BREAK_BEFORE_FINAL_APPROACH:
        komo.addObjective([4], ry.FS.jointState, [], ry.OT.eq, [1e1], order=1)
    komo.addObjective([5], ry.FS.jointState, [], ry.OT.eq, [1e1], order=1)

    # solve
    solver = ry.NLP_Solver(komo.nlp(), verbose=-1)
    ret = solver.solve()
    print(f"feasible: {ret.feasible}")

    if not ret.feasible:
        pprint.pp(komo.report(), depth=2)
        pprint.pp(solver.reportLagrangeGradients(komo.getFeatureNames()), depth=2)

    komo.set_viewer(C.get_viewer())
    komo.view(True)
    waypoints = komo.getPath()

    # execute path with botop
    bot = ry.BotOp(C, useRealRobot=False)
    bot.moveTo(bot.get_qHome()) # for some reason bot.home didnt work
    bot.wait(C)

    # close gripper
    bot.gripperMove(ry._left, width=.01, speed=.2)
    # move robot
    bot.move(waypoints, [5])
    bot.wait(C, forKeyPressed=False, forTimeToEnd=True)

    time.sleep(1)