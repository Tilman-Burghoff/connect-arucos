import robotic as ry
import numpy as np
import time

DISTANCE_BEFORE_FINAL_APPROACH = .2
MATCH_ROTATION = True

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
    komo = ry.KOMO(C, 2, 1, 1, True) # what is kOrder?
    komo.addControlObjective([], 0, 1e-1)
    komo.addControlObjective([], 1, 1e0)

    # Feasibility Constraints
    komo.addObjective([], ry.FS.accumulatedCollisions, [], ry.OT.eq)
    komo.addObjective([], ry.FS.jointLimits, [], ry.OT.ineq)

    # be above goal
    komo.addObjective([1], ry.FS.positionDiff, ['l_gripper','goal'], ry.OT.eq, [1e1], [0,0,DISTANCE_BEFORE_FINAL_APPROACH]) 
    # arrive at goal 
    komo.addObjective([2], ry.FS.positionDiff, ['l_gripper', 'goal'], ry.OT.eq, [1e1]) 

    # orientation
    # orient gripper to point downwards before last approach
    komo.addObjective([1,2], ry.FS.scalarProductXZ, ['world','l_gripper'], ry.OT.eq, [1e1], [0]) 
    komo.addObjective([1,2], ry.FS.scalarProductYZ, ['world','l_gripper'], ry.OT.eq, [1e1], [0])
    if MATCH_ROTATION: 
        # orient gripper to match goal rotation before last approach
        komo.addObjective([1,2], ry.FS.scalarProductXY, ["l_gripper", "goal"], ry.OT.eq, [1e1])
        komo.addObjective([1,2], ry.FS.scalarProductXZ, ["l_gripper", "goal"], ry.OT.eq, [1e1])

    ret = ry.NLP_Solver(komo.nlp(), verbose=10).setOptions(stopTolerance=0.01).solve()
    print(f"feasible: {ret.feasible}")

    komo.set_viewer(C.get_viewer())
    komo.view(False)
    time.sleep(1)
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