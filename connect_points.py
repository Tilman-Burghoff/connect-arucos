import robotic as ry
import numpy as np
import pprint

OBJECTIVE_ORDER = 1
NUM_MARKERS = 4
DISTANCE_TO_TABLE = 0.01 # small distance to be collision free
BREAK_AT_MARKERS = False  # whether to break at each marker
STRAIGHT_LINE = True
USE_CONSTANT_EE_SPEED = False
EE_SPEED = .1 # speed of end effector in m/s


ry.params_add({'botsim/verbose': 0})

C = ry.Config()
C.addFile(ry.raiPath('../rai-robotModels/scenarios/pandaSingle.g'))
coordinates = []
for i in range(NUM_MARKERS):
    marker = C.addFrame(f"marker_{i}")
    marker.setShape(ry.ST.marker, [.2])
    markerRot = np.random.randint(0,360)
    markerPos = np.random.random(2) * np.array([1,.5]) - np.array([.5,0])
    coordinates.append(markerPos)
    marker.setPoseByText(f"E(0 0 {markerRot}")
    marker.setPosition(list(markerPos)+[0.7])

qHome = C.getJointState()
C.view()

# solve ik to place finger at marker 1
komo = ry.KOMO(C, 1,1,0, True)
komo.addControlObjective([], 0, 1e1)
komo.addObjective([], ry.FS.accumulatedCollisions, [], ry.OT.eq)
komo.addObjective([], ry.FS.jointLimits, [], ry.OT.ineq)
komo.addObjective([], ry.FS.positionDiff, ["marker_0", "l_gripper"], ry.OT.eq, [1,1,1], [0,0,-DISTANCE_TO_TABLE])
komo.addObjective([], ry.FS.scalarProductXZ, ["table", "l_gripper"], ry.OT.eq)
komo.addObjective([], ry.FS.scalarProductYZ, ["table", "l_gripper"], ry.OT.eq)

solver = ry.NLP_Solver(komo.nlp(), verbose=-1)
ret = solver.solve()
if not ret.feasible:
    exit()

komo.set_viewer(C.get_viewer())
komo.view(False)

qStart = komo.getPath()
C.setJointState(qStart)

# generate path
komo = ry.KOMO(C, NUM_MARKERS-1, 10, 2, True)
komo.addControlObjective([], 0, 1e-1)
komo.addControlObjective([], OBJECTIVE_ORDER, 1)

komo.addObjective([], ry.FS.accumulatedCollisions, [], ry.OT.eq)
komo.addObjective([], ry.FS.jointLimits, [], ry.OT.ineq)

#keep in contact with table and pointed downwards
komo.addObjective([], ry.FS.positionDiff, ["l_gripper", "marker_0"], ry.OT.eq, [0,0,1], [DISTANCE_TO_TABLE])
komo.addObjective([], ry.FS.scalarProductXZ, ["table", "l_gripper"], ry.OT.eq)
komo.addObjective([], ry.FS.scalarProductYZ, ["table", "l_gripper"], ry.OT.eq)

# visit markers
for i in range(NUM_MARKERS-1):
    komo.addObjective([i], ry.FS.positionDiff, ["l_gripper", f"marker_{i}"], ry.OT.eq, [1,1,0])
    if BREAK_AT_MARKERS:
        komo.addObjective([i], ry.FS.jointState, [], ry.OT.eq, order=1)
    if STRAIGHT_LINE:
        line_vec = coordinates[i+1] - coordinates[i]
        projection = np.outer(line_vec, line_vec)/np.inner(line_vec, line_vec)
        orthogonal = np.eye(2) - projection
        target = np.concat([coordinates[i], [0]]) 
        scale = np.hstack([orthogonal, np.zeros((2,1))])
        komo.addObjective([i,i+1], ry.FS.position, ["l_gripper"], ry.OT.eq, scale, target)
        
komo.addObjective([NUM_MARKERS-1], ry.FS.positionDiff, ["l_gripper", f"marker_{NUM_MARKERS-1}"], ry.OT.eq, [1,1,0])
komo.addObjective([NUM_MARKERS-1], ry.FS.jointState, [], ry.OT.eq, order=1) # always break at last marker

solver = ry.NLP_Solver(komo.nlp(), verbose=0)
ret = solver.solve()

print(f"feasible: {ret.feasible}")

if not ret.feasible:
    pprint.pp(komo.report(), depth=2)
    pprint.pp(solver.reportLagrangeGradients(komo.getFeatureNames()), depth=2)

komo.set_viewer(C.get_viewer())
komo.view(True)

path = komo.getPath()

timing = [2*NUM_MARKERS] # fallback if USE_CONSTANT_EE_SPEED is False

if USE_CONSTANT_EE_SPEED:
    # compute timings
    timing = np.array([])
    for i in range(NUM_MARKERS-1):
        dist = np.linalg.norm(coordinates[i+1] - coordinates[i])
        time = dist / EE_SPEED
        starttime = (timing[-1] if timing.size > 0 else 0) + 0.1 * time
        endtime = starttime + time
        timing = np.concatenate([timing, np.linspace(starttime, endtime, 10)])


C.setJointState(qHome)
bot = ry.BotOp(C, useRealRobot=False)
bot.gripperMove(ry._left, width=.01, speed=.2)
bot.moveTo(qStart.squeeze())
bot.wait(C)
bot.move(path, timing)
bot.wait(C, forKeyPressed=False, forTimeToEnd=True)
C.view(True)
