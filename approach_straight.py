import robotic as ry
import numpy as np
import time

C = ry.Config()
C.addFile(ry.raiPath('scenarios/pandaSingle.g'))
goal = C.addFrame('goal')
goal.setShape(ry.ST.marker, [.2])
qHome = C.getJointState()
C.view()

print(C.getJointNames())

for k in range(10):
    C.setJointState(qHome)
    goal.setPoseByText(f"E(0 0 {np.random.randint(0,360)})")
    goal.setPosition(list(np.random.rand(2)*1.5-.75)+[0.65])
    C.view()

    komo = ry.KOMO(C, 5, 10, 2, False)
    komo.addControlObjective([], 0, 1e-1) 
    komo.addControlObjective([], 2, 1e0)

    # arrive at goal 
    komo.addObjective([5], ry.FS.positionDiff, ['l_gripper', 'goal'], ry.OT.eq, [1e1]) 
    # keep at least .1 distance bevor straight down approch
    komo.addObjective([1,4], ry.FS.positionDiff, ["goal","l_gripper"], ry.OT.ineq, [0,0,1e1], [0,0,-0.1]) 

    # keep xy aligned in final approach
    komo.addObjective([4,5], ry.FS.positionDiff, ['goal','l_gripper'], ry.OT.eq, [1e2, 1e2, 0]) 
    # orient gripper to point downwards before last approach
    komo.addObjective([4,5], ry.FS.scalarProductXZ, ['world','l_gripper'], ry.OT.eq, [1e1], [0]) 
    komo.addObjective([4,5], ry.FS.scalarProductYZ, ['world','l_gripper'], ry.OT.eq, [1e1], [0])
    # orient gripper to match goal rotation before last approach
    komo.addObjective([4,5], ry.FS.scalarProductXY, ["l_gripper", "goal"], ry.OT.eq, [1e1])
    komo.addObjective([4,5], ry.FS.scalarProductXZ, ["l_gripper", "goal"], ry.OT.eq, [1e1])

    # TODO close gripper
    # komo.addObjective([4,5], ry.FS.jointState, ["l_panda_joint7"], ry.OT.eq, [1e1])


    ret = ry.NLP_Solver(komo.nlp(), verbose=0 ) .solve()
    print(ret)
    q = komo.getPath()
    print('size of path:', q.shape)

    for t in range(q.shape[0]):
        C.setJointState(q[t])
        C.view(False, f'waypoint {t}')
        time.sleep(.1)

    time.sleep(1)