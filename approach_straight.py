import robotic as ry
import numpy as np
import time

C = ry.Config()
C.addFile(ry.raiPath('scenarios/pandaSingle.g'))
C.addFrame('goal'). setShape(ry.ST.marker, [.2]) .setPosition(list(np.random.rand(2)*1.5-.75)+[0.65])
qHome = C.getJointState()
C.view()

C.setJointState(qHome)
komo = ry.KOMO(C, 5, 10, 2, False)
komo.addControlObjective([], 0, 1e-1) 
komo.addControlObjective([], 2, 1e0)

# arrive at goal 
komo.addObjective([5], ry.FS.positionDiff, ['l_gripper', 'goal'], ry.OT.eq, [1e1]) 
# keep at least .1 distance bevor straight down approch
komo.addObjective([1,4], ry.FS.positionDiff, ["goal","l_gripper"], ry.OT.ineq, [0,0,1e1], [0,0,-0.1]) 

# keep xy aligned in final approach
komo.addObjective([4,5], ry.FS.positionDiff, ['goal','l_gripper'], ry.OT.eq, [1e2, 1e2, 0]) 
# orient gripper correctly before last approach
komo.addObjective([4,5], ry.FS.scalarProductXZ, ['world','l_gripper'], ry.OT.eq, [1e1], [0]) 
komo.addObjective([4,5], ry.FS.scalarProductYZ, ['world','l_gripper'], ry.OT.eq, [1e1], [0])

ret = ry.NLP_Solver(komo.nlp(), verbose=0 ) .solve()
print(ret)
q = komo.getPath()
print('size of path:', q.shape)

for t in range(q.shape[0]):
    C.setJointState(q[t])
    C.view(False, f'waypoint {t}')
    time.sleep(.1)