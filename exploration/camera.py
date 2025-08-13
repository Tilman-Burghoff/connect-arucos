import robotic as ry
import numpy as np
import time
import sys
import cv2.aruco

"""
ArUco tracking experiment. Move robot or marker; 
detected aruco position is shown as marker. Press q when done, the robot then tries to move to the marker"""

aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_6X6_250)

C = ry.Config()
C.addFile(ry.raiPath('scenarios/pandaSingle_camera.g'))

bot = ry.BotOp(C, True)

pclFrame = C.addFrame('pcl', 'l_cameraWrist')

bot.hold(floating=True, damping=False)

marker_frame = C.addFrame('marker', 'l_cameraWrist')
marker_frame.setShape(ry.ST.marker, [.2])


# phase 1: track marker
while bot.getKeyPressed()!=ord('q'):


    rgb, depth, points = bot.getImageDepthPcl('l_cameraWrist')
    
    corners, ids, _ = cv2.aruco.detectMarkers(rgb, aruco_dict)

    pclFrame.setPointCloud(points, rgb)

    if ids is not None:
        for corner, id in zip(corners, ids):
            corner_pixels = corner.squeeze().astype("int")
            corner_points = points[corner_pixels[:,1],corner_pixels[:,0]]
            rel_position = np.average(corner_points, axis=0)
            marker_frame.setQuaternion([1,0,0,0])
            marker_frame.setRelativePosition(rel_position)

    bot.sync(C, .1, 'testing the depth camera')

# phase 2 move to marker

target = C.addFrame("target")
target.setShape(ry.ST.marker, [.2])
target.setPosition(marker_frame.getPosition())

q0 = C.getJointState()
komo = ry.KOMO(C, 1, 1, 0, False) #one phase one time slice problem, with 'delta_t=1', order=0
komo.addObjective([], ry.FS.jointState, [], ry.OT.sos, [1e-1], q0) #cost: close to 'current state'
komo.addObjective([], ry.FS.accumulatedCollisions, [], ry.OT.eq, [1])
komo.addObjective([], ry.FS.jointLimits, [], ry.OT.ineq)
komo.addObjective([], ry.FS.positionDiff, ['l_gripper', 'target'], ry.OT.eq, [1], [0,0,0.05]) #constraint: gripper position

komo.addObjective([], ry.FS.scalarProductXZ, ['world','l_gripper'], ry.OT.eq, [1], [0]) 
komo.addObjective([], ry.FS.scalarProductYZ, ['world','l_gripper'], ry.OT.eq, [1], [0])

ret = ry.NLP_Solver(komo.nlp(), verbose=0) .solve()
komo.view(True)

if not ret.feasible:
    sys.exit(1)

q = komo.getPath()[0]

bot.moveTo(q)

bot.wait(C)