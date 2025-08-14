import time
import robotic as ry
import numpy as np
import cv2.aruco
from aruco_tracker import ArucoTracker, Smoothing
import pprint

class FindAndTouchMarkers:
    def __init__(self):
        self.C = ry.Config()
        print(ry.raiPath(''))
        self.C.addFile(ry.raiPath('scenarios/pandaSingle_camera.g'))

        self.bot = ry.BotOp(self.C, False)

        self.pcl = self.C.addFrame('pcl', 'l_cameraWrist')

        self.tracker = ArucoTracker(self.C, position_smoothing = Smoothing.AVERAGE)

        self.C.addFrame("coords").setShape(ry.ST.marker, [.5])

        print(self.C.getFrameNames())

    def get_search_path(self):
        komo = ry.KOMO(self.C, 6, 10, 2, True)
        
        komo.addControlObjective([], 0, 1e-1)
        komo.addControlObjective([], 2, 1e0)

        # Feasibility Constraints
        komo.addObjective([], ry.FS.accumulatedCollisions, [], ry.OT.eq)
        komo.addObjective([], ry.FS.jointLimits, [], ry.OT.ineq)

        # search path consists of 2 circles at constant height
        komo.addObjective([1,6], ry.FS.position, ['l_gripper'], ry.OT.eq, [0,0,1], [0, 0, 1])
        # big circle
        komo.addObjective([1,3], ry.FS.negDistance, ['l_gripper', 'l_panda_base'], ry.OT.eq, [1], [-.9])
        #komo.addObjective([1], ry.FS.jointState, [], ry.OT.eq, order=1)
        # small circle
        komo.addObjective([4,6], ry.FS.negDistance, ['l_gripper', 'l_panda_base'], ry.OT.eq, [1], [-0.65])

        # to make sure we move in a half circle we want to be left of the robot at the start
        # then in front of it, the on its right
        # big circle
        
        komo.addObjective([1], ry.FS.positionDiff, ['l_gripper', 'l_panda_base'], ry.OT.eq, [0,1,0], [0])
        komo.addObjective([1], ry.FS.positionDiff, ['l_panda_base', 'l_gripper'], ry.OT.ineq, [1,0,0], [0])

        komo.addObjective([2], ry.FS.positionDiff, ['l_gripper', 'l_panda_base'], ry.OT.eq, [1,0,0], [0])
        komo.addObjective([2], ry.FS.positionDiff, ['l_panda_base', 'l_gripper'], ry.OT.ineq, [0,1,0], [0])
        
        komo.addObjective([3], ry.FS.positionDiff, ['l_gripper', 'l_panda_base'], ry.OT.eq, [0,1,0], [0])
        komo.addObjective([3], ry.FS.positionDiff, ['l_panda_base', 'l_gripper'], ry.OT.ineq, [-1,0,0], [0])

        
        # small circle
        komo.addObjective([4], ry.FS.positionDiff, ['l_gripper', 'l_panda_base'], ry.OT.eq, [0,1,0], [0])
        komo.addObjective([4], ry.FS.positionDiff, ['l_panda_base', 'l_gripper'], ry.OT.ineq, [-1,0,0], [0])

        komo.addObjective([5], ry.FS.positionDiff, ['l_gripper', 'l_panda_base'], ry.OT.eq, [1,0,0], [0])
        komo.addObjective([5], ry.FS.positionDiff, ['l_panda_base', 'l_gripper'], ry.OT.ineq, [0,1,0], [0])

        komo.addObjective([6], ry.FS.positionDiff, ['l_gripper', 'l_panda_base'], ry.OT.eq, [0,1,0], [0])
        komo.addObjective([6], ry.FS.positionDiff, ['l_panda_base', 'l_gripper'], ry.OT.ineq, [1,0,0], [0])

        # point camera downwards
        komo.addObjective([1,6], ry.FS.scalarProductXZ, ['world','l_gripper'], ry.OT.eq, [1])
        komo.addObjective([1,6], ry.FS.scalarProductYZ, ['world','l_gripper'], ry.OT.eq, [1])


        solver = ry.NLP_Solver(komo.nlp(), verbose=-1)
        ret = solver.solve()
        print(f"feasible: {ret.feasible}")

        if not ret.feasible:
            pprint.pp(komo.report(), depth=2)
            pprint.pp(solver.reportLagrangeGradients(komo.getFeatureNames()), depth=2)

        komo.set_viewer(self.C.get_viewer())
        komo.view(True)

        self.searchPath = komo.getPath()

        # Demo, TODO remove for real robot
        for q in komo.getPath():
            self.C.setJointState(q)
            time.sleep(0.1)
            self.C.view()
        self.C.view(True)


    def search(self):
        self.bot.move(self.searchPath)
        while self.tracker[1] is None:
            rgb, depth, points = self.bot.getImageDepthPcl('l_cameraWrist')

            self.tracker.track_markers(rgb, points)

            self.pcl.setPointCloud(points, rgb)

            self.bot.sync(self.C, .1, 'Searching')

        self.bot.stop(self.C)
        self.bot.sync(self.C, .1, 'Improving Marker Position')
        # TODO Move bot closer to marker to get better measurements (is this necessary?)

def main():
    program = FindAndTouchMarkers()
    program.get_search_path()
    

if __name__ == "__main__":
    main()
