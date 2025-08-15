import time
import robotic as ry
import numpy as np
import cv2.aruco
from aruco_tracker import ArucoTracker, Smoothing
import pprint
import komo_paths

USE_REAL_ROBOT = False

class FindAndTouchMarkers:
    def __init__(self):
        self.C = ry.Config()
        print(ry.raiPath(''))
        self.C.addFile(ry.raiPath('scenarios/pandaSingle_camera.g'))

        self.bot = ry.BotOp(self.C, USE_REAL_ROBOT)

        self.pcl = self.C.addFrame('pcl', 'l_cameraWrist')

        self.tracker = ArucoTracker(self.C, position_smoothing = Smoothing.AVERAGE)

        self.C.addFrame("coords").setShape(ry.ST.marker, [.5])

        print(self.C.getFrameNames())


    def search(self, search_path):
        self.bot.move(search_path, [10])
        while self.tracker[1] is None:
            rgb, depth, points = self.bot.getImageDepthPcl('l_cameraWrist')

            self.tracker.track_markers(rgb, points)

            self.pcl.setPointCloud(points, rgb)

            self.bot.sync(self.C, .1, 'Searching')

        self.bot.stop(self.C)
        self.bot.wait(self.C)

    def record_target(self, times):
        for _ in range(times):
            rgb, depth, points = self.bot.getImageDepthPcl('l_cameraWrist')

            self.tracker.track_markers(rgb, points)

            self.pcl.setPointCloud(points, rgb)

            self.bot.sync(self.C, .1, 'Improving Marker Position')

        self.bot.wait(self.C)


    def run(self):
        search_path = komo_paths.search_path(self.C, verbose=True)
        self.search(search_path)
        q_above_target = komo_paths.look_at_target(self.C, self.tracker[0], height=0.2)[0]
        self.bot.moveTo(q_above_target)
        self.record_target(times=10)
        self.C.view(True)



def main():
    program = FindAndTouchMarkers()
    program.run()
    

if __name__ == "__main__":
    main()
