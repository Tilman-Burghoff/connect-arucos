import time
import robotic as ry
import numpy as np
import cv2.aruco
from aruco_tracker import ArucoTracker, Smoothing, tag_markers
import pprint
import komo_paths

USE_REAL_ROBOT = True

class FindAndTouchMarkers:
    def __init__(self):
        self.C = ry.Config()
        print(ry.raiPath(''))
        self.C.addFile(ry.raiPath('scenarios/pandaSingle_camera.g'))

        self.bot = ry.BotOp(self.C, USE_REAL_ROBOT)

        self.pcl = self.C.addFrame('pcl', 'l_cameraWrist')

        self.tracker = ArucoTracker(self.C, position_smoothing = Smoothing.LAST)

        self.C.addFrame("coords").setShape(ry.ST.marker, [.5])

        print(self.C.getFrameNames())


    def search(self, search_path):
        self.bot.move(search_path, [20])
        while self.tracker[1] is None:
            rgb, depth, points = self.bot.getImageDepthPcl('l_cameraWrist')

            self.tracker.track_markers(rgb, points)

            self.pcl.setPointCloud(points, rgb)

            self.bot.sync(self.C, .1, 'Searching')

        self.bot.stop(self.C)
        self.bot.wait(self.C)
        tag_markers(self.C, self.tracker.marker_positions)
        self.C.view()


    def improve_tracking(self, times, start_height=0.35, end_height=0.3):
        for i in range(times):
            height = start_height + (end_height - start_height) * (i/times)
            q_above_target = komo_paths.look_at_target(self.C, self.tracker[1], height=height)[0]
            self.bot.moveTo(q_above_target)
            rgb, _, points = self.bot.getImageDepthPcl('l_cameraWrist')
            self.tracker.track_markers(rgb, points)
            tag_markers(self.C, self.tracker.marker_positions)
            self.pcl.setPointCloud(points, rgb)
            self.bot.sync(self.C, .1, 'Improving Marker Position')
            self.tracker.position_smoothing = Smoothing.AVERAGE # hacky solution TODO improve

        self.bot.stop(self.C)
        self.bot.wait(self.C)



    def run(self):
        search_path = komo_paths.search_path(self.C, verbose=True)
        self.search(search_path)
        self.C.view()
        self.bot.wait(self.C)
        self.improve_tracking(times=10)
        q_point = komo_paths.touch_point(self.C, "marker_1")[0]
        self.bot.moveTo(q_point, 1)
        self.C.view(True)



def main():
    program = FindAndTouchMarkers()
    program.run()
    

if __name__ == "__main__":
    main()
