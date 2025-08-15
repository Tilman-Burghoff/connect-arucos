import time
import robotic as ry
import numpy as np
import cv2.aruco
from aruco_tracker import ArucoTracker, Smoothing, tag_markers
import pprint
import komo_paths
import sys

USE_REAL_ROBOT = False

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


    def search_for(self, id, search_path):
        self.bot.move(search_path, [20])
        while self.tracker[id] is None:
            rgb, depth, points = self.bot.getImageDepthPcl('l_cameraWrist')

            self.tracker.track_markers(rgb, points)

            self.pcl.setPointCloud(points, rgb)

            self.bot.sync(self.C, .1, f'Searching for {id}')

        self.bot.stop(self.C)
        tag_markers(self.C, self.tracker.marker_positions)
        self.C.view()

    
    def search(self, search_path):
        self.bot.move(search_path, [20])
        self.tracker.position_smoothing = Smoothing.AVERAGE
        while self.bot.getTimeToEnd() > 0:
            rgb, depth, points = self.bot.getImageDepthPcl('l_cameraWrist')

            visible = self.tracker.track_markers(rgb, points)

            self.pcl.setPointCloud(points, rgb)

            self.bot.sync(self.C, .1, f'Searching Table\nVisible Ids: {visible}')

            tag_markers(self.C, self.tracker.marker_positions)

        self.bot.stop(self.C)
        self.C.view()


    def improve_tracking(self, id, times, start_height=0.35, end_height=0.3):
        for i in range(times):
            height = start_height + (end_height - start_height) * (i/times)
            q_above_target, _ = komo_paths.look_at_target(self.C, self.tracker[id], height=height)[0]
            self.bot.moveTo(q_above_target)
            rgb, _, points = self.bot.getImageDepthPcl('l_cameraWrist')
            self.tracker.track_markers(rgb, points)
            tag_markers(self.C, self.tracker.marker_positions)
            self.pcl.setPointCloud(points, rgb)
            self.bot.sync(self.C, .1, f'Improving Marker {id} Position')
            self.tracker.position_smoothing = Smoothing.AVERAGE # hacky solution TODO improve
            time.sleep(0.1)

        self.bot.stop(self.C)
        self.bot.wait(self.C)



    def run(self):
        search_path, feasible = komo_paths.search_path(self.C, verbose=True)
        if not feasible:
            return 1
        self.search(search_path)
        self.improve_tracking(1, times=10)
        self.bot.home(self.C)
        approach_path, _ = komo_paths.approach_straight(self.C, 'marker_1')
        self.bot.move(approach_path, [10])
        self.C.view(True)
        self.bot.home(self.C)
        return 0



def main():
    program = FindAndTouchMarkers()
    return program.run()

    

if __name__ == "__main__":
    sys.exit(main())
