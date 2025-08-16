import time
import robotic as ry
import numpy as np
import cv2.aruco
from aruco_tracker import ArucoTracker, Smoothing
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

        # We use momentum because the first time a marker is seen the tracking is quite bad, but it improves quickly
        self.tracker = ArucoTracker(self.C, position_smoothing = Smoothing.MOMENTUM) 

        self.C.addFrame("coords").setShape(ry.ST.marker, [.5])

        print(self.C.getFrameNames())


    def search_for(self, id, search_path):
        self.bot.move(search_path, [20])
        while self.tracker[id] is None:
            self.bot.sync(self.C, .1, f'Searching for {id}')
            rgb, depth, points = self.bot.getImageDepthPcl('l_cameraWrist')
            self.tracker.track_markers(rgb, points)
            self.pcl.setPointCloud(points, rgb)
        
        self.bot.stop(self.C)
        self.tracker.tag_markers(ids=id)
        self.C.view()

    
    def search(self, search_path):
        self.bot.move(search_path, [20])
        self.tracker.position_smoothing = Smoothing.AVERAGE
        visible = []
        while self.bot.getTimeToEnd() > 0:
            self.bot.sync(self.C, .1, f'Searching Table\nVisible Ids: {visible}')
            rgb, depth, points = self.bot.getImageDepthPcl('l_cameraWrist')
            visible = self.tracker.track_markers(rgb, points)
            self.pcl.setPointCloud(points, rgb)
            self.tracker.tag_markers()

        self.bot.stop(self.C)
        self.C.view()


    def improve_tracking(self, id, times, start_height=0.35, end_height=0.3) -> bool:
        # check whether marker is accessible
        q_above_target, feasible = komo_paths.look_at_target(self.C, self.tracker[id], height=start_height)
        if not feasible:
            self.tracker.drop_marker(id)
            return False

        for i in range(times):
            self.bot.moveTo(q_above_target[0])
            self.bot.sync(self.C, .1, f'Improving Marker {id} Position')

            rgb, _, points = self.bot.getImageDepthPcl('l_cameraWrist')
            self.tracker.track_markers(rgb, points)
            self.tracker.tag_markers()
            self.pcl.setPointCloud(points, rgb)
            time.sleep(0.1)


            height = start_height + (end_height - start_height) * (i/times)
            q_above_target, feasible = komo_paths.look_at_target(self.C, self.tracker[id], height=height)

        self.bot.stop(self.C)
        return True


    def _teardown(self):
        self.bot.stop(self.C)
        del self.tracker
        del self.bot
        del self.C


    def _execute_with_teardown(func):
        # a little hacky solution, to guarantee teardown is called
        def wrapper(self, *args, **kwargs):
            try:
                exit_code = func(self, *args, **kwargs)
            except Exception as e:
                print(f"Encountered exception: {e}")
                exit_code = 1
            finally:
                self._teardown()
            return exit_code
        return wrapper

    
    @_execute_with_teardown
    def run(self):
        # Search markers
        search_path, feasible = komo_paths.search_path(self.C, verbose=True)
        if not feasible:
            return 1
        self.search(search_path)

        # improve positions
        for id in self.tracker.get_tracked_markers():
            self.improve_tracking(id, times=10)

        tracked_ids = self.tracker.get_tracked_markers()
        if tracked_ids == []:
            print("No markers found")
            return 1
        tracked_ids.sort()

        self.C.delFrame('pcl') # we no longer use the camera

        # touch first marker
        approach_marker, feasible = komo_paths.approach_straight(self.C, self.tracker.get_marker_names(tracked_ids[0]), show_result=True)
        if not feasible:
            print(f"Marker {tracked_ids[0]} not reachable.")
            return 1
        self.bot.move(approach_marker, [5])

        # connect the following markers
        connect_path, feasible = komo_paths.connect_markers(self.C, self.tracker.get_marker_names(tracked_ids), show_result=True)
        if not feasible:
            print(f"Path connecting markers not feasible.")
            return 1
        self.bot.move(connect_path, [len(tracked_ids) * 2])

        # end
        self.C.view(True, "Program finished, press key to return bot to home and terminate.")
        self.bot.home(self.C)
        return 0



def main():

    program = FindAndTouchMarkers()
    return program.run()

    

if __name__ == "__main__":
    sys.exit(main())
