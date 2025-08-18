import sys
import time
from enum import Enum

import komo_paths
from aruco_tracker import ArucoTracker, Smoothing

import robotic as ry
import numpy as np
import matplotlib.pyplot as plt


class Programs(Enum):
    TOUCH_MARKER = 0
    CONNECT_MARKERS = 1

USE_REAL_ROBOT = False
PROGRAM = Programs.TOUCH_MARKER
MARKER_TO_TOUCH = 0 # Id of the marker used in Programs.TOUCH_MARKER


ry.params_add({'botsim/verbose': 0})


class FindAndTouchMarkers:
    def __init__(self):
        self.C = ry.Config()
        print(ry.raiPath(''))
        self.C.addFile(ry.raiPath('scenarios/pandaSingle_camera.g'))

        self.bot = ry.BotOp(self.C, USE_REAL_ROBOT)
        ry.params_print()

        self.pcl = self.C.addFrame('pcl', 'l_cameraWrist')

        # We use momentum because the first time a marker is seen the tracking is quite bad, but it improves quickly
        self.tracker = ArucoTracker(self.C, position_smoothing = Smoothing.MOMENTUM) 

        print(self.C.getFrameNames())


    def search_for(self, id, search_path):
        self.bot.move(search_path, [20])
        while self.bot.getTimeToEnd() > 0:
            self.bot.sync(self.C, .1, f'Searching for {id}')
            rgb, _, points = self.bot.getImageDepthPcl('l_cameraWrist')
            self.pcl.setPointCloud(points, rgb)
            if id in self.tracker.track_markers(rgb, points):
                self.bot.stop(self.C)
                self.tracker.tag_markers(ids=id)
                self.C.view()
                return True
            
        return False

    
    def search(self, search_path):
        self.bot.move(search_path, [20])
        self.tracker.position_smoothing = Smoothing.AVERAGE
        visible = []
        while self.bot.getTimeToEnd() > 0:
            self.bot.sync(self.C, .1, f'Searching Table\nVisible Ids: {visible}')
            rgb, _, points = self.bot.getImageDepthPcl('l_cameraWrist')
            visible = self.tracker.track_markers(rgb, points)
            self.pcl.setPointCloud(points, rgb)
            self.tracker.tag_markers()

        self.bot.stop(self.C)
        self.C.view()


    def improve_tracking(self, id, times, start_height=0.35, end_height=0.3) -> bool:
        # check whether marker is accessible
        q_above_target, feasible = komo_paths.look_at_target(self.C, self.tracker[id], height=start_height)
        if not feasible:
            return False, []
        
        self.bot.moveTo(q_above_target[0])
        self.bot.wait(self.C)

        positions = [self.tracker[id]] # to track improvement

        for i in range(times):
            rgb, _, points = self.bot.getImageDepthPcl('l_cameraWrist')
            self.tracker.track_markers(rgb, points)
            self.tracker.tag_markers()
            self.pcl.setPointCloud(points, rgb)
            time.sleep(0.1)

            target = self.tracker[id]
            positions += [target]

            height = start_height + (end_height - start_height) * (i/times)
            q_above_target, feasible = komo_paths.look_at_target(self.C, target, height=height)
            self.bot.moveTo(q_above_target[0], overwrite=True)
            self.bot.sync(self.C, .1, f'Improving Marker {id} Position')

        self.bot.stop(self.C)
        return True, positions
    

    def plot_improvement(self, positions):
        positions = np.array(positions)
        distance_to_last = np.linalg.norm(positions - positions[:,-1, :], axis=2)
        avg_distance = np.mean(distance_to_last, axis=0)
        plt.plot(avg_distance)
        plt.xlabel("Iteration")
        plt.ylabel("Distance to Last Position")
        plt.title("Marker Position Improvement")
        plt.show()


    def get_kp(self):
        # TODO
        return None


    def apply_force(self, force=5):
        # The robot is controlled (roughly) by
        # tau = kp(q_des -q) + kd(q_dotdes -q_dot) + Mq_dodot
        # (see https://github.com/MarcToussaint/botop/blob/master/src/Franka/franka.cpp).
        # q_des, q_dotdes are set by spline control. 
        # The python interface doesn't allow setting velocities, but
        # by choosing a large time horizon, we can assume that
        # q_dotdes \approx 0 and only care about setting q_des.
        # To that end we use tau = J^T f which yields
        # q_des = (J^T f)/kp + q
        kp = self.get_kp()
        if kp is None:
            return False
        _, J = self.C.eval(ry.FS.position, 'l_gripper')
        tau = J[2] * force # we apply the force in z direction
        q_target = self.bot.get_q() + tau / kp
        self.bot.move(q_target, [10])


    def get_force(self):
        tau = self.bot.get_tauExternal()
        _, J = self.C.eval(ry.FS.position, ['l_gripper'])
        force_z = np.linalg.pinv(J[2,:].T) @ tau
        return force_z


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
    def run_connect(self):
        # Search markers
        search_path, feasible = komo_paths.search_path(self.C, verbose=True)
        if not feasible:
            print("Search path not feasible, check for obstructions")
            return 1
        self.search(search_path)

        # improve positions
        all_positions = []
        for id in self.tracker.get_tracked_markers():
            success, positions = self.improve_tracking(id, times=10)
            if not success:
                self.tracker.drop_marker(id)
                continue
            all_positions.append(positions)
        
        self.plot_improvement(all_positions)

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
        self.bot.moveAutoTimed(approach_marker)
        self.bot.wait(self.C)

        # connect the following markers
        connect_path, feasible = komo_paths.connect_markers(self.C, self.tracker.get_marker_names(tracked_ids), show_result=True)
        if not feasible:
            print(f"Path connecting markers not feasible.")
            return 1
        self.bot.moveAutoTimed(connect_path)

        # end
        self.C.view(True, "Program finished, press key to return bot to home and terminate.")
        self.bot.home(self.C)
        return 0
    

    @_execute_with_teardown
    def run_touch(self, marker_id):
        # Search marker
        search_path, feasible = komo_paths.search_path(self.C, verbose=True)
        if not feasible:
            print("Search path not feasible, check for obstructions")
            return 1
        
        if not self.search_for(marker_id, search_path):
            print("Marker was not found.")
            return 1

        # improve positions
        success, _ = self.improve_tracking(marker_id, times=10)
        if not success:
            print("Marker position could not be observed from above")
            return 1
        
        self.C.delFrame('pcl') # we no longer use the camera

        # touch marker
        approach_marker, feasible = komo_paths.approach_straight(self.C, "target", safety_dist=.001, verbose=True, show_result=True)#self.tracker.get_marker_names(marker_id), show_result=True)
        if not feasible:
            print(f"Marker is not reachable.")
            return 1
        self.bot.moveAutoTimed(approach_marker)
        self.bot.wait(self.C)

        self.apply_force()

        # end   
        self.C.view(True, "Program finished, press key to return bot to home and terminate.")
        self.bot.home(self.C)
        return 0


def main():
    program = FindAndTouchMarkers()
    match PROGRAM:
        case Programs.TOUCH_MARKER:
            return program.run_touch(MARKER_TO_TOUCH)
        case Programs.CONNECT_MARKERS:
            return program.run_connect()
        case _:
            print("Unknown program")
            return 1


if __name__ == "__main__":
    sys.exit(main())
