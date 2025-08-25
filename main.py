import sys
import time
from enum import Enum
from traceback import print_tb

import komo_paths
from aruco_tracker import ArucoTracker, Smoothing

import robotic as ry
import numpy as np
import matplotlib.pyplot as plt


class Programs(Enum):
    TOUCH_AND_PUSH = 0
    TOUCH_ALL = 1
    CONNECT_MARKERS = 2

USE_REAL_ROBOT = True
PROGRAM = Programs.CONNECT_MARKERS
MARKER_TO_PUSH = 14 # Id of the marker used in Programs.TOUCH_AND_PUSH
TABLE_HEIGHT = 0.614
PEN_HEIGHT = 0.725 # z value to use when using a pen


ry.params_add({'botsim/verbose': 0})


class FindAndTouchMarkers:
    def __init__(self, real_robot=False):
        self.C = ry.Config()
        print(ry.raiPath(''))
        self.C.addFile(ry.raiPath('scenarios/pandaSingle_camera.g'))

        self.bot = ry.BotOp(self.C, real_robot)

        self.pcl = self.C.addFrame('pcl', 'l_cameraWrist')

        # We use momentum because the first time a marker is seen the tracking is quite bad, but it improves quickly
        self.tracker = ArucoTracker(self.C, position_smoothing = Smoothing.FILTER)


    def _start_search(self, search_path):
        # this is a little hack to make sure the camera is ready when search starts
        # danger because this makes assumptions about search path (namely first 10 poses are used to move into position)
        self.bot.move(search_path[:10], [5]) # move to search starting position
        self.bot.getImageAndDepth('l_cameraWrist') # I assume this blocks execution until autoexposure is finished
        self.bot.wait(self.C)
        self.bot.moveAutoTimed(search_path[10:], maxVel=.3)



    def search_for(self, id, search_path):
        self._start_search(search_path)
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
        self._start_search(search_path)
        visible = []
        while self.bot.getTimeToEnd() > 0:
            self.bot.sync(self.C, .1, f'Searching Table\nVisible Ids: {visible}')
            rgb, _, points = self.bot.getImageDepthPcl('l_cameraWrist')
            visible = self.tracker.track_markers(rgb, points)
            self.pcl.setPointCloud(points, rgb)
            self.tracker.tag_markers()

        self.bot.stop(self.C)
        self.C.view()


    def improve_tracking(self, id, times, start_height=0.25, end_height=0.18) -> bool:
        # min height for 640x360 is 0.15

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


    def get_gains(self):
        try:
            # We want to read out the current parameters. This requieres adding
            # m.def("params_get", []() { return graph2dict(rai::params()); }, "returns dict of parameters");
            # to robotic/rai/src/ry/module.cpp
            params = ry.params_get()
            kp_freq = np.array(params['Franka/Kp_freq'])
            kd_ratio = np.array(params['Franka/Kd_ratio'])
        except:
            # as fallback we use default values set in botop/src/Franka/franka.cpp
            kp_freq = np.array([20., 20., 20., 20., 10., 15., 10.])
            kd_ratio = np.array([.6, .6, .4, .4, .1, .5, .1])
        kp = kp_freq **2
        kd = 2 * kd_ratio * kp_freq
        return kp, kd


    def apply_force(self, z_force=-5, time=5):
        # this function contains two methods of applying force:
        # 1. setting a point below the surface and solving the IK
        # 2. computing the desired joint positions based on the PD-controller
        
        # 1:
        # the amount to move down is just a guess
        q_target, _ = komo_paths.move_down(self.C, 0.0025)
        self.bot.moveTo(q_target[0])
        
        while self.bot.getTimeToEnd() > 0:
            real_force = self.get_force()
            if np.isnan(real_force):
                self.bot.sync(self.C)
            else:
                print(real_force)
                self.bot.sync(self.C, viewMsg=f'Force: {real_force}')

        real_force = self.get_force()
        print(real_force)
        self.bot.sync(self.C, viewMsg=f'Force: {real_force}')
        self.C.view(True)

        # 2:
        # The robot is controlled (roughly) by
        # tau = kp(q_des -q) + kd(q_dotdes -q_dot) + Mq_dodot
        # (see https://github.com/MarcToussaint/botop/blob/master/src/Franka/franka.cpp).
        # q_des, q_dotdes are set by spline control. 
        # The python interface doesn't allow setting velocities, but
        # by choosing a large time horizon, we can assume that
        # q_dotdes \approx 0 and only care about setting q_des.
        # To that end we use tau = J^T f which yields
        # q_des = (J^T f)/kp + q
        kp, kd = self.get_gains()
        _, J = self.C.eval(ry.FS.position, ['l_gripper'])
        tau = J[2] * z_force # we apply the force in neg z direction
        q = self.bot.get_q()
        q_target = q + tau / (kp + kd / time)
        self.bot.move([q_target], [time])
        while self.bot.getTimeToEnd() > 0:
            real_force = self.get_force()
            if np.isnan(real_force):
                self.bot.sync(self.C)
            else:
                print(real_force)
                self.bot.sync(self.C, viewMsg=f'Force: {real_force}')


    def get_force(self):
        tau = self.bot.get_tauExternal()
        _, J = self.C.eval(ry.FS.position, ['l_gripper'])
        force_z = (np.linalg.pinv(J.T) @ tau) [2]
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
                print("\nstacktrace:")
                print_tb(e.__traceback__)
                print()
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
            success, positions = self.improve_tracking(id, times=30)
            if not success:
                self.tracker.drop_marker(id)
                continue
            all_positions.append(positions)
        
        # self.plot_improvement(all_positions)

        tracked_ids = self.tracker.get_tracked_markers()
        if tracked_ids == []:
            print("No markers found")
            return 1
        tracked_ids.sort()

        self.C.delFrame('pcl') # we no longer use the camera

        self.bot.home(self.C)

        self.C.view(True)

        # touch first marker
        approach_marker, feasible = komo_paths.approach_straight(self.C, self.tracker.get_marker_names(tracked_ids[0]), z_overwrite=PEN_HEIGHT, safety_dist=0.001) 
        if not feasible:
            print(f"Marker {tracked_ids[0]} not reachable.")
            return 1
        self.bot.moveAutoTimed(approach_marker)
        self.bot.wait(self.C)

        # connect the following markers
        connect_path, feasible = komo_paths.connect_points(self.C, self.tracker.get_marker_names(tracked_ids), z_overwrite=PEN_HEIGHT, safety_dist=0.001) 
        if not feasible:
            print(f"Path connecting markers not feasible.")
            return 1
        self.bot.moveAutoTimed(connect_path)
        self.bot.wait(self.C)

        # end
        self.C.view(True, "Program finished, press key to return bot to home and terminate.")
        self.bot.home(self.C)
        return 0
    

    @_execute_with_teardown
    def run_touch_all(self):
        # Search markers
        search_path, feasible = komo_paths.search_path(self.C, verbose=True)
        if not feasible:
            print("Search path not feasible, check for obstructions")
            return 1
        self.search(search_path)

        # improve positions
        all_positions = []
        for id in self.tracker.get_tracked_markers():
            success, positions = self.improve_tracking(id, times=30)
            if not success:
                self.tracker.drop_marker(id)
                continue
            all_positions.append(positions)
        
        # self.plot_improvement(all_positions)

        tracked_ids = self.tracker.get_tracked_markers()
        if tracked_ids == []:
            print("No markers found")
            return 1
        tracked_ids.sort()

        self.C.delFrame('pcl') # we no longer use the camera

        self.C.view(True)

        for id in self.tracker.get_tracked_markers():
            self.bot.home(self.C)
            approach_marker, feasible = komo_paths.approach_straight(self.C, self.tracker.get_marker_names(id), z_overwrite=PEN_HEIGHT, safety_dist=0.001) 
            if not feasible:
                print(f"Marker {id} not reachable.")
            self.bot.moveAutoTimed(approach_marker)
            self.bot.wait(self.C)

        # end
        self.C.view(True, "Program finished, press key to return bot to home and terminate.")
        self.bot.home(self.C)
        return 0


    @_execute_with_teardown
    def run_touch_and_push(self, marker_id):
        # Search marker
        search_path, feasible = komo_paths.search_path(self.C, verbose=True)
        if not feasible:
            print("Search path not feasible, check for obstructions")
            return 1
        
        if not self.search_for(marker_id, search_path):
            print("Marker was not found.")
            return 1

        # improve positions
        success, _ = self.improve_tracking(marker_id, times=50)
        if not success:
            print("Marker position could not be observed from above")
            return 1
        
        self.C.delFrame('pcl') # we no longer use the camera

        self.bot.home(self.C)
        # touch marker
        approach_marker, feasible = komo_paths.approach_straight(self.C, self.tracker.get_marker_names(marker_id), z_overwrite=TABLE_HEIGHT, safety_dist=0.0005, verbose=True)
        if not feasible:
            print(f"Marker is not reachable.")
            return 1
        self.bot.moveAutoTimed(approach_marker)
        self.bot.wait(self.C)
        self.C.view(True)
        self.apply_force()

        # end   
        self.C.view(True, "Program finished, press key to return bot to home and terminate.")
        self.bot.home(self.C)
        return 0


def main():
    program = FindAndTouchMarkers(real_robot=USE_REAL_ROBOT)
    match PROGRAM:
        case Programs.TOUCH_AND_PUSH:
            return program.run_touch_and_push(MARKER_TO_PUSH)
        case Programs.TOUCH_ALL:
            return program.run_touch_all()
        case Programs.CONNECT_MARKERS:
            return program.run_connect()
        case _:
            print("Unknown program")
            return 1


if __name__ == "__main__":
    sys.exit(main())
