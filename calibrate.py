import main
import komo_paths
import robotic as ry
import numpy as np
from aruco_tracker import Smoothing

program = main.FindAndTouchMarkers(real_robot=True)
C = program.C
bot = program.bot
tracker = program.tracker
tracker.position_smoothing = Smoothing.LAST



bot.getImageDepthPcl('l_cameraWrist')
bot.hold(floating=True, damping=False)
while bot.getKeyPressed()!=ord('q'):
    rgb, depth, points = bot.getImageDepthPcl('l_cameraWrist')
    tracker.track_markers(rgb, points)
    program.pcl.setPointCloud(points, rgb)
    tracker.tag_markers()
    bot.sync(C, .1, 'Find markers by moving the robot, press q when done.')

tracker.position_smoothing = Smoothing.FILTER
for id in tracker.get_tracked_markers():
    success, _ = program.improve_tracking(id, times=50)
    if not success:
        print(f'ignoring marker {id}')
        tracker.drop_marker(id)
        continue


real_coords = dict()
for id in tracker.get_tracked_markers():
    bot.home(C)
    path, feas = komo_paths.approach_straight(C, f'marker_{id}', z_overwrite=.62)
    if feas:
        bot.moveAutoTimed(path)
        bot.wait(C)
    bot.hold(floating=True, damping=False)

    while bot.getKeyPressed()!=ord('q'):
        bot.sync(C, viewMsg="Move gripper to marker, then press q.")

    real_coords[id] = C.eval(ry.FS.position, ['l_gripper'])[0]


avg_offset = np.zeros((3))

for id in tracker.get_tracked_markers():
    real = real_coords[id]
    measured = tracker[id]
    offset = real - measured
    print(f'Marker {id}, real coordinate {real}, measured coordinate {measured}, offset {offset}')
    avg_offset += offset

print(f'average offset: {avg_offset / len(tracker)}')