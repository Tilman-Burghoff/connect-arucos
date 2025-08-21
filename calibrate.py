import main
import komo_paths
import robotic as ry
import numpy as np

program = main.FindAndTouchMarkers()
search_path, feasible = komo_paths.search_path_orient_gripper(program.C)
program.search(search_path)


for id in program.tracker.get_tracked_markers():
    success, positions = program.improve_tracking(id, times=20)
    if not success:
        program.tracker.drop_marker(id)
        continue

real_coords = dict()
for id in program.tracker.get_tracked_markers():
    program.bot.home(program.C)
    path, feas = komo_paths.approach_straight(program.C, f'marker_{id}', z_overwrite=.615)
    if feas:
        program.bot.moveAutoTimed(path)
        program.bot.wait(program.C)
    program.bot.hold(floating=True, damping=False)

    while program.bot.getKeyPressed()!=ord('q'):
        program.bot.sync(program.C)

    real_coords[id] = program.C.eval(ry.FS.position, ['l_gripper'])[0]

avg_offset = np.zeros((3))


for id in program.tracker.get_tracked_markers():
    real = real_coords[id]
    measured = program.tracker[id]
    offset = real - measured
    print(f'Marker {id}, real coordinate {real}, measured coordinate {measured}, offset {offset}')
    avg_offset += offset

print(f'average offset: {avg_offset / len(program.tracker)}')