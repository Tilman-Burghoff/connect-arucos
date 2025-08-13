import sys
from collections.abc import Callable
import robotic as ry
import numpy as np
from movements import Movement

def setup(
    config_file: str = '../rai-robotModels/scenarios/pandaSingle.g',
    real_robot: bool = False
) -> tuple[ry.Config, ry.BotOp]:
    ry.params_add({'botsim/verbose': -1})
    C = ry.Config()
    C.addFile(ry.raiPath(config_file))
    bot = ry.BotOp(C, real_robot)
    C.view()
    return C, bot


def add_markers_on_table(
    C: ry.Config,
    n: int, 
    names: str | list[str] = "marker",
    z_height: float = 0.65,
    rotate_marker: bool = False
) -> dict[str, tuple[float, float]]:
    if type(names) is list:
        assert len(names) == n, f"list should to contain {n} names, but contains {len(names)}."
    else:
        names = [f"{names}_{i:02}" for i in range(n)]
    
    coordinates = dict()
    for name in names:
        marker = C.addFrame(name)
        marker.setShape(ry.ST.marker, [.2])
        markerPos = np.random.random(2) * np.array([1,.5]) - np.array([.5,0])
        if rotate_marker:
            markerRot = np.random.randint(0,360)
            marker.setPoseByText(f"E(0 0 {markerRot}")
        marker.setPosition(list(markerPos)+[z_height])
        coordinates[name] = markerPos

    return coordinates


def loop_movement(
    C: ry.Config,
    bot: ry.BotOp,
    times: int,
    setup: Callable[[ry.Config], None],
    movements: list[Movement]
) -> None:
    for i in range(times):
        print(f"Starting iteration {i}")
        print("Setup")
        setup(C)
        print("Solving Movement-NLPs")
        solved = 0
        for movement in movements:
            if not movement.solve():
                break
            solved += 1
        print(f"Solved {solved}/{len(movements)} Movements")
        print("Resetting robot")
        bot.gripperMove(ry.ArgWord._left)
        bot.home(C)
        bot.wait(C, forKeyPressed=False, forTimeToEnd=False, forGripper=True)
        movement_idx = 0
        for movement in movements:
            movement_idx += 1
            if movement_idx > solved:
                break
            print(f"Executing Movement {movement_idx}")
            movement.move()


def main() -> int:
    C, bot = setup()
    markers = add_markers_on_table(C, 5)
    print(markers)
    C.view()



if __name__ == "__main__":
    sys.exit(main())