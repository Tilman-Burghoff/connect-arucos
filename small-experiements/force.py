import robotic as ry
import numpy as np

C = ry.Config()
C.addFile(ry.raiPath('scenarios/pandaSingle_camera.g'))

bot = ry.BotOp(C, True)

bot.hold(floating=True, damping=False)


while bot.getKeyPressed()!=ord('q'):
    bot.sync(C)

def get_force():
    tau = bot.get_tauExternal()
    _, J = C.eval(ry.FS.position, ['l_gripper'])
    force_z = (np.linalg.pinv(J.T) @ tau) [2]
    return force_z



kp_freq = np.array([20, 20, 20, 20, 10, 15, 10])
kp = kp_freq **2
force = 5


# The robot is controlled (roughly) by
# tau = kp(q_des -q) + kd(q_dotdes -q_dot) + Mq_dodot
# (see https://github.com/MarcToussaint/botop/blob/master/src/Franka/franka.cpp).
# q_des, q_dotdes are set by spline control. 
# The python interface doesn't allow setting velocities, but
# by choosing a large time horizon, we can assume that
# q_dotdes \approx 0 and only care about setting q_des.
# To that end we use tau = J^T f which yields
# q_des = (J^T f)/kp + q

print('applying force')
y, J = C.eval(ry.FS.position, ['l_gripper'])
tau = J[2] * force # we apply the force in z direction
q = bot.get_q()
q_target = q - tau / kp
C.setJointState(q_target)
print(f'current pos: {y}, target pos: {C.eval(ry.FS.position, ["l_gripper"])[0]}')
C.view(True)
C.setJointState(q)
bot.move([q_target], [10])
while bot.getTimeToEnd() > 0:
    bot.sync(C)
    f = get_force()
    print(f)
    C.view(message=f'applying force, current force: {f} N')



