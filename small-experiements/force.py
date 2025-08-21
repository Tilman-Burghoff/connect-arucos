import robotic as ry
import numpy as np

C = ry.Config()
C.addFile(ry.raiPath('scenarios/pandaSingle_camera.g'))
C.addFrame('test', 'l_cameraWrist').setShape(ry.ST.marker, [.1])

bot = ry.BotOp(C, True)

bot.hold(floating=True, damping=False)


while bot.getKeyPressed()!=ord('q'):
    bot.sync(C)

def get_force():
    tau = bot.get_tauExternal()
    _, J = C.eval(ry.FS.position, ['l_gripper'])
    force_z = (np.linalg.pinv(J.T) @ tau) [2]
    return force_z


# kp_freq and kd_ratio use default values set in botop/src/Franka/franka.cpp
# possible TODO create binding for getting params and use that to read values
kp_freq = np.array([20, 20, 20, 20, 10, 15, 10])
kd_ratio = np.array([.6, .6, .4, .4, .1, .5, .1])

kp = kp_freq **2
kd = 2 * kd_ratio * kp_freq
force = -5
time = 5

# The robot is controlled (roughly) by
# tau = kp(q_des -q) + kd(q_dotdes -q_dot) + Mq_dodot
# (see https://github.com/MarcToussaint/botop/blob/master/src/Franka/franka.cpp).
# q_des, q_dotdes are set by spline control. 
# We assume the gripper is in contact with a surface and therefore
# q_dot \approx 0. That leaves q_dotdes \approx (q_des - d)/ T.
# Finally, we use tau = J^T f which yields
# q_des = (J^T f)/(kp + kd/T) + q

print('applying force')
y, J = C.eval(ry.FS.position, ['l_gripper'])
tau = J[2] * (force) # we apply the force in z direction
q = bot.get_q()
q_target = q + tau / (kp + kd / time)
C.setJointState(q_target)
print(f'current pos: {y}, target pos: {C.eval(ry.FS.position, ["l_gripper"])[0]}')
C.setJointState(q)
bot.move([q_target], [time])
while bot.getTimeToEnd() > 0:
    bot.sync(C)
    f = get_force()
    print(f)
    C.view(message=f'applying force, current force: {f} N')
