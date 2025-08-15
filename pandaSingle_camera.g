world: {}

### table

origin (world): { Q: [0, 0, .6], shape: marker, size: [.03] }
table (origin): { Q: [0, 0, -.05], shape: ssBox, size: [2.3, 1.24, .1, .02], color: [.3, .3, .3], contact, logical:{ } }

## two pandas
Prefix: "l_"
Include: <../panda/panda.g>
Prefix: "r_"
Include: <../panda/panda.g>
Prefix: False

## position them on the table
Edit l_panda_base (origin): { Q: "t(-.4 -.3 .0) d(90 0 0 1)", motors, joint: rigid }
Edit r_panda_base (origin): { Q: "t( .4 -.3 .0) d(90 0 0 1)", motors, joint: rigid }

## copied from pandasTable_calibrated
Edit l_panda_base: { Q: "[-0.4, -0.3, 0, 0.707107, 0, 0, 0.707107]" }
Edit r_panda_base: { Q: "[0.402336, -0.298259, 0, 0.708997, 0, 0, 0.705212]" }

## make gripper dofs inactive (unselected)
Edit l_panda_finger_joint1: { joint_active: False }
Edit r_panda_finger_joint1: { joint_active: False }

### cameras

camera(world): {
 Q: "t(-0.01 -.2 2.) d(-150 1 0 0)",
 shape: camera, size: [.1],
 focalLength: 0.895, width: 640, height: 360, zRange: [.5, 100]
}

l_cameraWrist_o(l_gripper): {
 Q: [ 0.03056593, -0.0509864, 0.04855423, 0.02046703, 0.0075157, 0.99956733, -0.01974268],
 shape: camera, size: [.1],
 focalLength: 0.495, width: 640, height: 360, zRange: [.1, 10]
}

l_cameraWrist(l_cameraWrist_o): {
 Q: "t(0.0325 .0 0.)",
 shape: camera, size: [.1],
 focalLength: 0.495, width: 640, height: 360, zRange: [.01, 10]
}
