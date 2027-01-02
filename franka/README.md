# Franka Research 3 deployment

The fixed-base deployment of the framework (paper section "Deployment on a Fixed-Base Manipulator"). Operator
tracking, grounding and segmentation run on the same nodes as the Spot, selected by parameters. This folder holds what has
no Spot counterpart: the MPC node as extended for the FR3, the teleoperation node with the gamepad baseline, the grasp
generation, the map of the workspace, the camera calibration and the link to the arm controller.

## Files

| Path | Role |
|---|---|
| `mpc/curobo_mpc_node.py` | cuRobo MPC node run with `robot:=franka`: potential field toward the selected grasp (`pf_*`, settable while running), collision spheres for a held object, joint-trajectory output. Imports `held_attach.py` and `pf_intent.py` |
| `mpc/fr3_vcap1.2_acc10.yml` | cuRobo robot configuration of the FR3 with the Franka Hand |
| `mpc/spheres/fr3_mesh.yml` | FR3 collision spheres named by the robot configuration |
| `mpc/mpc_override.yml` | MPPI overrides, read from the folder of the robot configuration |
| `mpc/pf.yaml` | potential-field and held-object parameters |
| `teleop/fr3_input_teleop.py` | teleoperation node. `input_source:=joystick` is the gamepad baseline, `input_source:=zed` follows the operator wrist. Imports `joystick_grasp.py` (autonomous grasp on a button), `held_fit.py`, `cartesian_review.py`, `teleop_mapping.py` and `curobo_start.py` |
| `teleop/fr3_joy_teleop.yaml` | its parameters |
| `control/fr3_arm_jtc.yaml` | joint trajectory controller `fr3_arm_controller` |
| `control/direct_topic_fwd.py` | passes the MPC command to the controller only while the operator is engaged |
| `control/stick_goal_relay.py` | turns the teleoperation target (fingertips) into the MPC goal (`fr3_hand`) |
| `control/fr3_home.py` | joint-space return to the home pose, started by the teleoperation node. Imports `fr3_kin.py` |
| `mapping/robot_segmenter.py` | removes the arm from the depth images (cuRobo `RobotSegmenter`) |
| `mapping/mask_sync.py` | pairs the SAM 2 mask with every depth frame for nvblox |
| `mapping/nvblox_fr3.yaml` | nvblox parameters: 2 cm voxels, one static camera, the target in the dynamic layer |
| `mapping/camera_tf.py` | publishes the calibrated camera pose |
| `calibration/capture_pose.py`, `fit.py`, `calib_check.py` | camera-to-base calibration against the arm, and its check |
| `grasp/grasp_node.py` | object cloud, GraspGenX, selection, and the grasp goal. Uses `grasp_infer.py` and `grasp_select.py` |

## Shared nodes on the FR3

A single external ZED 2i (`zed1`) observes the workspace: its images feed the grounding and the segmentation, its depth
feeds the volumetric map. A second ZED 2i (`zed3`) faces the operator.

| Node | Parameters |
|---|---|
| `wrist_detector.py` | `color_topic:=/zed3/zed_node/rgb/image_rect_color depth_topic:=/zed3/zed_node/depth/depth_registered camera_info_topic:=/zed3/zed_node/rgb/camera_info output_frame:=fr3_link0 shoulder_offset:=[0.0,0.0,0.0] robot_reach:=0.855 scale_factor:=1.3153846153846154 teleop_udp_port:=47813 visualize:=false` |
| `sam2_tracker_node.py` | `rgb_topic:=/zed1/zed_node/rgb/image_rect_color depth_topic:=/zed1/zed_node/depth/depth_registered depth_info_topic:=/zed1/zed_node/depth/camera_info segmentation_mask_topic:=/zed1/segmentation_mask visualize:=false target_parent_frame:=fr3_link0` |
| `tf_projection_node.py` | `robot:=franka hand_camera_frame:=zed1_left_camera_optical_frame` |
| `vlm_relocalize_node.py` | `rgb_topic:=/zed1/zed_node/rgb/image_rect_color camera_info_topic:=/zed1/zed_node/rgb/camera_info target_frame:=fr3_link0 min_abs_rotation_deg:=360.0 stability_check_enabled:=false` |
| `coordinator_node.py` | `vlm_service_name:=/vlm/trigger_relocalize` |

Grounding uses the same Qwen3-VL server as the Spot (`vlm_url`). The camera is fixed, so the grounding node runs without
roll correction and without the camera-motion check. The wrist detector sends each target to the teleoperation node over
UDP (`teleop_udp_port`).

With the default parameters the shared nodes behave as on the Spot, except:

- `sam2_tracker_node.py`: `hand_seed_pixel_stamp_tolerance_s` defaults to 2.0 (was 0.5) and a seed pixel is accepted
  up to the image edge (the margin was 20 px).
- `tf_projection_node.py`: a new seed re-latches `target_object` at once, and a transform chain with stamp 0 (all
  static) is not treated as stale.
- `wrist_detector.py`: a torso landmark more than 10 cm off the median torso depth is moved back to that depth; the
  annotated image is also published on `/spot_wrist/overlay/compressed`.
- `coordinator_node.py`: every prompt change triggers grounding (no ordering of the change ids), and a failed
  grounding after a prompt change is retried after 3, 6 and 12 s.

## Running the FR3 nodes

All commands run from this folder.

```bash
# Driver (franka_ros2, ROS 2 Jazzy) and controller
ros2 launch franka_bringup franka.launch.py robot_type:=fr3 robot_ip:=<ROBOT_IP> load_gripper:=true
ros2 run controller_manager spawner fr3_arm_controller -p control/fr3_arm_jtc.yaml
python3 control/direct_topic_fwd.py
python3 control/stick_goal_relay.py

# Camera pose, with the file written by calibration/fit.py. Run the ZED wrapper of zed1 with publish_tf:=false
python3 mapping/camera_tf.py --calib extrinsic_zed1.json --cam zed1

# Map. --depth-scale is the depth_scale of the same file. robot_segmenter.py needs the cuRobo environment
python3 mapping/robot_segmenter.py --robot $PWD/mpc/fr3_vcap1.2_acc10.yml --depth-scale <depth_scale>
python3 mapping/mask_sync.py
ros2 run nvblox_ros nvblox_node --ros-args --params-file mapping/nvblox_fr3.yaml -r __node:=nvblox_curobo \
  -r camera_0/depth/image:=/franka_seg/depth -r camera_0/depth/camera_info:=/zed1/zed_node/depth/camera_info \
  -r camera_0/color/image:=/zed1/zed_node/rgb/image_rect_color \
  -r camera_0/color/camera_info:=/zed1/zed_node/rgb/camera_info \
  -r camera_0/mask/image:=/target_mask -r camera_0/mask/camera_info:=/zed1/zed_node/depth/camera_info

# Grasp generation. Plan again for every new target
python3 grasp/grasp_node.py --graspgen-python <GraspGenX>/.venv/bin/python
ros2 service call /grasp_node/plan std_srvs/srv/Trigger

# MPC (cuRobo environment). mpc_override.yml must sit next to the robot configuration.
python3 mpc/curobo_mpc_node.py --ros-args -r __node:=fr3_joystick_mpc \
  -r /wrist_pose:=/fr3_joystick_mpc/wrist_goal -r /arm/joint_command:=/fr3_joystick_mpc/joint_preview \
  -p robot:=franka -p base_frame:=fr3_link0 -p robot_config:=$PWD/mpc/fr3_vcap1.2_acc10.yml \
  -p use_sim:=false -p use_ros2_control:=false -p use_esdf:=true -p voxel_size:=0.02 \
  -p grid_size_m:=[1.0,1.4,1.0] -p grid_center_m:=[0.3,0.0,0.5] \
  -p esdf_service_name:=/nvblox_curobo/get_esdf_and_gradient -p esdf_frame_id:=fr3_link0 \
  -p esdf_global_frame:=fr3_link0 -p esdf_update_rate:=4.0 -p feedback_mode:=hybrid -p start_active:=false \
  -p command_type:=joint_trajectory -p command_period:=0.02 -p mpc_on_infeasible:=keep --params-file mpc/pf.yaml

# Teleoperation (franka_ros2 environment, ROS 2 Jazzy)
python3 teleop/fr3_input_teleop.py --ros-args --params-file teleop/fr3_joy_teleop.yaml -p joy_device:=auto \
  -p control_frame:=fr3_hand_tcp -p linear_speed:=0.20 -p vertical_speed:=0.16 -p angular_speed_deg:=30.0 \
  -p speed_scale:=0.625 -p rot_scale:=0.5 -p max_step:=0.02 -p max_slew_deg:=4.0 -p max_error:=10.0 \
  -p max_rot_error_deg:=30.0 -p use_workspace_box:=true -p workspace_min:=[0.10,-0.70,0.03] \
  -p workspace_max:=[0.80,0.70,1.00] -p max_lead:=0.03 -p input_source:=joystick -p auto_grasp_enabled:=true \
  -p quick_grasp_target_topic:=/quick_grasp_target -p quick_grasp_tol_m:=0.02 -p quick_grasp_width_m:=0.04 \
  -p controller:=fr3_curobo -p direct_mpc:=true
```

## Grasp generation

`grasp_node.py` cuts the target out of the robot-free depth with the SAM 2 mask and sends the point cloud to
[GraspGenX](https://github.com/NVlabs/GraspGenX) with the `franka_panda` gripper. The score of a candidate is its
confidence times how centred it is on the object times how much of the object lies between the fingertips. Approaches
far from vertical are left out while enough others remain. The best candidate goes to `/quick_grasp_target` (the
autonomous grasp of `joystick_grasp.py`) and `/grasp_target` (the potential field of the MPC), and moves with the object
until the next plan. `python3 grasp/tests/test_grasp_rank.py` tests the selection without a robot or a GPU.

## Camera calibration

The workspace camera is static. `fit.py` aligns its depth with the visual meshes of the arm over several arm poses, and
fits the camera pose together with a depth scale. Any other method works too, as long as it gives `T_base_cam`, the 4x4
pose of the left optical frame in `fr3_link0`.

```bash
# Once: fr3.urdf is the one cuRobo uses (see below), the meshes come from franka_description
cp <curobo>/content/assets/robot/fr3_description/fr3.urdf calibration/fr3.urdf
git clone -b 2.9.0 https://github.com/frankarobotics/franka_description calibration/meshes/franka_description

# At least 4 arm poses (we used 10), spread over the workspace and in view of the camera. Hold the arm still
python3 calibration/capture_pose.py run1 P0
python3 calibration/capture_pose.py run1 P1
# rough.json: {"T_base_cam": [[...], [...], [...], [0, 0, 0, 1]]}, within about 10 cm of the truth
python3 calibration/fit.py run1 --init rough.json --table-z <table height in fr3_link0>

# Later: is it still right?
python3 calibration/capture_pose.py check now
python3 calibration/calib_check.py check now --calib run1/extrinsic_zed1.json --table-z <table height in fr3_link0>
```

With a table that is not at z = 0, also pass `--z-floor <table height + 0.015>` to `grasp_node.py`.

## Not in this repository

- **cuRobo assets.** The robot configuration names `robot/fr3_description/fr3.urdf` and `spheres/fr3_mesh.yml` inside
  cuRobo's content tree: put the `fr3` URDF with the Franka Hand from franka_description 2.9.0 under
  `content/assets/robot/fr3_description/` and copy `mpc/spheres/fr3_mesh.yml` to `content/configs/robot/spheres/`.
- **Third-party packages**, to install from their authors: [franka_ros2](https://github.com/frankarobotics/franka_ros2),
  [Isaac ROS nvblox](https://github.com/NVIDIA-ISAAC-ROS/isaac_ros_nvblox) 3.2, GraspGenX with its model weights, and
  [cuRobo](https://github.com/NVlabs/curobo).
- **Our camera pose.** It is specific to our cell.
