# ChessRobot

A 4-DOF Chinese chess robot with camera-based perception and electromagnetic pick-and-place.

[简体中文](README_ZH.md) · **English** · [日本語](README_JA.md)

> **Vision candidate: `v2.3.0-vision-offline-rc.1` (2026-11-05).** Gen4 observation, game-state synchronization and fresh-frame action verification passed 180 offline tests. Status: **CONDITIONAL**; physical calibration and camera/arm validation are pending. Observation is the default. [Version notes](docs/releases/v2.3.0-vision-offline-rc.1.md) · [Runbook (Chinese)](docs/vision-readiness.zh-CN.md). The course-prototype descriptions below document the earlier physical system.

**Explore the implementation:** [Vision](docs/technical-notes.en.md#vision-history) · [Motion control](docs/technical-notes.en.md#motion-hardware) · [Game decision](docs/technical-notes.en.md#game-decision) · [Mathematical models](docs/technical-notes.en.md#mathematical-models) · [Hardware gallery](docs/technical-notes.en.md#hardware-gallery) · [Setup](docs/setup.en.md)

ChessRobot, also called “智弈·灵手”, is a team-built undergraduate robotics project. An overhead camera detects human moves, a software board selects a response, and a four-joint arm transfers magnetic pieces. The project explores how perception, game state, and physical actuation can work together on a small desktop board.

The course prototype uses **human-confirmed moves**. Its vision development progressed from circle detection and character classification to YOLO localization and temporal stabilization. Generation 4 adds automatic board rectification and grid classification to the observation and simulation workflows for non-opening positions.

![Physical robot demonstration](docs/images/demo_robot_arm_1.gif)

[Watch the full physical demonstration](https://www.bilibili.com/video/BV1aXLn6HEQd): magnetic pickup, transfer, and placement on the course prototype.

## Course prototype architecture

```mermaid
flowchart LR
    Camera[Overhead camera] --> Vision[YOLO localization and grid mapping]
    Confirm[Human move confirmation] --> Vision
    Vision --> Queue[Move queue]
    Queue --> Board[Board state and move checks]
    Board --> Decision[CNN scoring with motion checks]
    Decision --> Motion[Analytical IK and waypoint control]
    Motion --> Bridge[CH347 and PCA9685]
    Bridge --> Arm[Four servos and electromagnet]
    Motion -. Suppress move reports during actuation .-> Vision
```

Processing runs on a Windows PC. A CH347 USB bridge connects the PC to the PCA9685 servo driver and relay control. A USB camera observes a 35 × 35 cm beige flexible board with 32 handmade magnetic pieces, approximately 30 mm in diameter. The hardware geometry, calibration, and compensation values are specific to this prototype.

## System modules and engineering design

### Vision: from character recognition to structured board state

The vision module converts camera images into changes on the board. The course prototype used single-class YOLO localization and a four-point homography to map centers into a 10 × 9 grid. ROI masking, CLAHE, centroid smoothing, track energy, and history voting address background interference and unstable detections. Piece identities come from a standard opening and move history; the human presses Space to confirm a board snapshot.

These four generations describe successive responses to engineering bottlenecks. Generation 3 ran on the course prototype. Generation 4 is the current offline vision candidate.

| Generation | Approach and work | Main finding and status |
| :--- | :--- | :--- |
| **1 — Circles and characters** | Hough-circle localization, color analysis, and a grayscale ResNet-18 character classifier trained with synthetic character images. | Historical prototype. Lighting, small character crops, and the synthetic-to-real gap limited physical-board recognition. |
| **2 — Multi-class YOLO** | Physical image acquisition, manual annotation, and YOLO fine-tuning for 14 piece classes. Team records describe 500 images of the original green mat and 120 after changing to beige. | Historical experiments. The board change introduced domain shift; similar characters remained difficult to distinguish. |
| **3 — Localization and state tracking** | Single-class localization, homography mapping, track stabilization, and human-confirmed board differences. | Physical course prototype, with standard-opening initialization and manual confirmation. |
| **4 — Rectified grid classification** | Four-corner pose estimation, perspective normalization, synthetic board data, and Swin-based classification of 90 intersections into 16 states. | Integrated into observation and simulation, with offline verification. Physical calibration and camera/arm acceptance remain pending. |

The default recognizer uses SwinV2 Nano. The [opening comparison](recognition/evaluation_results/evaluation_metrics.json) runs Nano and experimental Tiny on the same 40 photographs before rule refinement. It measures agreement with one opening layout. The robot’s move results are recorded separately. The legacy YOLO training script checks a single `piece` class. For Gen4, the three synthesis loaders remove pixel-identical close-ups within each class. Collection and diagnostics report only completed writes.

[Vision algorithms, data, and training records](docs/technical-notes.en.md#vision-history) · [Generation 3 mechanisms](docs/technical-notes.en.md#vision-generation-3)

### Motion control: from board intersections to magnetic pickup

The motion module converts move endpoints into arm coordinates and coordinates four joints and an electromagnet for transfers and captures.

- **Coordinates and IK:** grid spacing, river width, and board offset define millimeter targets. Analytical geometric IK solves shoulder/elbow angles while keeping the tool directed downward.
- **Placement compensation:** empirical lateral scaling, radial correction, and reach-dependent height correction are applied before IK and tuned for placement offsets on this hardware.
- **Pickup and transfer:** lateral travel occurs at clearance height. An 8 mm near-board hover precedes slow vertical contact; captures remove the target piece before transferring the moving piece.
- **Interpolation and hardware:** Cartesian waypoints are interpolated at nominal 50 Hz. Joint angles become pulse commands through CH347 and PCA9685, while a GPIO-controlled relay switches the electromagnet.
- **Software stop:** the controller rechecks the stop flag after motion monitoring and before each servo or magnet command. A stop request waits for any write in progress to finish. Driver shutdown still switches the magnet off.

The implementation uses prescribed motion sequences and empirical compensation without measured joint-position or placement feedback. [Motion design, calibration, and equations](docs/technical-notes.en.md#motion-hardware)

### Game decision: rule-based candidates and neural scores

The decision module maintains the software board and turns detected human moves into robot responses.

- **Board and rules:** a 10 × 9 board stores both sides. Movement constraints include horse-leg and elephant-eye obstruction, river and palace boundaries, and blocked paths; these checks generate candidate moves. A missing general, checkmate or stalemate ends the game.
- **State and action encoding:** fourteen piece types become a 14 × 10 × 9 tensor. Ninety source and ninety destination intersections define an 8,100-dimensional action space.
- **Move selection:** Hardware mode requires `game/aaa.pth`. The PyTorch CNN ranks legal moves whose nominal trajectories pass the servo checks. Random fallback is confined to software play. [Historical decision weights](https://github.com/TJS-Git-Hub/ChessRobot/releases/tag/chessnet-legacy-weights-v1)

Historical decision code also contains supervised learning from board-state/move pairs extracted from game records. The technical notes distinguish that training path from current inference and explain rule coverage. [Decision network, training, and integration](docs/technical-notes.en.md#game-decision)

## Coordination in the course prototype

1. **Perception and confirmation:** the vision thread keeps capturing frames. After human confirmation, board differences produce source/destination coordinates for the move queue.
2. **State and decision:** the main thread converts coordinates, checks and applies the human move, then asks the rule module and decision network for a response.
3. **Physical execution:** validate the robot move, suppress visual reports, and execute the transfer or capture. Commit the software move and piece count only after the command sequence returns successfully; stop on failure for manual physical reconciliation.
4. **Next turn:** after the motion sequence returns, the expected piece count and vision baseline are updated before waiting for the human again.

The Gen4 candidate adds a check before committing a robot move. A new frame must match the expected board and show the target piece within tolerance. This path has been tested in simulation. Camera and arm validation is pending. [Coordination and verification](docs/technical-notes.en.md#system-coordination)

## Team contributions

| Member | Main responsibility | Contribution |
| :--- | :--- | :--- |
| **Tian Junshuo / 田峻硕** | Team lead, mechanics and motion | Arm assembly, hardware drivers, inverse kinematics, and pickup/transfer motion. |
| **Chaoran Liu / 刘超然** | Vision perception | Independently collected and annotated the physical vision data; led vision experiments and iteration, prepared the board and magnetic pieces, developed the GUI prototype, and assisted motion-compensation parameter tuning. Leads the fourth-generation vision work. |
| **Zichen Zhang / 张子琛** | Game rules and decision | Board representation, movement rules, and the PyTorch move-selection module. |
| **Yilong Xing / 邢艺龙** | System integration and fixtures | Electrical wiring, power distribution, end-effector fixtures, and assistance with hardware integration. |

Reports, slides, and oral presentations were shared by all four members. Module ownership distinguishes individual work from the complete team's system.

## Validation and current scope

| Evidence | Observation | Scope |
| :--- | :--- | :--- |
| Course prototype placement trial | **18 of 20 consecutive robot moves covered the target intersection center**; two were offset. | A 90% center-coverage rate in this small trial. It is not a measured millimeter error, a recognition score, or a full-match success rate. |
| Physical video | Magnetic pickup, transfer, placement, and return motions. | Demonstration of the course prototype, not a controlled recognition benchmark. |
| Vision data collection | Team-reported 620 annotated physical images across two board backgrounds. | Describes dataset preparation, not model accuracy; raw training data are not fully included in this repository. |
| Fourth-generation vision | 180 checks passed for the November 2026 offline candidate. | Covers observation, state synchronization and post-move frame checks. Physical validation is pending. |

The course prototype requires a standard opening, four-corner calibration and human move confirmation. The brightness-based orientation estimate can be overridden with `1` or `2`. Capture tracking, GUI interfaces, reach, and motion-result handling are documented together under [implementation and reproduction boundaries](docs/technical-notes.en.md#validation).

## Quick start

For a device-free check of the current candidate, run the simulation entry point below. `requirements.txt` provides dependency lower bounds rather than a tested environment lockfile.

```powershell
git clone https://github.com/TJS-Git-Hub/ChessRobot.git
cd ChessRobot
python -m pip install -r requirements.txt
```

The simulation uses a fake camera, recognizer and arm.

```powershell
python -B main.py --mode simulate
```

Standard games start with Red. Both the CLI and GUI require `--initialize-from-vision` with `--turn black`. Space requests a board check only with the legacy vision adapter.

Q and Esc remain responsive during a Gen4 camera stall. After the first valid frame, the main program and unified diagnostics stop if no fresh frame arrives for more than 2 seconds. Gen4 checks for cancellation before opening the camera. The Qt console distinguishes a cancelled start from a timeout and preserves initialization and shutdown errors. On stop, it clears the video and board and discards queued observations. If a stop closes the vision adapter’s own executor just as a frame is submitted, the adapter cancels that submission and still reports unrelated inference errors. In unified diagnostics, `R` immediately clears the current snapshot and image references while retaining the committed board for reconfirmation. Both diagnostics keep checking for hand occlusion during a stall without counting duplicate frames as new votes. In the HD preview, `R` resets the observation baseline. Resetting or exiting clears the previous result. Only the HD preview supports `L` (coordinate labels) and `F` (full screen). The manual Gen3 fallback stops on failed reads or expired frames. For live observation, model files and calibration requirements, see the [Gen4 runbook (Chinese)](docs/vision-readiness.zh-CN.md). The [course-prototype guide](docs/setup.en.md) describes the earlier setup.

[Vision diagnostics](tools/vision_debug.py) publish each batch with JSON last and roll back on write failure. The raw image and preview use `frame_id`. The corrected image uses `snapshot.frame_id` and can come from an earlier frame. [Servo calibration](tools/calibrate_servo.py) and the [electromagnet test](tools/test_electromagnet.py) attempt to close open devices on error while preserving the original exception. Servo calibration prints the full configuration only after all four channels are confirmed. A partial exit (`q`) returns 2, an error returns 1 and Ctrl+C returns 130.

## Further development and documentation

- **Vision:** evaluate the integrated candidate on independent board images and live camera sequences, including captures, partial occlusion, displaced pieces and endgames.
- **Motion:** align reach calculations with the active calibration, repeat placement trials across the board, and investigate smoother acceleration profiles.
- **Decision and integration:** validate movement constraints and checkpoint behavior, validate the connected GUI on hardware, and evaluate future decision improvements against a defined baseline.

[Technical notes](docs/technical-notes.en.md) cover algorithms, code references, results, and development status. The [setup guide](docs/setup.en.md) covers dependencies and operation. Each document links to its Chinese and Japanese versions.

Code in this repository is provided under the [MIT License](LICENSE). The project uses Ultralytics YOLO, OpenCV, PyTorch, PyQt5, and WCH hardware interfaces. The fourth-generation study also draws on OpenMMLab and a referenced Chinese-chess recognition implementation, identified in the technical notes. Third-party components retain their respective licenses.

## Maintenance and offline validation

Maintenance revision (2026-10): fixed the black-pixel ratio, GUI video and tuple-based board display; move filtering now rejects self-check and facing generals. Each interpolation segment is checked by IK before dispatch, driver failures propagate, and robot moves are committed to the software board only after the command sequence returns successfully. Failure stops operation and requires physical inspection. A software stop does not cut hardware power. Seven offline regression tests pass; no camera, CH347 or robot was connected and historical placement results were not remeasured.

2026-12-20 · Confirm the arm is at (220, 50, 150) mm before using `--confirm-wait-pose`. The controller rechecks all interpolated points with measured offsets, including captures and the return path, before issuing any commands. If a straight transfer exceeds the elbow limit, the planner checks a two-leg path over `e4` at Z = 70 mm. With zero offsets, 73 of 90 pickup paths pass. The other 17 contact points include all nine in Black’s palace. After `e6 → e5`, 25 of 44 legal replies pass the trajectory check.

Hardware mode rejects moves that leave every legal reply to an immediate check outside the arm’s range. At each turn the planner prefers candidates that preserve a reachable response to Red’s next move, including quiet setups. It also examines replies to successive checks. If a measured offset pushes the elbow outside its limits, the planner may reselect once before issuing an action token. If only the captured piece’s offset invalidates the route, the same attacker may move elsewhere. Otherwise the planner excludes the starting square. It checks the board and offsets again on a new frame. There is no automatic retry after motion starts. When no candidate passes the required checks, motion stops and the rules result remains separate. Preflight and output use the same 12-bit PWM conversion. Both the requested pulse and its nominal encoded width must fall within the calibrated limits. During motion, board inference pauses while camera and hand checks continue. A detected hand, lost frame or stale check stops further commands and leaves the last confirmed position unchanged.

When resuming from vision, the rules reject two pawns of the same side on one file if neither has crossed the river. Observation remains unrestricted.

With hand checks enabled, reading the same camera frame twice adds no board vote. Before committing either player’s move, the system checks the latest hand result, even between frames. A hand over the board, a missing result or one older than 0.50 s invalidates the pending move and requires a fresh, stable board observation.

A board conflict, excessive placement error or missing confirmation blocks the move until manual reconciliation. A conflict before commit still vetoes a match, and later frames cannot clear a failure. The first valid match must be published before the verification deadline, even if the waiting thread resumes later. Source tests use a synthetic board. Offline model acceptance requires RTMPose and SwinV2 Nano. See the [checklist](docs/vision-readiness.zh-CN.md) for separate photo and auxiliary model checks.
