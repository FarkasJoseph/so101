# Camera and arm calibration for the real runs

Everything here is in mm and in one frame, the same one that `x` and `y` in the run files use: the origin is on the desk under the
arm's shoulder, x goes ahead, y to the arm's left and z up.

| File | What it is |
|---|---|
| [by_time.json](by_time.json) | All three cameras at the times I have a copy from. Use this one for the runs in the folder above |
| [now/](now/) | The newest files, from 2 January 2027, 00:34. Copy them to `calibration/` at the top of the repo and the harness uses them |

`now/` has the desk camera (`eye.json`), the side camera (`side.json`), the wrist camera (`wrist.json`), what stands around the desk
(`around.json`), the joints' offsets and the height of the desk (`makecu.json`), and LeRobot's own motor calibration (`motors.json`).

## Which one for which run

Take the last `desk` and the last `side` whose `seen` is before the run started. `seen` is when that copy was saved, so the camera
may have been like that for a while before. Both cameras got bumped a lot, and the harness also corrects them by itself during a run,
by the wood's grain. So with a copy that is hours older than the run, expect to be off by a centimetre or so.

Known to be bad: the whole arm got turned by 3.7 degrees between 20:15 and 22:00 on 27 December, which moved things by up to 28 mm.
That's in the copies from `2026-12-28 00:27` on and not in the ones before, so the three runs from 22:01 on 27 December are off.
The side camera was also about 24 mm off from some time on 30 December until it was measured again on 2 January.

The wrist camera has been the same since 25 December, 18:30.

## The numbers

All pictures are 1280 x 720, and the middle of the lens is taken to be the middle of the picture.

- `camera`: a rotation vector (3 numbers, camera to desk), the camera's position (3, mm) and the natural log of the focal length in
  pixels. The camera looks along its own z, with x to the right and y down, as in OpenCV.
- `bent`: how the lens bends straight lines. What shows up `s` from the middle (in focal lengths) really lies in the direction
  `s / (1 + bent * s^2)`.
- `desk`: how high the desk is for the arm, which sags further out: `d[0] + d[1] * hypot(x, y) + d[2] * y`.
- The wrist camera has 8 numbers: the same 7, but measured from the gripper's tip and along the gripper's axes, and then `bent`.
- In `makecu.json`, `offsets_deg` are added to what the servos say, and `wrist_axis` is the line that the wrist really turns about.

[agent/eyes.py](../../eyes.py) does all of this, and [kinematics.py](../../../kinematics.py) says where the gripper is:

```python
import json
from eyes import Eye, carried, level  # from agent/

c = json.load(open("agent/runs/calibration/by_time.json"))["desk"][5]
eye = Eye(c["camera"], c["desk"], c["size"], c["bent"])
eye.pixel((250, 0, level(eye.desk, 250, 0)))  # where a place on the desk is in the picture
eye.place((640, 360))  # and the other way round
# the wrist's: carried(wrist, tip, turn, desk). Kinematics.fk() gives the tip, and turn is the gripper's rotation matrix, see turn() in agent/hands.py
```
