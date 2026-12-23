"""What the arm can do, one skill a file. keys.py puts them on keys.

A skill that moves the arm is a generator. Each `yield {joint: deg}` is the goals for one tick, HZ of them a second, and
`yield {}` leaves the goals as they are. Whoever runs it sends them, so a skill can be stopped after any tick, and a new
one can be made of others with `yield from`. One that can't do its move raises Refused. The gripper is separate, so it
works while the arm moves.

    gripper.py      Gripper: toggle() clamps hard or opens a little. Call tick() all the time: it keeps the servo cool
    moves.py        to(): joints to a pose. Moves: extend_retract(), lower_raise()
    compliant.py    compliant(): holds still until pushed, then follows the hand and holds where it is left, until stopped
"""
HZ = 100


class Refused(Exception):
    """Why a skill won't move the arm."""
