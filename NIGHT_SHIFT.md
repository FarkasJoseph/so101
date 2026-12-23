# Night shift, 2026-12-23

Three things: labs for the ETH lectures, a DIY mini π1 in sim, and a look at viser and pyroki. Branch `night-shift`,
nothing pushed. The real arm stays untouched all night: no script here opens COM11 until you run it.

## Plan

**A. Labs: one per lecture, 15 to 20 minutes on the arm** (`labs/`)

- [x] A1. Read all 11 lectures (transcripts and slides) and the course's own 4 homeworks. Done: 33 lab ideas, 11 picked
- [x] A2. A simulated arm that answers like the real one, so every lab can be tested without touching yours. `f0db7ee`
- [ ] A3. Write the 11 labs: guess first, do it on the arm, then check yourself
- [ ] A4. Run every lab in sim, then have a separate reviewer go through each as if they were you

**B. Mini π1, in sim** (`pi/`)

- [x] B1. Work out how π1 is built, from PI's paper and what its people have said. `f044332`,
      [pi/PI1.md](pi/PI1.md)
- [x] B2. Sim world: SO-101, coloured cubes and pads, instructions of one to three placements, and an expert to copy.
      `ba3e249`, `eaec27a`: 20,000 episodes, the expert finishes 93 to 100% of its lists
- [x] B3. One small transformer that learns text, images, future frames and actions. `adce8d4`: 7.7M parameters
- [ ] B4. The experiment: the arm's actions from the first step, against the arm's data last. Same model and same samples,
      plus three versions with one part taken out
- [ ] B5. Score them all on tables they never saw, and film the best

**C. viser and pyroki**

- [x] C1. Install both, load the SO-101, and time pyroki's IK against `kinematics.py`. Done, see [below](#viser-and-pyroki)
- [x] C2. A browser view of the arm that the labs and the mini π1 can both use. `f0db7ee`, `28a3add`: `labs/view.py`, and
      `pi/play.py` for the model

B2 goes first, because training needs the hours.

## Decisions I made for you

Labs
- One lab a lecture, picked from three ideas each. The leftovers are listed at the end of `labs/README.md`.
- Your bets and results go to `labs/notes/`, which git ignores, because this repo is public.
- The ETH course repo has no licence, so I link to its homework and copied none of it. Its slide PDFs are password
  protected: I left them locked and read the slides off the videos.

Mini π1
- It lives in `pi/` with its own environment, because it needs the GPU build of PyTorch. The arm's environment stays small.
- PI's site turns automated readers away, so I left it alone and read their paper on alphaXiv instead.
- The model starts from nothing, not from someone's vision-language model. That is the point of "action-native". So the
  half that acts may change the half that sees and reads, which PI forbids to protect its language model.
- The robot gets 2,000 of the 20,000 episodes in the comparison: robot time is what costs in real life.
- The comparison is 5 versions, 2 seeds and 5,000 steps each, about 25 minutes a run. That is enough to see a big gap and too
  little for a small one.
- After its main training the best model drives, and the scripted expert shows it how to carry on from wherever it ended up
  (DAgger, from your lecture 3). PI learns from its robot's own driving too, but with a value network in place of an expert.
- How the losses are weighed, the optimiser (Muon) and how actions are scaled are my picks. PI doesn't publish theirs.

viser
- Added to the main project for the labs' 3D page. It moved `websockets` from 17.4 to 16.1.1, which nothing here uses
  directly.

Your own files
- One line changed in `goto.py` (`a6c02d0`) and one in `arm.py` (`15c5059`), each in its own commit so it's easy to drop: see
  [the bugs](#two-bugs-in-your-files) below.

pyroki
- A page to try it on, `around.py`, sits on its own branch, `pyroki-try`, so that this one doesn't need JAX.

## viser and pyroki

**viser: yes, use it.** It's a Python library that puts a 3D scene and some sliders on a web page. What it's good for with
your arm is seeing what a script or a model is about to do before the arm does it. I built two things on it: `labs/view.py`
(drag a target, a see-through arm follows with your own IK) and `pi/play.py` (the mini π1 draws the 20 ways it's thinking of
moving). It places the arm exactly where `kinematics.py` does, showing 50 poses a second takes 8% of one core, and a run can be
saved as one HTML file that plays without Python (6.7 MB a minute).

What I'd do next with it, if you like the idea: `goto.py` shows the move on a see-through arm before you say yes. About 30
lines.

Four things that bit me, for when you use it yourself: anyone on the same Wi-Fi can open the page and move the sliders unless
you pass `host="127.0.0.1"`. If the port is taken it quietly uses the next one. Your callbacks run on another thread. And
`scene.as_html()` ends a recording that's running; use `get_scene_serializer().as_html()`.

**pyroki: not yet.** It solves for joint angles and whole paths on JAX, Google's library for fast maths.

- Joint angles (IK): 2.5 ms a solve against 45 ms for yours. But yours never missed over the desk in 300 tries, and nothing
  here needs 400 solves a second.
- Paths that go round things: this is what you don't have. With a box between start and end, moving every joint in a straight
  line hit it in 27 of 30 tries. pyroki's path went round in 30 of 30, never nearer than 9 mm, and took about a second to plan
  after a 20 s warm-up. Lifting over the box with your own IK also worked every time but took 7.2 s of moving against 2.9.
- So the day you want it to work around a board, a lamp or a soldering iron, that's the tool. To see it: `git switch
  pyroki-try`, `uv run around.py`, open http://localhost:8011 and drag the box into the arm's way. It cleared 20 random boxes
  out of 20, by MuJoCo's count. It never talks to the real arm.
- Two traps. A fresh install broke on 21 December, when JAX 0.12.2 came out: ask for `jax==0.12.1`. And its own IK example asks
  for a full position and direction, which five joints can't give: it got within 1 mm in 4% of tries, against 97% when asked
  for the tip and how far down it points.

**Your 7 mm.** Trying pyroki on the calibration showed where the error comes from: mostly the touches, not the maths. You
touched each corner twice, and the two touches are 6 to 18 mm apart. Fitting more unknowns makes it worse (13.8 mm on a corner
left out of the fit, against 9.2 with your three). In simulation, 24 touches in place of 8 take the tip's real error from 3.9
to 2.8 mm.

## Two bugs in your files

Neither fix has been tried on the real arm.

**`arm.move()` jerks after a stall.** If the PC stutters for 0.3 s in the middle of a move, the loop catches up by sending all
the positions it missed at once: 11 degrees in one go at the normal speed. `keys.py` already guards against that ("a late tick
isn't made up for"), so I gave `arm.move()` the same line. `goto.py` and `bringup.py` both move with it. My own lab kit had the
same bug, fixed in `6a2fdba`.

**`goto.py` can fold the arm through the table.** If one move turns the base more than about 150 degrees, from far right
to far left say, the IK sometimes found the point by folding the arm over backwards. The tip would have got there, with
the rest of the arm going through the table: in the maths, 10 of 38 such moves. Turns under 150 degrees were fine in 122
of 122. The IK starts from the joint angles the arm has now, so `plan()` now turns the base towards the point first, and
then it's 0 of 38.

## Log

- 06:10: the PC froze, and stayed that way until you restarted it at 11:45. Nothing was lost except the training run that was
  going. I can't say what did it, because Windows wrote nothing down. What the log does show is that this was the tenth time
  since 31 October that this PC went down without shutting down properly, so it isn't only tonight's work. Two of the ten
  (6 and 8 December) left code 0x101: a processor core stopped answering. That usually means hardware, firmware or a driver,
  not a program, so a BIOS update is the first thing I'd try.
- I may have pushed it, though: it was running flat out on the processor and the graphics chip, with 0.9 of 32 GB of memory
  free ten minutes before. Since the restart I run about half as much at once. On the way I found that my simulator set aside
  32 MB for each table and used 3; that's fixed in `e2e5b02`.
