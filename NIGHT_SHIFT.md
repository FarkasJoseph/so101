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

- [ ] B1. Work out how π1 is built, with each claim marked: from PI, from the press, or my guess
- [x] B2. Sim world: SO-101, coloured cubes and pads, instructions of one to three placements, and an expert to copy.
      `ba3e249`, `eaec27a`: 20,000 episodes, the expert finishes 93 to 100% of its lists
- [x] B3. One small transformer that learns text, images, future frames and actions. `adce8d4`: 7.7M parameters
- [ ] B4. The experiment: actions from the first step against vision and language first, actions bolted on later. Same
      model, data and compute
- [ ] B5. Score both by success rate and by PI's "task horizon" (how long a task it can still do), with videos

**C. viser and pyroki**

- [ ] C1. Install both, load the SO-101, and time pyroki's IK against `kinematics.py`
- [ ] C2. A browser view of the arm that the labs and the mini π1 can both use

B2 goes first, because training needs the hours.

## Decisions I made for you

Labs
- One lab a lecture, picked from three ideas each. The other 22 are listed at the end of `labs/README.md`.
- Your bets and results go to `labs/notes/`, which git ignores, because this repo is public.
- The ETH course repo has no licence, so I link to its homework and copied none of it. Its slide PDFs are password
  protected: I left them locked and read the slides off the videos.

Mini π1
- It lives in `pi/` with its own environment, because it needs the GPU build of PyTorch. The arm's environment stays small.
- PI's site turns automated readers away, so I left it alone and read their paper on alphaXiv instead.
- The model starts from nothing, not from someone's vision-language model. That is the point of "action-native".
- The robot gets 2,000 of the 20,000 episodes in the comparison: robot time is what costs in real life.

viser
- Added to the main project for the labs' 3D page. It moved `websockets` from 17.4 to 16.1.1, which nothing here uses
  directly.

## Log
