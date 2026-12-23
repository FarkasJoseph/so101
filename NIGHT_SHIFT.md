# Night shift, 2026-12-23

Three things: labs for the ETH lectures, a DIY mini π1 in sim, and a look at viser and pyroki. Branch `night-shift`,
nothing pushed. The real arm stays untouched all night: no script here opens COM11 until you run it.

## Plan

**A. Labs: one per lecture, 15 to 20 minutes on the arm** (`labs/`)

- [ ] A1. Read all 11 lectures (transcripts and slides) and the course's own 4 homeworks
- [ ] A2. A simulated arm that answers like the real one, so every lab can be tested without touching yours
- [ ] A3. Write the 11 labs: guess first, do it on the arm, then check yourself
- [ ] A4. Run every lab in sim, then have a separate reviewer go through each as if they were you

**B. Mini π1, in sim** (`pi/`)

- [ ] B1. Work out how π1 is built, with each claim marked: from PI, from the press, or my guess
- [ ] B2. Sim world: SO-101, coloured objects, spoken-style instructions, tasks of growing length, and an expert to copy
- [ ] B3. One small transformer that learns text, images, future frames and actions
- [ ] B4. The experiment: actions from the first step against vision and language first, actions bolted on later. Same
      model, data and compute
- [ ] B5. Score both by success rate and by PI's "task horizon" (how long a task it can still do), with videos

**C. viser and pyroki**

- [ ] C1. Install both, load the SO-101, and time pyroki's IK against `kinematics.py`
- [ ] C2. A browser view of the arm that the labs and the mini π1 can both use

B2 goes first, because training needs the hours.

## Decisions I made for you

## Log
