# Night shift, 2026-12-23

Five things: labs for the ETH lectures, a DIY mini π1 in sim, a look at viser and pyroki, Claude on the arm (your message at
14:45), and the arm typing an email on your keyboard (19:46). At 22:43 you offered the real arm, your keyboard and two webcams
for that last one, and at 01:44 on the 24th you said go. At 11:21 that day you gave me the arm, to let it play ([F](#plan)), and in
the evening new things to learn ([G](#plan)). The work was done on branch `night-shift`, and on the 25th it went to `main`.

## 29 December, the night: what stands in its way

Only in simulation, the arm is folded and its motors are off. By noon it had all been on the real arm: [how that went](README.md#the-harness-right-now).

- [x] **Why the cup broke, and jaws that feel when something gives way.** On the films its gentle grips left the cup whole, and three full squeezes on the bare wall broke it. Now the jaws feel what they don't know while they close and stop as
  soon as it gives way: at 7 N in simulation, where the grip that cracked the first cup had 24 (4a9cc23)
- [x] **What handicapped the mind yesterday.** The harness lost things off its list, let Opus finish thoughts that the arm had already overtaken, looked again where nothing had changed, and let a new move replace another that did something else (4a9cc23, 15b710a, a964b3b).
  Then the hand itself, on simulated desks without a mind:

  | | Before | Now |
  |---|---|---|
  | Stands a domino up beside another: the other one is knocked over (76852d1) | 3 of 15 | 0 of 15 |
  | Brings a domino from 29 to 35 cm out: it lands where it should (e41632c) | 37 of 45 | 58 of 58 |
  | Takes a domino 3 to 6 cm from one that stands: that one is knocked over (8a54b30) | 4 of 28 | 0 of 28. But it refuses more: it gets 17 of them, before 23 |
  | Carries a domino away from beside one that stands: that one is knocked over (0b7e5fd) | 8 of 47 | 0 of 47 |
  | Looks at the desk: something that still stands is gone from the list (f29924a, e103ae8) | 23 of 144 looks | 5 of 144 |
  | One look with the wrist camera, on 32 real ones of the last run (633c87c) | 0.72 s | 0.48 s, and the same things found |
  | Pours the cup out (1ec0dec). It had looked at the whole desk seven times | 37 s, and in 2 of 9 the list then had the cup in a wrong place | 27 s, and 0 of 16 |
  | One look of the trained reflex while the big recognition model is busy (59d9269) | 67 ms | 13 ms |

- [x] **Helpers.** Six orders it had never had, each once alone and once with two more Opus that try ways out in the copies: 2 of 6 done either way. So they are off, and `--helpers 2` turns them on (6d68ceb). [SWARM.md](agent/SWARM.md) has all of it
- [x] **Opus 5.5 against 5.6.** 5.6 stays. On one desk it took 268 s with five dominoes, 5.5 332 s with four. On another 5.5 wasn't done after 540 s
- [x] **The harness of yesterday evening against tonight's.** The domino order on ten simulated desks, once each, cut off after about 560 s. On the six desks that I worked on, yesterday's got three done and tonight's five. On four that neither had seen, both got all four.
  Where both got there they took the same time, 327 and 328 s on average. So it fails less often, but in simulation it isn't faster. Tonight's was the version of 0b7e5fd
- [x] **The whole test, with the cup dumped out first,** on three simulated desks with the last version: 237, 255 and 439 s. On the first two also with the pour as it was: 341 and 417 s
- [x] **What the mind thinks, on the page.** Beside it the copies of the desk, moving, while something is tried out in them (47f94f8)
- [x] **All recorded runs once more.** Of the evening's 7,916 s, 53 % went into doing something again or undoing it. The largest causes: trying on where nothing came nearer (827 s), the wrist camera's cable that tipped the cup over (746 s), ways that
  only worked in the copy (643 s), and its next step throwing over what already stood (577 s). In the older runs a quarter of the time went into decisions that were wrong by what Opus knew at that moment
- [x] **The runs as text, for Karthik:** 54 of them, with all that it saw, planned and got wrong, in [agent/runs](agent/runs/README.md) (f8e8f71)
- [x] **README and how the harness works,** as it is now. And the whole harness runs at a simulated desk with one command, without an arm: `agent/simulated.py` (d627b2c)

Also: the copies of the desk take a third of the memory and a short program runs in 0.8 s instead of 2.2, so there can be twelve of them (7a3168d).
The simulator was too hard on the arm: it charged 0.4 s for planning each move, and its gripper overheated. By the real arm's logs it's 0.07 s (5508437), and the gripper never got above 52 °C (8020643).

**Decisions I made for you**

- Helpers are off, Opus 5.6 stays, and there are at most twelve copies.
- I pushed the commits of this night, the runs and SWARM.md, as you said. No pictures and no films.
- Eleven lines that it learnt in simulation went into the real arm's notebook, each marked "In simulation:", and its new move `lay_cup()` into its moves. A copy of the notebook from before is in `agent/logs`.
- `hook_in()` does again what it did for the dominoes. What the arm had made of it for the cup is called `hook_cup()` now.

**Needs you**

- The feeling jaws have to be set on the real gripper: it squeezes a cup and a domino once each, about a minute.
- The wrist camera's cable hangs in a loop that hooks things. Taped to the forearm it can't.
- A new cup.

## 28 December, evening: it thinks ahead, and feels how hard it presses

- **It imagines the next step while the arm is still at the present one.** The physics copies of the desk begin with how things will be once the arm is through. Before, they began with how things were, so most
  of what the mind tried out for the next step told it nothing. What works in one copy runs in three more, with everything a few mm off, rougher or smoother, lighter or heavier.
- **Orders it has never had,** in simulation, one after the other, with what it learnt from each: a bridge out of two dominoes and the eraser 161 s, on another day with the eraser across 133 s. A domino leaning on the cup 186 s, on the
  upright eraser 76 s. Sweeping with the eraser 286 s, to the other side 213 s. Swapping the cup and the eraser 108 s, two dominoes 98 s. Two guards beside the eraser stood after 200 s. Beside the cup they stood too, but it had knocked the
  cup over and then waited for a person.
- **It had learnt to give up.** Its notebook said "ask the person at once" about a fallen cup, so it asked and waited. Now a line there may only say which ways have failed and which to try next, and it has to imagine a dozen before it asks.

**On the real arm at 19:50:** dump the cup, line up, knock over, clean up. All done after 591 s. The five dominoes stood after 178 s (204 s at noon) and fell in one go. The arm's own cable had tipped the empty cup over. It noticed that,
finished the row, and then stood the cup up by itself, for the first time: it tried ways in its imagination, lifted the cup, saw that it hung 40 degrees askew, and tilted the hand by as much. That took 270 s, 179 of them thinking.

**It also cracked the cup.** The first grip on it closed along its length with full force. In the copy that is 24 N on two places 18 mm apart, so the wall has to bend. Its usual grip on the rim is 11 N, with the fingers right opposite each
other. The copy had these numbers and never said so, and the instructions said that next to nothing here breaks.

- **The copy now says how hard a finger pressed on each thing,** in newtons, and whether a wall had to bend. A learnt move can promise to stay under a limit.
- **What you say after a job reaches the learner,** also while it is already practising.
- **It tries out quite different ways before it writes a move down.** With the forces told it first threw its own move away, because that would crack the next cup too, and gave up. Now it has to go through at least six other ways before
  that. After 18 it had a first `stand_cup()`, and 4 more led to the version that it kept: one fingertip in the opening draws the upper rim back over the foot, in small steps, and never squeezes shut. It worked on 17 of 23 imagined desks that it hadn't practised on, with 12 N in the median
  and 19 at worst.

**What isn't known:** how much a real cup takes. The real gripper still closes with full force and feels no crack. `stand_cup()` only works up to 25 cm out, and has never run on the real arm.

## 28 December, from noon: it mends itself

You said that I shouldn't fix what goes wrong in a run, the arm's own brain should. So I threw my fixes away and built what lets it do that.

- **After every job it goes through it once more, in the background.** It reads what each move did, picks the move that was to blame, reads that one's code and writes it anew. Old and new are tried on 12 imagined
  desks, and the new one only stays if it does as well and nothing else that worked in the job gets worse. Then it writes down what was new as a move of its own and practises that on 24 desks. You can give the next order
  meanwhile, and with that it hears which moves are new.
- **What it made of the second domino run:** the empty cup had been parked 64 degrees to the right, where nothing gets into it any more. It rewrote that move so that it looks for a place within reach first. And it had dragged a
  pile along with the domino on top, so it wrote `unstack()`, which worked on 17 of 20 imagined desks. In a rehearsal with simulated cameras a brain that started fresh used it at once, three times out of three.
- **What it made of the upright wipe:** `wipe_upright()`, 20 of 20 imagined desks, with your words that the whole end should touch the desk and that it should wipe in more lanes.
- **It also gives up.** Taking the top thing out of a cup worked on 5 of 21 desks, and it threw that away.
- **Does it get better that way?** Eight domino jobs in a row on simulated desks, once with this and once without, the same desks both times. The first four were no better: 900+, 766, 447 and 900+ s against 577, 530, 585
  and 900+. The next four all were: 427, 381, 449 and 401 s against 647, 900+, 476 and 490. (A job was stopped at 900 s.) It had written two moves of its own by then, mended `hold()` and `stand()`, and had better rules for a row.
- **It hears where the time went.** After a job it gets a table of what each move and each wait took, and writes rules like "laying dominoes down first, to take them up again, cost about 15 s each".
- **What it couldn't do, it practises.** If an order failed because no move does it, it works one out afterwards, on imagined desks.

**A cup that has fallen over.** At noon you told the arm to get creative and stand the cup up, and it failed. Its list only knew standing cups, and in its imagination yours was a solid block. Now the brain can say that something has
fallen over, the list keeps that, and the imagination has a hollow cup that rolls. In simulation it then found the way by itself in 254 s: roll the cup round with a fingertip, pinch the rim, swing it up. On four other desks,
with the cup lying differently, it took 90, 57, 183 and 73 s.

- **Where a clear cup lies** the arm now measures by sliding a drawn outline over the picture until the edges match. On two photos from noon that fits exactly. Where the picture cuts the cup off it says that it can't tell.
- **The imagination was wrong about your cup.** At noon the real one shot out when the jaws squeezed it, and three times the arm noted "though imagining it worked". In the copy the rubbery finger held everything. With the
  slippery plastic the copy now does what the real cup did.
- **And it threw things apart.** What overlaps by some mm in the list flew off as soon as the physics began, in 41 of 42 real states of your desk. Now 2 of 554 things move more than 8 mm.
- **Learnt on one desk isn't learnt.** A cup move that worked on 15 of 16 variations of the desk it was made for did 2 of 6 on mixed ones. So on half of the practice desks the thing now lies anywhere.
- **An order from the page or the phone now wakes this brain,** and it stays for the next one. Until 13:20 those orders went to the old pair of Haiku and Opus whenever no brain was running. That pair is out of the page now.
- **Out with the old:** 36 moves from before `put()` that nothing had called since.

**On the real arm that day,** before all of this was in: the first wipe of its life took 172 s. It practised that by itself, and "top down" was then one call, with the first pass over after 41 s. Dominoes: 725 s with all five in the
first run, after three had fallen and one had landed out of reach. In the second all five stood after 204 s, and then it got stuck on the cup.

**What still fails:** the fallen cup has only been stood up in simulation. The desk camera sent torn pictures for a while, half old and half new, so the arm saw a hand that wasn't there. Those are thrown away now.

## 28 December: say what shall be true, not how

In simulation only. Your question was whether the skills are too hard-coded. They were: to turn one domino upside down the mind had to work its way around `stand()`, `topple()` and `lay()`.

**What is new**

- **One move for all of that, `put(thing, place, which side up)`.** It searches the way itself: grips, places in between, pushing over, a detour if no way leads straight there. It checks the whole way
  against everything on the desk before it touches anything, looks again after each step, and plans anew. If it can't, it says what stands against it.
  I tried it on random jobs with dominoes, erasers, boxes, cubes, cans, glue sticks and bottles. In the bare physics copy 134 of 140 ended as wanted. With the simulated cameras and with
  what they recognise it was 50 of 53. Yesterday's moves had no way at all for 34 of 70 such jobs, and did 26.
- **It knows what lies on what.** The list of the desk was flat, so a stack counted as one domino high and the jaws pressed into it. Now each thing has the number of what it lies on, and `put(3, 2)` lays
  number 3 on top of number 2. With the simulated cameras a tower of four or five dominoes stood on 11 of 12 desks. Taking the lowest one out from under the others worked on 9 of 16.
- **It carries the cup with everything in it,** by the far rim. With the simulated cameras that went well 16 times of 18. The cup fell over twice, and it lands about 1 cm further out than asked.
- **It gets out from between standing things.** The hand now also tries to go straight up and then back over its base. Before, it gave up there and the whole program ended.
- **It writes moves for itself.** After a job, or on a wish, Opus writes a move down and practises it on 24 imagined desks. "Lay down what stands" went from 0 to 7 to 19 of 22.
- **Its own numbers count more than the copy's.** The physics copy has things standing 12 mm further out than the level hand thinks. The real arm has measured 8 mm nearer, 21 times. `put()` goes by the arm.
- **Standing things stay up better.** The jaws centre themselves again before they back off, and the hand passes higher over what stands. In rows 55 of 60 stood, with the code before that 46 of 60.
- **`reach()` keeps the tilt that it is asked for** while the jaws hold something. It used to add the tilt of the grip, and Opus had to find that out by trying.

**What did not work:** two ways to be faster. Without the repeat looks 49 of 60 dominoes stood, and with the arm travelling on while it works out a look 47 of 60, where the code as it is had 55.
Neither saved time worth having: tidying took 22 to 23 s a piece each time. Both stayed out.

**The small trained model stays.** Against the hand-written end of a grip it held 58 of 60 dominoes at a median lean of 1.1 deg and took 17.5 s each. The hand-written way held 45 of 45 at 0.9 deg and took 20.6 s.

**What still fails:** laying a domino on something as small as the end of the eraser. That needs about 5 mm, and two dominoes slid off.

**Tried on the real arm since 11:40 the next day:** see the section on that day.

## 27 December: one mind for the whole job, a trained reflex, and a hand that hangs askew

Until 03:00 on the real arm, after that in simulation only.

**Why it went worse than the evening before**

- **The hand hangs askew.** Everything had been measured with the wrist at -90 degrees. Turned by 90 from there, the hand leans by nearly 4 degrees more than the arm
  thought: its fingertips are 6 mm off, and what its camera sees of the desk 15 mm. Three things that have nothing to do with each other say so: the grain of the desk in two
  cameras (43 views), the fingertip beside the domino in 42 grips, and the outline of the hand from above (87 pictures).
- **Some grips missed because of that, again and again.** To stand a domino up, the arm takes it 5 mm from its end. With the wrist turned beyond -30 degrees it missed 14 of 25 grips,
  otherwise 9 of 56. Thirteen of those 14 were at two spots: each look had the same error, so it tried the same wrong place up to ten times.
- **A domino falls if it leans as the jaws open.** Of 59 that I counted on film, 3 of 33 fell that leaned less than 4 degrees, 8 of 18 between 4 and 7, and all 8 beyond that.

**What is new**

- **One Opus has the whole job** and remembers all of it. It looks at the last move while the arm is at the next one. Before, four took turns that had never seen the
  earlier pictures.
- **It mends its own moves.** At one desk the wrist's camera sat 2 degrees askew, and nobody had told it. After three missed grips it read the move's code, shifted the hand
  by 8.5 mm and went on.
- **It learns from one job to the next.** At a domino run round a corner its first try fell over. It found out why, wrote that down, and at the next desk all five stood and
  fell.
- **A small network does the last seconds of a grip and of a set-down.** It has 7 million numbers and learnt that in simulation in two and a half hours. It looks five times a
  second through two cameras. I examined it on 40 new tries for each case: 120 of 120 grips, where the hand-written move got 98, and 120 of 120 ordinary set-downs against 115. On
  last night's real pictures it sees how far a held domino leans (r = .86 over 59 of them). At desks where nothing is off, the hand-written moves are as good.
- **The simulated arm fails like the real one.** It sags, gives way when it presses, heats its gripper and lets dominoes fall. Last night's code misses 21 % of its grips there, on the
  real arm it was 25 %. Things dropped beside the cup it doesn't get right yet: 0 %, and 45 % in reality.
- **It no longer takes a flat domino for a standing one.** It went by the outline alone, and from the camera above a domino that points away looks like one that stands. On 69 real
  pictures of flat ones it was wrong 16 times. Now it counts the measured height too, and gets all 69 right.
- **The arm looks once more from right above before it grips,** goes round what stands on the desk, and measures with the camera at the side how far a domino leans before
  it lets go.
- **The whole job works at four of four desks that fail like the real one.** Pour the cup out, stand five dominoes up, knock them over, put everything back with the eraser on top:
  595, 497, 376 and 491 s, with 6, 5, 1 and 5 moves that failed on the way. The brain put each of them right by itself.
- **It knows where the clear cup is.** Five of eleven things had landed beside it. The film shows why: a finger had pushed the cup 5 to 7 cm away, and the arm went on dropping at the
  old place. It also took the cup for 5 mm lower than it is, so its fit of the rim wandered by up to 10 cm. With the size measured on nine real pictures it finds the cup in 98 of 108,
  and is wrong in 3. It now looks once more right before it lets go. In the simulator, with the cup pushed 5 cm away unseen, 12 of 16 dominoes went in, without that look 1 of 16.
- **The camera at the side is measured anew.** It had been fitted to the hand, which hangs lower than its motors say, and was up to 60 pixels off for things on the desk. Now it is 6.
  How far a held domino leans it can tell for 53 of 59, where it was 49, and nine in ten of those come out within 2.7 degrees, where it was 3.8.
- **The gripper stays cooler.** It squeezes hard for 1.5 s, where it was up to 5. In a row of stand-ups that would have peaked at 48 degrees and not at 55, and at 55 it has to pause.
- **The list no longer learns "domino, stands on its end" as the name of a thing.** The brain had corrected the list with those words, and from then on some flat dominoes were
  called that. On 23 real pictures of that night everything that is whole in the picture has its right name now, before that one domino each in 2 of them had a wrong one. What lies
  closer than 7 cm to the arm's foot gets on the list too.

**Not tried on the real arm yet:** all of this. The first thing there is a minute of looks and some twenty grips by themselves, to see whether the hand's tilt is right.

## 26 December, in simulation only

Nothing below has run on the real arm yet. The order was always the same: pour the cup out, stand the five dominoes up in a row, knock
them all down, put them and the eraser back into the cup. Every desk is laid out at random, and what counts is where the simulator
says the things are at the end.

**Put right in the morning: the counts below are too kind**

They only looked at whether everything was back in the cup, and took the arm's word for the row. Counted in the simulator, the code of that night had
all five dominoes standing, falling and back in the cup at 30 of 64 desks, in one try each. The arm said "5 of 5" when fewer had fallen.
On 24 desks that no fix had seen:

| one try each | that night | now | now, `--pace 2` |
|---|---|---|---|
| all of it right | 9 | 16 | 13 |
| five stood and fell | 10 | 19 | 14 |
| the arm counted its row right | 13 of 24 | 22 of 23 | 21 of 23 |
| middle time | 176 s | 149 s | 133 s |

- **A domino that lay far out was held askew**, because the hand can't point straight down there. It stood 10 to 17 degrees off and took the row
  with it. `reach()` now tilts what the hand holds, and not the hand.
- **One that stood on its long edge** was left out, or stood across the row. The jaws feel that now, and `tip_flat()` tips it over.
- **It counts the row before it knocks it down**, and builds it up again if some have fallen.
- **Packing looks round once for everything**, where it had looked five times. That took 64 s in the middle case, and takes 54.
- **On 8 real pictures of rows the count was right twice.** The arm had met a compass, and the side of a domino in the shade is as grey as that. So it
  threw the domino out, and would have thrown out more with every thing it met. Now it is right on all 8.
- **The real desk camera sees 24 cm ahead of the arm, the simulated one 37.** So the wrist's camera still looks wherever something lay further out.

**It fails less**

- **The whole order works at 21 of 24 desks, up from 11 of 24.** Those are the same 24 desks for the old and the new code, and no fix had
  seen them before. Haiku's three lines were given, so this is the arm alone. The code as it is now did it at
  23 of 24 new desks, and at the last one it said what was missing.
- **With `--pace 2` it was 22 of 24, in 139 s in the middle case**, against 21 of 24 in 164 s at the same desks. I left the pace as it was, for
  that has to be tried with you beside the arm.
- **What went wrong was hardly ever the plan.** In 104 orders on the real arm since the 24th, Opus thought for 114 minutes and the arm
  moved for 174. In the long orders a quarter to a half of all programs ended early, and each of those wakes Opus again.
- **A failed step runs once more by itself** before anybody is asked.
- **The gripper came down 5 mm too high and up to 13 mm too far out**, because `sink()` never made up for friction. One domino by itself was
  held 46 of 60 times before that, and 108 of 120 times after.
- **The row falls towards the arm.** Pushed away from it the last domino slid out of reach. The arm now hooks behind the farthest one, and
  all five end up 24 to 35 cm out. In a heap it takes the one on top first, and looks at that place again after each.
- **It knows how tall things are that it can look through.** The clear cup counted as flat, so the arm laid dominoes beside it and knocked it over.
- **It says so when one is left over.** Twice it had reported success with a domino beside the cup. Now it compares what it saw at first with what
  it put in, and looks again at the end.

**It sees more, in half the time**

- **A look with the wrist's camera takes 0.4 s where it took 0.6 to 0.95.** SAM 3 gets smaller pictures from there, and doesn't read the same
  picture twice. Tried on 29 pictures from the real arm.
- **It sees all that isn't desk.** SAM 3 knows a domino by its dots and misses a blank one. But it cuts the desk itself out almost
  perfectly, so what is left over is a thing, whatever it is called. All blank dominoes in those pictures are found now.

**It plans better, and nobody waits for that**

- **A second Opus reads each plan of Haiku's while the arm is at it already.** That takes 1.5 s. If the plan is wrong it ends as soon as the arm is
  up, and the first Opus takes over. Of 47 plans that Haiku had written for earlier orders it stopped 10, all of them wrong, and let 37 run.
- **Nine whole orders with the real Haiku and Opus, nine right.** The second Opus was there for the last five. In two of those I had spoiled Haiku's
  plan: it noticed, and they still took only 188 and 190 s. The big order took 201 to 257 s without that, 2 s of it thinking.
- **Haiku plans the big order by itself**, also in your words from last night: 14 of 16 times, and the other two went to Opus. Before, it was 0
  of 12. It picks a move by its one line of description alone, so those lines now say in everyday words what a move does from start to end.
- **Haiku only hears of moves that need no coordinates**, 19 of 57. It can't see, and had laid a triangle by guesswork. Such orders go to Opus now.
- **Sonnet between Haiku and Opus wasn't faster:** 1548 s for six orders against 1219 with Opus alone, five of six right both times. I took it out again.

## 25 December

- **Dominoes on the real arm.** It stood five up and all five fell. A second round was cut short by the camera's cable.
- **One program for dominoes is gone.** Opus puts `stand_up`, `push_over`, `drag`, `look_around` and `look_closer` together instead.
- **Functions that a program defines now last for the whole job.** `code()` shows the source of one, or of a move that it knows,
  and `change()` mends it.
- **`Pick up the domino whose sum is 6 and place it on the note`** has no move of its own. Opus reads the dots, points at the right
  domino and has it moved: 20 of 20 runs on 10 layouts, in simulation only. It took 16 s from the sentence to the end, and 11 s
  since a thing that Opus has pointed at keeps its name while the arm's shadow moves over it.
- **The same order on the real arm, three times:** 105 s, 72 s and 31 s. The first time Opus wrote `count_dots()` and
  `domino_with_sum()`, and laid the 5|1 on the note. The second time the count was one dot short from far off, so the move took
  nothing, and Opus taught it to count again from close by. The third time Haiku did it without Opus.
- **Dominoes on the real arm in the evening:** it took 11 minutes and two false alarms to find out why they tipped over (the finger
  that stays still dragged them along), and then three of three stood and fell. The other two lay where it doesn't get at them.
- **Three rounds of dominoes in a row**, each in another place, from plain sentences: 2 of 2 times, in simulation only. A round
  took 48 to 213 s. Haiku tries the function that Opus kept, and Opus mends it where that fails.
- **The wrist camera sees up to the edge of its picture.** There the old lens formula was off by 51 mm in the middle case, on real
  pictures. Now it is 1.8 mm.
- **Sonnet as system 2 wasn't faster than Opus**: 17.5 s against 16, four runs each, all right.
- **Skills practise now.** `agent/practice.py` runs a move on random simulated desks, Opus mends it from what went wrong, and a new
  version only stays if it does better on desks that neither has seen. `stack_flat()` went from 5 to 10 of 16 in 23 minutes. With
  one shape only, or the same desks each round, a move learnt those desks and not the job.
- **`stand_up()` had never worked by itself**: 0 of 18, because it put things where the level hand can't reach. Only the domino
  move, which told it where, had hidden that.
- **A clear plastic cup, on the real arm.** From one sentence it measured the cup by its two rings (72 mm high), pulled it nearer
  and put five of five dominoes in, in 170 s. From the next one it poured them out and stood the cup up again.
- **It used the eraser as a hook.** Two dominoes lay further round to its left than its base can turn. A finger didn't reach either, so
  Opus took the eraser by one end, pressed the other end on them and pulled them in. Then it stacked all five and put a roll of
  tape on top: 13 minutes, 47% of it thinking. The moves are `grip_end()` and `pull_with()`.
- **It took one thing for another.** The memory of how a thing looks was updated at every look, and in the lamp's light the pink
  eraser had bit by bit become white. Now colours are compared with some room for the light, a memory only follows what still
  looks like it, and the wrist's camera checks colours too: it had seen up to six erasers, and now sees the one.
- **The camera over the desk was 6.5 mm off sideways, all evening.** That was behind most nudges and lost grips. The wrist's camera
  hangs on the arm, so it knows where what it sees is, and the wood's grain is in both pictures: comparing the two gives the error
  without moving anything. `agent/grain.py` now does that by itself after an order, and refits the camera from 3 mm on. With the old
  calibration put back it healed in under a minute. A square laid after that was 2 to 4 mm off.
- **A face, a sad face, the word Hi, a flower and a square** out of five dominoes, an eraser and a roll of tape, each from one
  sentence. The tower with the tape on top took 13 minutes the first time and 4 the second, with nothing out of reach that time.
- **Where the time goes:** 18 orders in simulation, with the real Haiku and Opus. Of the 100 s that a triangle takes, 65 are thinking,
  and half of those are its very first thought: what goes first, what is in the way, what the wrist can reach. Telling Opus to
  write the whole job as one program didn't make it faster, nor did telling it to think less. What did help was a move that
  Haiku can call: putting something on a tower went from 120 s and more to 80.
- **Numbers got lost between two programs**, only functions stayed, and a function that no longer ran stopped every program after
  it. Both are mended.
- **It played dominoes.** Told to lay them in one line with matching halves, it read the dots with the wrist's camera, stood a tile
  that lay face down on its end and pushed it over to read that too, and laid 2-3, 3-1, 1-4, 4-6. The fifth, 1-5, fits nowhere.
  13 minutes.
- **It cleaned up:** all five dominoes and the eraser into the cup in 3.5 minutes. It had been told to leave a compass where it was, and
  had nudged it, so it took 5 more minutes to put that back.
- **The simulator taught a wrong habit.** The arm and the cameras in it had the same small error at every desk, and `arrange()`
  learned to make up for exactly that. Now each desk has its own error, and nothing can be learned from that.
- **More moves aren't better.** With eight near-copies in its repertoire it often took the wrong one first. Without them, and with
  `arrange()`, Haiku lays a row of dominoes in simulation by itself: 63 s at best, against 187 with Opus at the same desk.
- **What didn't work on the real arm:** a cup upside down over a tower, two rounds of dominoes in a row (21 minutes), and a gate of
  three dominoes (31 minutes, both feet stood, the top never stayed). It is 5 to 7 mm off when it puts things down out there.
- **It crushed one of the cups.** The jaws squeezed everything at 78% of the motor's load. `jaws(0, gently=True)` holds a domino at
  8%, and `about(name, note, soft=True)` has a thing taken like that from then on.
- **`--alone`**: after it has run into something the arm goes on by itself, and asks after the fourth time in a row. A person's stop
  holds until they say something or press Go on.
- **`agent/phone.py`** shows the arm on a phone in the same wifi and takes orders there. Only who has the link gets in.
- **Haiku passes on an order whole** if any part of it is for Opus. It had done the first half and left the rest.

Local branches that are not merged. They are only on this PC, and the `grow-` ones are experiments that are not checked yet:

- `grow-build`: builds a structure out of blocks from a sentence or a photo.
- `grow-ears`: you say an order instead of typing it, and it hears a stop.
- `grow-eyes`: stands still as long as a hand is there, and waits out a silent camera.
- `grow-last`: the wrist's camera leads the gripper down to a thing.
- `grow-last-on-build`: `grow-last` on top of an earlier `grow-build`.
- `grow-last-on-next3`: an earlier part of `grow-last`, merged on `next3`.
- `grow-lessons`: finds things by their looks too, and goes down the last 2 mm with `sink()`.
- `grow-meddle`: tests whether a job gets done while a person meddles.
- `grow-memory`: knows a thing again after losing it, and takes nothing else for one that is gone.
- `grow-motion`: keeps the shape of a shown move, lets go more gently, and notices a slip at once.
- `grow-rehearse`: runs Opus's program in the simulator and says what would come of it.
- `grow-replica`: simulates a public test desk, with new moves to press, wipe and fold.
- `grow-replica-on-night-shift`: `grow-replica` merged with `night-shift`.
- `grow-room`: moves other things out of the way to make room.
- `grow-touch`: weighs what it holds, and presses while it turns.
- `lessons-merge`: unfinished work on names and looks, on the way to `grow-lessons`.
- `lessons-wip`: an earlier state of the same.
- `next`: an earlier try at faster motion.
- `pyroki-try`: plans a way round a box with pyroki.

## Start here this weekend

Every time, first: clear the desk around the arm, plug in its 12 V, stop anything else that talks to it, and run
`uv run keys.py --release`. My programs change the gripper's limits, and that puts them back. All commands are from the repo's
folder. STOP on the page and F1 in any window stop the arm, except in a lab. There it is
Ctrl+C in the lab's own terminal, so keep that window in front. With a finger in the jaws: hand under the arm, pull the 12 V plug.

**1. Tell the arm what to do.** Both webcams, and any small things on the desk.

```
uv run --project vla agent/server.py --real --names --camera USB --wrist Innomaker --pace 1.5 --left 42     # then open http://localhost:8020
```

`--left 42` keeps it off your side of the desk, as in the night. If the high camera has moved since the night, say `calibrate the camera` first (two minutes, on a bare desk). That doesn't help the one
on the wrist: if that sits differently now, rename `calibration/wrist.json`, and the arm goes by the high one alone. Leave `--wrist` in, because it keeps the cable from being pulled out. Then try these, one after the other. The right side of the
page shows who hands what to whom, and what each of them thinks:

- `put the eraser on the note`. Haiku and plain code do that alone. While the arm is on its way, pull the note somewhere else: it should
  stop, look, and go there
- `swap the eraser and the glue stick`, and in the middle of that `no, the compass instead of the glue stick`
- `undo that`, and then `where was the compass before?`
- `put the blue case on the note`, for something that it has no name for: Opus points it out, and from then on that is its name
- `put the four things in a row, from short to long`. No layer below has a move for that, so Opus wakes up, and you can read what it is told and what it writes
- five games, with what to lay where: `agent/logs/today/GUIDE.md`, on this PC only

At first it waits for the green button before each move, but not before it folds away or shuts its jaws. `--no-ask` leaves that out. Keep your hands away from the games: there it doesn't look out for them. What is new since you went to bed (faster motion, watching the desk while it moves, undo, the
games, the page) has only run in simulation, so stay near F1 for the first few. [agent/README.md](agent/README.md) has the rest.

**2. The model that the arm taught itself.** The pink eraser, a card taped where it was, and both cameras exactly where they were on the 24th.

```
uv run --project vla agent/server.py --real --camera USB --wrist Innomaker --policy vla/runs/small_play     # then open http://localhost:8020
claude --mcp-config agent/mcp.json                                                                          # in a second terminal
```

Lay the eraser beside the card and say `put the pink eraser on the note with the small model`. Then press the green button on the page: twice
for the first job, once for each one after that. From the note you can send it `left of the note`, `right of the note`, `in front of the
note`, `far left of the note` and `far right of the note`, and back. That is as the arm sees it, so its left is the picture's right, and in
front is further away from it. It did 17 of 18 such jobs by itself. Keep your phone and hands out of the high camera's picture, and
cables off the desk: those are what it stumbled over. If it stops and says that it ran into something, look, then press **Go on**. [vla/README.md](vla/README.md) says how to teach it another thing.

**3. Labs 1 to 3**, for the three lectures you've seen, 15 to 20 minutes each. They haven't run on the real arm yet, but none of the
11 brings the wrist camera near the arm or the desk, or turns the wrist further than its cable goes (I ran each one in simulation).

```
uv run labs/lab01_engineer_and_pupil.py     # paper, tape, a ruler, a felt-tip pen
uv run labs/lab02_chicken_head.py           # a marker that stands on its end, your phone to film
uv run labs/lab03_green_light.py            # nothing
```

Add `--sim` to try one on a simulated arm first. Each has 4 to 14 lines for you to write; `--solution` uses mine.

**4. Typing again:** unplug the wrist camera first, because the wrist has to turn further for it than that cable goes, and start the
arm with only `uv run agent/server.py --real`. Then put the keyboard back, 13 cm between the arm's base and the space bar. The arm has to
be shown five keys first, and the page says when.

**5. The mini π1 on the real arm**, if you cut some coloured paper: cubes of about 24 mm and squares of 5 cm, in red, green, blue or
yellow. Same as 2, but with `--policy pi/runs/final-varied/model.pt --eye calibration/eye_pi1.json`, then `calibrate the camera` once, so that Claude can mark the
fingers in the wrist's picture. Then `put the red cube on the blue pad with the small model`. It only ever saw simulated rooms, and it
likes to turn the wrist further than the camera's cable goes, so take this one as an experiment.

## Plan

**A. Labs: one per lecture, 15 to 20 minutes on the arm** (`labs/`)

- [x] A1. Read all 11 lectures (transcripts and slides) and the course's own 4 homeworks. Done: 33 lab ideas, 11 picked
- [x] A2. A simulated arm that answers like the real one, so every lab can be tested without touching yours. `f0db7ee`
- [x] A3. Write the 11 labs: guess first, do it on the arm, then check yourself. Done, [labs/README.md](labs/README.md)
- [x] A4. Run every lab in sim, then have a separate reviewer go through each as if they were you. Done. All 11 also ran
      through LeRobot's own servo code with 1 in 100 messages lost; the last fix is `f7de727`

**B. Mini π1, in sim** (`pi/`)

- [x] B1. Work out how π1 is built, from PI's paper and what its people have said. `f044332`,
      [pi/PI1.md](pi/PI1.md)
- [x] B2. Sim world: SO-101, coloured cubes and pads, instructions of one to three placements, and an expert to copy.
      `ba3e249`, `eaec27a`: 20,000 episodes, the expert finishes 93 to 100% of its lists
- [x] B3. One small transformer that learns text, images, future frames and actions. `adce8d4`: 7.7M parameters
- [x] B4. The experiment: the arm's actions from the first step, against the arm's data last. Same model and same samples,
      plus three versions with one part taken out, each trained three times. Together finished 79% of its lists and the arm's
      data last 69%, which luck alone would do. What did matter: the recordings without a robot (79% against 21%), and learning
      to say its step (79% against 23%). The second only saves time: one trained for longer finished 94% without it
- [x] B5. Score them all on tables they never saw, and film the best. `ec31c3a`: the best one finishes 94 to 98%, on 2,000
      tables it never saw. [Film](pi/film.gif)

**C. viser and pyroki**

- [x] C1. Install both, load the SO-101, and time pyroki's IK against `kinematics.py`. Done, see [below](#viser-and-pyroki)
- [x] C2. A browser view of the arm that the labs and the mini π1 can both use. `f0db7ee`, `28a3add`: `labs/view.py`, and
      `pi/play.py` for the model

**D. Claude on the arm, a robot-use agent** (`agent/`)

- [x] D1. Find out what the labs and other SO-101 owners have shipped, and what fits your arm and your laptop. Done: the short
      version is [below](#what-to-run-on-your-arm), the six long notes are in `agent/logs/research/`, on this PC only
- [x] D2. Build it in simulation, on top of your own code. `7dbd6af`, [agent/README.md](agent/README.md)
- [x] D3. Put a small model of your own under it: Claude hands the mini π1 its jobs. Same commit
- [x] D4. Have others try to break it, and fix what they find. `45b6ea3`: four reviewers. The worst they found was that a Stop
      only lasted until Claude's next program. Now nothing moves until you press **Go on**
- [x] D5. Let you show it a move by hand. Same commit: after one showing of how a drawer opens, it did the whole job at 13
      other desks of 13
- [x] D6. Type an email on your keyboard. `7f0405f`: 40 simulated arms of 40 typed 64 characters without a mistake left in
- [x] D7. A second review of the finished thing, by people who hadn't seen it. `4c8a206`: the worst they found was that somebody
      else's hand on the keys, or a bump, didn't always stop it for good. Both do now

B2 goes first, because training needs the hours.

**E. The night of the 24th, with you at the arm until 4:45**

- [x] E1. Type on your real keyboard. `01f897f`: six texts, 205 characters, all right in the end. It first stopped by itself
      three times, because a motor that has stood still for a while reports its angle late. Fixed, and the simulation has it now
- [x] E2. One page in Jarvis style for everything, with a Stop, the green button and a box to send it a text. `2870a76` to
      `6657cd3`. Since `7e13aaa` it shows both of the arm's cameras live. That part has only run with simulated cameras
- [x] E3. Pick something up by looking. Your eraser, second try, 04:38. Film: `agent/logs/first_pick.mp4`, on this PC only
- [x] E4. A calibration that fits the real arm. `f546b0b`: ten touches on the desk count most now, since the arm's idea of a
      place in the air is about a centimetre off from the one on the desk. Yours is in `calibration/eye.json`, made from
      last night's touches
- [x] E5. The mini π1 with your wrist camera, which sits on the other side than its own. `607ac34`, in simulation
- [ ] E6. A real VLA, taught by the arm's own picks. `5cdf623`, `6b6db90`: 8 of 20 in simulation. I ended its training on the real films
      twice on the 24th, to free the graphics card for the arm. It has been training since 03:25 on the 25th, for about 3 hours

**F. Christmas Eve by day: the arm plays by itself, with you next to it** (from 11:21)

- [x] F1. Let it play, and record all of it. [play.py](agent/programs/play.py), `f8be802`: an hour and a half of
      play, 255 good recordings and 28 that went wrong
- [x] F2. A small model that learns from that. [vla/small.py](vla/small.py), `f1f111b`, `5f70fa0`. After 70 recordings and 23
      minutes of training it got 8 of 10 on your real arm, and after 129 it did 22 of 24 jobs in a row by itself. With Claude giving
      the jobs it did two of two, in 41 s. Film: `agent/logs/films/small_model_by_itself.mp4`, on this PC only
- [x] F3. Something fast that notices when the desk changes, so that the arm never starts on an old picture. `a3d6edb`, plain code, about 50
      lines: it noticed the moved eraser in 47 of 47 pairs of today's pictures, with 2 false alarms in 45. In
      [a paper from last week](https://arxiv.org/abs/2612.26338) a small AI that hadn't been trained for it caught 20% of the problems.
      While the arm moves nothing watches yet. A reviewer showed that it can be done, on today's films
- [x] F4. The open π1, the man who "solved" JEPA, and "think slow, act fast": read, and nothing to install. The notes are in
      `agent/logs/research/`, on this PC only
- [x] F5. Left of, right of, in front of, behind and far from the note, all as the arm sees it. `dd4eb69`. The small model followed three
      at first: with 196 recordings it did 22 of 22 jobs, on the note, right of it and far right of it.
      Film: `agent/logs/films/small_model_12_of_12.mp4`, on this PC only. With 255 it does all of them but behind: 17 of 18. Between 5 and 10
      recordings of a new word were enough. That one is `vla/runs/small_play` now, the other `small_play_196`
- [x] F6. The scissors. Claude moves them by name now, takes them by the neck and turns them the way they should lie. They are never left to the
      small model, and only taken and put down closed
- [x] F7. Put things down where they should go: typically 5 mm off now, and 9 before. `f66d21f`, `3c424b8`, `28e1f09`. The desk's height
      was wrong on the arm's left, and the printed fingers bend when they squeeze, so the arm took the eraser for 15 mm wide when it is 22
- [x] F8. A second review of the day's code. `78a805e`, `147c653`, `d6aea46`. The worst it found was that a program that waited for
      **Go on** could still start on an old picture

**G. New things, and a mind in three layers** (from 18:50 on the 24th)

- [x] G1. Three layers, as you described them. `8f7de21`, `b5550f3`, `b2361ab`. Code finds things by their names, plans, moves and checks. Haiku turns what
      you say into those moves in about 0.6 s. Opus only wakes for what that can't do
- [x] G2. Learn new things. `27a7fe1`, `b8ffb84`, `a1fe02e`, `aa4391c`. Opus tries, writes down what it found out, and keeps what worked as a new move, which Haiku
      then has. Standing the glue stick up took Opus 77 s, and 19.5 s from then on without it. The compass took five minutes, then 20 s.
      The earbud case, which you put there during the demo, took 96 s
- [x] G3. Longer jobs. `12fa822`, `839fcb8`, `f0694ee`, `41d8153`, `3dc961d`. A job is a list of facts that have to be true at the end, and it can go on watching that
      they stay true. It swaps things, puts everything back where it was, stacks three, and hands you things
- [x] G4. The film of it learning: `agent/logs/films/learning/christmas_eve.mp4`, on this PC only
- [ ] G5. The candle's lid. `e96dd52`, `705a4e4`, `925f4a3`. It grips the lid and turns it without slipping, but the jar has to be held or taped, or it turns along. In
      simulation it turned a lid 1.4 times in 45 s, 5 of 5 times. Say `unscrew the candle's lid`
- [x] G6. Which architecture to bet on. `844ea0c`: four advocates, a battle and a judge. Code first, language models on top of it, and no VLA in the middle.
      [agent/ARCHITECTURE.md](agent/ARCHITECTURE.md) has the verdict and the answers to your questions
- [x] G7. The arm repeated its moves because it thought that things had moved: two looks at the desk mixed up their maps. `e96dd52`, 12 of 12 times before and 0 of 12 since
- [x] G8. A new page: what you say, what the arm sees and does, and who did what. `bb7b6df`
- [x] G9. The same page, until somebody who has never seen it can tell what each layer was given, thinks and hands on. Three newcomers watched it live. They got 73 of 89
      questions right and none wrong, after 58 of 89 with the page before. A two-minute film of it: `agent/logs/films/learning/who_does_what.mp4`, on this PC only
- [x] G10. Words in the middle of a job change that job. `6d0940c`: in simulation the arm broke off within 2.2 s, and 10 of 10 times the desk came out right
- [x] G11. Faster motion. `307a5df`: it goes past its poses without stopping. In simulation one move takes 13 s where it took 17 s, at the same top speed. It also pushes less when something is in its way
- [x] G12. Nine more projects side by side, each in its own copy. These five are in: faster motion, watching the desk with every picture while it moves (`watch.py`), a diary of
      the desk with "undo that" (`memory.py`), pointing at things that have no name, and five games. These four are built, but not in yet: steering each grip by the wrist's camera
      (`grow-last`), weighing by touch (`grow-touch`), trying Opus's programs out in simulation first (`grow-rehearse`), and hearing you (`grow-ears`)
- [ ] G13. Three more out of what six readers found out about where to go next (`agent/logs/research/next.md`, on this PC only): build what a photo shows, make room between things
      that touch, and the public test for the SO-101. Running

**H. Plan better and wait less, in the night to the 26th** (simulation only)

- [x] H1. Find out what the time goes on. 104 real orders: mostly on steps that fail, not on thinking
- [x] H2. See more in less time. `2537555`
- [x] H3. Come down where it should, and flow from move to move. `f97c2df`
- [x] H4. The row falls towards the arm, and a heap is cleared from its top. `9c03228`
- [x] H5. A second Opus reads each plan while the arm runs it, and a failed step runs once more. `c91fe9d`
- [x] H6. Say so when a domino is left over. `7bf241a`
- [x] H7. Try Sonnet between Haiku and Opus. Not faster, so it's out again
- [ ] H8. The same on the real arm. Needs you beside it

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
- The comparison is 5 versions, 3 seeds and 5,000 steps each, about 25 minutes a run. That is enough to see a big gap and too
  little for a small one.
- A list only counts as finished if it stays finished for the next 8 actions, most of a second. Before that a cube that was
  about to roll off counted too.
- After its main training the best model drives, and the scripted expert shows it how to carry on from wherever it ended up
  (DAgger, from your lecture 3). PI learns from its robot's own driving too, but with a value network in place of an expert.
- How the losses are weighed, the optimiser (Muon) and how actions are scaled are my picks. PI doesn't publish theirs.

viser
- Added to the main project for the labs' 3D page. It moved `websockets` from 17.4 to 16.1.1, which nothing here uses
  directly.

Claude on the arm
- I read "RUA" as robot-use agent, the name people use for a big model that works a robot through tools.
- Claude Code is the brain, on your normal plan. No API key, nothing rented, nothing bought.
- Claude sends small programs in place of single moves, because that did better on real robots.
- You start its server by hand. If it sat in a `.mcp.json` in this folder, every Claude session here would try to reach the arm.
- `mcp` is a new dependency of the main project.
- After a Stop nothing moves until somebody presses **Go on** on the page. Before, Claude's next program ended the stop.
- A Stop while it is picking something up opens the jaws, in case that's a finger. The thing can fall, from at most 8 cm. What
  it already carries, it keeps.
- A servo that reaches 55 C gets a rest. The gripper lets go at 60.
- What you show it by hand stays in `agent/moves/`, which git ignores.
- The server starts the real arm without a camera now, and then it can only type. `--camera` used to mean 0, the laptop's own,
  unless you said otherwise. Now you say it.
- The arm types and never sends. It starts when you click where the text goes and press the right arrow key, because clicking a
  button on the page would have put the page in front.
- For capitals you switch on Sticky Keys, a Windows setting. I read it and didn't touch it. The page asks for it when a text
  needs it.
- After the real arm has bumped into something, nothing moves until somebody presses **Go on**, also with `--no-ask`: you could
  be reaching in to free it.
- While it types, a key that goes down two or more away from its finger counts as a person's, and stops it. One right beside
  its finger counts as the arm's own mistake.
- `keys.py` and this server both leave the gripper's limits changed, and then `arm.py` refuses to start. I left `arm.py` alone:
  the message now says to run `uv run keys.py --release` first.

The night of the 24th
- The page took viser's place for the real arm. The simulation still has viser, to drag the arm by hand.
- The Send box is also there after a Stop or a bump, since the next text waits for **Go on** anyway.
- The first two presses of a text may go unheard, because your Bluetooth keyboard sleeps. The arm presses again and doesn't
  take that for a wrong map.
- When it calibrates, the gripper is turned the other way than before: at the old turn the wrist camera's plate would have hit
  the shoulder.
- `--camera` and `--wrist` take a part of a webcam's name. Windows gave them new numbers when you plugged one in.
- The VLA learns from the arm's own picks, so you don't need a leader arm. It has its own environment, `vla/`, with the
  graphics card's build of PyTorch.
- I trained it with a loop of my own in place of LeRobot's, because that was too slow for one night on your card.

The 24th by day
- With a wrist camera the arm keeps its wrist between −110 and 40 degrees and doesn't type, because at −145 its plug came out.
- On nothing the jaws only press lightly now. They had shut hard on nothing about twenty times when the white finger wedged itself into
  its socket. I told you the gearbox was probably broken, and that was wrong: the motor runs as easily as before.
- You put that finger back a quarter turn further round, so I moved the gripper's zero by the same amount, in the motor and in
  LeRobot's file. The old file is `calibration/backup/lerobot_makecu_before_24_dec.json`.
- I fitted the high camera's calibration again, with the arm's own picks and touches: it was off by 11 mm. The one before is
  `calibration/backup/eye_before_24_dec.json`, but it only fits the code from before `f66d21f`.
- Left and right in the arm's recordings are the arm's own now. The 111 older ones had them as the picture shows them, and each of those keeps
  its old sentence in `before.json`.
- When the small model's jaws shut on nothing and it comes home as if it were done, the driver lets it start over, for up to 40 s.

The night to the 25th
- The arm runs at 1.5 times the old pace (`--pace 1.5`). Twice as fast works in simulation, and you should see it on the real arm before that becomes the rule.
- I replaced the numbers for how the wrist camera sits (`calibration/wrist.json`): they were 10 to 18 mm off.
- `restore_desk` and `stand_up`, which Opus had written, are shorter now, and I dropped one that no longer worked.
- When a hand comes into the arm's reach it stops, folds back and looks again from there. That costs 4 s, but before that it could take your hand for its own gripper.
- At 03:24 you said stop, so the arm is folded in front of its base with all motors off, and both cameras are off.
- With ten agents at work this PC came within 2 GB of the most memory that Windows gives out. Everything heavy goes through a queue now.
- I put tonight's projects together into one version before their critics were all done, so that you can try it today. It passed all the usual jobs in simulation, and the real start command
  ran with simulated servos and webcams. Then five readers looked for what such runs don't show. They found about 25 faults, and those that you could meet today are mended.
- Haiku no longer guesses which thing you mean by its colour: it took the wrong one in 7 of 15 tries. Opus looks instead, which takes longer.
- Left and right are the arm's own for all three layers, as you asked on the 24th. Opus used to go by the picture, and so it once put a thing on the wrong side.
- Speech is built, on the branch `grow-ears`, and waits for your yes. You hold F8, say what you want and let go. The laptop writes it down itself, so only the words
  go to Claude. I tested it with recordings, 139 of 140 right in a quiet room, and opened no microphone. The numbers are in `agent/logs/research/speech.html`, on this PC only.
- I took the looks of the eraser, the teal case and the small box out of `agent/things.json`. All three had those of the pale case, so the arm would have mixed them up. It
  learns them again when it sees them. The file from before is `agent/logs/things_before_25_dec.json`.
- The arm's README is new. The older ways to use it are in `agent/MORE.md`.
- `swap()` and the five games are in git, though it otherwise leaves out `agent/moves/`.

In the night to the 26th
- `topple_row()` only lines dominoes up. They fall only with `knock=True`, which Haiku adds when you ask for it.
- The row falls towards the arm, no longer away from it.
- Every plan of Haiku's costs one short answer of Opus's more, since that reads it.
- The notes on dominoes and on the clear cup in `agent/things.json` are new. The old file is kept.
- I compressed the raw films of the last days, from 17.8 to 10.9 GB, because the disk was filling up.

Your own files
- Three lines changed in `skills/gripper.py`: how far it asks the jaws to shut is now a number that the agent can set. `keys.py` works as before,
  so F1 on nothing can still wedge a finger in its socket. I added that to its help text and to the table in `README.md`.
- One line changed in `goto.py` (`a6c02d0`) and one in `arm.py` (`15c5059`), each in its own commit so it's easy to drop: see
  [the bugs](#two-bugs-in-your-files) below.
- `arm.py` now also asks again when a message gets lost while it turns the motors on (`f7de727`).
- `bringup.py` now says to switch the arm's power off and on after a calibration (`b9c2caa`): see the second trap
  [below](#what-to-run-on-your-arm).

pyroki
- A page to try it on, `around.py`, sits on its own branch, `pyroki-try`, so that this one doesn't need JAX.

## What to run on your arm

**Can the mini π1 go on it? Yes, as an experiment.** Everything it needs is there since you plugged in the wrist camera: the
code lines both pictures up with the ones it learned with. The first one had only ever seen one tidy room: give the simulated
table a brown top and it finished 1% of its jobs. So I trained it further in rooms that change all the time, and now it finishes
92% on that brown table and 94% on the tidy one. In Claude's simulated desk, with a wrist camera where yours is, it finished
119 of 158 jobs of one cube each. No real room yet.
[pi/README.md](pi/README.md#getting-it-onto-the-real-arm) has the whole table and the next steps. Somebody else trained in
MuJoCo only and got a cube right [7 times out of 10](https://github.com/mintaeshkim/pick_and_place) on a real SO-101.

**The best model for it** depends on how many recordings you make, each one a run where you steer the arm through the job.
These are all real SO-101s, with one camera on the wrist and one looking on:

| Jobs finished | Runs on | 50 recordings | 100 recordings | 100 for each of five jobs |
|---|---|---|---|---|
| ACT, a small network trained from nothing, one job at a time | your laptop | 18 and 14 of 40 | **37 of 40** | |
| SmolVLA, 0.45 billion parameters, follows sentences | your laptop | 21 and 26 of 40 | 14 of 40 | |
| π0.5, from PI, about 4 billion, follows sentences | a rented card | **27 and 34 of 40** | 30 of 40 | 78% |
| GR00T N1.7, from NVIDIA, 3 billion, follows sentences | a rented card | | | **82%** |

The first number in a cell is from [one paper](https://arxiv.org/abs/2610.37170), the second from
[another owner](https://github.com/Yufeng1216/Lerobot_so101), and the last column from
[RoboColosseum](https://arxiv.org/abs/2611.02497), a big test that came out in November.

**The plan I'd follow:** let the arm record one job 50 times with its own picks ([vla/](vla/README.md), about 25 minutes), and
train SmolVLA on that on your laptop. If it's fun but not good enough, train π0.5 on the same recordings on a rented card for
about $18: `vla/dataset.py` makes the dataset for it. I can run both while you watch, and I rent nothing without your yes.

1. **π0.5 is the strongest.** The other owner trained it for
   [about $18](https://github.com/Yufeng1216/Lerobot_so101/blob/HEAD/docs/07_pi05.md) in 7 hours. Set LeRobot to 3,000 steps
   as they did, because its own 30,000 would cost about $175. Don't pick LoRA, the way of training that saves memory: it got 4
   of 110 in that paper. Driving costs about $0.80 an hour. π0.5 has been measured
   [in 5.7 GB](https://github.com/VinRobotics/vla.cpp/blob/main/docs/benchmark/rtx-5070-laptop.md), and your card has 6.0 with
   Windows using some of it, so plan on renting for that too.
2. **SmolVLA is the one for your laptop.** With LeRobot on Windows it plans in about 0.4 s (timed on an RTX 3070 laptop), which
   is quick enough, because each plan covers 1.7 s. Cut the still seconds off the start of your recordings: in the paper its arm
   never started in 94 of 200 tries. Earlier I told you it learned mostly from SO-100 and SO-101 arms. That was wrong: its
   [paper](https://arxiv.org/abs/2506.01844) says it never saw an SO-101.
3. **ACT is worth it from about 100 recordings.** It trained in
   [4 hours and 3.7 GB](https://github.com/Yufeng1216/Lerobot_so101/blob/HEAD/docs/04_act.md) on that same laptop. Yours is
   slower, so count on a night. A third owner got 24 of 25 with it for $8 of rented time, and 21 of 25 with π0.5 for
   [$47](https://github.com/gpahal/so-101).
4. **To feel a big one this week, without recording anything: MolmoAct2.** Take
   [LeRobot's copy](https://huggingface.co/lerobot/MolmoAct2-SO100_101-LeRobot). The maker's original counts one joint the other
   way round and two from another zero, so your arm could swing the wrong way. It takes two cameras and a sentence, on a rented
   card at about $0.80 an hour if you add `--policy.dtype=bfloat16`. Expect little: one owner's arm
   [stalled after a small first move](https://huggingface.co/datasets/abdul004/molmoact2-so101-zero-shot-eval), and without
   training it finished 6 to 13% in RoboColosseum.
5. **PI may do it for you.** Since 13 October they have a
   [beta](https://siliconnoon.com/physical-intelligence-launches-a-hosted-api-for-its-robot-models/) where you upload
   recordings and they train and run the model. You have to apply, and there's no price yet. Nothing I could read says whether
   it takes an SO-101.

You don't need a leader arm for the recordings. One team used a gamepad: 43 recordings, then
[10 out of 10](https://arxiv.org/abs/2611.19979) inside a small taped-off area when they placed the cube by hand, and 28 of 47
when the arm ran on by itself. LeRobot's own gamepad mode can't turn or tilt the wrist.

**What I'd do first is Claude on the arm.** It needs no recordings. In RoboColosseum, Claude Opus 5.5 came out ahead of
everything else that hadn't been trained for the job on this arm, though that ranking changes a lot with which test sites you
count. Start with simple jobs, because nothing there got past 13% on any kind of job. Claude had to give joint angles, one move
at a time. With tools that move the gripper, Haiku 5.5 put a soft toy in a box
[29 times out of 40](https://github.com/Yufeng1216/Lerobot_so101/blob/HEAD/docs/09_zero_shot_vlm.md).

A trained model can later take over what Claude can't do. One test put an agent over SmolVLA on this arm, and five jobs went
from [46% to 71%](https://arxiv.org/abs/2610.10498). Most of that came from understanding the request, and the most careful
grasp didn't get any better.

**Cameras.** You have what it takes: a webcam on a stand finds things, and the wrist camera lines up the grasp. If yours is a
bare board of 32 x 32 mm, TheRobotStudio has a [wrist mount](https://github.com/TheRobotStudio/SO-ARM100) to print. That takes
two M3 x 8 mm screws with nuts, and the gripper's motor has to come out once.

**Two traps with LeRobot.**
- Its own record and run commands set your servos back to P 16 each time they connect, and your arm runs on P 160, so it would
  sag. Add `--robot.position_p_coefficient=160 --robot.position_d_coefficient=16`.
- After a calibration a servo can believe it is a full turn away from where it is. When the motors come on, that joint runs for
  its end stop, and every number `bringup.py` checks looks right ([open issue](https://github.com/huggingface/lerobot/issues/5324)).
  So calibrate only with `lerobot-calibrate`, then switch the arm's power off and on before anything turns the motors on.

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
- 16:53: my own tests filled the memory to 61.4 of 62.1 GB. I stopped them before anything went down, and since then a small
  script stops my tests when memory runs short.
- 09:53 on the 25th: one of my reviewers' tests kept 6 GB and left the PC with 0.2 GB free. I stopped it.
