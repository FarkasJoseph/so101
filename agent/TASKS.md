# What one SO-101 can do

Easiest first, researched on Christmas Eve and checked by a sceptic. "Now" is where this arm stands on 25 December. The odds are the sceptic's guesses for one try in this week.

| | Say | You need | Now | Odds |
|---|---|---|---|---|
| 1 | `put the eraser on the note and the compass behind the scissors, and keep it like that` | what's on the desk | Works in simulation while somebody meddles. On the real arm it has done such a job once through, without the "keep" | 85% once, 50% for ten rounds with somebody meddling |
| 2 | `remember how the eraser, the scissors, the compass and the glue stick lie`, make a mess, `put everything back where it was` | what's on the desk | Worked on the real arm at 00:21, 3 of 4 things at the first try. Faster and more exact since | 60% for all four within 1 cm |
| 3 | `which way is north? point the scissors there` | compass, scissors | Not tried. It has to read the dial from 3 cm up or more, because the gripper's motor pulls the needle. Check it with your phone | 65% |
| 4 | `hand me the scissors, handles first` | taped blades | Worked with the eraser on the real arm at the first try, in 17 s. Pull a little, and it lets go | 70% |
| 5 | `let's play noughts and crosses` | a taped 15 x 15 cm sheet, five corks or bricks, five coins | 12 games without a loss in simulation | 65% for a game without help |
| 6 | `here is something new, find out how to hold it and put it in the tray`, ten times | a low taped tray, ten things 1 to 4 cm wide | `practice()` learns a new thing in about 25 s in simulation. On the real arm: glue stick, compass and earbud case learned | 60% for seven of ten |
| 7 | `stand the glue stick up, put it on the note, and lay it down again` | glue stick | Standing up and carrying it work on the real arm. Laying it down is left | 45% |
| 8 | `draw a house on this card and sign it` | a felt pen pushed through a cork, a tape roll as its stand, a taped A6 card | It can draw lines in simulation, 0.2 mm off. Never held a pen | 55% for a house, 35% for a name |
| 9 | `glue the cork onto the card and show me that it holds` | glue stick without its cap, standing in a tape roll | It can press down until something stops it, in simulation | 50% |
| 10 | `put the compass in the drawer and shut it` | a small chest, taped down | One showing was enough in simulation, 13 of 13 | 45% |
| 11 | `set these up like dominoes and knock the first one over` | five Jenga blocks | 10 of 10 times in simulation. On the real arm on 25 December it stood five up and all five fell. A second round was cut short by the camera's cable | 25% |
| 12 | `make a birthday card` | everything from 8 and 9 | For January | 10% |

New since that list: `unscrew the candle's lid`. The arm grips a lid of 76 mm and turns it, but somebody has to hold the jar.

Worth 15 minutes each: pull the glue stick's cap off while it stands in a holder, pour beads out of a cup under 42 mm wide, pick up a sock, a pencil, a playing card.

**Out of reach for now**, with who tried:

- Cutting: needs slots for the handles and touch, [44 of 50 with it, 4 of 50 without](https://arxiv.org/abs/2612.28134).
- Zips, padlocks, envelopes: [0 of 72 for two top models](https://robocurve.org/blog/six-easy-tasks/), on better arms.
- Anything that fits with less than 3 mm of play. This one is typically 5 mm off.
- Chess on a normal board. [One SO-101 plays it](https://hakim-site.pages.dev/posts/so101/), with 28 mm squares.
- Long runs with nobody there: after a bump the arm waits for a person.

What the list rests on: a big model that writes programs for an industrial arm did [75 of 85 tries at jobs like these](https://arxiv.org/abs/2611.34750) without any training. On an SO-101, code stacked
cubes [10 of 10 times, a trained model 4 of 10](https://github.com/GGOMOONG/so101-cube-stacking). And one learned model for a whole long job does badly: [3 of 20 chess moves, against 184 of 200 with the job
split up](https://hakim-site.pages.dev/posts/so101/).
