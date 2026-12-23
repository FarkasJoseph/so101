# How π1 is built

π1 is Physical Intelligence's robot model from December 2026. The usual way to make a robot model is to take a finished
vision-language model (one that can already talk about pictures) and bolt actions onto it. PI started from a model that
only knew text, and taught it to see, talk and act in the same training run. They call that action-native.

They published a [33-page paper](https://www.alphaxiv.org/abs/2612.action-native-robot-reasoning-control), but no
weights, code or data. What this page says about how it works comes from that paper or from people at PI. Where a number
is my own measurement or count, it says so.

## The three networks

```
 camera pictures          instruction, plan, memory, joint angles, q
        |                                 |
 [ vision encoder ] -----> [ backbone, 8 billion parameters ] -----> text: plan, memory, reasoning
                                |                      |
                     [ generation expert ]      [ value expert ]     (both read what the backbone is thinking)
                         |            |                |
                   next actions   future video     how good is this?  ->  q
                                  (training only)  (training only)
```

**Backbone.** Starts from Qwen3 8B, the text-only version. The vision encoder starts from random numbers. Then one run
on internet data, first-person human video and robot data, bad demonstrations included. The backbone learns text,
questions about pictures, and actions written as tokens, the way words are.

**Generation expert.** A second network with its own weights that reads what the backbone is thinking. It turns noise
into two things at once, the next stretch of actions and a compressed video of what happens next, in a few small steps
(flow matching). The video may look at the actions but the actions never look at the video, so the robot can skip the
video when it runs. The expert's mistakes don't change the backbone: that protects what the language model already knew.

**Value expert.** Learns how good a situation is and how good an action is, from the same data, during the same run.
That becomes a number q from 0 to 1, one more input to the network that picks the actions. In training q says how good
each recorded action was. On the robot you ask for a high q and get the good ones. So a bad demonstration can teach
something without being copied. How the scores turn into q isn't published.

**Memory and reasoning.** It sees the pictures from now and from 1 to 5 seconds ago, and keeps a written plan and a list
of objects that it rewrites as it goes. It writes down what it is doing every second or two, how the hand should move
about four times a second, and the actions run faster than that.

## What each part is worth

PI's own tests, in successes per hour. Every version saw the same amount of robot data.

| Version | Short tasks | Long tasks |
|---|---|---|
| everything | 49.9 | 9.8 |
| q set to 0 (only at run time) | 44.8 | |
| no future video | 44.0 | |
| no extended reasoning, though it still names its subtask (only at run time) | 41.7 | 6.5 |
| starts from Qwen3-VL, a finished vision-language model | 36.4 | 3.4 |

The last row is the usual recipe, actions bolted on later, and it does a third as well on long tasks. Switching the
reasoning off costs about a third there too. The rows for q and future video are weaker evidence: they were only tried
on short tasks, where their error bars, as I measure them in the figure, overlap with the full model's. Nobody outside
PI has repeated any of this.

## What PI doesn't say

How much data of each kind, how many training steps, how much compute, the sizes of the two experts, how many actions it
predicts at a time, how the losses are weighed against each other, and who or what wrote the reasoning text it learned from.

## Three things the news got wrong

- **"Works for seven minutes."** The 6 min 53 s is how long an expert needs to do a task by driving the robot by remote
  control, for tasks where π1 gets half the steps done. It isn't how long the robot runs.
- **"+188% from robot data."** That compares PI's own pre-training with a Qwen3-VL start. Both had the same robot data.
- **"Trained from scratch."** The vision encoder and the generation expert were. The language model is Qwen3.

## What the mini version keeps

| π1 | Mini π1 | |
|---|---|---|
| Text, human video and robot data in one run | Questions about pictures, the arm, and the arm's own recordings redrawn as a cartoon hand, in one run | same idea, much easier |
| Backbone plus generation expert | The same, 7.7 million parameters in all | about 1,000 times smaller |
| Actions and compressed future video by flow matching, one-way look | The same, with one small future picture in plain pixels | simpler |
| Mostly heavy noise on the video | The same | same |
| Reasons in words before it acts | Says which placement it is on, which PI's "no extended reasoning" version does too | much simpler |
| Starts from a language model, and shields it from the expert | Starts from nothing, so nothing to shield | different |
| The backbone also learns actions written as words | It doesn't: the expert's errors teach it directly | different |
| Pictures from the last five seconds, written memory | Only the present | left out |
| Value expert and q | None: every demonstration here is a good one | left out |

This page was put together with an automated reader, from the paper, PI's earlier papers
([π0](https://arxiv.org/abs/2410.24164), [π0.5](https://arxiv.org/abs/2504.16054),
[knowledge insulation](https://arxiv.org/abs/2505.23705), [π\*0.6](https://arxiv.org/abs/2511.14759),
[π0.7](https://arxiv.org/abs/2604.15483)), posts by PI's authors, and their open code for the older models
([openpi](https://github.com/Physical-Intelligence/openpi)). PI's own blog post isn't used, because their site turns
automated readers away.
