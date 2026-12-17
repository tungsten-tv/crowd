# How a crowd turns deadly

The simulation behind *We Simulated How a Crowd Turns Deadly (and How to Get Out)*, on the channel
[Tungsten](https://www.youtube.com/@tungsten-tv).

![One person near a corner, with pushes arriving from four sides](images/lines.jpg)

Most people who die in crowd disasters aren't trampled. They can't breathe, and many die standing up. Nobody has to run,
and nobody has to panic. This code shows how that can happen: about 2,000 simulated people in one room with one door,
each pushing no harder than you'd lean on a stuck door.

## Try it

You need Python 3.11 or newer.

```
pip install -r requirements.txt

python experiments.py        # does it behave like real people? (under a minute)
python room.py 60            # the first minute of the video's room (under a minute)
python draw.py room 60       # draw it: out/room_60s.png
python room.py               # the full five minutes (about 4 minutes to compute)
python draw.py room 200
```

![The room from above after 200 seconds: every hard push is an orange line](images/draw.png)

Each circle is a person. Each orange line is a push of more than about 25 kg between two people. The thicker the line,
the harder the push.

## How it works

Each person follows two rules.

1. **What they want:** walk to the door at their own speed and keep a small gap to whoever is ahead. In the video's room,
   they keep trying to move forward when the way is blocked.
2. **What their body does:** people are soft circles. Two that touch push each other apart equally. Legs can push back,
   but only up to about 25 kg of force.

There is no rule for panic, and no rule that says "make a crush". It's all in [`model.py`](model.py), with every number and
what it means at the top.

## Does it match real people?

Four experiments with real volunteers, repeated with the model:

| Experiment | Real people | Ours |
|---|---|---|
| 60 people through a 1 m gap | 1.9 a second | 1.8 a second |
| Five gap widths, 0.8 to 1.2 m | | typically 5% off |
| A push running along a row of 20 people | 1.7 to 3.0 m/s | 1.5 to 3.0 m/s, typically 17% off |
| Jams moving back round a ring of 52 people | 0.50 m/s | 0.46 m/s |
| The same ring with 59 people | 0.32 m/s | 0.51 m/s |
| How tightly people pack at a narrow gate, told to hurry | 5.9 to 8.2 per square metre | typically 21% off |
| The same gate, told there's no rush | 2.3 to 4.5 per square metre | typically 43% off |

Some of the model's numbers were chosen to fit these experiments, so this shows that one set of numbers can fit several
of them roughly. It doesn't prove that the model is right about crowds it hasn't been tested on.

## What it gets wrong

- **Our people are too narrow.** They're circles 34 cm across, and real shoulders are about 49 cm. So our crowds pack
  tighter than real ones before they jam.
- **No waves and no sudden shoves in the room.** In the 2006 Hajj disaster, cameras recorded stop-and-go waves and then
  people being pushed in every direction. Our room shows neither.
- **Calm crowds pack too tightly** at a narrow gate, and our jams don't slow down as more people join.
- **Every run is a little different.** A packed crowd is chaotic: the smallest change moves every push somewhere else.
  In the run filmed for the video, 7 in 10 of the hardest squeezes were at a wall. In five other runs it was 8 or 9 in 10.

This is one simplified crowd in one made-up room. It isn't a safety tool. Don't use it to plan an event.

## What isn't here

The video's pictures were made from these runs in Blender. Our rendering tools aren't part of this repository. Some
scenes aren't simulated at all: the square metre, the people leaning on a railing and the person raising their arms were
posed by hand, and the Hajj crowd and the person slipping out of a crowd were drawn.

## Sources

- The walking rule: Tordeux, Chraibi & Seyfried 2016, [Collision-free speed model for pedestrian dynamics](https://arxiv.org/abs/1512.05597)
- Bodies and pushes: Helbing, Farkas & Vicsek 2000, [Simulating dynamical features of escape panic](https://arxiv.org/abs/cond-mat/0009448)
- The gap: Seyfried et al. 2009, [New insights into pedestrian flow through bottlenecks](https://arxiv.org/abs/physics/0702004)
- The push: Feldmann et al. 2025, [arXiv:2503.19110](https://arxiv.org/abs/2503.19110)
- The ring: Ziemer, Seyfried & Schadschneider 2016, [arXiv:1602.03053](https://arxiv.org/abs/1602.03053)
- The gate: Adrian, Seyfried & Sieben 2020, [arXiv:2007.06396](https://arxiv.org/abs/2007.06396)
- The 2006 Hajj: Helbing, Johansson & Al-Abideen 2007, [arXiv:physics/0701203](https://arxiv.org/abs/physics/0701203)
- Shoulder width: the LEMONS body model, 2025, [arXiv:2508.19865](https://arxiv.org/abs/2508.19865)

The facts in the video and their sources are in its description.

## Licence

The code is under the [MIT licence](LICENSE). The pictures are from the video, © Tungsten.
