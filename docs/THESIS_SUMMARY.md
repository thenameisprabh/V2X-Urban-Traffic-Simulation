# Thesis plan — short version

**Title (provisional):** Safety-Validated AI Decision Support for V2X
Emergency-Vehicle Priority: Design and Evaluation of an Urban Traffic
Simulation

## What the thesis is about

I built a traffic simulation of a Finnish city centre (Keskustori-inspired).
It has cars, pedestrians, traffic lights and connected-vehicle (V2X)
messages. Ambulances use these messages to get priority: cars pull aside,
and lights turn green ahead of the ambulance.

An AI layer can give advice, including advice from an LLM such as NVIDIA
Nemotron. Safety always stays with fixed, tested rules. AI advice is used
only if it is valid, safe and fresh. Otherwise the fixed rules decide.

## Research problem

How can a traffic simulation use V2X to give ambulances priority, and
allow AI advice, while safety stays deterministic and protected from late
or wrong AI output?

## Research questions

1. Does V2X messaging change how vehicles behave, and what happens when
   messages are lost?
2. How much faster is the ambulance with a corridor and early green
   lights, and does safety stay intact?
3. Can an LLM advise in real time, given that advice must arrive within
   1–5 seconds?
4. Does the validation layer stop every unsafe or late AI decision?

## Method

The method is Design Science Research: build → test → measure → improve,
repeated. All experiments are repeatable simulation runs with fixed random
seeds, compared before and after each change. There are no user surveys.

## Key results so far

- **Safety:** 6 runs of 10 minutes each, with 70 cars and 40 pedestrians.
  There were 0 collisions, 0 red-light violations and 0 pedestrian
  conflicts.
- **Ambulance:** average arrival improved from 25.4 s to 19.2 s. Total
  stopped time fell from 36 s to 14 s.
- **V2X:** with 70 % message loss, the share of cars that yield fell from
  99.8 % to 60.3 %.
- **LLM:** a real Nemotron decision passed every safety check. However,
  the model took 12–169 s to answer, and the limit is 1–5 s. Its answers
  in the live simulation were always too late, so the fixed rules
  decided. This is an important finding: today's cloud LLMs are too slow
  for real-time traffic control.
- **Realistic driving:** jerky turns and position jumps were almost
  removed (8 447 → 2 and 67 → 2). The cost is that about 24 % fewer cars
  complete their turns in the same time.

## Limitations

- Everything is simulated: no real cars, sensors or radios.
- The map is hand-made, and every road has one lane per direction.
- The LLM is too slow to be used live.
- The simulation runs slower than real time on my laptop.

## Remaining work

- **Software:** save the final version in git and finish the full test
  run. Re-run two older experiments on the final version. The software
  itself is complete.
- **Writing:** literature review, then the chapters, results and
  discussion. Writing has not started yet.

## Planned chapters

1. Introduction
2. Background
3. Requirements
4. Architecture
5. Traffic model
6. V2X and emergency priority
7. AI layer
8. Evaluation method
9. Results
10. Discussion
11. Conclusion

About 60 pages.
