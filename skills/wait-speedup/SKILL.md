---
name: wait-speedup
description: Play a stretch of a screen recording fast where nobody speaks but the screen shows something going on, an install, a build, a page loading, and cut the stretches where nothing does.
---

# Waits in a screen recording

- A wait is a stretch where nobody speaks. What the screen shows in it
  decides: play it fast where something is going on, cut it where nothing
  is.
- Find them in the transcript. `observe` `measure` with `media` and `transcript`: where
  one cue's `to` is seconds before the next one's `from`, nothing is said.
  `unheard` marks those that hold sound as loud as speech, keys or a
  system sound. `observe` `measure` with `cuts` as `{"pauses": 2}` lists the quiet ones
  as the sequence plays them, by the words `after` and `before`. A wait
  with sound in it reads short there, so go by the cues for those. Under
  two or three seconds is a pause, for `speech-cleanup`.
- Look at each before deciding: `observe` `frame` with `sheet`, eight frames or so,
  `from` and `to` the wait's ends on the sequence.
- Speed it where the frames differ in a way that tells the viewer
  something: a bar filling, a log scrolling, a page drawing. Cut it where
  they are one frame, or differ by a spinner or a clock alone, by
  closing the gap with `output cut` windows (`out=<flicks>`, `dur=<flicks>`,
  `world=<flicks>`). Where sound is heard inside the wait, tell the user
  where it is and do not cut it blindly. Where it is not clear that what
  shows matters, ask.
- A wait ends before its result shows. The page that has loaded, the test
  gone green, plays at its own speed for as long as it takes to read.
- Words said during a wait play as they were said. Speed the silent parts
  either side of them, never speech.
- Three `output cut` entries make a sped wait in Layer-E: the normal-speed
  segment up to the quiet gap after the last word before it, the sped
  segment `output cut wait1 observer=<cam> out=<flicks> dur=<flicks> world=<flicks> scale=<rate>`
  covering the wait, and the normal-speed segment rest1 resuming right
  at the end of wait1 before the first word after it.
- Keep picture and sound in lockstep across the three `output cut`
  windows, or adjust any parallel `warp` knot range together so no cut
  boundary lands inside speech.
- Where a wait's own sound leaves no quiet beside a word, place the cut
  boundary a few frames clear of the word's time, and read what `cuts`
  says of that cut afterwards: `quiet` or `low` will do, `sound` or
  `inWords` will not.
- Choose `scale=<rate>` so the wait plays for two to five seconds: its
  length over that, so forty seconds at 10 play four. Give one with stages
  worth seeing more time.
- Sound played fast keeps its pitch and turns to chatter. Silence the
  sped wait's audio window with a scoped `output audio_op` (or a silent
  `audio_observer=<mic>`).
- Do the last wait of the sequence first, so that the positions read for
  the earlier ones still hold.
- Look at what it made. `observe` `frame` with `sheet` across the sped
  wait shows the thing going on, and the frame after it the result.
  `observe` `measure` with `cuts`: `summary` has no `inWords` and no
  `sound`, and the `joins` either side are whole. `observe` `measure` with
  `transcript` over it: nothing heard in the wait, and every word either
  side still there.
- Say for each wait where it was, how long it ran, and what it plays for
  now or that it was cut, and which were left as they were.
