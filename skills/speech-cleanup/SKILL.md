---
name: speech-cleanup
description: Tidy what someone talking says by taking out a phrase said and taken again, doubled words and fillers, and long pauses, with every cut in quiet and every sentence still whole.
---

# Tidying speech

- Take out only what the speaker would not miss: a start taken again, a
  doubled word, a filler, dead air. No meaning changes.
- Read first. `observe` `measure` with `media` and `transcript` for each media the
  sequence speaks from, 15 minutes a call with `from` and `to`: the word
  times and lists below all read that transcript. Read it through before
  cutting. `unheard` is sound like speech with no words, not silence.
- Then `observe` `measure` with `cuts`, as `{"pauses": 0.5}` for ordinary talk, since
  it lists them from 0.75 s otherwise: `restarts`, `repeats`, and `pauses`,
  each with its `clip` and where it is `at`. Each lists eight of its
  `count`; `from` and `to` take a long sequence a part at a time.
- Take out in this order: restarts, then doubled words and fillers, then
  pauses. Words go first because each cut of them leaves a pause of its
  own, and pauses are judged on what is left.
- A restart is `said`, then `between`, then `again`. Keep the later saying,
  the one the speaker settled on, by splitting around the unwanted span
  with adjacent `output cut <id> observer=<cam> out=<flicks> dur=<flicks> world=<flicks>`
  entries (submitted via `python`) whose boundaries land in quiet
  gaps read from `transcript` with `words`. Keep the first only where the
  second is the worse take, and leave both where the sentence means the
  repeat, as a list or an emphasis does.
- A doubled word is said twice in its stretch: read both word timestamps
  from `transcript` with `words`, and excise only the redundant one by
  advancing the following `output cut` entry's `world=<flicks>` past it
  and closing `out=<flicks>` and `dur=<flicks>` so the join stays seamless.
  Fillers are in no list: find them in the transcript, and take one out
  only where the line is better without it.
- Shorten a long pause by trimming the outgoing `output cut` `dur=<flicks>`
  and shifting the incoming `output cut` `out=<flicks>` and `world=<flicks>`
  around the words it comes `after`. Leave 0.3 s to 0.5 s between
  sentences, and more where a thought turns or a point lands. One with
  `cutTo` lies across a cut, so shorten its own side without cutting into
  the neighbor.
- In a script, update cuts in order so no two `output cut` entries overlap
  on the same layer, or remove superseded ones with `output remove cut <id>`
  before placing the tightened windows.
- Do not force a cut inside running speech. Words that run on into the
  next have no quiet to cut in. A pause that holds sound at the level of
  speech which no word accounts for may be a word the transcriber missed,
  a cough, or a laugh; leave it in place, run the rest, and tell the user
  where it is and why. It goes only if they say so.
- Then read it as it will be heard. `observe` `measure` with `cuts` again, with
  `proposal` while the edit waits for review. Each of the `joins` reads as
  a sentence in `plays`, beside what it `took`: a cut that takes a word the
  sentence needs still measures clean. `summary` has no `inWords` and no
  `sound`, and any `tight` cut is nudged further into quiet by adjusting
  its `output cut` `dur=<flicks>` and `world=<flicks>`. Of `restarts` and
  `repeats`, none is counted in `atCuts` and none is left by mistake.
- The edit's check findings have no `cut.in_word`, `cut.in_sound`, or
  `cut.fade_in_sound`. `phrase.restarted`, `word.repeated`, and
  `pause.kept` are information: each one left is one you chose to leave.
- `observe` `measure` with `transcript` and no `media` hears the sequence as it plays.
  Read it top to bottom once.
- Say what went, how long the sequence was and is (`# duration` on its
  line of the document), what was left on purpose, and what was left
  untouched for the user to decide.
