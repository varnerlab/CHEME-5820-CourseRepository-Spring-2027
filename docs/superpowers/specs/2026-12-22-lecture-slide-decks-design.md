# Lecture slide decks for CHEME 5820

Approved in conversation on December 22, 2026. The instructor accepted the pilot deck, L8c, the same
day. The other 27 decks follow the pilot.

## Goal

Draft one Beamer deck for each of the 28 lectures (the `a` and `c` meetings), in the style of the
CHEME 5800 and CHEME 5660 Fall 2026 decks, with much less text on each slide. Labs get no deck.

## Format

- Each deck is in the lecture's `slides/` folder: LaTeX source, PDF, Makefile, README, the three
  CHEME 5800 style files, and an `assets/` folder.
- A deck follows the section order of its lecture notebook. A deck has no content that is not in the
  lecture notebook or its example.
- Figures are the light PDF builds in the lecture's `figs/` folder.

## Text density

The count is the number of words of three or more letters on a slide, without equation symbols or the
footer. The median slide of the 51 CHEME 5800 and CHEME 5660 decks has 66 of these words. The first
L8c draft had 40, and the instructor called it "too empty". The CHEME 5820 decks aim for a median near
50 and a maximum near 75.

- One point on each slide, with a lead-in of one or two short sentences.
- An equation has one or two sentences that say what the equation means.
- A figure has its own slide, with one or two short sentences below the figure.
- Cut text before math. Split a full slide instead of shrinking the type.
- No other lecture, lab, or week is named by number on a slide. Use "Previously" or "In the lab".
- Every symbol on a slide is defined on that slide or on an earlier slide.

## Checks

1. The deck builds with no overfull boxes, and every page is rendered and read.
2. Codex compares the deck with the lecture: math, notation, unsupported claims, and crowded slides.
3. Valid findings are fixed, and Codex checks the fixes.

## Approaches considered

- **A pilot deck first (chosen).** The instructor judges the text density once, before 27 more decks
  repeat it.
- **All 28 decks at once.** This is faster, but a change to the density means editing 28 decks.

## Not included

No new lecture figures appear only in a deck. The report on each deck lists where a new figure would
replace text. The L6a figure that is marked for redrawing is redrawn with the L6a deck.
