# Repository Working Agreements

## Prose density (standing rule, all courses) — November 6, 2026

The instructor has asked for this many times. When writing, editing, or reviewing
text in lecture or example notebooks:

- Paragraphs: at most 3 sentences or about 60 words. Longer means split it.
- One idea per sentence. No chains joined by "so", "and with it", "therefore",
  or semicolons.
- To shorten, reorganize: a lead sentence, then short paragraphs or bullets
  with full sentences. Never compress several points into one sentence, and
  avoid fragment-only bullets.
- Plain, direct English. Cut restatements and qualifiers that add no
  information.
- Before showing any new prose, check every paragraph against these limits and
  fix it. Reviews should flag any paragraph that breaks them.
- Exception: algorithm pseudocode steps (Initialize, the numbered loop steps,
  Output) may run longer than the paragraph limit. They list inputs and
  actions and have a purpose. Do not split them or flag them in reviews.

## Course notebook voice and formatting

Before authoring, editing, or reviewing course notebooks, read the shared guide:

[Course notebook style guide](../CHEME-5660-CourseRepository-Fall-2026/lectures/instructor/NOTEBOOK-STYLE-GUIDE.md)

Keep the CHEME 5660 and CHEME 5800 Fall 2026 checkouts in the same parent
folder so this relative reference works on any machine.

The guide records the instructor's September 10, 2026 reset for CHEME 5660 and
CHEME 5800: rigorous, formal explanations in his teaching voice, with the
motivation, intermediate reasoning, and interpretation students need. References
are CHEME 5820 Spring 2026 and CHEME 5660 Fall 2025. Preserve existing instructor
revisions. The slide workflow is outside the reset.

This agreement supersedes conflicting older notebook voice and formatting rules,
including `.claude/skills/notebook-style/SKILL.md`, its `canon.md`, the personal
notebook-style skill, and older notebook presentation prescriptions. Do not run
legacy style auto-fixes. A style audit finding alone does not justify a rewrite.

Lecture and example notebooks have exactly three learning objectives and exactly
three key takeaways. Use `___` immediately before a new level-two heading at a
major-section boundary, and always end the final Summary with `___`. Never put one
between level-three subsections.

Keep CHEME 5820's separate requirements for student work in labs, course content,
code, execution validation, and releases. Weekly bundles include lab reference
solutions as `src/Compute-solution.jl` alongside the student `src/Compute.jl` files.
Package releases with the GitHub Action; a local ZIP is only a validation artifact.
The style reset does not replace those requirements or require copying 5820's notebook
decomposition.

Read the guide rather than asking the instructor to repeat the discussion. If the
sibling checkout is unavailable, use the principles here and report the missing
reference. Maintain the full agreement in its single source rather than creating
divergent copies in each course.

## Interactive notebook polishing

For a "notebook polish round," use
[the shared notebook-polish workflow](.agents/skills/notebook-polish/SKILL.md).
This repository's skill directory links to the maintained copy in the sibling
CHEME 5660 checkout. [Moving the workflow to another machine](../CHEME-5660-CourseRepository-Fall-2026/lectures/instructor/NOTEBOOK-POLISH-WORKFLOW.md)
describes the setup. Update the shared workflow in CHEME 5660 rather than
creating a separate copy here.

## Light and dark notebook figures

For new or revised notebook figures, follow
[the figure-theme convention](instructor/FIGURE-THEMES.md): SVG diagrams carry
light/dark styles and receive VS Code's theme through their notebook image block.
Computed plots offer `theme(:default)` / `theme(:dark)` in setup, with annotation
and edge colors that remain readable in both modes. Check both appearances;
retain light print output and the existing slide workflow.

## Student work in labs

New labs and the reworked L3b lab put student code in `src/Compute.jl`, with the reference
solution in `src/Compute-solution.jl` and tests in the week's validation. Kept 2026 labs keep their
2026 form. The design is Section 5.4 of
`docs/superpowers/specs/2026-12-09-spring-2027-course-design.md`.

## Lab discussion activities and check-in

Every lab notebook except the L1b setup lab, kept labs included, has exactly three discussion
activities. Every lab notebook ends with a check-in cell; the L1b check-in asks for the result of
the system check in place of the discussion activities.

- The three activities come in this order: Predict (before a task runs), Check (one number on the
  screen after the task runs), and Explain (at the end, out loud to a partner and then in the
  check-in).
- Each activity is one markdown cell that starts with `> __Discussion activity (pairs, 3 minutes):__`.
- The last code cell sets `session_code = 0` with a TODO comment and calls the lab's
  `checkin_number(session_code)` function from `src/CheckIn.jl`.
- Session codes never go in the repository. Each code lives in Canvas as the access code of the
  lab's check-in quiz.
