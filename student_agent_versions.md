## STUDENT AGENT VERSIONS

### V1

`student_Agent_1.py` combines iterative deepening with minimax and alpha-beta
pruning. It searches to depths 0, 1, and 2, keeping the best move found at the
deepest completed depth. Terminal wins and losses are scored at approximately
`+1,000,000` and `-1,000,000`, with a ply adjustment that favors faster wins
and slower losses.

At the depth limit, V1 evaluates positions from its own player's perspective:

- It scores uncontested four-cell lines using weights of 1, 8, and 60 for one,
  two, and three visible pieces, respectively. Lines containing the obstacle
  or both players' pieces are ignored.
- It adds or subtracts 1, 3, or 5 for each visible top piece, according to
  whether it is small, medium, or large. Covered pieces do not count.
- It adds a small reserve term: the difference in remaining pieces by size,
  weighted 1, 3, and 5, then scaled by 0.25.

The evaluator does not simulate moves to count immediate wins, and it has no
mobility term. Instead, it uses open-line threats as its inexpensive positional
signal and relies on the search's terminal checks to recognize completed wins
and losses.

