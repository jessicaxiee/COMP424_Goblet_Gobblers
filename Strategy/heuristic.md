# Goblet Gobblers Heuristic

## Purpose

The heuristic estimates how favorable a **nonterminal** board is when
`_alphabeta` reaches depth zero. It guides minimax; it does not select moves
or replace the game's terminal checks.

The score is always from this agent's perspective:

- Positive means favorable to `self.me`.
- Negative means favorable to the opponent.

This perspective does not change with whose turn it is.

## Required method

Implement the evaluator as a method on `StudentAgent` with this interface:

```python
def _evaluate(self, board, reserves, player_to_move):
    ...
```

Return one numeric score. Use `self.me` as the scoring perspective and
`3 - self.me` as the opponent. `player_to_move` is available for turn-specific
features if needed; it must not determine the sign of the score.

## Terminal positions

`_alphabeta` calls `check_endgame` before `_evaluate`, and handles a completed
win, loss, or draw through `_terminal_score`. Therefore:

- `_evaluate` should evaluate nonterminal positions only.
- Do not duplicate winner checks or return mate scores from `_evaluate`.
- A move that uncovers an opponent's winning line is already handled as a
  terminal loss by the search.

Terminal outcomes must remain more important than every heuristic estimate;
that is the responsibility of `_terminal_score`, not this function.

## Position features

The target game uses a 4 x 4 board and requires **four in a row** to win.
Three visible pieces in a line are a threat, not a win. Only the visible top
piece in each cell counts toward a line. Use `top_view(board)` so covered
pieces do not appear to occupy a line.

### 1. Open-line potential (primary feature)

For each valid four-cell winning line, count its visible top pieces. Ignore a
line if it contains the obstacle or pieces belonging to both players. Give
the remaining lines a score based on how many cells belong to one player:

| Visible pieces in an uncontested line | Starting weight |
|---|---:|
| 1 | 1 |
| 2 | 8 |
| 3 | 60 |

Add the weight for `self.me` and subtract it for the opponent. These are
starting values, not proven optimal coefficients. The three-piece line gets
the strongest nonterminal weight because it is one move from a four-piece
line, while actual wins and losses are already handled by the terminal
search.

The line score can be written as:

```text
line_score = sum(my open-line weights) - sum(opponent open-line weights)
```

Use the game's actual winning-line list (for example, `LINES[4]`) rather than
assuming only the two long diagonals and rows. A line through the obstacle
cannot be completed and receives no score.

### 2. Top-piece size (small secondary feature)

Top pieces can contribute modestly to the score because larger pieces can
cover smaller ones and have more placement options. Count only top pieces,
and keep this term clearly smaller than an open three-piece line. For example,
begin with relative values of 1, 3, and 5 for small, medium, and large pieces,
respectively, adding for `self.me` and subtracting for the opponent.

This is a tie-breaker, not a reason to prefer material over a winning threat.
Do not count covered pieces as current line pieces or current top-piece
material.

### 3. Reserves (small secondary feature)

Remaining reserve pieces represent future placement options. A modest
reserve-difference term may reward having useful sizes available, but it
should not encourage hoarding over creating or blocking a four-in-a-row.
Start with a small size-weighted difference and tune only after observing
test-game behavior.

### 4. Uncovering and threats

Evaluate the board as it exists at the leaf. Because `top_view(board)` sees
the piece exposed by a move, the line score naturally reflects uncovering
consequences. Do not add a separate score for an already completed
uncovered opponent line; the terminal check handles that loss.

Avoid enumerating and simulating every possible move just to count immediate
winning or blocking moves in the first version. The open-line score gives a
cheap signal for three-in-a-row threats, and alpha-beta examines actual
replies within its search depth. Add more tactical simulation only if tests
show a clear need and it fits the time budget.

### 5. Mobility (optional, benchmark first)

The README lists having more legal moves as a useful positional signal.
However, generating legal moves for both players at every leaf can be
expensive. Start without a mobility term. If timing allows, add a small,
capped legal-move difference:

```text
mobility_score = small_weight * (my_legal_moves - opponent_legal_moves)
```

Benchmark this addition against the simpler evaluator before keeping it.
Mobility must never outweigh an open three-piece line.

## Fast baseline

A suitable first version is:

```text
score =
    open_line_score
  + small_top_piece_score
  + small_reserve_score
```

Compute `top_view(board)` once, inspect the winning lines, and read the
reserves directly. Do not call `get_valid_moves`, copy states, or simulate
moves in this baseline. This keeps the evaluator's work bounded and avoids
duplicating work in the search.

The most important property is score ordering: a position with an uncontested
three-piece line should evaluate substantially better for that player than a
quiet position, and an opponent's such line should be a strong negative for
our agent.

## Validation

Check at least these nonterminal cases:

- Our open three-piece line scores positively and strongly.
- The opponent's open three-piece line scores negatively and strongly.
- A line blocked by the opponent or obstacle does not receive open-line
  potential.
- A stack move that exposes a different top piece is evaluated using the
  newly visible board.
- Swapping player numbers and perspectives reverses the score for symmetric
  positions.

Wins, losses, and draws should be tested through `_alphabeta`'s terminal path,
not by calling `_evaluate` on terminal states.

Run several test games, including opening positions with many legal moves,
and confirm that every `step()` remains below the 2-second limit. Record the
slowest move time, not just the average. If timing is close to the limit,
remove optional mobility or other expensive features before reducing
`MAX_DEPTH`.

The weights above are an initial engineering choice. They should be adjusted
only after testing both player seats and checking that improvements do not
cause unacceptable move times.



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
