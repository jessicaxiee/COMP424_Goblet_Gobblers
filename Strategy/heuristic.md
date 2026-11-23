# Goblet Gobblers Heuristic Function

## 1. Purpose

The heuristic evaluates a nonterminal Goblet Gobblers position for a minimax
or negamax search. It is intended to rank moves when search reaches a
depth/time limit, rather than replace terminal win-loss-draw detection.

The score is always from the perspective of the player supplied to the
function, here called `root_player`. Positive values favor
`root_player`; negative values favor `root_player`'s opponent. This convention
is used consistently for line potential, top-piece material, reserves,
mobility, stack control, and terminal values.

## 2. Inputs

The heuristic receives:

- `board`: a 4 x 4 x 3 NumPy array;
- `reserves`: a 3 x 3 array containing the remaining pieces for both players;
- `root_player`: the player for whose perspective the score is calculated;
- `ply`: the number of turns already played, or the position's depth in the
  game tree; and
- `opponent = 3 - root_player`.

The board's three layers represent `SMALL`, `MEDIUM`, and `LARGE`. A square
must be interpreted by the largest piece in it, not by the sum of all pieces.
The obstacle and both full board arrays are therefore inspected using
`top_view(board)` rather than individual board layers alone.

## 3. Final formula

The baseline evaluation is:

```text
H(state) =
      100000 * terminal_win
    - 100000 * terminal_loss
    + 60 * uncovered_threats
    + 120 * immediate_threat_delta
    + 1800 * own_threatened_lines
    - 2200 * opponent_threatened_lines
    + 180 * own_open_two_lines
    - 220 * opponent_open_two_lines
    + 20 * own_open_three_cell_line_potential
    - 25 * opponent_open_three_cell_line_potential
    + 1 * own_top_small
    + 5 * own_top_medium
    + 12 * own_top_large
    - 1 * opponent_top_small
    - 5 * opponent_top_medium
    - 12 * opponent_top_large
    + 2 * own_small_under_stack_control
    + 4 * own_medium_under_stack_control
    + 6 * own_large_under_stack_control
    - corresponding_opponent_stack_control
    + 3 * (own_valid_moves - opponent_valid_moves)
    + 4 * reserve_piece_difference
    + late_game_piece_release_bonus
```

Not every term should be given the same importance at every search depth.
Terminal scores must dominate all nonterminal terms; otherwise, a sum of
many potential lines could incorrectly outweigh an eventual win or loss.

### 3.1 Winning and losing lines

At a leaf, the search should first test for a game-ending line with
`check_winner`. For Goblet Gobblers, `check_winner` has priority for the
player who just moved and then checks the mover; it also implements the
uncovering rule.

```python
winner = check_winner(board, last_mover)

if winner == root_player:
    return 100000
if winner == opponent:
    return -100000
```

The terminal magnitude is deliberately much larger than every partial-line
or mobility term. Without this separation, alpha-beta might prefer a
position with a large number of open lines to an actual terminal win.

A draw or the 100-ply cap receives `0`. In an otherwise drawn position, the
heuristic may still prefer a tactically superior state, but it must never
assign it a win or loss magnitude.

### 3.2 Line potential

For every legal winning line supplied by `LINES[WIN_LENGTH]`, count
`root_player` top pieces, opponent top pieces, and empty cells. Lines passing
through the obstacle can never be completed and are ignored.

```python
own_count = sum(owners[r, c] == root_player for r, c in line)
opp_count = sum(owners[r, c] == opponent for r, c in line)
empty_count = sum(owners[r, c] == EMPTY for r, c in line)

if own_count > 0 and opp_count > 0:
    continue
```

Mixed lines have no short-term value because one move cannot replace the
opponent pieces already in the line. This is a common but useful pruning of
the heuristic: producing a partial score for blocked lines would exaggerate
their future importance.

The values are:

| Line state | Root-player score | Opponent score |
|---|---:|---:|
| 3 occupied, 1 empty | +1,800 | -2,200 |
| 2 occupied, 2 empty | +180 | -220 |
| 1 occupied, 3 empty | +20 | -25 |

The opponent's threatened line is worth slightly more than the root
player's threatened line. This creates an appropriate defensive bias:
falling behind on a forced win is more damaging than moving ahead on a
potential line.

For the `WIN_LENGTH = 3` variant, the equivalent weights become a
three-cell line win and a two-cell `(+900, -1100)` threat. The
implementation must read `WIN_LENGTH` dynamically and must not assume
that only a row/column/diagonal of length 4 exists.

### 3.3 Immediate threats and uncovered losses

A three-in-a-row for Goblet Gobblers 4 x 4 is a highly urgent threat.
Before relying on the general line formula, the search function should
count legal moves that:

1. complete a winning line for `root_player`;
2. prevent an opponent immediate win;
3. cover an opponent piece to destroy a threat;
4. reveal an opponent winning line by lifting a piece.

At the heuristic level, this can be represented as:

```python
threat_delta = (
    winning_move_count(root_player)
    - winning_move_count(opponent)
)
score += 120 * threat_delta
```

An actual uncovered opponent line is penalized more strongly:

```python
score -= 60
```

The immediate threat term is intentionally smaller than completing a line,
but larger than ordinary two-in-a-row potential. It supplies a useful
signal to depth-limited search when no exact terminal node is reached.

### 3.4 Top-piece material

At a square, the top piece is the only piece that matters to winning and
must be used for material:

```python
small = 1
medium = 5
large = 12
```

Material is not simply one point per piece. A larger top piece can cover
every smaller piece and more flexibly block or complete lines, while a
small top piece is easily covered. Counting only top pieces prevents
covered pieces from being double-counted or treated as movable.

The values are deliberately not equal to full search values. Search can
discover that a material advantage may be lost when the piece structure
changes; the heuristic only uses material as a tie-breaker.

### 3.5 Stack control

Every piece in a stack remains visible and can become top again when pieces
above it move. The heuristic should therefore count the owner's pieces at
each size, not only at the top.

```python
for r in range(BOARD_SIZE):
    for c in range(BOARD_SIZE):
        stack = board[r, c]

        for size in (SMALL, MEDIUM, LARGE):
            owner = stack[size]
            if owner == root_player:
                score += (2, 4, 6)[size]
            elif owner == opponent:
                score -= (2, 4, 6)[size]
```

Stack control rewards a player for:

- retaining future top pieces;
- preserving cover options;
- maintaining pieces that can reappear after an opponent uncovers the stack;
- controlling the piece size that can legally occupy a square.

It is lower than top-piece material because covered pieces cannot act
immediately. It is especially useful for differentiating positions in which
both players have equal top material.

### 3.6 Mobility

Mobility is the difference in the number of legal moves:

```python
own_moves = len(get_valid_moves(board, reserves, root_player))
opp_moves = len(get_valid_moves(board, reserves, opponent))
score += 3 * (own_moves - opp_moves)
```

With board movement enabled, mobility captures the number of legal:

- reserve placements;
- captures/cover moves;
- board moves;
- defensive reactions.

Mobility is therefore useful in the middle game, but it is a secondary
signal. A player may have many low-quality moves while being one move away
from a forced loss.

The code must not call `get_valid_moves` for a terminal position in an
evaluation hot loop without a terminal check first. Doing so wastes search
time and may produce a misleading score for a no-move position.

### 3.7 Reserve advantage

Every remaining reserve piece is weighted by size:

```python
reserve_score = 0
for size in (SMALL, MEDIUM, LARGE):
    reserve_score += 4 * (
        reserves[root_player, size]
        - reserves[opponent, size]
    )
```

Because reserves begin symmetrically, a reserve difference is not usually
material that one player has permanently lost. It instead represents
which placements remain available and how much flexible coverage the
player can still perform.

Reserve size should become less dominant when almost no reserve pieces
remain, except for pieces that are uniquely useful in the current position.
For example, if board movement is enabled and most pieces are already on
the board, mobility and stack structure dominate.

### 3.8 Late-game adjustment

A phased term improves the heuristic in three stages:

```text
opening = reserve_total > 10
middle  = 5 <= reserve_total <= 10
late    = reserve_total < 5
```

Where `reserve_total` is the sum of the reserves of both players.

- **Opening:** favor development and flexible reserve choices.
- **Middle:** increase threatened-line and top-material weights.
- **Late:** increase stack mobility and top-piece control, and reduce raw
  reserve weight.

A conservative adjustment is:

```python
if reserve_total < 5:
    score += 2 * mobility_difference
    score += 2 * top_piece_size_difference
elif reserve_total > 10:
    score -= 2 * reserve_exhaustion_risk
```

The phase thresholds are tunable constants. They should not be independently
optimized until baseline controlled matches are available.

## 4. Terminal and special-rule handling

The implementation must handle Goblet Gobblers-specific rules explicitly:

1. `check_winner(board, last_mover)` checks the opponent's winning line
   before the mover's line.
2. A line through the obstacle is invalid and must not receive a line score.
3. A move that reveals the opponent's line can lose immediately.
4. Board moves remain a material and positional option after reserves empty.
5. At 100 plies, the position is a draw even if no board line exists.
6. With no legal move while board moves are enabled, the player to move
   loses.
7. With movement disabled, the rule variant passes or draws as specified by
   `check_endgame`.

The line heuristic must use `top_view(board)`, not raw board values. Raw
layers contain pieces that are covered and should not contribute to a
winning line.

## 5. Suggested implementation structure

```python
def evaluate(board, reserves, player, opponent, last_mover, ply):
    winner = check_winner(board, last_mover)
    if winner == player:
        return 100000
    if winner == opponent:
        return -100000
    if ply >= MAX_PLIES:
        return 0

    score = 0
    owners, sizes = top_view(board)

    score += line_potential(owners, player)
    score -= line_potential(owners, opponent)
    score += immediate_threat_delta(board, reserves, player)
    score += top_piece_material(owners, sizes, player)
    score += stack_control(board, player)
    score += 3 * (
        len(get_valid_moves(board, reserves, player))
        - len(get_valid_moves(board, reserves, opponent))
    )
    score += reserve_advantage(reserves, player)
    score += late_game_adjustment(board, reserves, ply)

    return score
```

This structure keeps the terminal test first, so exact outcomes take
precedence over heuristic estimates.

## 6. Why these components are appropriate

### 6.1 Line potential

Goblet Gobblers is won only through a top-piece line. Line potential directly
tracks the number of such lines that can be completed. It is more useful
than a general board-density score because dense placements away from a
winning line do not advance the objective.

### 6.2 Asymmetric threat weights

Opponent three-in-a-row positions are weighted more heavily because:

- the opponent may win on its next turn;
- a move that merely improves another line can lose immediately;
- blocking is often more urgent than creating a symmetrical threat;
- the uncovering rule can make a tactically attractive move fatal.

### 6.3 Material and stack awareness

Top-piece material is relevant because only top pieces count and move.
Counting pieces in all stack layers captures future mobility. This balances
two common mistaken interpretations:

- counting only top pieces ignores useful covered pieces;
- counting every piece as independent double-counts the same stack.

### 6.4 Mobility and reserve information

Goblet Gobblers has no voluntary pass. Mobility matters because a player
with more legal actions has more ways to make threats or respond to
opponent threats. Reserve counts provide an additional source of future
placements. Together, they distinguish apparently similar boards.

### 6.5 Phase dependence

The board is a stateful game: reserve values become less relevant as pieces
are spent, and board moves become more important. Phase-aware terms reflect
this transition rather than applying identical weights to every turn.

## 7. Advantages

1. **Fast:** all terms require at most a top-view pass, line iteration,
   reserve inspection, and legal-move enumeration.
2. **Interpretable:** every component has a clear connection to a rule or
   objective.
3. **Tactical:** asymmetric line weights and immediate-threat checks make
   common local wins and losses visible before they reach the search horizon.
4. **Game-specific:** it accounts for covered pieces, stack ownership,
   uncovering losses, obstacles, reserves, and top-piece mobility.
5. **Suitable for alpha-beta:** the bounded, additive structure is easy to
   maintain, and terminal values have a clear dominance over partial terms.
6. **Supports tuning:** each family of weights can be tested independently.
7. **Works in both seats:** it is symmetric and receives both current
   reserves; no assumption is made that player 1 or player 2 is always
   the maximizing player.

## 8. Limitations

1. **It is static:** it cannot evaluate a tactical chain beyond the search
   horizon.
2. **Line potential can overcount lines:** an open two-in-a-row can belong
   to several winning lines.
3. **Top-piece material is context-sensitive:** a medium piece covering the
   right opponent threat may be more valuable than a large piece elsewhere.
4. **Mobility can be deceptive:** a position may have many legal moves but
   no safe or useful ones.
5. **Stack control is symmetric:** it does not by itself determine whether
   a piece can be uncovered or which size can legally move.
6. **Weights are manual:** the selected coefficients are reasonable
   hypotheses, not proven globally optimal weights.
7. **Quiescence matters:** a one-ply threat may remain unresolved at an
   arbitrary leaf. Search must extend tactically unstable nodes.
8. **The formula has no opening book:** initial placements rely on search
   and may be inefficient for known opening configurations.

These limitations do not invalidate the heuristic. They indicate that
heuristic quality is joint work with search depth, move ordering, and
time management.

## 9. Safeguards for search integration

The final agent should implement the following safeguards:

1. Perform terminal checks before heuristic evaluation.
2. Apply the exact 100-ply cap.
3. Use `check_winner` after each complete move.
4. Use `top_view` for top-piece values and winning-line occupancy.
5. Cache repeated line/mobility calculations with a transposition table.
6. Add a quiescence extension for:
   - direct winning moves;
   - opponent winning replies;
   - moves that uncover an opponent threat;
   - moves that cover an opponent threat.
7. Order winning moves and threat-blocking moves before quiet moves.
8. Use iterative deepening and return the best completed iteration.
9. Stop within a safety margin below the 2-second step limit.
10. Never store mutable search state in NumPy views shared across branches;
    each branch must use `copy_state`.

## 10. Tuning and evidence plan

Calling this the “best” heuristic would require evidence across all
configurations and opponent types. The defensible goal is to demonstrate
that it is a strong, appropriately scoped heuristic and improve it against
measured baselines.

The report should include:

- win/draw/loss totals against random and greedy agents;
- separate results for both seats;
- equal seed and obstacle distribution in each comparison;
- average and maximum search depth completed;
- average, median, and 95th percentile move time;
- strike and forfeit counts;
- ablation studies removing each component;
- matched seeding of every compared agent pair;
- enough games that random variance is reported with confidence intervals.

Recommended controlled ablations:

| Variant | Components removed or altered |
|---|---|
| Material-only | remove line, mobility, reserve, and stack terms |
| Lines-only | remove material, mobility, reserve, and stack terms |
| No stack control | remove covered-piece term |
| No mobility | remove valid-move difference |
| No reserve term | remove reserve difference |
| Threat-sensitive | add immediate winning/losing threat term |
| Final heuristic | all components |

The comparison should change only one condition at a time. If a variant
cannot be distinguished under matched seeds, that is useful evidence;
it should not be presented as a heuristic failure unless the sample is
large enough.

### 10.1 Parameter tuning

Suggested tuning method:

1. Use a fixed random seed range.
2. Run paired games with each agent occupying each seat once.
3. Keep depth and time budget fixed.
4. Change one weight family at a time.
5. Measure tournament points and terminal reasons.
6. Retain changes only if they improve both seats or improve one seat
   without a material regression in the other.

Candidate weight families to tune only after baseline data are collected:

- threatened-line weights;
- opponent defense multiplier;
- top-piece material weights;
- stack weights;
- mobility multiplier;
- reserve multiplier;
- quiescence extension threshold;
- opening/middle/late thresholds.

This process will produce quantified evidence rather than unsupported claims
that a particular coefficient is optimal.

## 11. Why this heuristic is justified for this project

This heuristic is a strong justified choice because it combines the project's
four independent sources of positional value:

1. **the objective:** top-piece winning lines;
2. **piece identity:** size and top/covered status;
3. **action availability:** reserves and legal board moves; and
4. **rule timing:** terminal priority, uncovering, obstacles, and the 100-ply
   cap.

It is not merely a material heuristic. It also evaluates urgency and
structural future options. It is not an expensive learned model, so it fits
the Python 3.11, 2-second move, 500-MB, and import restrictions.

Within this project, “best” should therefore mean:

- strongest measured playing performance;
- acceptable time and memory use;
- legal-move safety;
- controlled and reproducible comparisons;
- a clear link between every term and Goblet Gobblers rules.

Until matched tournament or baseline experiments are run, the coefficients
and phase thresholds are a first engineering hypothesis. The final report
should present them as tuned parameters with measured results, not claim
global optimality.