# COMP424 FINAL PROJECT

Final report on Overleaf: 
 https://www.overleaf.com/project/6b0462030ed4ea52a12bbad3/share#6954c27a89ab2bad22c49265d8be54f5f478659bc89a8f5b


# Our approach

### We will use the following algorithmns
    Iterative Deepening Search (IDS)    (Areebah)
    Minimax alpha/beta pruning          (Aahaan)

### as well as
    Heuristic evaluation function       (Jessica)


The idea is that we don't just select the move that looks best immediately. 
We also look at how the opponent will play and we try to stop it.

The search will assume that both players make rational decisions. 
When evaluating a position, the agent tries to maximize its own score while assuming the opponent will choose moves that minimize that score.

The evaluation function can estimate how favorable a board position is for the agent:
It will look at: immediate wins, immediate opponent wins, potential winning lines, blocking opportunities,
piece sizes, reserve availability, uncovering consequences, and mobility (having more legal moves)

We can also store previously evaluated positions so that the agent does not repeatedly search equivalent states.


Minimax + alpha/beta implementation:
1. When it is your turn, minimax tries to maximize the evaluation.
2. When it is your opponent's turn, minimax tries to minimize the evaluation.
3. When the search reaches its depth limit, the evaluation function estimates how good the position is.
4. If a player wins, the position receives a very large positive or negative score.

Search depth represents the number of individual moves examined. Tentatively 5


IDS implementation (Areebah):
1. step() just calls _ids().
2. _ids() sets self.me and counts how many plies have been played so far.
3. Following lecture 3: "do depth-limited search, but with increasing depth". Limit = 0, 1, 2, 3, ...
   Our depth-limited search is Aahaan's _alphabeta.
4. It stops when the goal (a win for us) is found, or when time runs out.
5. Time limit (game_rules.txt): 2s per move, slower = strike (4th strike loses), over 10s = loss.
   So _ids stops at 2s - TIME_MARGIN (0.25s) = 1.75s and keeps the best move from the deepest limit that finished.
   A fixed depth doesn't work: depth 3 took up to 3.4s on the first moves and depth 4 took 61s.
6. If not even limit 1 finishes in time, it plays a random legal move so we never return no move.
Other changes:
- MATE_SCORE moved to the top of the file so _ids can use it to detect a win.

Tested with Jessica's _evaluate: beat greedy_agent 6-0 and random_agent 4-0, and beat v1 (depth 2) 2-0 with 4 draws.
Slowest move 1.75s, 0 timeouts/strikes.


