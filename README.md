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
3. Following lecture 3: "do depth-limited search, but with increasing depth". Limit = 0, 1, 2 (MAX_DEPTH = 2).
   Our depth-limited search is Aahaan's _alphabeta.
4. It stops when the goal (a win for us) is found.
5. Why MAX_DEPTH = 2: measured on our machine, depth 2 always takes under 0.1s, but depth 3 took up to 3.4s
   on the first moves (over the 2s limit = strike) and depth 4 took 61s (over the 10s limit = loss).
Other changes:
- MATE_SCORE moved to the top of the file so _ids can use it to detect a win.

Waiting on: _evaluate(board, reserves, player_to_move) from the heuristic (Jessica).
The agent can't run until it exists.


