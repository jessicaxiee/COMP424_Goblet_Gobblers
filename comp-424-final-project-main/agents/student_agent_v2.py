"""Original student agent: edit ONLY this file."""
from agents.agent import Agent
from store import register_agent
from helpers import (Move, get_valid_moves, execute_move, check_winner,
                     check_endgame, random_move, copy_state, top_view, LINES)
from constants import *
import numpy as np
import time

MATE_SCORE = 1_000_000 #we want actual wins and losses to be more important than ordinary heuristic evaluations, hence the big number
                       #defined here (not inside _terminal_score) because _ids also needs it to check if the goal (a win) was found
TIME_MARGIN = 0.25 #seconds kept as a safety buffer: game_rules.txt gives 2s per move, slower = strike

class SearchTimeout(Exception):
    """
    Raised when the minimax search runs out of its allocated time.
    Allows us to stop an incomplete search iteration
    without losing the best move from a previous iteration.
    """
    pass
@register_agent("student_agent_v2")          # do not change this string
class StudentAgent(Agent):
    def __init__(self):
        """Set up your agent. This runs once per game, before the first move, and must finish
        within INIT_TIME_LIMIT seconds."""
        super().__init__()
        self.name = "StudentAgent"

        self.me = None; #player number representing the agent. Going to be assigned in step(...)
        self.calls = 0; #how many times step has been called. Will help calculate current turn
        self.deadline = 0; #deadline for current search. Set at the start of every move in _ids
        self.rng = np.random.default_rng(); #random generator for choosing a fallback move.

    def _check_time(self):
        """
        Check whether the search has exceeded its time budget.
        If the deadline has passed, stop the current search by raising SearchTimeout.
        """
        if time.perf_counter() >= self.deadline:
            raise SearchTimeout()

    def _terminal_score(self, winner, ply):
        """
        Assign a score to a terminal game position.
        Scores are always calculated from our agent's perspective: win +, loss -, draw 0.
        The turn adjustment encourages faster wins and slower losses.
        """
        #MATE_SCORE is now defined at the top of the file

        #the game ended in a draw
        if winner == 0:
            return 0

        #our agent won
        if winner == self.me:
            return MATE_SCORE - ply

        #our opponent won
        return -MATE_SCORE + ply

    def step(self, board, reserves, player, opponent):
        """Return the Move you want to play.

        Takes: board, reserves - your own copies of the current position.
               player, opponent - your player number (1 or 2) and the other one.
        Agent.step in agents/agent.py explains each argument and the time limit.
        """
        # ALLOW_MOVES and WIN_LENGTH (from constants) are the rule flags of this game.
        # helpers.get_valid_moves / check_winner already respect them; your own
        # move generator and evaluation function must too.

        return self._ids(board, reserves, player) #search with iterative deepening

    # Heuristic evaluation function
    def _evaluate(self, board, reserves, player):
        """
        Evaluate the current position and return a score.
        Scores are always calculated from our agent's perspective: win +, loss -, draw 0.
        """
        owners, sizes = top_view(board)
        opponent = 3 - self.me
        score = 0

        line_weights = (0, 1, 8, 60)

        for line in LINES[4]:
            line_owners = [int(owners[r, c]) for r, c in line]

            # The obstacle makes this line impossible to complete.
            if OBSTACLE in line_owners:
                continue

            my_count = line_owners.count(self.me)
            opponent_count = line_owners.count(opponent)

            # A contested line is not open for either player.
            if my_count and opponent_count:
                continue

            if my_count:
                score += line_weights[my_count]
            elif opponent_count:
                score -= line_weights[opponent_count]

        # Count only visible top pieces; sizes are SMALL=0, MEDIUM=1, LARGE=2.
        score += sum(2 * int(size) + 1 for size in sizes[owners == self.me])
        score -= sum(2 * int(size) + 1 for size in sizes[owners == opponent])

        # Keep reserve value small so it cannot outweigh a strong line threat.
        score += 0.25 * sum(
            (2 * size + 1) * int(reserves[self.me, size] - reserves[opponent, size])
            for size in range(NUM_SIZES)
        )

        return score

    def _alphabeta(self, board, reserves, player_to_move, depth, alpha, beta, ply):
        """
        Minimax search with alpha-beta pruning.
        Parameters:
            board: Current board configuration.
            reserves: Remaining pieces belonging to both players.
            player_to_move: The player whose turn it is (1 or 2).
            depth: Number of additional plies to search.
            alpha: Best score MAX can guarantee so far.
            beta: Best score MIN can guarantee so far.
            ply: Number of game plies played so far.

        Returns : (best_score, best_move)
            best_score: The minimax score of this position.
            best_move: The best move found from this position. At a terminal position or depth limit, this is None.
        """

        self._check_time() #check the time limit

        """
        This helper handles normal winning lines, the special uncovering rule, 100-ply game limit, and positions 
        where a player has no legal moves
        
        Checks whether the game has already ended.
        """
        is_over, winner, reason = check_endgame(board, reserves, player_to_move, ply)

        if is_over: #if the game has ended, return its terminal score
            return self._terminal_score(winner, ply), None

        # Check whether we have reached search depth
        # We cannot search further, so estimate the position
        if depth == 0:
            return self._evaluate(board, reserves, player_to_move), None

        moves = get_valid_moves(board, reserves, player_to_move) #generate every legal move

        if not moves: #defensive check
            winner = 3 - player_to_move
            return self._terminal_score(winner, ply), None

        maximizing = (player_to_move == self.me) #determine whether this is a max or min node (max belongs to our agent, min to the opponent)

        #initialize the best score
        if maximizing:
            best_score = float("-inf")
        else:
            best_score = float("inf")

        best_move = None
        next_player = 3 - player_to_move  #the other player's number

        for move in moves: #loop to explore every legal move
            self._check_time()  #check time before exploring another branch
            new_board, new_reserves = copy_state(board, reserves) #create copies so we don't modify the current position or another search branch
            execute_move(new_board, new_reserves, player_to_move, move) #execute the hypothetical move on the copies
            child_score, _ = self._alphabeta(new_board, new_reserves, next_player, depth - 1, alpha, beta, ply + 1) #recursively search the resulting position

            #if max node --> chose the highest score
            if maximizing:
                if child_score > best_score:
                    best_score = child_score
                    best_move = move
                #update alpha
                alpha = max(alpha, best_score)

            #if min node --> choose the lowest score
            else:
                if child_score < best_score:
                    best_score = child_score
                    best_move = move
                # Update beta
                beta = min(beta, best_score)

            #if beta <= alpha, this branch cannot influence the final minimax decision
            #therefore, stop exploring the remaining moves
            if beta <= alpha:
                break
            
        return best_score, best_move

    def _ids(self, board, reserves, player):
        """
        IDS with time limit
        Algorithm: do depth-limited search, but with increasing depth
        Limit = 0, 1, 2, 3, ... until the goal is found or time runs out
        Returns: the best move from the deepest limit that finished.
        """
        self.me = player #which player we are (1 or 2)
        self.deadline = time.perf_counter() + STEP_TIME_LIMIT - TIME_MARGIN #the search must stop before this time

        #ply = how many plies both players have played so far in this game (1 ply = 1 move)
        #player 1 plays on plies 0, 2, 4, ... and player 2 on plies 1, 3, 5, ...
        #self.calls = how many moves we've made so far
        ply = 2 * self.calls + (player - 1)
        self.calls += 1

        #fallback in case not even limit 1 finishes in time (a missing move would be a strike)
        best_move = random_move(board, reserves, player, self.rng)

        #increase the limit by 1 each time
        #the game ends after MAX_PLIES plies, so there is nothing to search past that
        for limit in range(0, MAX_PLIES - ply + 1):
            try:
                #depth-limited search with this limit
                score, move = self._alphabeta(board, reserves, player, limit, float("-inf"), float("inf"), ply)
            except SearchTimeout:
                break #out of time: this limit did not finish, so keep the move from the last limit that did

            if move is not None: #limit 0 only looks at the current board so it gives no move
                best_move = move

            if score >= MATE_SCORE - MAX_PLIES: #goal found (only a win gets a score this high), so stop
                break

        return best_move