"""Student agent: edit ONLY this file."""
from agents.agent import Agent
from store import register_agent
from helpers import (Move, get_valid_moves, execute_move, check_winner,
                     check_endgame, random_move, copy_state, top_view, LINES)
from constants import *
import numpy as np
import time

class SearchTimeout(Exception):
    """
    Raised when the minimax search runs out of its allocated time.
    Allows us to stop an incomplete search iteration
    without losing the best move from a previous iteration.
    """
    pass
@register_agent("student_agent")          # do not change this string
class StudentAgent(Agent):
    def __init__(self):
        """Set up your agent. This runs once per game, before the first move, and must finish
        within INIT_TIME_LIMIT seconds."""
        super().__init__()
        self.name = "StudentAgent"

        self.me = None; #player number representing the agent. Going to be assigned in step(...)
        self.calls = 0; #how many times step has been called. Will help calculate current ply
        self.deadline = 0; #deadline for current search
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
        The ply adjustment encourages faster wins and slower losses.
        """
        MATE_SCORE = 1_000_000 #we want actual wins and losses to be more important than ordinary heuristic evaluations, hence the big number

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
        start = time.perf_counter()
        # ALLOW_MOVES and WIN_LENGTH (from constants) are the rule flags of this game.
        # helpers.get_valid_moves / check_winner already respect them; your own
        # move generator and evaluation function must too.
        # TODO: replace with your search. Keep (time.perf_counter() - start) < STEP_TIME_LIMIT - margin.
        return random_move(board, reserves, player)

        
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

