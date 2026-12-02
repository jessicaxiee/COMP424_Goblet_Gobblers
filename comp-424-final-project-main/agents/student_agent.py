"""Student agent V2: edit ONLY this file."""
import time
from agents.agent import Agent
from helpers import Move, LINES
from store import register_agent
import constants

#terminal scores must dwarf every ordinary heuristic score. This makes the
# search prefer a forced win over any merely attractive-looking position.
MATE_SCORE = 1_000_000
INF = 2_000_000

#keep a substantial margin below the 2-second per-move limit
TIME_BUDGET = 1.35

#check the clock periodically inside recursive search and expensive loops.
#a smaller interval improves deadline responsiveness at a tiny CPU cost.
TIME_CHECK_INTERVAL = 8

#bound memory spent on cached positions.  Each key contains six bitboards,
# three reserve counts per side, player-to-move, ply, and quiescence depth.
TT_LIMIT = 20000

FULL = 0xFFFF

EXACT = 0
LOWER = 1
UPPER = 2

#Relative value of a visible small, medium, or large piece.  A large piece
# is harder to cover, so it receives a greater value; it is not invulnerable,
# because its owner may still move it and uncover a line beneath it.
PIECE_VALUES = (1.2, 2.7, 5.2)

#Reserve pieces are useful because they create new board presence without
# removing an existing top piece.  Large reserve pieces are especially
# flexible because they can cover any smaller piece.
RESERVE_VALUES = (0.7, 1.7, 3.2)

#Values for an uncontested line containing 0, 1, 2, 3, or 4 visible pieces.
#Three-piece lines are valuable, but the search separately checks whether
# the missing square can actually be reached by a legal winning action.
LINE_WEIGHTS = (0, 4, 22, 150, 0)

#Central squares participate in more useful line combinations.  This is a
# small positional bonus only: corners are not automatically bad squares.
CELL_POSITION = (
    0.0, 0.5, 0.5, 0.0,
    0.5, 1.0, 1.0, 0.5,
    0.5, 1.0, 1.0, 0.5,
    0.0, 0.5, 0.5, 0.0,
)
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

        self.calls = 0
        self.deadline = 0
        self.nodes = 0
        self.lines = []
        self.obs = 0
        self.degree = [0] * 16
        self.tt = {}
        self.killers = {}
        self.history = {}

    def _check_time(self):
        """Abort the current iteration if its safe time allowance is exhausted.

        SearchTimeout is deliberately caught only by step().  Iterative
        deepening means step() still has a legal move from the last fully
        completed depth when a deeper iteration is interrupted.
        """
        if time.perf_counter() >= self.deadline:
            raise SearchTimeout()

    def _terminal_score(self, winner, ply):
        """
        Assign a score to a terminal game position.
        Scores are always calculated from our agent's perspective: win +, loss -, draw 0.
        The turn adjustment encourages faster wins and slower losses.
        """
        #the game ended in a draw
        if winner == 0:
            return 0

        #our agent won
        if winner == self.me:
            return MATE_SCORE - ply

        #our opponent won
        return -MATE_SCORE + ply

    def _from_arrays(self, board, reserves):
        bb = [0] * 6
        obs = 0
        for r in range(4):
            for c in range(4):
                bit = 1 << (r * 4 + c)
                for s in range(3):
                    value = int(board[r, c, s])

                    if value == 1:
                        bb[s] |= bit
                    elif value == 2:
                        bb[3 + s] |= bit
                    elif value == 3:
                        obs |= bit
        res = (
            [int(reserves[1, s]) for s in range(3)]
            + [int(reserves[2, s]) for s in range(3)]
        )

        return bb, res, obs

    #visible top pieces
    def _tops(self, bb):
        """Return bitmasks for the pieces currently visible on the board.

        A square may contain multiple stacked pieces.  The largest piece on
        that square is visible, irrespective of its owner.  These masks are
        therefore the only pieces that count toward a winning line.
        """
        s1, m1, l1, s2, m2, l2 = bb
        any_l = l1 | l2
        any_ml = m1 | m2 | any_l
        top1 = l1 | (m1 & ~any_l) | (s1 & ~any_ml)
        top2 = l2 | (m2 & ~any_l) | (s2 & ~any_ml)

        return top1, top2

    #winner detection
    def _winner_after(self, bb, mover):
        """Return the winner immediately after `mover` has made a move.

        The game has a special uncovering rule: if the move exposes an
        opponent's completed line, the opponent wins even if the mover also
        completes a line. Therefore, the opponent's visible lines must be
        checked first.
        """
        top1, top2 = self._tops(bb)
        if mover == 1:
            mine, theirs = top1, top2
        else:
            mine, theirs = top2, top1

        #Opponent's line is checked first
        for line in self.lines:
            if (theirs & line) == line:
                return 3 - mover

        for line in self.lines:
            if (mine & line) == line:
                return mover

        return 0

    def _dest_masks(self, bb):
        """Return legal destination masks for small, medium, and large pieces.

        Bit i corresponds to board square (i // 4, i % 4).  Small pieces may
        only go on empty squares; medium pieces may cover small pieces; large
        pieces may cover small or medium pieces.  Obstacles are excluded from
        every mask.
        """
        s1, m1, l1, s2, m2, l2 = bb
        any_l = l1 | l2
        any_ml = m1 | m2 | any_l
        free = FULL & ~self.obs

        #small can only occupy empty squares, medium can cover small pieces, large can cover small or medium pieces.

        return (free & ~(s1 | s2 | any_ml), free & ~any_ml, free & ~any_l,)

    def _gen_moves(self, bb, res, player):
        """Generate every legal placement and (if enabled) top-piece move.

        A move is stored as (source, destination, size). source == -1 means
        the piece comes from reserve; otherwise source and destination are
        integer square indices from 0 through 15.
        """
        s1, m1, l1, s2, m2, l2 = bb
        dest = self._dest_masks(bb)
        k = 0 if player == 1 else 3
        moves = []

        #reserve placements
        for size in range(3):
            if res[k + size] <= 0:
                continue

            d = dest[size]

            while d:
                bit = d & -d
                d ^= bit
                dst = bit.bit_length() - 1
                moves.append((-1, dst, size))

        #moving existing visible pieces
        if constants.ALLOW_MOVES:

            any_l = l1 | l2
            any_ml = m1 | m2 | any_l

            own_top = (bb[k] & ~any_ml, bb[k + 1] & ~any_l, bb[k + 2],)

            for size in range(3):
                src_mask = own_top[size]
                while src_mask:
                    bit = src_mask & -src_mask
                    src_mask ^= bit
                    src = bit.bit_length() - 1
                    d = dest[size] & ~bit

                    while d:
                        dst_bit = d & -d
                        d ^= dst_bit
                        dst = dst_bit.bit_length() - 1
                        moves.append((src, dst, size))

        return moves

    #make/unmake move
    def _apply(self, bb, res, player, move):
        """Apply a generated move in-place.

        The bitboard and reserve arrays are intentionally mutated to avoid
        allocating NumPy board copies for every node in the search tree.
        """
        src, dst, size = move
        k = (0 if player == 1 else 3) + size

        if src < 0:
            res[k] -= 1
        else:
            bb[k] &= ~(1 << src)

        bb[k] |= 1 << dst

    def _undo(self, bb, res, player, move):
        """Undo exactly the change made by _apply()."""
        src, dst, size = move
        k = (0 if player == 1 else 3) + size
        bb[k] &= ~(1 << dst)

        if src < 0:
            res[k] += 1
        else:
            bb[k] |= 1 << src

    def _to_move(self, move):
        src, dst, size = move

        return Move(None if src < 0 else divmod(src, 4), divmod(dst, 4), size,)


    #exact immediate win detection
    def _winning_move(self, bb, res, player):

        top1, top2 = self._tops(bb)
        mine = top1 if player == 1 else top2
        dest = self._dest_masks(bb)
        k = 0 if player == 1 else 3

        for line_index, line in enumerate(self.lines):
            #There are only a small number of winning lines, but this check also protects unusual positions
            #  with many candidate move tests
            if (line_index % 4) == 0:
                self._check_time()

            gap = line & ~mine

            #Exactly one missing square is required
            if gap == 0 or (gap & (gap - 1)):
                continue

            dst = gap.bit_length() - 1

            #First consider reserve placements
            for size in range(3):
                if res[k + size] > 0 and (gap & dest[size]):
                    return (-1, dst, size)

            #then consider moving an existing piece
            if constants.ALLOW_MOVES:
                s1, m1, l1, s2, m2, l2 = bb
                any_l = l1 | l2
                any_ml = m1 | m2 | any_l

                own_top = (bb[k] & ~any_ml, bb[k + 1] & ~any_l, bb[k + 2],)

                for size in range(3):
                    if not (gap & dest[size]):
                        continue

                    src_mask = own_top[size]

                    while src_mask:
                        self._check_time()

                        bit = src_mask & -src_mask
                        src_mask ^= bit
                        src = bit.bit_length() - 1
                        move = (src, dst, size)
                        self._apply(bb, res, player, move)
                        winner = self._winner_after(bb, player)
                        self._undo(bb, res, player, move)

                        if winner == player:
                            return move

        return None

    def _playable_three_gaps(self, bb, res, player):
            """Return distinct gaps that are actually safe winning moves for the player.
    
            A visible three-in-a-row is not automatically a real threat. 
            The missing square may be unreachable, and a move that reaches it may uncover an opponent's completed line. 
            Under this game's special uncovering rule, that would lose immediately—even if we also make four in a row.
    
            This function, therefore, tests candidate actions by applying them to
            the bitboards and calling _winner_after(). It is used by the static
            evaluation, not as a substitute for _winning_move(), which remains
            the fast exact immediate-win detector used by the search.
    
            It returns a set of square indices (0..15), deduplicated so several
            winning lines sharing one gap are not incorrectly treated as
            separate fork threats.
            """
            top1, top2 = self._tops(bb)
            mine = top1 if player == 1 else top2
            theirs = top2 if player == 1 else top1
            reserve_start = 0 if player == 1 else 3
            piece_start = reserve_start
    
            #destination masks already enforce obstacles and piece-size rules
            dest_masks = self._dest_masks(bb)
    
            #Only currently visible own pieces may move. A piece buried under
            # a larger top piece is not a legal source
            s1, m1, l1, s2, m2, l2 = bb
            any_large = l1 | l2
            any_medium_or_large = m1 | m2 | any_large
            own_top = (bb[piece_start] & ~any_medium_or_large, bb[piece_start + 1] & ~any_large, bb[piece_start + 2],)
            playable_gaps = set()
            checked_lines = 0
    
            for line in self.lines:
                checked_lines += 1
                if checked_lines % 4 == 0:
                    self._check_time()
    
                #Only an uncontested line with exactly three visible own tops can be completed into a four-piece winning line.
                if (mine & line).bit_count() != 3 or (theirs & line):
                    continue
    
                gap_mask = line & ~mine
                if gap_mask.bit_count() != 1:
                    continue
                gap_index = gap_mask.bit_length() - 1
    
                #first test reserve placements. Applying the move also verifies
                # the exact post-move winner priority, including uncovering.
                safe_winning_move = False
                for size in range(3):
                    if res[reserve_start + size] <= 0:
                        continue
                    if not (dest_masks[size] & gap_mask):
                        continue
    
                    move = (-1, gap_index, size)
                    self._apply(bb, res, player, move)
                    winner = self._winner_after(bb, player)
                    self._undo(bb, res, player, move)
    
                    if winner == player:
                        safe_winning_move = True
                        break
    
                # If no reserve piece wins safely, test legal moves of our
                # visible top pieces from outside the line. Moving one of the
                # three pieces in the line would destroy the threat itself.
                if not safe_winning_move and constants.ALLOW_MOVES:
                    for size in range(3):
                        if not (dest_masks[size] & gap_mask):
                            continue
    
                        sources = own_top[size] & ~line
                        while sources:
                            self._check_time()
                            source_bit = sources & -sources
                            sources ^= source_bit
                            source = source_bit.bit_length() - 1
    
                            move = (source, gap_index, size)
                            self._apply(bb, res, player, move)
                            winner = self._winner_after(bb, player)
                            self._undo(bb, res, player, move)
    
                            if winner == player:
                                safe_winning_move = True
                                break
                        if safe_winning_move:
                            break
    
                if safe_winning_move:
                    playable_gaps.add(gap_index)
    
            return playable_gaps

    #heuristic evaluation
    def _evaluate(self, bb, res, player):
        """Estimate the position from the perspective of `player`.

        Positive values are good for the side to move; negative values are
        good for its opponent.  This is a deliberately lightweight heuristic:
        exact wins, losses, and immediate tactical threats are handled by the
        search rather than approximated here.
        """
        top1, top2 = self._tops(bb)

        if player == 1:
            mine, theirs = top1, top2
            my_reserve, opp_reserve = 0, 3
        else:
            mine, theirs = top2, top1
            my_reserve, opp_reserve = 3, 0

        score = 0.0

        #First identify which three-in-a-row threats can actually be completed by a legal move.
        #This is more accurate than simply counting empty squares.
        my_gaps = self._playable_three_gaps(bb, res, player)
        opp_gaps = self._playable_three_gaps(bb, res, 3 - player)

        for line in self.lines:
            a = mine & line
            b = theirs & line

            # A line containing both players' visible pieces cannot become a winning line without changing its contents
            if a and b:
                continue
            if a:
                count = a.bit_count()
                if count == 3:
                    gap = line & ~a
                    if gap.bit_count() == 1:
                        gap_index = gap.bit_length() - 1
                        if gap_index in my_gaps:
                            #A real, legally reachable winning threat
                            score += LINE_WEIGHTS[count] + 45
                        else:
                            #still a useful line to develop, but do not value it as highly as an immediately
                            # reachable three-in-a-row threat.
                            score += 70
                else:
                    score += LINE_WEIGHTS[count]
            elif b:
                count = b.bit_count()
                if count == 3:
                    gap = line & ~b
                    if gap.bit_count() == 1:
                        gap_index = gap.bit_length() - 1
                        if gap_index in opp_gaps:
                            #The opponent has a genuine winning threat.
                            #Penalize this more heavily so the agent prioritizes defending it
                            score -= LINE_WEIGHTS[count] + 55
                        else:
                            #The opponent has a three-piece line, but cannot currently complete it legally
                            score -= 70
                else:
                    score -= LINE_WEIGHTS[count]

        #A fork occurs when one player has multiple different reachable winning gaps.
        # If the opponent can only occupy one square per turn, two
        # independent winning gaps can create a very difficult position.
        # The gaps are stored in sets, so a square shared by multiple
        # lines is counted only once. This avoids exaggerating a threat
        # simply because several lines point toward the same square.

        if len(my_gaps) >= 2:
            score += 130
        elif len(my_gaps) == 1:
            score += 25
        if len(opp_gaps) >= 2:
            score -= 160
        elif len(opp_gaps) == 1:
            score -= 35

        #Visible-piece value and positional value. Large visible pieces are harder for the opponent to cover.  
        # The centre/line-degree terms reward squares that participate in several
        # winning lines, while keeping the positional bonus smaller than meaningful line-building or piece-security terms.
        s1, m1, l1, s2, m2, l2 = bb
        any_l = l1 | l2
        any_ml = m1 | m2 | any_l
        p1_top = (s1 & ~any_ml, m1 & ~any_l, l1,)
        p2_top = (s2 & ~any_ml, m2 & ~any_l, l2,)

        for size in range(3):
            masks = ((p1_top[size], 1), (p2_top[size], -1),)

            for mask, sign in masks:
                if player == 2:
                    sign *= -1

                while mask:
                    bit = mask & -mask
                    mask ^= bit
                    idx = bit.bit_length() - 1

                    #Security value plus modest positional bonus
                    value = (PIECE_VALUES[size] + 0.6 * CELL_POSITION[idx] + 0.25 * self.degree[idx])
                    score += sign * value

        #Reserve value: a reserve piece can be deployed without uncovering an existing
        # square, so retaining useful sizes has strategic flexibility.
        for size in range(3):
            score += 0.5 * RESERVE_VALUES[size] * (res[my_reserve + size] - res[opp_reserve + size])

        #Hidden-piece structure: stacked pieces matter even when they are not currently visible:
        # removing a top piece can expose the piece beneath it and change which player owns a visible line. 
        #  These small bonuses are only tie-breakers; _winner_after() handles the actual rule exactly.
        all_mine = (
            (s1 | m1 | l1)
            if player == 1
            else (s2 | m2 | l2)
        )

        all_theirs = (
            (s2 | m2 | l2)
            if player == 1
            else (s1 | m1 | l1)
        )

        # Own hidden pieces underneath opponent tops can be
        # strategically useful: lifting the opponent piece may expose our winning line.
        score += 0.6 * (all_mine & theirs).bit_count()

        # Conversely, our top pieces may be covering opponent pieces that we must be careful not to uncover.
        score -= 0.6 * (all_theirs & mine).bit_count()

        return score

    #tactical move ordering
    def _order_moves(self, bb, res, player, moves, ply, tt_move=None):
        top1, top2 = self._tops(bb)

        if player == 1:
            mine, theirs = top1, top2
        else:
            mine, theirs = top2, top1

        opponent_gaps = set()
        own_threat_sources = 0

        for line in self.lines:
            a = mine & line
            b = theirs & line

            if not b and a.bit_count() == 3:
                gap = line & ~a

                if gap.bit_count() == 1:
                    own_threat_sources |= a

            if not a and b.bit_count() == 3:
                gap = line & ~b

                if gap.bit_count() == 1:
                    opponent_gaps.add(gap.bit_length() - 1)

        killers = self.killers.get(ply, [])
        scored = []

        for move_index, move in enumerate(moves):
            if (move_index % 4) == 0:
                self._check_time()

            src, dst, size = move
            bit = 1 << dst
            score = 0.0

            #always prioritize a transposition-table move
            if move == tt_move:
                score += 1_000_000

            #killer moves caused cutoffs in earlier branches
            if move in killers:
                score += 50_000 - killers.index(move) * 1000

            score += self.history.get((player, move), 0)

            #prefer useful destination squares
            score += 4 * (CELL_POSITION[dst] + 0.25 * self.degree[dst])

            #larger pieces provide more security
            score += PIECE_VALUES[size]

            #block the opponent's immediate winning gap
            if dst in opponent_gaps:
                score += 80

            #covering an opponent's visible piece can be useful
            if theirs & bit:
                score += 12

            #moving a piece out of an existing three-piece line can destroy our own threat
            if src >= 0 and (own_threat_sources & (1 << src)):
                score -= 30

            #check whether the move immediately wins or loses
            self._apply(bb, res, player, move)
            winner = self._winner_after(bb, player)
            self._undo(bb, res, player, move)

            if winner == player:
                score += 2_000_000
            elif winner != 0:
                score -= 2_000_000

            scored.append((score, move))

        scored.sort(key=lambda item: item[0], reverse=True)

        return [move for _, move in scored]

    #negamax + alphabeta + transposition table
    def _search(self, bb, res, player, depth, alpha, beta, ply, qdepth=0):
        """Negamax alpha-beta search.

        Negamax lets each recursive call evaluate from the perspective of the
        player whose turn it is.  After making a move, the child score is
        negated.  Alpha-beta bounds prune branches that cannot improve the
        current choice.
        """
        self.nodes += 1
        if (self.nodes % TIME_CHECK_INTERVAL) == 0:
            self._check_time()

        if ply >= constants.MAX_PLIES:
            return 0

        #Tactical horizon handling: a static evaluation is unreliable if the side to move can win
        # immediately. First detect that exact tactical result.
        # We also look for an immediate winning move for the other side.  If
        # one exists, the current player must be allowed one more search ply
        # to find a block, counter-win, or other legal response.  The qdepth
        # limit prevents an endless sequence of extensions in tactical loops.
        if depth <= 0:
            winning = self._winning_move(bb, res, player) #check whether the current player can win now
            if winning is not None:
                #an immediate win is better than any heuristic score
                return MATE_SCORE - (ply + 1)
            
            opponent_winning = self._winning_move(bb, res, 3 - player) #check whether the opponent has an immediate win

            if opponent_winning is not None and qdepth < 2:
                # The current player needs another search ply to find a block, counter-win, or other legal response.
                depth = 1
                qdepth += 1

            else:
                """A position with very few legal moves is often more
                 constrained than an ordinary middle-game position.
                
                 A shallow static evaluation can miss a forced sequence in these positions. 
                 We therefore allow a limited extension when the current player's legal move count is small.
                
                 This is deliberately restricted:
                   1) at most three extra extension levels, and
                   2) only when there are ten or fewer legal moves.
                
                 The limits prevent this extension from turning into an uncontrolled search explosion.
                """
                if qdepth < 3:
                    horizon_moves = self._gen_moves(bb, res, player)
                    if len(horizon_moves) == 0:
                        #no legal move means the player to move loses
                        return -MATE_SCORE + ply

                    if len(horizon_moves) <= 10:
                        #search one more ply before evaluating
                        depth = 1
                        qdepth += 1
                    else:
                        #this is still a high-branching position.
                        #avoid spending the remaining time expanding it.
                        return self._evaluate(bb, res, player)
                else:
                    #extension limit reached
                    return self._evaluate(bb, res, player)

        #Include ply and qdepth because terminal scores depend
        # on distance from the root and tactical extensions.
        key = (tuple(bb), tuple(res), player, ply, qdepth,)
        alpha_original = alpha
        beta_original = beta
        entry = self.tt.get(key)
        tt_move = None

        if entry is not None:
            stored_depth, value, flag, best_move = entry
            tt_move = best_move

            if stored_depth >= depth:
                if flag == EXACT:
                    return value
                elif flag == LOWER:
                    alpha = max(alpha, value)
                elif flag == UPPER:
                    beta = min(beta, value)
                if alpha >= beta:
                    return value

        moves = self._gen_moves(bb, res, player)

        if not moves:
            return -MATE_SCORE + ply

        moves = self._order_moves(bb, res, player, moves, ply, tt_move)

        best_value = -INF
        best_move = None

        for i, move in enumerate(moves):
            if (i % 4) == 0:
                self._check_time()

            self._apply(bb, res, player, move)
            winner = self._winner_after(bb, player)

            if winner == player:
                value = MATE_SCORE - (ply + 1)
            elif winner != 0:
                value = -MATE_SCORE + (ply + 1)
            elif ply + 1 >= constants.MAX_PLIES:
                value = 0
            else:
                value = -self._search(bb, res, 3 - player, depth - 1, -beta, -alpha, ply + 1, qdepth,)

            self._undo(bb, res, player, move)

            if value > best_value:
                best_value = value
                best_move = move

            alpha = max(alpha, best_value)

            if alpha >= beta:

                #update killer moves
                killers = self.killers.setdefault(ply, [])

                if move not in killers:
                    killers.insert(0, move)
                    del killers[2:]

                #update history heuristic
                history_key = (player, move)

                self.history[history_key] = min(1_000_000, self.history.get(history_key, 0) + depth * depth)

                break

        #store the result in the transposition table
        if best_value <= alpha_original:
            flag = UPPER
        elif best_value >= beta_original:
            flag = LOWER
        else:
            flag = EXACT

        if len(self.tt) < TT_LIMIT or key in self.tt:
            self.tt[key] = (depth, best_value, flag, best_move,)

        return best_value

    def _root_search(self, bb, res, player, depth, ply):
        """Search one complete iterative-deepening depth from the root.

        This method returns only after every relevant root move has been
        considered or a terminal alpha-beta result is established.  step()
        updates its saved move only after this method completes.
        """
        key = (tuple(bb), tuple(res), player, ply, 0,)
        entry = self.tt.get(key)
        tt_move = entry[3] if entry else None
        moves = self._gen_moves(bb, res, player)
        moves = self._order_moves(bb, res, player, moves, ply, tt_move)
        best_value = -INF
        best_move = moves[0]
        alpha = -INF
        beta = INF

        for move_index, move in enumerate(moves):
            #check on every root move: root move ordering and evaluation can
            # otherwise consume most of the allowance before recursion starts.
            self._check_time()
            self._apply(bb, res, player, move)
            winner = self._winner_after(bb, player)

            if winner == player:
                value = MATE_SCORE - (ply + 1)
            elif winner != 0:
                value = -MATE_SCORE + (ply + 1)
            elif ply + 1 >= constants.MAX_PLIES:
                value = 0
            else:
                value = -self._search(bb, res, 3 - player, depth - 1, -beta, -alpha, ply + 1,)

            self._undo(bb, res, player, move)

            if value > best_value:
                best_value = value
                best_move = move

            alpha = max(alpha, best_value)

        return best_value, best_move
    
    #main step
    def step(self, board, reserves, player, opponent):
        """Choose one legal move within the per-move time allowance.

        The NumPy state supplied by the framework is converted to compact
        bitboards once.  Iterative deepening then searches depth 1, 2, 3, ...
        and preserves the best move from the last fully completed iteration.
        """
        start = time.perf_counter()
        self.deadline = start + TIME_BUDGET

        #Each player has its own agent instance
        #This reconstructs the global ply count
        ply = 2 * self.calls + (player - 1)
        self.calls += 1
        bb, res, self.obs = self._from_arrays(board, reserves)
        self.lines = []

        for line in LINES[constants.WIN_LENGTH]:
            mask = sum(
                1 << (r * 4 + c)
                for r, c in line
            )

            if not (mask & self.obs):
                self.lines.append(mask)

        #Number of winning lines containing each square
        self.degree = [0] * 16

        for line in self.lines:
            for idx in range(16):
                if line & (1 << idx):
                    self.degree[idx] += 1

        self.tt = {}
        self.killers = {}
        self.history = {}
        self.nodes = 0

        moves = self._gen_moves(bb, res, player)

        if not moves:
            #The framework should normally end the game before requesting a move in this situation.
            return None

        # Always retain a legal fallback before starting any operation that can time out
        # If the timer expires unusually early, the framework
        # still receives a move generated by our legal move generator.
        best_move = moves[0]

        try:
            #immediate wins take priority over all heuristic considerations
            winning = self._winning_move(bb, res, player)

            if winning is not None:
                return self._to_move(winning)

            #Improve the fallback through move ordering
            ordered = self._order_moves(bb, res, player, moves, ply)
            best_move = ordered[0]

            #IDS: a completed shallow search is always available as a fallback.
            # If a deeper iteration runs out of time, SearchTimeout unwinds
            # to the handler below and the previous completed result survives.
            #These heuristic weights are starting values and should be tuned
            # against both seats and multiple seed batches; they are not a
            # mathematical guarantee of beating every possible opponent.
            for depth in range(1, constants.MAX_PLIES - ply + 1):
                self._check_time()
                value, candidate = self._root_search(bb, res, player, depth, ply)

                if candidate is not None:
                    best_move = candidate

                #a forced win has been found
                if value >= MATE_SCORE - constants.MAX_PLIES:
                    break

        except SearchTimeout:
            pass #Keep the best move from the last completed depth

        return self._to_move(best_move)
