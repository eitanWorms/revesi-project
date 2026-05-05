from subprocess import check_output
import copy
import numpy as np
import random
import json
import neural_network
import torch
import ai_try_things


class Game:
    #constructor
    def __init__(self):
        self.reset_table()
        self.y = 0.95
        with open(r"C:\Users\eitan\PycharmProjects\PythonProject5\boards_for_revesi_hueristic_efficint.json","r")as f:
            self.games_dct = json.load(f)
        self.games_dct = {int(k): v for k, v in self.games_dct.items()}
        self.epsilon = 1
        self.POSITION_WEIGHTS = np.array([
            [100, -20, 10, 5, 5, 10, -20, 100],
            [-20, -50, -2, -2, -2, -2, -50, -20],
            [10, -2, 0, 0, 0, 0, -2, 10],
            [5, -2, 0, 0, 0, 0, -2, 5],
            [5, -2, 0, 0, 0, 0, -2, 5],
            [10, -2, 0, 0, 0, 0, -2, 10],
            [-20, -50, -2, -2, -2, -2, -50, -20],
            [100, -20, 10, 5, 5, 10, -20, 100]
        ])
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = ai_try_things.load_network(
            r'C:\Users\eitan\PycharmProjects\final_reversi_project\reversi_model_work.pth',
            self.device
        )

    def reset_table(self):
        self.dont_know =0
        self.boards_count = 0
        self.table = np.zeros((8, 8))
        self.table = self.table.astype(int)
        self.agent_pieces = 2
        self.rival_pieces = 2
        self.table[3, 3] = 1
        self.table[4, 4] = 1
        self.table[3, 4] = 2
        self.table[4, 3] = 2
        self.empty_indexes = [tuple(pos) for pos in np.argwhere(self.table == 0)]
        self.game_state = "ongoing"
        self.games_list = []

    def play(self, play_mode,opponent_mode):
        self.reset_table()
        self.enter_to_list()
        while self.game_state == "ongoing":
            self.boards_count += 1

            # agent move
            if play_mode == 0:
                if random.random() < self.epsilon:
                    self.perform_greedy_agent_move()
                else:
                    self.perform_random_agent_move()
            elif play_mode == 1:
                if random.random() < self.epsilon:
                    self.perform_heuristic_agent_move()
                else:
                    self.perform_random_agent_move()
            elif play_mode == 2:
                if random.random() < self.epsilon:
                    self.perform_nn_agent_move()
                else:
                    self.perform_random_agent_move()
            else:
                print("Invalid play mode")

            self.enter_to_list()
            if self.game_state != "ongoing":
                break

            # opponent move
            if opponent_mode == 0:
                self.perform_random_rival_move()
            elif opponent_mode == 1:
                self.perform_heuristic_rival_move()
            elif opponent_mode == 2:
                self.perform_nn_rival_move()
            else:
                print("Invalid opponent mode")

            self.enter_to_list()

        self.score_boards()
        return self.get_winner()

    def board_to_base3(self,board):
        state = 0
        power = 1
        for r in range(8):
            for c in range(8):
                state += int(board[r, c]) * power
                power *= 3
        return state

    def enter_to_list(self):
        temp = [self.board_to_base3(self.table),0]
        self.games_list.append(temp)

    def return_list(self):
        return self.games_list

    def print_table(self):
        for i, row in enumerate(self.table):
            print(' '.join(map(str, row)))
        print("++++++++")

    def make_human_move(self, row, column):
        move = (row, column)

        if move not in self.empty_indexes:
            return False


        is_legal, flips = self.check_move_legal(move, 2)

        if not is_legal:
            self.check_win()
            return False


        self.table[row, column] = 2
        self.empty_indexes.remove(move)


        for fy, fx in flips:
            self.table[fy, fx] = 2

        self.rival_pieces += 1 + len(flips)
        self.agent_pieces -= len(flips)

        return True
    #using the other two functions for making a heuristic move
    def perform_heuristic_agent_move(self):
        move, flips = self.choose_heuristic_move(player=1)
        self.apply_move(move, flips, player=1)
    #the algorithem for choosing the hueristic move
    def choose_heuristic_move(self, player=1):

        legal_moves = []

        for move in self.empty_indexes:
            is_legal, flips = self.check_move_legal(move, player)
            if is_legal:
                legal_moves.append((move, flips))

        if not legal_moves:
            return None, None

        best_score = float("-inf")
        best_move = None
        best_flips = None

        for (y, x), flips in legal_moves:
            board_copy = self.table.copy()
            board_copy[y, x] = player
            for fy, fx in flips:
                board_copy[fy, fx] = player

            score = self.heuristic_score(board_copy, player)

            if score > best_score:
                best_score = score
                best_move = (y, x)
                best_flips = flips

        return best_move, best_flips
    #applys the hueristic move
    def apply_move(self, move, flips, player=1):

        if move is None or flips is None:
            # No legal moves
            self.check_win()
            return

        self.empty_indexes.remove(move)
        y, x = move
        self.table[y, x] = player

        for fy, fx in flips:
            self.table[fy, fx] = player

        if player == 1:  # agent
            self.agent_pieces += 1 + len(flips)
            self.rival_pieces -= len(flips)
        else:  # human/rival
            self.rival_pieces += 1 + len(flips)
            self.agent_pieces -= len(flips)
    # greedy agent uses board
    def perform_greedy_agent_move(self):
        legal_moves = []

        for move in self.empty_indexes:
            is_legal, flips = self.check_move_legal(move, 1)
            if is_legal:
                legal_moves.append((move, flips))

        if not legal_moves:
            return

        best_score = float("-inf")
        best_move = None
        best_flips = None

        for (y, x), flips in legal_moves:
            self.board_copy = self.table.copy()
            self.board_copy[y, x] = 1

            for fy, fx in flips:
                self.board_copy[fy, fx] = 1

            score = self.check_dct()

            if score > best_score:
                best_score = score
                best_move = (y, x)
                best_flips = flips
        if best_score ==0.500:
            self.dont_know += 1

        if best_move is None:
            self.perform_random_agent_move()
            return

        # apply move
        self.empty_indexes.remove(best_move)
        y, x = best_move
        self.table[y, x] = 1

        for fy, fx in best_flips:
            self.table[fy, fx] = 1
        self.agent_pieces += 1 + len(flips)
        self.rival_pieces -= len(flips)
    #uses the neural network to predict board score (similer operation to greedy)
    def perform_nn_agent_move(self):
        legal_moves = []

        for move in self.empty_indexes:
            is_legal, flips = self.check_move_legal(move, 1)
            if is_legal:
                legal_moves.append((move, flips))

        if not legal_moves:
            return

        best_score = float("-inf")
        best_move = None
        best_flips = None

        for (y, x), flips in legal_moves:
            board_copy = self.table.copy()
            board_copy[y, x] = 1

            for fy, fx in flips:
                board_copy[fy, fx] = 1

            board_str = self.board_to_base3(board_copy)

            score = ai_try_things.predict_score(
                self.model,
                board_str,
                self.device
            )

            if score > best_score:
                best_score = score
                best_move = (y, x)
                best_flips = flips

        if best_move is None:
            self.perform_random_agent_move()
            return

        # apply move
        self.empty_indexes.remove(best_move)
        y, x = best_move
        self.table[y, x] = 1

        for fy, fx in best_flips:
            self.table[fy, fx] = 1

        self.agent_pieces += 1 + len(best_flips)
        self.rival_pieces -= len(best_flips)

    def perform_random_agent_move(self):
        # get all legal moves
        legal_moves = []
        for move in self.empty_indexes:
            is_legal, flips = self.check_move_legal(move, 1)
            if is_legal:
                legal_moves.append((move, flips))

        if not legal_moves:
            self.check_win()
            return

        # pick random legal move
        move, flips = random.choice(legal_moves)
        y, x = move
        self.empty_indexes.remove(move)
        self.table[y, x] = 1

        for fy, fx in flips:
            self.table[fy, fx] = 1

        # update counters
        self.agent_pieces += 1 + len(flips)
        self.rival_pieces -= len(flips)

    def perform_random_rival_move(self):
        # get all legal moves
        legal_moves = []
        for move in self.empty_indexes:
            is_legal, flips = self.check_move_legal(move, 2)
            if is_legal:
                legal_moves.append((move, flips))

        if not legal_moves:
            self.check_win()
            return

        # pick random legal move
        move, flips = random.choice(legal_moves)
        y, x = move
        self.empty_indexes.remove(move)
        self.table[y, x] = 2

        for fy, fx in flips:
            self.table[fy, fx] = 2

        # update counters
        self.rival_pieces += 1 + len(flips)
        self.agent_pieces -= len(flips)

    def perform_heuristic_rival_move(self):
        move, flips = self.choose_heuristic_move(player=2)
        self.apply_move(move, flips, player=2)

    def perform_nn_rival_move(self):
        legal_moves = []
        for move in self.empty_indexes:
            is_legal, flips = self.check_move_legal(move, 2)
            if is_legal:
                legal_moves.append((move, flips))

        if not legal_moves:
            self.check_win()
            return

        best_score = float("-inf")
        best_move = None
        best_flips = None

        for (y, x), flips in legal_moves:
            board_copy = self.table.copy()
            board_copy[y, x] = 2
            for fy, fx in flips:
                board_copy[fy, fx] = 2

            board_str = self.board_to_base3(board_copy)
            score = neural_network.predict_score(self.model, board_str, self.device)

            if score < best_score:  # rival wants to MINIMIZE agent's score
                best_score = score
                best_move = (y, x)
                best_flips = flips

        if best_move is None:
            self.perform_random_rival_move()
            return

        self.apply_move(best_move, best_flips, player=2)

    #gives the hueristic score to a given board (helps with choose hueristic move)
    def heuristic_score(self, board, player):
        opponent = 2 if player == 1 else 1

        position_score = np.sum(self.POSITION_WEIGHTS * (board == player)) - \
                         np.sum(self.POSITION_WEIGHTS * (board == opponent))

        player_count = np.sum(board == player)
        opponent_count = np.sum(board == opponent)
        piece_score = player_count - opponent_count

        player_moves = 0
        opponent_moves = 0

        for move in self.empty_indexes:
            legal_p, _ = self.check_move_legal(move, player)
            legal_o, _ = self.check_move_legal(move, opponent)
            if legal_p:
                player_moves += 1
            if legal_o:
                opponent_moves += 1

        mobility_score = player_moves - opponent_moves

        total_score = (
                3 * position_score +
                2 * mobility_score +
                1 * piece_score
        )

        return total_score
    #checks if the move is legal by checking if the move is in a legal spot, and if there is a streight or diagonal to another friendly piceac
    def check_move_legal(self, move, player):

        DIRECTIONS = [
            (-1, 0), (1, 0), (0, -1), (0, 1),
            (-1, -1), (-1, 1), (1, -1), (1, 1)
        ]
        r0, c0 = move

        if move not in self.empty_indexes:
            return False, []

        opponent = 2 if player == 1 else 1
        all_flips = []

        for dr, dc in DIRECTIONS:
            r, c = r0 + dr, c0 + dc
            temp = []

            while 0 <= r < 8 and 0 <= c < 8:
                cell = self.table[r, c]

                if cell == opponent:
                    temp.append((r, c))
                elif cell == player:
                    if temp:
                        all_flips.extend(temp)
                    break
                else:  # empty
                    break

                r += dr
                c += dc

        return (len(all_flips) > 0), all_flips
    #checks if there are any legal moves (or moves) left. if not updates the game state to whoever got more pieses
    def check_win(self):
        has_agent_move = False
        has_rival_move = False

        for move in self.empty_indexes:
            legal_agent, _ = self.check_move_legal(move, 1)
            legal_rival, _ = self.check_move_legal(move, 2)

            if legal_agent:
                has_agent_move = True
            if legal_rival:
                has_rival_move = True

        if has_agent_move or has_rival_move:
            self.game_state = "ongoing"
            return "ongoing"

        # no legal moves for anyone
        if self.agent_pieces > self.rival_pieces:
            self.game_state = "agent win"
        elif self.rival_pieces > self.agent_pieces:
            self.game_state = "rival win"
        else:
            self.game_state = "ty"

        return self.game_state

    def get_winner(self):
        return self.game_state
    #scores the boards for the dictinary
    def score_boards(self):
        if self.game_state == "agent win":
            score = 1
        if self.game_state == "rival win":
            score = 0
        if self.game_state == "ty":
            score = 0.1
        length = len(self.games_list)
        for i in range(len(self.games_list)):
            self.games_list[i][1] = score * (self.y ** (length - i - 1))

    def check_dct(self):
        board_state = self.board_to_base3(self.board_copy)
        if board_state in self.games_dct:
            return self.games_dct[board_state][0]

        return 0.5

    def get_cell_state(self,row,col):
        return self.table[row][col]

    def get_game_state(self):
        return self.check_win()

    def return_board_count(self):
        return self.boards_count,self.dont_know

    def board_to_string(self, board):
        flat = board.flatten()
        return "".join(str(int(x)) for x in flat)
