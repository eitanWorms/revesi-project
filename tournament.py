from game import Game
import json
class tournament():
    def __init__(self):
        self.game1 = Game()
        self.dct_games = {}
        self.dont_know = 0
        self.board_count = 0
    def run_tournament(self,runs,game_mode,opponent_mode):
        self.game1 = Game()
        self.dct = {"agent win":0,"rival win":0,"ty":0}
        #runs number of game runs
        for run in range(runs):
            self.game1.play(game_mode,opponent_mode)
            result = self.game1.play(game_mode,opponent_mode)
            self.dct[result] += 1
            self.enter_to_dct()
            count,conf = self.game1.return_board_count()
            self.board_count += count
            self.dont_know += conf

            game1 = Game()
            if(run%1000 == 0):
                game1.print_table()
                print(run)

        return self.dct

    def enter_to_dct(self):
        data = self.game1.return_list()  # list of [board_string, score]

        for board, score in data:
            if board not in self.dct_games:
                self.dct_games[board] = [score, 1]
            else:
                old_score, cnt = self.dct_games[board]
                new_avg = (old_score * cnt + score) / (cnt + 1)
                self.dct_games[board] = [new_avg, cnt + 1]

    def return_dct(self):
        return self.dct_games

    def return_things(self):
        return self.board_count,self.dont_know

    def save_to_json(self):
        with open("boards_for_revesi_hueristic.json", "w") as f:
            json.dump(self.dct_games, f)
