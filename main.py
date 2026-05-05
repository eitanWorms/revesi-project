import sys
print(sys.executable)
import game
import tournament
tournament = tournament.tournament()
dct = tournament.run_tournament(2,0,2)
print(dct)
games_dct = tournament.return_dct()
board_count,dont_know = tournament.return_things()
top_n = 10
print(f"count: {board_count}, dont know: {dont_know}")

for board, (score, cnt) in sorted(
        games_dct.items(),
        key=lambda x: x[1][1],
        reverse=True
    )[:top_n]:

    print(f"cnt={cnt}, avg_score={score:.3f}")
    print(board)
    print("-" * 40)
# tournament.save_to_json()
# print(tournament.return_dct())