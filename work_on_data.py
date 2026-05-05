import numpy as np
import json

with open(r"C:\Users\eitan\PycharmProjects\final_reversi_project\boards_for_revesi_hueristic.json", "r") as f:
    df = json.load(f)
def prune_low_score_entries(dct, threshold=3):
    return {k: v for k, v in dct.items() if v[1] >= threshold}

def base3_to_board(base3_key):
    board = np.zeros((8, 8), dtype=int)
    n = base3_key
    for r in range(8):
        for c in range(8):
            board[r, c] = n % 3
            n //= 3
    return board

def board_to_onehot(board):
    vec = []
    for r in range(8):
        for c in range(8):
            one_hot = [0, 0, 0]
            one_hot[board[r, c]] = 1
            vec.extend(one_hot)
    return vec  # length 192

def convert_base3_to_onehot_json(dct):
    new_dct = {}
    for key, value in dct.items():
        board = base3_to_board(int(key))
        vec = board_to_onehot(board)
        # store the one-hot vector as a string key
        new_key = str(vec)
        new_dct[new_key] = value
    return new_dct

with open(r"C:\Users\eitan\PycharmProjects\final_reversi_project\boards_for_revesi_hueristic_for_model.json", "r") as f:
    df = json.load(f)

print("Loaded entries:", len(df))

df_converted = convert_base3_to_onehot_json(df)

print("Converted entries:", len(df_converted))
print("Sample key:", list(df_converted.keys())[0])
print("Sample value:", list(df_converted.values())[0])

with open("boards_onehot.json", "w") as f:
    json.dump(df_converted, f)

# print("Saved to boards_onehot.json")
# # Usage
# df_good= prune_low_score_entries(df, 2)
# print(type(df_good))
# print(len(df_good))
# with open("boards_for_revesi_hueristic_for_model.json", "w") as f:
#     json.dump(df_good, f)