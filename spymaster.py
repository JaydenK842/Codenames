import json
import re
import sys
import numpy as np
from common import load

#Weights that I can tune as needed
#Biggest group that it will try and link
MAX_K = 5
#Weights for each of the card types if we accidently guess one.
W_ASSASSIN = 1.6
W_ENEMY = 1.0
W_BYSTANDER = 0.1
#Reward for each extra word
K_BONUS = 0.25
#How far the assasin should be below our weakest word
ASSASSIN_GAP = 0.08

#Makes sure the clue is legal
def is_legal(clue, board):
    if not re.fullmatch(r"[a-z]{1,30}", clue):
        return False
    
    for c in board:
        w = c["word"].lower()

        if not c["revealed"] and (clue in w or w in clue):
            return False
        
    return True

def main():
    #Pull in and set up data
    req = json.load(sys.stdin)
    team = req["team"]
    board = req["board"]
    words, vecs, index = load()

    #Sort the cards by type
    live = [c for c in board if not c["revealed"]]
    mine = [c["word"] for c in live if c["type"] == team]
    enemy = [c["word"] for c in live if c["type"] not in (team, "bystander", "assassin")]
    byst = [c["word"] for c in live if c["type"] == "bystander"]
    assn = [c["word"] for c in live if c["type"] == "assassin"]

    #Builds a matrix out of the vectors of a list of words
    def mat(ws):
        if len(ws) == 0:
            return np.zeros((0, 100))

        rows = []
        for w in ws:
            row_number = index[w]
            vector = vecs[row_number]
            rows.append(vector)

        return np.stack(rows)

    #Gets all possible clues
    #Every vocabulary word is one except board words and illegal words
    board_words = {c["word"].lower() for c in board}
    cand_idx = []
    for i, w in enumerate(words):
        if w in board_words:
            continue

        if not is_legal(w, board):
            continue
        cand_idx.append(i)
    C = vecs[cand_idx]

    #Scores every clue against every card using matrix math
    S_mine = C @ mat(mine).T

    #Gets the similarity to the closest card in a bad group
    def worst(ws):
        if len(ws) == 0:
            return np.full(len(cand_idx), -1.0)

        card_vectors = mat(ws)
        card_vectors_flipped = card_vectors.T

        similarities = C @ card_vectors_flipped

        return similarities.max(axis=1)
    d_enemy, d_byst, d_assn = worst(enemy), worst(byst), worst(assn)

    #The worst card become's the clue's danger. It's weighted by the weights at the top
    danger = np.maximum.reduce([W_ASSASSIN * d_assn, W_ENEMY * d_enemy, W_BYSTANDER * d_byst])

    #Sorts similarities for each clue to my words from best to worst
    order = np.argsort(-S_mine, axis=1)
    sorted_sims = np.take_along_axis(S_mine, order, axis=1)

    #Tries to find the best clues for any size from 1 - k, which is the max k from the top of the file
    best = (-1e9, None, 1)
    for k in range(1, min(MAX_K, len(mine)) + 1):
        kth = sorted_sims[:, k - 1]
        ok = kth - d_assn > ASSASSIN_GAP

        score = kth - danger + K_BONUS * (k - 1)
        score = np.where(ok, score, -1e9)
        j = int(np.argmax(score))

        if score[j] > best[0]:
            best = (float(score[j]), cand_idx[j], k)
        
        if k == 1 and len(mine) == 0:
            break

    #If ci is none, it picks the least risky clue, otherwise ci is our best option
    score, ci, k = best
    if ci is None:
        j = int(np.argmax(sorted_sims[:, 0] - danger))
        ci, k = cand_idx[j], 1
    clue = words[ci]

    #Debug and json dump
    print(f"clue={clue} count={k} score={score:.3f}", file=sys.stderr)
    json.dump({"clue": clue, "count": k}, sys.stdout)

if __name__ == "__main__":
    main()
