import json
import sys
from common import load

#How similar a guess must be to the clue (currently 12%)
MIN_SIM = 0.12
#A guess must be this strong as best guess (currently 45%)
DROP_RATIO = 0.45
#How similar a leftover card needs to be to guess as a bonus (currently 30%)
LEFTOVER_MIN = 0.30


def main():
    #Pull and set up data
    req = json.load(sys.stdin)
    team = req["team"]
    clue = req["clue"]["word"].lower()
    count = req["clue"]["count"]
    allowed = req["guesses_allowed"]
    unrevealed = [c["word"] for c in req["board"] if not c["revealed"]]

    #Load the vectors and ensure clue is in index, otherwise guesses the first unrevealed card
    _, vecs, index = load()
    unrevealed_known = [w for w in unrevealed if w in index]
    if clue not in index or not unrevealed_known:
        json.dump({"guesses": [unrevealed[0]]}, sys.stdout)
        return

    #Score and rank cards from highest to lowest
    cv = vecs[index[clue]]
    sims = {w: float(vecs[index[w]] @ cv) for w in unrevealed_known}
    ranked = sorted(sims, key=sims.get, reverse=True)

    #Top ranked card is always guessed, then others are considered
    #As long as they are !< Min_Sim and !< Drop_Ratio, it will guess the next too
    guesses = [ranked[0]]
    top = sims[ranked[0]]
    for w in ranked[1:count]:
        if sims[w] >= MIN_SIM and sims[w] >= DROP_RATIO * top:
            guesses.append(w)
        else:
            break

    #This is a bonus guess
    #Only gets here if all main guesses filled the count total and allowed was > count
    if len(guesses) == count and allowed > count:
        left = []

        #Loop over past turns
        for turn in req["history"]:
            #Skips turns when it wasn't our turn and a turn when the spymaster forfeited
            if turn["team"] != team or not turn.get("clue"):
                continue

            #Counts guesses that was our team's color
            found = sum(1 for g in turn["guesses"] if g["result"] == team)
            #Number of clues promised - number actualy found
            missed = turn["clue"]["count"] - found
            #Old clue word
            oc = turn["clue"]["word"].lower()

            #Score the remaining cards against oc
            if missed > 0 and oc in index:
                for w in unrevealed_known:
                    if w not in guesses:
                        left.append((float(vecs[index[w]] @ vecs[index[oc]]), w))

        #Pick the best leftover guess if it's above our Leftover_Min score
        if left:
            s, w = max(left)

            if s >= LEFTOVER_MIN:
                guesses.append(w)

    #Debug and json dump
    print(f"clue={clue} {count} -> {[(g, round(sims.get(g, 0), 2)) for g in guesses]}", file=sys.stderr)
    json.dump({"guesses": guesses[:allowed]}, sys.stdout)

if __name__ == "__main__":
    main()