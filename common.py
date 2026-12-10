import os
import numpy as np

#Builds a path to the folder all of this is in
HERE = os.path.dirname(os.path.abspath(__file__))


def load():
    #Loads the vectors.npz
    d = np.load(os.path.join(HERE, "vectors.npz"))

    #The saved words and vectors in the .npz
    words = [str(w) for w in d["words"]]
    vecs = d["vecs"].astype(np.float32)

    #BUilds a dictonary from each word to its row number
    index = {w: i for i, w in enumerate(words)}

    return words, vecs, index