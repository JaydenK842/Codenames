import gzip
import re
import sys
import numpy as np
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from wordfreq import top_n_list

#Settings
DEFAULT_GLOVE_PATH = "glove100.gz"
WORDLIST_PATH = "wordlist.txt"
OUTPUT_PATH = "vectors.npz"
N_CANDIDATES = 15000
CLUE_PATTERN = r"[a-z]{3,12}"
COMMON_WORD_COUNT = 60000

#The 400 board words
def read_board_words(path):
    with open(path) as f:
        return [line.strip() for line in f if line.strip()]

#Returns a dictionary of words pointing to a vector
def read_glove(path):
    glove = {}

    with gzip.open(path, "rt", encoding="utf8") as f:
        for line in f:
            parts = line.rstrip().split(" ")
            glove[parts[0]] = np.asarray(parts[1:], dtype=np.float32)
    
    return glove, list(glove)

#Chooses clue words
def pick_candidates(glove_order, board_words):
    real_words = set(top_n_list("en", COMMON_WORD_COUNT))
    board_set = set(board_words)

    candidates = [
        w for w in glove_order
        if re.fullmatch(CLUE_PATTERN, w)
        and w in real_words
        and w not in board_set
        and w not in ENGLISH_STOP_WORDS
    ]

    return candidates[:N_CANDIDATES]

#Finds the vector for a word
def word_vector(word, glove):
    return np.mean([glove[part] for part in word.split("_")], axis=0)

#Builds a matrix for the words. Lot of fancy math that I barely remember how it works
def build_matrix(words, glove, n_board):
    matrix = np.array([word_vector(w, glove) for w in words], dtype=np.float32)

    matrix -= matrix[n_board:].mean(axis=0)

    matrix /= np.linalg.norm(matrix, axis=1, keepdims=True) + 1e-9

    return matrix

#Does all the fancy stuff from above
def main():
    glove_path = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_GLOVE_PATH

    board_words = read_board_words(WORDLIST_PATH)
    glove, glove_order = read_glove(glove_path)
    candidates = pick_candidates(glove_order, board_words)

    words = board_words + candidates
    matrix = build_matrix(words, glove, n_board=len(board_words))

    np.savez_compressed(
        OUTPUT_PATH,
        words=np.array(words),
        vecs=matrix.astype(np.float16),
    )
    print(f"Saved {OUTPUT_PATH}: {matrix.shape[0]} words x {matrix.shape[1]} dimensions")

if __name__ == "__main__":
    main()