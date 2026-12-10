# Codenames bot
This is my entry for the codenames bot tournament.

## Files and their use

### spymaster.py
- Reads the board and generates clues for my operator

### operative.py
- Guesses words ranked by how related they are to a given clue

### common.py
- Only opens vectors.npz and gives the data to which ever bot asked

### build_vectors.py
- One time script that created the vectors.npz file
- Reads a word relationship file and keeps 400 board words and 15,000 clue candidates

### vectors.npz
- List of related words stored as numbers
- Each word has a row of 100 numbers

### wordlist.txt
- The 400 official board words
- Only used by build_vectors.py
