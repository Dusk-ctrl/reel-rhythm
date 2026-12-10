## Notebooks for model training:

- Download and put each notebook in Google Colab.
- Connect to a GPU runtime (G4 or A100 preferred, but L4 or T4 are passable).
- Run the cells in order.
- Both notebooks assume connection to Google Drive.

## For SFT (sft_training.ipynb):
- Make sure and upload "train_all.jsonl" when prompted by a cell.
## For GRPO (grpo_training.ipynb):
- Upload "train_all.jsonl", "movies_clean.csv", and "spotify_clean.csv" when prompted.

#### The .jsonl and .csv files were created by following instructions associated with the /preprocessing/ directory. (The files themselves are too large to upload to GitHub).

#### Run 'sft_training' before 'grpo_training.'
