## Preprocessing Python files for training and test datasets:

- `clean_imdb.py` and `clean_spotify.py` keep only relevant information from the datasets. 
- `create_movie_sft.py` and `create_music_sft.py` create the movie and music training and test files that will be used to train Qwen2.5-0.5B-Instruct.
- `create_combined_sft.py` creates the combined movies and music training and test files.
- `combine_training_data.py` combines the three training datasets ("movie_train.jsonl", "music_train.jsonl", "combined_train.jsonl").
- `validate_combined_sft.py`, `validate_movie_sft.py`, and `validate_music_sft.py` simply were there to double-check the files were created correctly.

Datasets are sourced from [Kaggle](https://www.kaggle.com/datasets/wardabilal/spotify-global-music-dataset-20092025) and the [IMDb non-commercial datasets](https://data.imdb.com/non-commercial-datasets/).

## To run the files on the datasets:

```bash
# place datasets linked above in the same folder as the python files (they must be named: "spotify_data.csv", "title.basics.tsv", and "title.ratings.tsv")
# run in this order:
python clean_imdb.py
python clean_spotify.py
python create_movie_sft.py
python create_music_sft.py
python create_combined_sft.py
python combine_training_data.py
```
