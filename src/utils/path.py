import os

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


PATH_TO_DATA_FOLDER = os.path.join(REPO_ROOT, "dataset")
PATH_TO_MODELS = os.path.join(REPO_ROOT, "models")

PATH_TO_HYPSO_DATA_FOLDER = os.path.join(PATH_TO_DATA_FOLDER, "Hypso")
PATH_MODEL_HYPSO = os.path.join(PATH_TO_MODELS, "Hypso")
PATH_HYPSO_DATA_UNLABELED = os.path.join(
    PATH_TO_HYPSO_DATA_FOLDER, "train", "unlabeled"
)
PATH_HYPSO_DATA_LABELED = os.path.join(PATH_TO_HYPSO_DATA_FOLDER, "train", "labeled")
PATH_STATS_HYPSO = os.path.join(PATH_TO_HYPSO_DATA_FOLDER, "train", "stats")

######################## WHU-HI-HANCHUAN ########################
PATH_TO_WHU_HI_HANCHUAN_DATA_FOLDER = os.path.join(
    PATH_TO_DATA_FOLDER, "WHU-Hi-HanChuan"
)
PATH_MODELS_WHU_HI_HANCHUAN = os.path.join(PATH_TO_MODELS, "WHU_Hi_HanChuan")
PATH_STATS_WHU_HI_HANCHUAN = os.path.join(PATH_TO_WHU_HI_HANCHUAN_DATA_FOLDER, "stats")
