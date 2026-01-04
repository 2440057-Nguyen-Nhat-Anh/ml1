import mlflow
import ktrain
from ktrain import text
from preprocessing import load_and_preprocess

mlflow.set_experiment("BBC_Text_Classification_BERT")

df = load_and_preprocess("data/bbc-text.csv")

trn, val, preproc = text.texts_from_df(
    df,
    text_column='text_final',
    label_columns='category',
    preprocess_mode='bert',
    maxlen=300
)

with mlflow.start_run(run_name="BERT"):
    model = text.text_classifier(
        'bert',
        train_data=trn,
        preproc=preproc
    )

    learner = ktrain.get_learner(
        model,
        train_data=trn,
        val_data=val,
        batch_size=4
    )

    learner.fit_onecycle(2e-5, 2)

    loss, acc = learner.validate(class_names=preproc.get_classes())
    mlflow.log_metric("accuracy", acc)
