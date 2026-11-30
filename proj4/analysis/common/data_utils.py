import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def get_feature_columns(train_data, schema):
    id_columns = schema.get("id_columns", [])
    label_columns = schema.get("label_columns", [])

    excluded_columns = set(id_columns + label_columns + schema.get("metadata_columns", []))

    feature_columns = [
        column
        for column in train_data.columns
        if column not in excluded_columns
        and pd.api.types.is_numeric_dtype(train_data[column])
    ]

    return feature_columns, label_columns


def load_train_eval_data(data_dir):
    data_dir = Path(data_dir)

    train_path = data_dir / "train.csv"
    eval_path = data_dir / "eval.csv"
    schema_path = data_dir / "schema.json"

    train_data = pd.read_csv(train_path)
    eval_data = pd.read_csv(eval_path)

    with open(schema_path) as f:
        schema = json.load(f)

    feature_columns, label_columns = get_feature_columns(
        train_data,
        schema,
    )

    train_data.attrs["plot_categories"] = schema.get("plot_categories", [])
    if "eval_data" in locals(): eval_data.attrs["plot_categories"] = schema.get("plot_categories", [])
    X_train = train_data[feature_columns].to_numpy(dtype=float)

    X_eval = eval_data[feature_columns].to_numpy(dtype=float)

    return (
        train_data,
        eval_data,
        X_train,
        X_eval,
        feature_columns,
        label_columns,
    )


def load_train_data(data_dir):
    data_dir = Path(data_dir)

    train_path = data_dir / "train.csv"
    schema_path = data_dir / "schema.json"

    train_data = pd.read_csv(train_path)

    with open(schema_path) as f:
        schema = json.load(f)

    feature_columns, label_columns = get_feature_columns(
        train_data,
        schema,
    )

    train_data.attrs["plot_categories"] = schema.get("plot_categories", [])
    if "eval_data" in locals(): eval_data.attrs["plot_categories"] = schema.get("plot_categories", [])
    X_train = train_data[feature_columns].to_numpy(dtype=float)

    return (
        train_data,
        X_train,
        feature_columns,
        label_columns,
    )


def save_embedding(
    embedding,
    output_path,
    column_names,
):
    embedding_df = pd.DataFrame(
        embedding,
        columns=column_names,
    )

    embedding_df.to_csv(
        output_path,
        index=False,
    )


def plot_embedding(
    embedding,
    train_data,
    label_columns,
    xlabel,
    ylabel,
    title,
    output_path,
):
    plt.figure(figsize=(8, 6))

    if label_columns:
        label_column = label_columns[0]

        values = train_data[label_column].fillna("Unannotated").astype(str)
        categories = train_data.attrs.get("plot_categories") or sorted(values.unique())
        if "Unannotated" not in categories: categories = list(categories) + ["Unannotated"]
        cmap = plt.get_cmap("tab20" if len(categories) <= 20 else "gist_ncar", len(categories))
        for i, label in enumerate(categories):
            mask = values == label
            if not mask.any(): continue

            plt.scatter(
                embedding[mask, 0],
                embedding[mask, 1],
                label=str(label),
                color=cmap(i),
                s=12,
                alpha=0.7,
            )

        plt.legend(title=("Predicted cell type" if label_column.startswith("predicted_cell_type") else label_column), bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=7)

    else:
        plt.scatter(
            embedding[:, 0],
            embedding[:, 1],
            alpha=0.7,
        )

    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.title(title)
    plt.tight_layout()

    plt.savefig(
        output_path,
        dpi=300,
    )

    plt.close()

def detect_modality(data_dir):
    schema = json.loads((Path(data_dir) / "schema.json").read_text())
    if schema.get("modality") in ("image", "scrna"):
        return schema["modality"]
    df = pd.read_csv(Path(data_dir) / "train.csv", nrows=5)

    if "pixel_0" in df.columns:
        return "image"

    if "sample_id" in df.columns and "cell_type" in df.columns:
        return "scrna"