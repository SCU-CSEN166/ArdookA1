from datasets import Dataset
from sentence_transformers import (
    CrossEncoder,
    CrossEncoderTrainer,
    CrossEncoderTrainingArguments,
)
from sentence_transformers.cross_encoder.losses import BinaryCrossEntropyLoss


def _pairs_to_dataset(pairs: Sequence[Tuple[str, str, float]]) -> Dataset:
    """Build a clean 3-column HF Dataset so loss functions never see extra columns."""
    return Dataset.from_dict(
        {
            "sentence_1": [str(s1) for s1, _, _ in pairs],
            "sentence_2": [str(s2) for _, s2, _ in pairs],
            "label": [float(lbl) for _, _, lbl in pairs],
        }
    )


def train_cross_encoder_model(
    pairs: Sequence[Tuple[str, str, float]],
    output_dir: str = "./grant_cross_encoder_finetuned",
    base_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
    batch_size: int = 8,
    epochs: int = 3,
    warmup_steps: int = 10,
    test_size: float = 0.2,
    seed: int = 42,
    max_length: int = 512,
    learning_rate: float = 2e-5,
) -> str:
    """Fine-tune a CrossEncoder on (sentence_1, sentence_2, label) pairs and return saved path."""
    if not pairs:
        raise ValueError("Cannot train CrossEncoder with an empty pairs list.")

    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    pair_list = list(pairs)
    if 0.0 < test_size < 1.0 and len(pair_list) >= 5:
        binary_strata = [1 if float(p[2]) >= 0.5 else 0 for p in pair_list]
        stratify = binary_strata if len(set(binary_strata)) > 1 else None
        train_pairs, val_pairs = train_test_split(
            pair_list,
            test_size=test_size,
            random_state=seed,
            stratify=stratify,
        )
    else:
        train_pairs, val_pairs = pair_list, []

    model = CrossEncoder(base_model, num_labels=1, max_length=max_length)
    train_dataset = _pairs_to_dataset(train_pairs)
    eval_dataset = _pairs_to_dataset(val_pairs) if val_pairs else None
    loss = BinaryCrossEntropyLoss(model=model)

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    args = CrossEncoderTrainingArguments(
        output_dir=str(out_path),
        num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        learning_rate=learning_rate,
        warmup_steps=warmup_steps,
        seed=seed,
        eval_strategy="epoch" if eval_dataset is not None else "no",
        save_strategy="no",
        logging_strategy="epoch",
        report_to="none",
    )

    trainer = CrossEncoderTrainer(
        model=model,
        args=args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        loss=loss,
    )
    trainer.train()
    model.save(str(out_path))
    return str(out_path)
