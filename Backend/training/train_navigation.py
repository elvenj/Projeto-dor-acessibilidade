import argparse
import hashlib
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch
from torch import nn

from Models.embedding_model import EMBEDDING_MODEL_ID, EMBEDDING_MODEL_REVISION, embedding_model
from Models.navigation_model import CHECKPOINT_PATH, CHECKPOINT_VERSION, NavigationMLP, encode_requests
from Services.navigation import DESTINATIONS, LABELS, navigation_policy, normalize_request


DIRECTORY = Path(__file__).resolve().parent
DEFAULT_EXAMPLES = DIRECTORY / 'navigation_examples.json'
SEED = 42
HIDDEN_SIZE = 64
LEARNING_RATE = 0.008
MAX_EPOCHS = 140
PATIENCE = 18


def read_examples(path: Path) -> dict:
    splits = json.loads(path.read_text(encoding='utf-8'))
    seen = set()
    examples = {}
    for split in ('train', 'validation', 'test'):
        labels = splits[split]
        if set(labels) != set(LABELS) or any(not texts for texts in labels.values()):
            raise ValueError(f'Classes faltantes, vazias ou desconhecidas em {split}.')
        examples[split] = []
        for label, texts in labels.items():
            for text in texts:
                normalized = normalize_request(text)
                if not normalized or normalized in seen:
                    raise ValueError(f'Exemplo vazio ou repetido em {split}: {text!r}')
                seen.add(normalized)
                examples[split].append((text, label))
    return examples


def train_model(splits: dict):
    torch.manual_seed(SEED)
    features = {}
    targets = {}
    for split, examples in splits.items():
        features[split] = encode_requests(embedding_model, [text for text, _ in examples])
        targets[split] = torch.tensor([LABELS.index(label) for _, label in examples])
    model = NavigationMLP(features['train'].shape[1], HIDDEN_SIZE, len(LABELS))
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)
    loss_function = nn.CrossEntropyLoss()
    best_loss = float('inf')
    best_epoch = 0
    best_weights = None
    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        optimizer.zero_grad()
        loss_function(model(features['train']), targets['train']).backward()
        optimizer.step()
        model.eval()
        with torch.inference_mode():
            loss = float(loss_function(model(features['validation']), targets['validation']))
        if loss < best_loss - 1e-5:
            best_loss, best_epoch = loss, epoch
            best_weights = {name: weights.detach().clone() for name, weights in model.state_dict().items()}
        if epoch - best_epoch >= PATIENCE:
            break
    if best_weights is None:
        raise RuntimeError('O treino não produziu um checkpoint válido.')
    model.load_state_dict(best_weights)
    with torch.inference_mode():
        scores = {split: model(vectors).softmax(dim=1) for split, vectors in features.items()}
    return model, scores, best_epoch, best_loss


def evaluate(examples: list, scores: torch.Tensor, minimum_score: float, minimum_margin: float) -> dict:
    correct_destinations = 0
    incorrect_redirects = 0
    classifier_hits = 0
    clarifications = 0
    routed_to_rag = 0
    navigation_requests = sum(label in DESTINATIONS for _, label in examples)
    for (text, expected_label), probabilities in zip(examples, scores, strict=True):
        classifier_hits += LABELS[int(probabilities.argmax())] == expected_label
        decision = navigation_policy(text, probabilities, minimum_score, minimum_margin)
        if decision is None:
            routed_to_rag += 1
        elif decision.action is None:
            clarifications += 1
        elif decision.action.destination_id == expected_label:
            correct_destinations += 1
        else:
            incorrect_redirects += 1
    redirects = correct_destinations + incorrect_redirects
    return {
        'examples': len(examples),
        'classifier_accuracy': classifier_hits / len(examples),
        'navigation_requests': navigation_requests,
        'correct_destinations': correct_destinations,
        'incorrect_redirects': incorrect_redirects,
        'navigation_precision': correct_destinations / redirects if redirects else 0.0,
        'navigation_coverage': correct_destinations / navigation_requests,
        'clarifications': clarifications,
        'routed_to_rag': routed_to_rag,
    }


def calibrate(examples: list, scores: torch.Tensor) -> tuple[float, float]:
    choices = []
    for minimum_score in (0.55, 0.65, 0.75, 0.85, 0.95, 1.01):
        for minimum_margin in (0.10, 0.20, 0.30):
            metrics = evaluate(examples, scores, minimum_score, minimum_margin)
            choices.append((metrics['incorrect_redirects'], -metrics['correct_destinations'],
                            -minimum_score, -minimum_margin))
    _, _, score, margin = min(choices)
    return -score, -margin


def record_mlflow(folder: Path, checkpoint_path: Path, report: dict, examples_path: Path) -> str:
    import mlflow

    folder.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(f"sqlite:///{(folder / 'mlflow.db').resolve().as_posix()}")
    name = 'dor-challenge2-voice-navigation'
    client = mlflow.MlflowClient()
    existing = client.get_experiment_by_name(name)
    experiment_id = (existing.experiment_id if existing else
                     client.create_experiment(name, artifact_location=(folder / 'artifacts').resolve().as_uri()))
    with mlflow.start_run(experiment_id=experiment_id, run_name='minilm-mlp-destino-oficial') as run:
        mlflow.log_params({
            'seed': SEED, 'encoder': EMBEDDING_MODEL_ID, 'encoder_revision': EMBEDDING_MODEL_REVISION,
            'hidden_size': HIDDEN_SIZE, 'learning_rate': LEARNING_RATE,
            'minimum_score': report['minimum_score'], 'minimum_margin': report['minimum_margin'],
        })
        mlflow.set_tag('dataset_sha256', report['dataset_sha256'])
        mlflow.set_tag('data_origin', report['data_origin'])
        mlflow.log_metrics({f'{split}_{key}': value for split in ('validation', 'test')
                            for key, value in report[split].items()})
        mlflow.log_metric('validation_loss', report['validation_loss'])
        mlflow.log_artifact(str(checkpoint_path), 'model')
        mlflow.log_artifact(str(examples_path), 'data')
        mlflow.log_dict({**report, 'mlflow_run_id': run.info.run_id}, 'evaluation.json')
        return run.info.run_id


def main() -> None:
    parser = argparse.ArgumentParser(description='Treina a RNA de navegação por voz do Dør.')
    parser.add_argument('--examples', type=Path, default=DEFAULT_EXAMPLES)
    parser.add_argument('--checkpoint', type=Path, default=CHECKPOINT_PATH)
    parser.add_argument('--report', type=Path, default=DIRECTORY / 'navigation_evaluation.json')
    parser.add_argument('--tracking-dir', type=Path)
    args = parser.parse_args()

    torch.set_num_threads(min(2, torch.get_num_threads()))
    splits = read_examples(args.examples)
    model, scores, best_epoch, validation_loss = train_model(splits)
    minimum_score, minimum_margin = calibrate(splits['validation'], scores['validation'])
    checkpoint = {
        'format_version': CHECKPOINT_VERSION, 'labels': LABELS,
        'encoder_id': EMBEDDING_MODEL_ID, 'encoder_revision': EMBEDDING_MODEL_REVISION,
        'embedding_size': model[0].in_features, 'hidden_size': HIDDEN_SIZE,
        'minimum_score': minimum_score, 'minimum_margin': minimum_margin, 'weights': model.state_dict(),
    }
    args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=args.checkpoint.parent, delete=False) as temporary:
        temp_path = Path(temporary.name)
    try:
        torch.save(checkpoint, temp_path)
        temp_path.replace(args.checkpoint)
    finally:
        temp_path.unlink(missing_ok=True)

    report = {
        'encoder': EMBEDDING_MODEL_ID, 'encoder_revision': EMBEDDING_MODEL_REVISION, 'seed': SEED,
        'data_origin': ('exemplos de desenvolvimento escritos em português' if args.examples.resolve() == DEFAULT_EXAMPLES
                        else 'arquivo de exemplos fornecido ao treinamento'),
        'dataset_sha256': hashlib.sha256(args.examples.read_bytes()).hexdigest(),
        'checkpoint_sha256': hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
        'training_examples': len(splits['train']), 'best_epoch': best_epoch, 'validation_loss': validation_loss,
        'minimum_score': minimum_score, 'minimum_margin': minimum_margin,
        **{split: evaluate(splits[split], scores[split], minimum_score, minimum_margin)
           for split in ('validation', 'test')},
    }
    if args.tracking_dir:
        report['mlflow_run_id'] = record_mlflow(args.tracking_dir, args.checkpoint, report, args.examples)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
