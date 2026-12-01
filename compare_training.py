import tenseal as ts
import torch
from torch.nn import functional as F
from torchvision.datasets import MNIST


def select_digits(dataset, examples_per_digit, seed):
    generator = torch.Generator().manual_seed(seed)
    indices = []

    for digit in (0, 1):
        matches = (dataset.targets == digit).nonzero(as_tuple=True)[0]
        order = torch.randperm(len(matches), generator=generator)
        indices.extend(matches[order[:examples_per_digit]].tolist())

    images = dataset.data[indices].unsqueeze(1).double() / 255.0
    labels = dataset.targets[indices]

    # Average each 7x7 patch to get 16 features per image.
    features = F.avg_pool2d(images, kernel_size=7).flatten(start_dim=1)

    # The weight on the constant feature acts as the learned bias.
    features = torch.cat([features, torch.ones_like(features[:, :1])], dim=1)
    return features, labels


def train_plaintext(features, targets, step_scale):
    # The first update starts at zero, so the residual is just targets.
    weights = features.T @ (targets * step_scale)

    # The second update uses the predictions from the first set of weights.
    residual = targets - features @ weights
    return weights + step_scale * (features.T @ residual)


def encrypt_columns(context, features):
    return [ts.ckks_vector(context, column.tolist()) for column in features.T]


def score_encrypted(columns, weights):
    # TenSEAL broadcasts each encrypted scalar weight over its feature column.
    scores = columns[0] * weights[0]
    for column, weight in zip(columns[1:], weights[1:]):
        scores = scores + column * weight
    return scores


def train_encrypted(columns, targets, step_scale):
    # First update. The targets are public, and the dot products are encrypted.
    scaled_targets = [target * step_scale for target in targets]
    weights = [column.dot(scaled_targets) for column in columns]

    # Second update. Both the predictions and residuals remain encrypted.
    scores = score_encrypted(columns, weights)
    residual = (-scores) + targets
    return [
        weight + column.dot(residual) * step_scale
        for column, weight in zip(columns, weights)
    ]


def main():
    train_data = MNIST("data", train = True, download = True)
    test_data = MNIST("data", train = False, download = True)

    x_train, train_labels = select_digits(train_data, 10, seed=0)
    x_test, test_labels = select_digits(test_data, 100, seed=1)

    # Encode digit 0 as -1 and digit 1 as +1.
    targets = 2 * train_labels.double() - 1
    learning_rate = 1.0
    step_scale = learning_rate / len(targets)

    # Run A. Train and evaluate in plaintext.
    plaintext_weights = train_plaintext(x_train, targets, step_scale)
    plaintext_scores = x_test @ plaintext_weights

    # Client setup for run B. Encrypt the training and test features.
    context = ts.context(
        ts.SCHEME_TYPE.CKKS,
        poly_modulus_degree=16384,
        coeff_mod_bit_sizes=[50] + [35] * 7 + [50],
    )
    context.global_scale = 2**35
    context.generate_galois_keys()
    secret_key = context.secret_key()

    train_columns = encrypt_columns(context, x_train)
    test_columns = encrypt_columns(context, x_test)
    context.make_context_public()

    # Run B. Train and evaluate using the public context.
    encrypted_weights = train_encrypted(
        train_columns, targets.tolist(), step_scale
    )
    encrypted_scores = score_encrypted(test_columns, encrypted_weights)

    # The client decrypts the test scores. The weights stay encrypted.
    ckks_scores = torch.tensor(
        encrypted_scores.decrypt(secret_key), dtype=torch.float64
    )

    plaintext_predictions = (plaintext_scores >= 0).long()
    ckks_predictions = (ckks_scores >= 0).long()

    plaintext_accuracy = (plaintext_predictions == test_labels).double().mean()
    ckks_accuracy = (ckks_predictions == test_labels).double().mean()
    agreement = (plaintext_predictions == ckks_predictions).double().mean()
    max_error = (plaintext_scores - ckks_scores).abs().max()

    print(f"Training images:       {len(train_labels)}")
    print(f"Test images:           {len(test_labels)}")
    print("Gradient steps:        2")
    print(f"Plaintext accuracy:    {plaintext_accuracy:.1%}")
    print(f"CKKS accuracy:         {ckks_accuracy:.1%}")
    print(f"Prediction agreement:  {agreement:.1%}")
    print(f"Max score difference:  {max_error:.3e}")
    print("\nLabel   Plain score   CKKS score")
    for label, plain, ckks in zip(test_labels, plaintext_scores, ckks_scores):
        print(f"{label.item():5d}   {plain.item():11.6f}   {ckks.item():10.6f}")


if __name__ == "__main__":
    main()