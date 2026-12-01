import csv

import tenseal as ts
import torch
from torchvision import datasets, transforms

from ckks_inference import evaluate_encrypted
from train import DigitMLP


def load_model(activation):
    model = DigitMLP(activation)
    model.load_state_dict(
        torch.load(f"checkpoints/{activation}.pt", weights_only=True)
    )
    return model.eval()


@torch.no_grad()
def main():
    relu = load_model("relu")
    square = load_model("square")
    test_data = datasets.MNIST(
        "data", train=False, transform=transforms.ToTensor()
    )

    indices = []
    for digit in range(10):
        matches = (test_data.targets == digit).nonzero(as_tuple=True)[0]
        indices.extend(matches[:2].tolist())

    context = ts.context(
        ts.SCHEME_TYPE.CKKS,
        poly_modulus_degree=8192,
        coeff_mod_bit_sizes=[50, 35, 35, 35, 50],
    )
    context.global_scale = 2**35
    context.generate_galois_keys()
    secret_key = context.secret_key()
    context.make_context_public()

    with open("pilot_results.csv", "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow([
            "image_index", "intensity", "label", "relu_prediction",
            "square_prediction", "ckks_prediction", "max_logit_error",
            "square_margin",
        ])

        for intensity in (1.0, 0.5, 0.25):
            relu_correct = square_correct = ckks_correct = disagreements = 0

            for index in indices:
                image, label = test_data[index]
                image = image * intensity
                batch = image.unsqueeze(0)

                relu_pred = relu(batch).argmax().item()
                square_logits = square(batch).squeeze(0)
                square_pred = square_logits.argmax().item()

                encrypted = ts.ckks_vector(context, image.flatten().tolist())
                encrypted_logits = evaluate_encrypted(encrypted, square)
                ckks_logits = torch.tensor(
                    encrypted_logits.decrypt(secret_key), dtype=torch.float64
                )
                ckks_pred = ckks_logits.argmax().item()

                error = (square_logits - ckks_logits).abs().max().item()
                top_two = square_logits.topk(2).values
                margin = (top_two[0] - top_two[1]).item()

                writer.writerow([
                    index, intensity, label, relu_pred, square_pred,
                    ckks_pred, error, margin,
                ])

                relu_correct += relu_pred == label
                square_correct += square_pred == label
                ckks_correct += ckks_pred == label
                disagreements += ckks_pred != square_pred

            print(
                f"{intensity:.0%} intensity | out of {len(indices)} | "
                f"ReLU {relu_correct}, square {square_correct}, CKKS {ckks_correct} | "
                f"square–CKKS disagreements {disagreements}",
                flush=True,
            )


if __name__ == "__main__":
    main()